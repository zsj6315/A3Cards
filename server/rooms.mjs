import { randomUUID } from 'node:crypto';
import {
  applyGameAction,
  createGame,
} from '../src/game/index.ts';
import { AiPlayer } from '../src/ai/AiPlayer.ts';
import {
  loadRoomSnapshots,
  recordMatch,
  removeRoomSnapshot,
  saveRoomSnapshot,
} from './db.mjs';
import { buildGameView, currentActor } from './gameView.mjs';

const CODE_ALPHABET = 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789';
const TARGETS = new Set([15, 20, 25, 30]);
const envMs = (name, fallback) => {
  const value = Number(process.env[name]);
  return Number.isFinite(value) && value >= 0 ? value : fallback;
};
const DISCONNECT_GRACE = envMs('A3_DISCONNECT_GRACE_MS', 30_000);
const NEXT_ROUND_DELAY = envMs('A3_NEXT_ROUND_DELAY_MS', 10_000);
const AI_DELAY = envMs('A3_AI_DELAY_MS', 900);
const HUMAN_TIMEOUT = envMs('A3_HUMAN_TIMEOUT_MS', 20_000);
const DEAL_MS = envMs('A3_DEAL_MS', 5_700);
const HAND_READY_MS = envMs('A3_HAND_READY_MS', 7_500);
const CONFIRM_MS = envMs('A3_CONFIRM_MS', 10_000);
const AI_CONFIRM_MS = envMs('A3_AI_CONFIRM_MS', 800);
const AI_REVEAL_MS = envMs('A3_AI_REVEAL_MS', 300);
const GIVE_MS = envMs('A3_TRIBUTE_GIVE_MS', 5_000);
const AI_GIVE_MS = envMs('A3_AI_GIVE_MS', 900);
const GIVE_HOLD_MS = envMs('A3_GIVE_HOLD_MS', 2_000);
const TRIBUTE_DISTRIBUTE_MS = envMs('A3_TRIBUTE_DISTRIBUTE_MS', 1_600);
const RECEIVE_MS = envMs('A3_TRIBUTE_RECEIVE_MS', 5_000);
const AI_RECEIVE_MS = envMs('A3_AI_RECEIVE_MS', 700);
const PICK_HOLD_MS = envMs('A3_PICK_HOLD_MS', 2_000);
const EMPTY_ROOM_TTL = envMs('A3_EMPTY_ROOM_TTL_MS', 30 * 60_000);
const WAITING_ROOM_TTL = envMs('A3_WAITING_ROOM_TTL_MS', 6 * 60 * 60_000);
export const ROOM_CLEANUP_INTERVAL = envMs('A3_ROOM_CLEANUP_INTERVAL_MS', 60_000);

const rooms = new Map();
const gameTimers = new Map();
const roundTimers = new Map();
const disconnectTimers = new Map();
const setupTimers = new Map();
const pickTimers = new Map();
let notify = () => {};

function persistRoom(room) {
  void saveRoomSnapshot(room).catch((error) => {
    console.error(`[db] save room ${room.code} failed:`, error instanceof Error ? error.message : error);
  });
}

function persistMatch(input) {
  void recordMatch(input).catch((error) => {
    console.error(`[db] record match ${input.id} failed:`, error instanceof Error ? error.message : error);
  });
}

function dropRoomSnapshot(code) {
  void removeRoomSnapshot(code).catch((error) => {
    console.error(`[db] remove room ${code} failed:`, error instanceof Error ? error.message : error);
  });
}

export function setRoomNotifier(fn) {
  notify = fn;
}

function roomError(status, message) {
  const error = new Error(message);
  error.status = status;
  return error;
}

function newCode() {
  for (;;) {
    let code = '';
    for (let i = 0; i < 6; i += 1) {
      code += CODE_ALPHABET[Math.floor(Math.random() * CODE_ALPHABET.length)];
    }
    if (!rooms.has(code)) return code;
  }
}

function emptySeat(seat) {
  return {
    seat,
    userId: null,
    name: null,
    ai: false,
    reservedFor: null,
    autoReclaim: false,
    ready: false,
    connected: false,
  };
}

function activeSeat(room, userId) {
  return room.seats.find((seat) => seat.userId === userId) ?? null;
}

function reservedSeat(room, userId) {
  return room.seats.find((seat) => seat.reservedFor === userId) ?? null;
}

function findRoomForUser(userId) {
  for (const room of rooms.values()) {
    if (activeSeat(room, userId) || reservedSeat(room, userId)) return room;
  }
  return null;
}

function touchRoom(room) {
  const now = Date.now();
  room.seq = (room.seq ?? 0) + 1;
  room.lastActivityAt = now;
  const humans = room.seats.filter((seat) => seat.userId).length;
  if (humans === 0) {
    if (!room.emptySince) room.emptySince = now;
  } else {
    room.emptySince = null;
  }
  persistRoom(room);
  notify();
}

function clearTimer(map, code) {
  const timer = map.get(code);
  if (timer) clearTimeout(timer);
  map.delete(code);
}

function clearGameTimer(room) {
  clearTimer(gameTimers, room.code);
}

function clearRoundTimer(room) {
  clearTimer(roundTimers, room.code);
}

function clearDisconnectTimer(code, seat) {
  clearTimer(disconnectTimers, `${code}:${seat}`);
}

function clearSetupTimers(room) {
  const timers = setupTimers.get(room.code);
  if (timers) {
    for (const timer of timers) clearTimeout(timer);
  }
  setupTimers.delete(room.code);
}

function clearPickTimer(room) {
  clearTimer(pickTimers, room.code);
}

function scheduleSetupTimer(room, delay, fn) {
  const timers = setupTimers.get(room.code) ?? new Set();
  const timer = setTimeout(() => {
    timers.delete(timer);
    if (timers.size === 0) setupTimers.delete(room.code);
    fn();
  }, Math.max(0, delay));
  timers.add(timer);
  setupTimers.set(room.code, timers);
  return timer;
}

function clearRoomTimers(room) {
  clearGameTimer(room);
  clearRoundTimer(room);
  clearSetupTimers(room);
  clearPickTimer(room);
  for (const seat of room.seats) clearDisconnectTimer(room.code, seat.seat);
}

function filled(room) {
  return room.seats.every((seat) => seat.ai || Boolean(seat.userId));
}

function canStart(room, userId) {
  if (room.status !== 'waiting' || room.hostId !== userId) return false;
  if (!filled(room)) return false;
  return room.seats.every((seat) => seat.ai || seat.ready);
}

function seatName(seat) {
  if (seat.ai) {
    if (seat.reservedFor) return seat.name ?? `AI ${seat.seat + 1}`;
    return `AI ${seat.seat + 1}`;
  }
  return seat.name ?? '空位';
}

function startHint(room, userId) {
  if (room.status === 'playing') return '对局进行中';
  if (room.hostId !== userId) return '只有房主可以开始';
  if (!filled(room)) return '还有空位：等待玩家加入或设为 AI';
  if (room.seats.some((seat) => !seat.ai && !seat.ready)) return '等待所有真人准备';
  return '可以开始';
}

function roomSummary(room) {
  const humans = room.seats.filter((seat) => seat.userId).length;
  const ai = room.seats.filter((seat) => seat.ai).length;
  const hostSeat = room.hostId
    ? room.seats.find((seat) => seat.userId === room.hostId) ?? null
    : null;
  return {
    code: room.code,
    name: room.name,
    visibility: room.visibility,
    target: room.target,
    status: room.status,
    hostName: hostSeat ? hostSeat.name : null,
    humans,
    ai,
    filled: humans + ai,
    createdAt: room.createdAt,
  };
}

function roomView(room, userId) {
  const hostSeat = room.hostId
    ? room.seats.find((seat) => seat.userId === room.hostId) ?? null
    : null;
  const yourSeat = activeSeat(room, userId) ?? reservedSeat(room, userId);
  return {
    code: room.code,
    name: room.name,
    visibility: room.visibility,
    target: room.target,
    status: room.status,
    hostSeat: hostSeat ? hostSeat.seat : null,
    hostName: hostSeat ? hostSeat.name : null,
    isHost: Boolean(hostSeat && hostSeat.userId === userId),
    yourSeat: yourSeat ? yourSeat.seat : null,
    youActive: Boolean(yourSeat && yourSeat.userId === userId),
    youReserved: Boolean(yourSeat && yourSeat.reservedFor === userId),
    canStart: canStart(room, userId),
    startHint: startHint(room, userId),
    createdAt: room.createdAt,
    startedAt: room.startedAt ?? null,
    seq: room.seq ?? 0,
    seats: room.seats.map((seat) => ({
      seat: seat.seat,
      name: seatName(seat),
      ai: seat.ai,
      reserved: Boolean(seat.reservedFor),
      ready: seat.ready,
      connected: seat.connected,
      isHost: Boolean(hostSeat && hostSeat.seat === seat.seat),
      you: seat.userId === userId || seat.reservedFor === userId,
      empty: !seat.ai && !seat.userId,
    })),
  };
}

export function publicRooms() {
  return [...rooms.values()]
    .filter((room) => room.visibility === 'public')
    .sort((a, b) => b.createdAt - a.createdAt)
    .map(roomSummary);
}

export function stateFor(userId) {
  const room = findRoomForUser(userId);
  const active = room ? activeSeat(room, userId) : null;
  return {
    type: 'state',
    lobby: { rooms: publicRooms() },
    room: room ? roomView(room, userId) : null,
    game: room && active ? buildGameView(room, active.seat) : null,
  };
}

export function createRoom(user, input) {
  const existing = findRoomForUser(user.id);
  if (existing && activeSeat(existing, user.id)) {
    throw roomError(409, '请先退出当前房间');
  }
  releaseReservations(user.id, null);
  const code = newCode();
  const now = Date.now();
  const room = {
    code,
    name: String(input.roomName ?? '').trim().slice(0, 16) || `${user.displayName}的房间`,
    visibility: input.visibility === 'private' ? 'private' : 'public',
    target: TARGETS.has(Number(input.target)) ? Number(input.target) : 15,
    status: 'waiting',
    hostId: user.id,
    createdAt: now,
    lastActivityAt: now,
    emptySince: null,
    startedAt: null,
    seats: [emptySeat(0), emptySeat(1), emptySeat(2), emptySeat(3)],
    game: null,
    setup: null,
    lastPass: null,
    lastPick: null,
    returnInfo: null,
    pickHoldUntil: null,
    pickStarted: false,
    gameDeadline: null,
    nextRound: null,
    matchId: null,
    matchStartedAt: null,
    seq: 1,
  };
  const seat = room.seats[0];
  seat.userId = user.id;
  seat.name = user.displayName;
  seat.connected = true;
  rooms.set(code, room);
  persistRoom(room);
  notify();
  return room;
}

function releaseReservations(userId, keepCode) {
  let changed = false;
  for (const room of rooms.values()) {
    if (room.code === keepCode) continue;
    for (const seat of room.seats) {
      if (seat.reservedFor === userId) {
        seat.reservedFor = null;
        seat.autoReclaim = false;
        changed = true;
      }
    }
    if (changed) {
      room.seq = (room.seq ?? 0) + 1;
      persistRoom(room);
    }
    changed = false;
  }
}

function reclaimSeat(room, seat, user) {
  seat.ai = false;
  seat.userId = user.id;
  seat.reservedFor = null;
  seat.autoReclaim = false;
  seat.name = user.displayName;
  seat.connected = true;
  seat.ready = false;
  clearDisconnectTimer(room.code, seat.seat);
  if (!room.hostId) room.hostId = user.id;
}

export function joinRoom(room, user) {
  const existing = findRoomForUser(user.id);
  if (existing && existing.code !== room.code && activeSeat(existing, user.id)) {
    throw roomError(409, '请先退出当前房间');
  }
  releaseReservations(user.id, room.code);

  const active = activeSeat(room, user.id);
  if (active) {
    active.name = user.displayName;
    active.connected = true;
    clearDisconnectTimer(room.code, active.seat);
    if (!room.hostId) room.hostId = user.id;
    touchRoom(room);
    return;
  }

  const reserved = reservedSeat(room, user.id);
  if (reserved) {
    reclaimSeat(room, reserved, user);
    touchRoom(room);
    scheduleGame(room);
    return;
  }

  if (room.status !== 'waiting') {
    throw roomError(409, '对局已开始，只有退出后保留的座位可以返回');
  }

  let seat = room.seats.find((current) => !current.ai && !current.userId);
  if (!seat) seat = room.seats.find((current) => current.ai && !current.reservedFor);
  if (!seat) throw roomError(409, '房间已满');
  seat.ai = false;
  seat.userId = user.id;
  seat.name = user.displayName;
  seat.connected = true;
  seat.ready = false;
  if (!room.hostId) room.hostId = user.id;
  touchRoom(room);
}

function transferHost(room, leavingUserId) {
  if (room.hostId !== leavingUserId) return;
  const next = room.seats.find((seat) => seat.userId && seat.userId !== leavingUserId);
  room.hostId = next ? next.userId : null;
}

export function leaveRoom(room, userId, explicit = true) {
  const seat = activeSeat(room, userId);
  if (!seat) throw roomError(409, '你不在这个房间里');
  clearDisconnectTimer(room.code, seat.seat);
  const oldName = seat.name;
  seat.ai = true;
  seat.userId = null;
  seat.reservedFor = userId;
  seat.autoReclaim = !explicit;
  seat.name = oldName;
  seat.connected = false;
  seat.ready = true;
  if (room.setup?.phase === 'confirm' && !room.setup.confirmed.includes(seat.seat)) {
    room.setup.confirmed.push(seat.seat);
    maybeAdvanceSetup(room);
  }
  transferHost(room, userId);
  clearGameTimer(room);
  touchRoom(room);
  scheduleGame(room);
}

export function setReady(room, userId, ready) {
  const seat = activeSeat(room, userId);
  if (!seat) throw roomError(409, '你不在这个房间里');
  if (room.status !== 'waiting') throw roomError(409, '对局已开始');
  seat.ready = Boolean(ready);
  touchRoom(room);
}

export function setTarget(room, userId, target) {
  if (room.hostId !== userId) throw roomError(403, '只有房主可以修改目标分');
  if (room.status !== 'waiting') throw roomError(409, '对局已开始');
  const value = Number(target);
  if (!TARGETS.has(value)) throw roomError(400, '目标分不合法');
  room.target = value;
  touchRoom(room);
}

export function setAi(room, userId, seatIndex, enabled) {
  if (room.hostId !== userId) throw roomError(403, '只有房主可以调整 AI');
  if (room.status !== 'waiting') throw roomError(409, '对局已开始');
  const seat = room.seats[Number(seatIndex)];
  if (!seat) throw roomError(400, '座位不存在');
  if (enabled) {
    if (seat.userId || seat.ai) throw roomError(409, '座位不是空位');
    seat.ai = true;
    seat.name = null;
    seat.ready = true;
    seat.connected = false;
  } else {
    if (!seat.ai || seat.reservedFor) throw roomError(409, '这个 AI 座位不能取消');
    seat.ai = false;
    seat.name = null;
    seat.ready = false;
  }
  touchRoom(room);
}

export function beginSetup(room) {
  const now = Date.now();
  clearSetupTimers(room);
  room.lastPass = null;
  room.lastPick = null;
  room.returnInfo = null;
  room.pickHoldUntil = null;
  room.pickStarted = false;
  room.setup = {
    phase: 'deal',
    startedAt: now,
    dealStartedAt: now,
    handReadyAt: now + HAND_READY_MS,
    deadline: now + DEAL_MS,
    confirmed: [],
    giverOrder: [],
    giverIndex: 0,
    givenSeats: [],
    receiveConfirmed: [],
  };
  scheduleSetupTimer(room, DEAL_MS, () => enterConfirm(room));
  touchRoom(room);
}

function enterConfirm(room) {
  if (!room.setup || room.setup.phase !== 'deal') return;
  clearSetupTimers(room);
  room.setup.phase = 'confirm';
  room.setup.deadline = Date.now() + CONFIRM_MS;
  room.setup.confirmed = [];
  room.setup.giverOrder = [];
  room.setup.giverIndex = 0;
  room.setup.givenSeats = [];
  room.setup.receiveConfirmed = [];
  touchRoom(room);

  scheduleSetupTimer(room, AI_CONFIRM_MS, () => {
    if (!room.setup || room.setup.phase !== 'confirm') return;
    for (const seat of room.seats) {
      if (seat.ai && !room.setup.confirmed.includes(seat.seat)) {
        room.setup.confirmed.push(seat.seat);
      }
    }
    touchRoom(room);
    maybeAdvanceSetup(room);
  });

  const soloSeat = room.game?.round?.teams.solo
    ? room.game.round.teams.soloSeat
    : undefined;
  if (soloSeat !== undefined && room.seats[soloSeat]?.ai) {
    scheduleSetupTimer(room, AI_REVEAL_MS, () => {
      if (!room.setup || room.setup.phase !== 'confirm') return;
      if (new AiPlayer(soloSeat).shouldRevealSolo(room.game)) {
        revealInConfirm(room, soloSeat);
      }
    });
  }

  scheduleSetupTimer(room, CONFIRM_MS, () => {
    if (!room.setup || room.setup.phase !== 'confirm') return;
    room.setup.confirmed = [0, 1, 2, 3];
    touchRoom(room);
    maybeAdvanceSetup(room);
  });
}

function confirmSeat(room, seat) {
  if (!room.setup || room.setup.phase !== 'confirm') {
    throw roomError(409, '当前不在确认手牌阶段');
  }
  if (!room.setup.confirmed.includes(seat)) {
    room.setup.confirmed.push(seat);
  }
  touchRoom(room);
  maybeAdvanceSetup(room);
}

function maybeAdvanceSetup(room) {
  if (!room.setup || room.setup.phase !== 'confirm') return;
  if (room.setup.confirmed.length < 4) return;
  clearSetupTimers(room);
  const delay = Math.max(0, (room.setup.handReadyAt ?? 0) - Date.now());
  scheduleSetupTimer(room, delay, () => beginGiveOrPlay(room));
}

function revealInConfirm(room, seat) {
  if (!room.game || !room.setup || room.setup.phase !== 'confirm') return;
  const result = applyGameAction(room.game, { type: 'REVEAL', player: seat });
  if (!result.ok) {
    console.warn(`[game] reveal rejected in ${room.code}: ${result.error}`);
    return;
  }
  room.game = result.state;
  touchRoom(room);
}

function beginGiveOrPlay(room) {
  if (!room.setup || room.setup.phase !== 'confirm') return;
  clearSetupTimers(room);
  if (room.game?.lastTribute) {
    beginGive(room);
    return;
  }
  finishSetup(room);
}

function beginGive(room) {
  if (!room.setup || !room.game?.lastTribute) {
    finishSetup(room);
    return;
  }
  const givers = room.game.lastTribute.plan.givers;
  if (givers.length === 0) {
    startDistribute(room);
    return;
  }
  room.setup.phase = 'give';
  room.setup.giverOrder = [...givers];
  room.setup.giverIndex = 0;
  room.setup.givenSeats = [];
  room.setup.receiveConfirmed = [];
  room.setup.deadline = Date.now() + GIVE_MS;
  touchRoom(room);
  scheduleGiver(room);
}

function scheduleGiver(room) {
  clearSetupTimers(room);
  if (!room.setup || room.setup.phase !== 'give') return;
  const giver = room.setup.giverOrder[room.setup.giverIndex];
  if (giver === undefined) {
    room.setup.deadline = Date.now() + GIVE_HOLD_MS;
    touchRoom(room);
    scheduleSetupTimer(room, GIVE_HOLD_MS, () => startDistribute(room));
    return;
  }
  room.setup.deadline = Date.now() + GIVE_MS;
  touchRoom(room);
  const seat = room.seats[giver];
  const delay = seat?.ai ? AI_GIVE_MS : GIVE_MS;
  scheduleSetupTimer(room, delay, () => confirmGiver(room, giver));
}

function confirmGiver(room, giver) {
  if (!room.setup || room.setup.phase !== 'give') return;
  if (room.setup.giverOrder[room.setup.giverIndex] !== giver) return;
  if (!room.setup.givenSeats.includes(giver)) {
    room.setup.givenSeats.push(giver);
  }
  room.setup.giverIndex += 1;
  clearSetupTimers(room);
  if (room.setup.giverIndex >= room.setup.giverOrder.length) {
    room.setup.deadline = Date.now() + GIVE_HOLD_MS;
    touchRoom(room);
    scheduleSetupTimer(room, GIVE_HOLD_MS, () => startDistribute(room));
    return;
  }
  scheduleGiver(room);
}

function startDistribute(room) {
  if (!room.setup) return;
  clearSetupTimers(room);
  room.setup.phase = 'distribute';
  room.setup.deadline = Date.now() + TRIBUTE_DISTRIBUTE_MS;
  touchRoom(room);
  scheduleSetupTimer(room, TRIBUTE_DISTRIBUTE_MS, () => startReceive(room));
}

function startReceive(room) {
  if (!room.setup) return;
  clearSetupTimers(room);
  room.setup.phase = 'receive';
  room.setup.deadline = Date.now() + RECEIVE_MS;
  room.setup.receiveConfirmed = [];
  touchRoom(room);
  const received = room.game?.lastTribute?.received ?? {};
  for (const seat of room.seats) {
    if ((received[seat.seat] ?? []).length === 0) continue;
    if (seat.ai) {
      scheduleSetupTimer(room, AI_RECEIVE_MS, () => confirmReceive(room, seat.seat));
    }
  }
  scheduleSetupTimer(room, RECEIVE_MS, () => {
    if (!room.setup || room.setup.phase !== 'receive') return;
    room.setup.receiveConfirmed = [0, 1, 2, 3];
    touchRoom(room);
    maybeFinishReceive(room);
  });
}

function confirmReceive(room, seat) {
  if (!room.setup || room.setup.phase !== 'receive') return;
  const received = room.game?.lastTribute?.received ?? {};
  if ((received[seat] ?? []).length === 0) return;
  if (!room.setup.receiveConfirmed.includes(seat)) {
    room.setup.receiveConfirmed.push(seat);
  }
  touchRoom(room);
  maybeFinishReceive(room);
}

function maybeFinishReceive(room) {
  if (!room.setup || room.setup.phase !== 'receive') return;
  const received = room.game?.lastTribute?.received ?? {};
  const receivers = [0, 1, 2, 3].filter((seat) => (received[seat] ?? []).length > 0);
  if (!receivers.every((seat) => room.setup.receiveConfirmed.includes(seat))) return;
  clearSetupTimers(room);
  finishSetup(room);
}

function finishSetup(room) {
  clearSetupTimers(room);
  room.setup = null;
  room.gameDeadline = null;
  touchRoom(room);
  scheduleGame(room);
}
export function startRoom(room, userId) {
  if (room.hostId !== userId) throw roomError(403, '只有房主可以开始');
  if (room.status !== 'waiting') throw roomError(409, '对局已开始');
  if (!filled(room)) throw roomError(409, '还有空位');
  if (room.seats.some((seat) => !seat.ai && !seat.ready)) {
    throw roomError(409, '还有玩家没有准备');
  }
  const created = createGame({
    target: room.target,
    seed: `${room.code}:${Date.now()}:${randomUUID()}`,
  });
  const result = applyGameAction(created, { type: 'START_ROUND' });
  if (!result.ok) throw roomError(500, result.error);
  room.status = 'playing';
  room.startedAt = Date.now();
  room.matchId = randomUUID();
  room.matchStartedAt = room.startedAt;
  room.game = result.state;
  room.nextRound = null;
  room.setup = null;
  room.seats.forEach((seat) => {
    if (seat.ai) seat.ready = true;
  });
  beginSetup(room);
}

export function resetRoom(room, userId) {
  if (room.hostId !== userId) throw roomError(403, '只有房主可以重置房间');
  clearRoomTimers(room);
  room.status = 'waiting';
  room.startedAt = null;
  room.game = null;
  room.setup = null;
  room.lastPass = null;
  room.lastPick = null;
  room.returnInfo = null;
  room.pickHoldUntil = null;
  room.pickStarted = false;
  room.gameDeadline = null;
  room.nextRound = null;
  room.matchId = null;
  room.matchStartedAt = null;
  room.seats.forEach((seat) => {
    seat.ready = Boolean(seat.ai);
  });
  touchRoom(room);
}

function actionForUser(action, seat) {
  if (!action || typeof action !== 'object') throw roomError(400, '无效的动作');
  switch (action.type) {
    case 'PLAY':
      if (!Array.isArray(action.cards) || action.cards.length === 0) {
        throw roomError(400, '请选择要出的牌');
      }
      return { type: 'PLAY', player: seat, cards: action.cards.map(String) };
    case 'PASS':
      return { type: 'PASS', player: seat };
    case 'REVEAL':
      return { type: 'REVEAL', player: seat };
    case 'RETURN':
      if (!Array.isArray(action.cards)) throw roomError(400, '回牌数据无效');
      return { type: 'RETURN', player: seat, cards: action.cards.map(String) };
    case 'PICK':
      if (typeof action.card !== 'string') throw roomError(400, '选牌数据无效');
      return { type: 'PICK', player: seat, card: action.card };
    default:
      throw roomError(400, '不支持的动作');
  }
}

export function gameAction(room, userId, action) {
  if (room.status !== 'playing' || !room.game) throw roomError(409, '当前没有进行中的对局');
  const seat = activeSeat(room, userId);
  if (!seat || seat.ai) throw roomError(403, '你的座位当前不可操作');
  if (room.setup) {
    if (room.setup.phase === 'confirm') {
      if (action?.type === 'CONFIRM_HAND') {
        confirmSeat(room, seat.seat);
        return;
      }
      if (action?.type === 'REVEAL') {
        revealInConfirm(room, seat.seat);
        return;
      }
    }
    if (room.setup.phase === 'give' && action?.type === 'GIVE_CONFIRM') {
      if (room.setup.giverOrder[room.setup.giverIndex] !== seat.seat) {
        throw roomError(409, '还没轮到你贡牌');
      }
      confirmGiver(room, seat.seat);
      return;
    }
    if (room.setup.phase === 'receive' && action?.type === 'RECEIVE_CONFIRM') {
      confirmReceive(room, seat.seat);
      return;
    }
    throw roomError(409, '开局流程尚未结束');
  }
  if (action?.type === 'REVEAL') {
    throw roomError(409, '独食公布只能在确认手牌阶段进行');
  }
  if (room.game.phase === 'roundOver' || room.game.phase === 'matchOver') {
    throw roomError(409, '当前不能出牌');
  }
  if (action?.type === 'PICK' && room.pickHoldUntil && Date.now() < room.pickHoldUntil) {
    throw roomError(409, '回牌收齐，稍后开始选牌');
  }
  clearGameTimer(room);
  const mapped = actionForUser(action, seat.seat);
  const handBefore = room.game.round?.players[seat.seat].hand ?? [];
  const returnCards = mapped.type === 'RETURN'
    ? mapped.cards
      .map((id) => handBefore.find((card) => card.id === id))
      .filter((card) => card !== undefined)
    : [];
  const pickCard = mapped.type === 'PICK'
    ? room.game.inter?.returnPool.find((card) => card.id === mapped.card) ?? null
    : null;
  const result = applyGameAction(room.game, mapped);
  if (!result.ok) {
    scheduleGame(room);
    throw roomError(409, result.error);
  }
  room.game = result.state;
  if (returnCards.length > 0) recordReturned(room, seat.seat, returnCards);
  if (pickCard) recordPicked(room, seat.seat, [pickCard]);
  if (mapped.type === 'PASS') {
    room.lastPass = { seat: seat.seat, at: Date.now() };
  }
  afterGameAction(room);
}

export function confirmNextRound(room, userId) {
  if (!room.game || room.game.phase !== 'roundOver' || !room.nextRound) {
    throw roomError(409, '当前没有待确认的下一局');
  }
  const seat = activeSeat(room, userId);
  if (!seat) throw roomError(403, '你不在这个房间里');
  if (!room.nextRound.confirmed.includes(userId)) {
    room.nextRound.confirmed.push(userId);
  }
  const humans = room.seats.filter((current) => !current.ai && current.userId);
  if (humans.every((current) => room.nextRound.confirmed.includes(current.userId))) {
    startNextRound(room);
    return;
  }
  touchRoom(room);
}

function ensureReturnInfo(room) {
  if (!room.returnInfo) room.returnInfo = { returned: {}, picked: {} };
  return room.returnInfo;
}

function recordReturned(room, seat, cards) {
  if (cards.length === 0) return;
  const info = ensureReturnInfo(room);
  info.returned[seat] = cards;
}

function recordPicked(room, seat, cards) {
  if (cards.length === 0) return;
  const info = ensureReturnInfo(room);
  const current = info.picked[seat] ?? [];
  info.picked[seat] = [...current, ...cards];
}

function autoGiveLastPicker(room) {
  if (!room.game || room.game.phase !== 'picking' || !room.game.inter) return;
  const remaining = room.game.inter.pickSequence.slice(room.game.inter.pickIndex);
  const seats = new Set(remaining);
  if (seats.size !== 1) return;
  const seat = [...seats][0];
  const picked = [];
  while (room.game.phase === 'picking' && room.game.inter?.returnPool.length) {
    const card = room.game.inter.returnPool[0];
    const result = applyGameAction(room.game, {
      type: 'PICK',
      player: seat,
      card: card.id,
    });
    if (!result.ok) break;
    picked.push(card);
    room.game = result.state;
  }
  if (picked.length > 0) {
    recordPicked(room, seat, picked);
    room.lastPick = { player: seat, cards: picked, at: Date.now() };
  }
}

function schedulePickStart(room) {
  clearPickTimer(room);
  if (!room.game || room.game.phase !== 'picking') return;
  const delay = Math.max(300, (room.pickHoldUntil ?? 0) - Date.now());
  const timer = setTimeout(() => {
    pickTimers.delete(room.code);
    startPicking(room);
  }, delay);
  pickTimers.set(room.code, timer);
}

function startPicking(room) {
  if (!room.game || room.game.phase !== 'picking') return;
  room.pickHoldUntil = null;
  room.pickStarted = true;
  autoGiveLastPicker(room);
  if (room.game.phase === 'picking') {
    scheduleGame(room);
  } else {
    afterGameAction(room);
  }
}

function afterGameAction(room) {
  if (!room.game) return;
  if (room.game.phase !== 'picking') {
    room.pickStarted = false;
    room.pickHoldUntil = null;
  }
  if (room.game.phase === 'picking') {
    if (!room.pickStarted) {
      clearGameTimer(room);
      room.pickHoldUntil = Date.now() + PICK_HOLD_MS;
      room.gameDeadline = room.pickHoldUntil;
      touchRoom(room);
      schedulePickStart(room);
      return;
    }
    autoGiveLastPicker(room);
    if (room.game.phase === 'picking') {
      scheduleGame(room);
      return;
    }
  }
  if (room.game.phase === 'roundOver') {
    clearGameTimer(room);
    room.gameDeadline = null;
    room.nextRound = { deadline: Date.now() + NEXT_ROUND_DELAY, confirmed: [] };
    touchRoom(room);
    scheduleNextRound(room);
    return;
  }
  if (room.game.phase === 'matchOver') {
    clearGameTimer(room);
    clearRoundTimer(room);
    room.gameDeadline = null;
    room.nextRound = null;
    if (room.matchId) {
      persistMatch({
        id: room.matchId,
        roomCode: room.code,
        target: room.target,
        startedAt: room.matchStartedAt ?? room.startedAt ?? Date.now(),
        endedAt: Date.now(),
        result: {
          scores: room.game.scores,
          standings: room.game.standings,
          history: room.game.history,
        },
      });
    }
    touchRoom(room);
    return;
  }
  scheduleGame(room);
}

function autoAction(room, actor) {
  const game = room.game;
  if (!game) return;
  const current = currentActor(game);
  if (current !== actor) {
    scheduleGame(room);
    return;
  }
  const seat = room.seats[actor];
  const ai = new AiPlayer(actor);
  let action = ai.chooseAction(game);
  if (!action) {
    if (game.phase === 'playing') {
      if (game.round?.trick.lastPlay) {
        action = { type: 'PASS', player: actor };
      } else {
        const hand = game.round?.players[actor].hand ?? [];
        const mustLeadFour = Boolean(game.round && !game.round.firstPlayMade);
        const card = mustLeadFour
          ? hand.find((item) => item.rank === '4' && item.suit === 'D') ?? hand[0]
          : hand[0];
        if (card) action = { type: 'PLAY', player: actor, cards: [card.id] };
      }
    }
  }
  if (!action) {
    scheduleGame(room);
    return;
  }
  const handBefore = game.round?.players[actor].hand ?? [];
  const returnCards = action.type === 'RETURN'
    ? action.cards
      .map((id) => handBefore.find((card) => card.id === id))
      .filter((card) => card !== undefined)
    : [];
  const pickCard = action.type === 'PICK'
    ? game.inter?.returnPool.find((card) => card.id === action.card) ?? null
    : null;
  const result = applyGameAction(game, action);
  if (!result.ok) {
    room.autoFailures = (room.autoFailures ?? 0) + 1;
    console.error(`[game] auto action failed in ${room.code}: ${result.error}`);
    if (room.autoFailures < 3) {
      scheduleGame(room);
    } else {
      console.error(`[game] ${room.code}: giving up after ${room.autoFailures} failed auto actions`);
    }
    return;
  }
  room.autoFailures = 0;
  room.game = result.state;
  if (returnCards.length > 0) recordReturned(room, actor, returnCards);
  if (pickCard) recordPicked(room, actor, [pickCard]);
  if (action.type === 'PASS') {
    room.lastPass = { seat: actor, at: Date.now() };
  }
  if (seat) seat.ready = true;
  afterGameAction(room);
}

function scheduleGame(room) {
  clearGameTimer(room);
  if (room.setup) return;
  if (room.status !== 'playing' || !room.game) return;
  if (room.game.phase === 'roundOver' || room.game.phase === 'matchOver') return;
  if (room.pickHoldUntil && Date.now() < room.pickHoldUntil) return;
  const actor = currentActor(room.game);
  if (actor === null) return;
  const seat = room.seats[actor];
  if (!seat) return;
  const auto = seat.ai || !seat.userId;
  const delay = auto ? AI_DELAY : HUMAN_TIMEOUT;
  room.gameDeadline = Date.now() + delay;
  persistRoom(room);
  notify();
  const timer = setTimeout(() => {
    gameTimers.delete(room.code);
    if (!room.game || currentActor(room.game) !== actor) {
      scheduleGame(room);
      return;
    }
    autoAction(room, actor);
  }, delay);
  gameTimers.set(room.code, timer);
}

function scheduleNextRound(room) {
  clearRoundTimer(room);
  if (!room.nextRound) return;
  const delay = Math.max(250, room.nextRound.deadline - Date.now());
  const timer = setTimeout(() => {
    roundTimers.delete(room.code);
    startNextRound(room);
  }, delay);
  roundTimers.set(room.code, timer);
}

function restoreSetup(room) {
  if (!room.setup || !room.game) return;
  clearSetupTimers(room);
  const setup = room.setup;
  if (setup.phase === 'reveal') {
    // 兼容旧快照：独立 reveal 阶段已废弃，回到 confirm 后按现有流程继续。
    setup.phase = 'confirm';
    setup.deadline = Date.now();
  }
  const delay = Math.max(0, (setup.deadline ?? 0) - Date.now());
  if (setup.phase === 'deal') {
    if (setup.deadline && setup.deadline > Date.now()) {
      scheduleSetupTimer(room, delay, () => enterConfirm(room));
    } else {
      enterConfirm(room);
    }
    return;
  }
  if (setup.phase === 'confirm') {
    const soloSeat = room.game?.round?.teams.solo
      ? room.game.round.teams.soloSeat
      : undefined;
    if (soloSeat !== undefined && room.seats[soloSeat]?.ai) {
      scheduleSetupTimer(room, AI_REVEAL_MS, () => {
        if (!room.setup || room.setup.phase !== 'confirm') return;
        if (new AiPlayer(soloSeat).shouldRevealSolo(room.game)) {
          revealInConfirm(room, soloSeat);
        }
      });
    }
    if (setup.confirmed.length < 4) {
      scheduleSetupTimer(room, Math.max(300, delay), () => {
        if (!room.setup || room.setup.phase !== 'confirm') return;
        room.setup.confirmed = [0, 1, 2, 3];
        touchRoom(room);
        maybeAdvanceSetup(room);
      });
    } else {
      maybeAdvanceSetup(room);
    }
    return;
  }
  if (setup.phase === 'give') {
    if (!setup.giverOrder || setup.giverOrder.length === 0) {
      startDistribute(room);
    } else {
      scheduleGiver(room);
    }
    return;
  }
  if (setup.phase === 'distribute') {
    scheduleSetupTimer(room, Math.max(300, delay), () => startReceive(room));
    return;
  }
  if (setup.phase === 'receive') {
    const received = room.game?.lastTribute?.received ?? {};
    for (const seat of room.seats) {
      if ((received[seat.seat] ?? []).length === 0) continue;
      if (seat.ai) {
        scheduleSetupTimer(room, AI_RECEIVE_MS, () => confirmReceive(room, seat.seat));
      }
    }
    scheduleSetupTimer(room, Math.max(300, delay), () => {
      if (!room.setup || room.setup.phase !== 'receive') return;
      room.setup.receiveConfirmed = [0, 1, 2, 3];
      touchRoom(room);
      maybeFinishReceive(room);
    });
    return;
  }
  scheduleSetupTimer(room, delay, () => finishSetup(room));
}
function startNextRound(room) {
  clearRoundTimer(room);
  if (!room.game || room.game.phase !== 'roundOver') return;
  const result = applyGameAction(room.game, { type: 'START_ROUND' });
  if (!result.ok) {
    console.error(`[game] next round failed in ${room.code}: ${result.error}`);
    return;
  }
  room.game = result.state;
  room.nextRound = null;
  room.gameDeadline = null;
  beginSetup(room);
}

function disconnectSeat(room, seatIndex, userId) {
  const seat = room.seats[seatIndex];
  if (!seat || seat.userId !== userId || seat.connected) return;
  seat.ai = true;
  seat.userId = null;
  seat.reservedFor = userId;
  seat.autoReclaim = true;
  seat.connected = false;
  seat.ready = true;
  transferHost(room, userId);
  clearGameTimer(room);
  touchRoom(room);
  scheduleGame(room);
}

function scheduleDisconnect(room, seat, userId) {
  clearDisconnectTimer(room.code, seat.seat);
  const key = `${room.code}:${seat.seat}`;
  const timer = setTimeout(() => {
    disconnectTimers.delete(key);
    disconnectSeat(room, seat.seat, userId);
  }, DISCONNECT_GRACE);
  disconnectTimers.set(key, timer);
}

export function userConnected(user) {
  let anyChanged = false;
  let needSchedule = false;
  for (const room of rooms.values()) {
    let changed = false;
    const reserved = reservedSeat(room, user.id);
    if (reserved && reserved.autoReclaim) {
      reclaimSeat(room, reserved, user);
      changed = true;
      needSchedule = true;
    }
    const active = activeSeat(room, user.id);
    if (active) {
      clearDisconnectTimer(room.code, active.seat);
      if (!active.connected) {
        active.connected = true;
        changed = true;
      }
      if (!active.name) {
        active.name = user.displayName;
        changed = true;
      }
    }
    if (changed) {
      room.seq = (room.seq ?? 0) + 1;
      room.lastActivityAt = Date.now();
      const humans = room.seats.filter((seat) => seat.userId).length;
      room.emptySince = humans === 0 ? room.emptySince ?? Date.now() : null;
      persistRoom(room);
      anyChanged = true;
    }
  }
  if (needSchedule) {
    for (const room of rooms.values()) {
      if (activeSeat(room, user.id)) scheduleGame(room);
    }
  }
  if (anyChanged) notify();
}

export function userDisconnected(userId) {
  for (const room of rooms.values()) {
    const seat = activeSeat(room, userId);
    if (!seat || !seat.connected) continue;
    seat.connected = false;
    room.seq = (room.seq ?? 0) + 1;
    persistRoom(room);
    scheduleDisconnect(room, seat, userId);
    notify();
  }
}

export async function recreateRoomEngine() {
  rooms.clear();
  for (const timer of gameTimers.values()) clearTimeout(timer);
  for (const timer of roundTimers.values()) clearTimeout(timer);
  for (const timer of disconnectTimers.values()) clearTimeout(timer);
  for (const timers of setupTimers.values()) {
    for (const timer of timers) clearTimeout(timer);
  }
  gameTimers.clear();
  roundTimers.clear();
  disconnectTimers.clear();
  setupTimers.clear();
  for (const room of await loadRoomSnapshots()) {
    if (!room || !room.code || !Array.isArray(room.seats)) continue;
    room.seq = room.seq ?? 0;
    room.status = room.status === 'playing' ? 'playing' : 'waiting';
    room.game = room.game ?? null;
    room.setup = room.setup ?? null;
    room.lastPass = room.lastPass ?? null;
    room.lastPick = room.lastPick ?? null;
    room.returnInfo = room.returnInfo ?? null;
    room.pickHoldUntil = room.pickHoldUntil ?? null;
    room.pickStarted = room.pickStarted ?? false;
    if (room.setup) {
      room.setup.confirmed = room.setup.confirmed ?? [];
    }
    room.gameDeadline = room.gameDeadline ?? null;
    room.nextRound = room.nextRound ?? null;
    room.matchId = room.matchId ?? null;
    room.matchStartedAt = room.matchStartedAt ?? null;
    const now = Date.now();
    room.lastActivityAt = room.lastActivityAt ?? room.createdAt ?? now;
    const activeHumans = room.seats.filter((seat) => seat.userId).length;
    room.emptySince = activeHumans === 0
      ? room.emptySince ?? now
      : null;
    for (const seat of room.seats) {
      seat.connected = false;
      seat.autoReclaim = seat.autoReclaim ?? false;
    }
    rooms.set(room.code, room);
    for (const seat of room.seats) {
      if (seat.userId) scheduleDisconnect(room, seat, seat.userId);
    }
    if (room.status === 'playing' && room.game) {
      const actor = currentActor(room.game);
      if (actor !== null && room.seats[actor]) {
        room.gameDeadline = room.gameDeadline && room.gameDeadline > Date.now()
          ? room.gameDeadline
          : Date.now() + 500;
      }
      scheduleGame(room);
    }
    if (room.nextRound) scheduleNextRound(room);
    if (room.setup) restoreSetup(room);
    if (room.game?.phase === 'picking' && !room.setup) {
      if (room.pickHoldUntil && room.pickHoldUntil > Date.now()) {
        schedulePickStart(room);
      } else {
        room.pickHoldUntil = null;
        room.pickStarted = true;
        scheduleGame(room);
      }
    }
  }
  cleanupRooms();
}

export function findRoom(code) {
  return rooms.get(String(code).toUpperCase()) ?? null;
}

export function roomExists(code) {
  return rooms.has(String(code).toUpperCase());
}

export function shutdownRoomEngine() {
  for (const timer of gameTimers.values()) clearTimeout(timer);
  for (const timer of roundTimers.values()) clearTimeout(timer);
  for (const timer of disconnectTimers.values()) clearTimeout(timer);
  for (const timers of setupTimers.values()) {
    for (const timer of timers) clearTimeout(timer);
  }
  gameTimers.clear();
  roundTimers.clear();
  disconnectTimers.clear();
  setupTimers.clear();
}

export function removeRoom(room) {
  clearRoomTimers(room);
  rooms.delete(room.code);
  dropRoomSnapshot(room.code);
  notify();
}

export function cleanupRooms() {
  const now = Date.now();
  for (const room of [...rooms.values()]) {
    const humans = room.seats.filter((seat) => seat.userId).length;
    const emptyFor = room.emptySince ? now - room.emptySince : 0;
    const idleFor = now - (room.lastActivityAt ?? room.createdAt ?? now);
    const emptyExpired = humans === 0 && emptyFor >= EMPTY_ROOM_TTL;
    const waitingExpired = room.status === 'waiting' && idleFor >= WAITING_ROOM_TTL;
    if (emptyExpired || waitingExpired) {
      removeRoom(room);
    }
  }
}

export function clearAllRooms() {
  for (const room of [...rooms.values()]) {
    removeRoom(room);
  }
}








