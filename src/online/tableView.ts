import { isReturnForbidden, type Card, type Seat } from '../game';
import {
  KIND_LABEL,
  PHASE_LABEL,
  seatPosition,
  type TableCard,
  type TablePhase,
  type TableSeat,
  type TableView,
} from '../table/view';
import type { GameView, RoomView } from './types';

export interface TableViewOptions {
  readonly selected?: ReadonlySet<string>;
  readonly passSeat?: Seat | null;
  readonly banner?: string | null;
}

const ALL_SEATS: readonly Seat[] = [0, 1, 2, 3];
const DECK_CARD_ID = 'deck';

function seatName(room: RoomView, seat: Seat): string {
  const found = room.seats.find((current) => current.seat === seat);
  return found && found.name.length > 0 ? found.name : `座位 ${seat + 1}`;
}

function cardsOf(
  record: Readonly<Record<string, readonly Card[]>> | undefined,
  seat: Seat,
): readonly Card[] {
  if (!record) return [];
  return record[String(seat)] ?? [];
}

function tablePhase(game: GameView): TablePhase {
  const setupPhase = game.setup?.phase;
  if (setupPhase === 'deal') return 'deal';
  if (setupPhase === 'confirm') return 'confirm';
  if (setupPhase === 'give') return 'give';
  if (setupPhase === 'distribute') return 'distribute';
  if (setupPhase === 'receive') return 'receive';
  return game.phase;
}

function captionFor(
  game: GameView,
  names: readonly string[],
  canPick: boolean,
  pickHold: boolean,
): string | null {
  const setup = game.setup;
  if (setup) {
    if (setup.phase === 'deal') return '正在发牌';
    if (setup.phase === 'confirm') return '请确认手牌；独食可在此阶段公布';
    if (setup.phase === 'give') return '按顺序确认贡牌';
    if (setup.phase === 'distribute') return '贡牌正在分配';
    if (setup.phase === 'receive') return '确认后收入手牌';
  }
  if (game.phase === 'playing') {
    return game.round.trick.lastPlay ? null : '自由领牌';
  }
  if (game.phase === 'returning') {
    return game.actor === null ? '等待回牌' : `${names[game.actor]} 正在回牌`;
  }
  if (game.phase === 'picking') {
    if (pickHold) return '回牌收齐，稍后开始选牌';
    if (canPick) return '轮到你选牌';
    return game.actor === null ? '等待选牌' : `${names[game.actor]} 正在选牌`;
  }
  return null;
}

function poolTitleFor(game: GameView): string | null {
  if (game.phase === 'returning') return '回牌';
  if (game.phase === 'picking') return '选回牌';
  return null;
}

/**
 * 把服务端下发的联机视图映射成牌桌视图。
 * 练习与联机共用同一套渲染层，规则由这里保证一致。
 */
export function toTableView(
  game: GameView,
  room: RoomView,
  options: TableViewOptions = {},
): TableView {
  const selected = options.selected ?? new Set<string>();
  const setup = game.setup;
  const viewer = game.viewerSeat;
  const tribute = setup?.tribute ?? null;
  const roundEnd = game.phase === 'roundOver' || game.phase === 'matchOver';
  const names = ALL_SEATS.map((seat) => seatName(room, seat));

  const givenIds = new Set<string>();
  const receivedBySeat = new Map<Seat, readonly Card[]>();
  for (const seat of ALL_SEATS) {
    const received = cardsOf(tribute?.received, seat);
    receivedBySeat.set(seat, received);
    for (const card of cardsOf(tribute?.given, seat)) givenIds.add(card.id);
  }
  const viewerReceived = receivedBySeat.get(viewer) ?? [];
  const receivedIds = new Set(viewerReceived.map((card) => card.id));

  const cards: TableCard[] = [];
  const used = new Set<string>();
  const push = (card: TableCard): boolean => {
    if (used.has(card.id)) return false;
    used.add(card.id);
    cards.push(card);
    return true;
  };

  const handSource: Card[] = [];
  for (const card of game.hand) {
    if (receivedIds.has(card.id) || givenIds.has(card.id)) continue;
    handSource.push(card);
  }
  const transferring = setup?.phase === 'distribute' || setup?.phase === 'receive';
  if (transferring) {
    for (const card of viewerReceived) handSource.push(card);
  }

  handSource.forEach((card, index) => {
    push({
      id: card.id,
      rank: card.rank,
      suit: card.suit,
      zone: 'hand',
      seat: viewer,
      index,
      faceUp: true,
      selected: selected.has(card.id),
      forbidden: game.phase === 'returning' && isReturnForbidden(card),
      hidden: false,
      enterFrom: setup?.phase === 'deal' ? 'deck' : null,
    });
  });

  for (const seat of ALL_SEATS) {
    if (seat === viewer) continue;
    const player = game.players.find((current) => current.seat === seat);
    const open = roundEnd ? player?.showHand ?? null : null;
    if (open && open.length > 0) {
      open.forEach((card, index) => {
        push({
          id: card.id,
          rank: card.rank,
          suit: card.suit,
          zone: 'seat',
          seat,
          index,
          faceUp: true,
          selected: false,
          forbidden: false,
          hidden: false,
          enterFrom: null,
        });
      });
      continue;
    }
    const count = player?.handCount ?? 0;
    for (let index = 0; index < count; index += 1) {
      push({
        id: `back-${seat}-${index}`,
        rank: 'A',
        suit: 'S',
        zone: 'seat',
        seat,
        index,
        faceUp: false,
        selected: false,
        forbidden: false,
        hidden: false,
        enterFrom: setup?.phase === 'deal' ? 'deck' : null,
      });
    }
  }

  const lastPlayView = game.round.trick.lastPlay;
  if (lastPlayView) {
    lastPlayView.cards.forEach((card, index) => {
      push({
        id: card.id,
        rank: card.rank,
        suit: card.suit,
        zone: 'center',
        seat: null,
        index,
        faceUp: true,
        selected: false,
        forbidden: false,
        hidden: false,
        enterFrom: 'center',
      });
    });
  }

  let poolIndex = 0;
  for (const card of game.inter?.returnPool ?? []) {
    const added = push({
      id: card.id,
      rank: card.rank,
      suit: card.suit,
      zone: 'pool',
      seat: null,
      index: poolIndex,
      faceUp: true,
      selected: false,
      forbidden: false,
      hidden: false,
      enterFrom: 'center',
    });
    if (added) poolIndex += 1;
  }

  let tributeIndex = 0;
  for (const seat of ALL_SEATS) {
    for (const card of cardsOf(tribute?.given, seat)) {
      const added = push({
        id: card.id,
        rank: card.rank,
        suit: card.suit,
        zone: 'tribute',
        seat,
        index: tributeIndex,
        faceUp: true,
        selected: false,
        forbidden: false,
        hidden: false,
        enterFrom: 'hand',
      });
      if (added) tributeIndex += 1;
    }
  }

  const dealt = game.players.reduce(
    (total, player) => total + (player.handCount ?? 0),
    0,
  );
  const deckRemaining = setup?.phase === 'deal' ? Math.max(0, 52 - dealt) : 0;
  if (deckRemaining > 0) {
    push({
      id: DECK_CARD_ID,
      rank: 'A',
      suit: 'S',
      zone: 'deck',
      seat: null,
      index: 0,
      faceUp: false,
      selected: false,
      forbidden: false,
      hidden: false,
      enterFrom: null,
    });
  }

  const seats: TableSeat[] = ALL_SEATS.map((seat) => {
    const player = game.players.find((current) => current.seat === seat);
    const open = roundEnd
      ? seat === viewer
        ? game.hand
        : player?.showHand ?? null
      : null;
    const received = (receivedBySeat.get(seat) ?? []).map(
      (card, index): TableCard => ({
        id: card.id,
        rank: card.rank,
        suit: card.suit,
        zone: 'seat',
        seat,
        index,
        faceUp: true,
        selected: false,
        forbidden: false,
        hidden: false,
        enterFrom: null,
      }),
    );
    const openHand = (open ?? []).map(
      (card, index): TableCard => ({
        id: card.id,
        rank: card.rank,
        suit: card.suit,
        zone: 'seat',
        seat,
        index,
        faceUp: true,
        selected: false,
        forbidden: false,
        hidden: false,
        enterFrom: null,
      }),
    );
    return {
      seat,
      position: seatPosition(viewer, seat),
      name: names[seat],
      score: game.scores[seat] ?? 0,
      remaining: player?.handCount ?? 0,
      identity: player?.identity.label ?? null,
      identityTone: player?.identity.tone ?? 'unknown',
      isYou: player?.isYou ?? seat === viewer,
      isAI: player?.isAI ?? false,
      active: game.actor === seat,
      confirmed: setup?.confirmed.includes(seat) ?? false,
      revealed: player?.identity.revealed ?? false,
      finished: player?.finished ?? false,
      received,
      openHand,
    };
  });

  const pickHold = game.pickHoldUntil !== null && game.pickHoldUntil > Date.now();
  const canPick = game.phase === 'picking'
    && game.actor === viewer
    && !pickHold;

  const lastPlay = lastPlayView
    ? {
      seat: lastPlayView.player,
      label: `${names[lastPlayView.player]} 出了 ${KIND_LABEL[lastPlayView.kind]}`,
      cardIds: lastPlayView.cards.map((card) => card.id),
    }
    : null;

  const phase = tablePhase(game);

  return {
    phase,
    phaseLabel: PHASE_LABEL[phase],
    seats,
    cards,
    deckRemaining,
    lastPlay,
    caption: captionFor(game, names, canPick, pickHold),
    poolTitle: poolTitleFor(game),
    canPick,
    pickHold,
    deadline: setup?.deadline ?? game.deadline ?? null,
    banner: options.banner ?? null,
    passSeat: options.passSeat ?? null,
    result: game.round.result,
    standings: game.standings,
    scores: [...game.scores],
    target: game.target,
    roundNumber: game.roundNumber,
  };
}
