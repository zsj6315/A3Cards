import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { isReturnForbidden } from '../game';
import { ActiveHand } from '../ui/ActiveHand';
import { CardStage, type StageCard } from '../ui/CardStage';
import { FlightLayer, type Flight } from '../ui/FlightLayer';
import { ResultPanel } from '../ui/ResultPanel';
import { SeatPanel } from '../ui/SeatPanel';
import { TableCenter } from '../ui/TableCenter';
import { RESULT_DELAY_MS, SUIT_SYMBOL, sortHand, type SortMode } from '../ui/shared';
import { fanLayout, type FanDirection } from '../ui/fanLayout';
import type { ClientAction, GameView, RoomView } from './types';
import type { RoomSystem } from './useRoomSystem';
import { AiPlayer } from '../ai/AiPlayer';
import { LeaveModal } from './LeaveModal';
import { playerNames, positionsFor, toGameState } from './gameAdapter';
import type { Card, Seat } from '../game';

const TRACKER_RANKS = ['4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K', 'A', '2', '3'] as const;

const RULE_SECTIONS = [
  ['人数与身份', '4 人、52 张，每人 13 张。拿到黑桃 A 和黑桃 3 的两人一队；同一个人拿齐则为独食 1 vs 3。身份牌不公开，直到被打出；独食可在本局开打前主动公布，公布后下一局贡牌数按括号值计算。'],
  ['出牌顺序', '持有方块 4 的人领牌，每局第一手必须包含方块 4。逆时针出牌/过牌；必须与前一手张数相同且不小于前一手（相等可接）。其余未出完的人全过，则最后出牌者领牌；领牌者不能过。'],
  ['单牌大小', '数字 4<5<6<7<8<9<10<J<Q<K<A<2<3，再看花色 方块<梅花<红桃<黑桃。10 及以下不看花色，一律视为相等。'],
  ['牌组', '单牌、对子、三张；五张仅有顺子、同花、一铺（三带二）、炸弹（四带一）、同花顺。五张跨型大小：顺子 < 同花 < 一铺 < 炸弹 < 同花顺。同花和同花顺先比花色。'],
  ['计分', '长局累计分，先到房主设定的目标分结束，同分同序。无独食按第一名所在队伍计分；有独食按独食视角计分。'],
  ['贡牌', '下一局开始时，上一局输家各给出自己最大的 X 张，但保留黑桃 A/黑桃 3。先收集全部贡牌并按单牌大小排序，收牌方按上局名次从高到低领取：X≥2 每次拿最大和最小各一张，X=1 拿最大一张；循环直到分完。'],
  ['回牌', '收到贡牌的人各选 Y 张（Y=收到的数量）回牌，不能选方块 4、黑桃 A、黑桃 3。收齐后上一局输家按自己贡牌中最大牌的牌力排序，依次选回，直到每人拿回自己给出的数量。'],
  ['牌局结束', '一队全部出完本局结束，按出完顺序和独食情况结算，并生成下一局贡牌；长局到达目标分后结束。'],
] as const;

function pointOf(node: Element | null): { x: number; y: number } | null {
  if (!node) return null;
  const rect = node.getBoundingClientRect();
  return { x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 };
}

function queryPoint(selector: string): { x: number; y: number } | null {
  return pointOf(document.querySelector(selector));
}

function handEndPoint(offset = 0): { x: number; y: number } | null {
  const hand = document.querySelector('[data-hand]');
  if (!hand) return null;
  const handRect = hand.getBoundingClientRect();
  const cards = hand.querySelectorAll('.hand-card');
  if (cards.length === 0) {
    return { x: handRect.left + 40 + offset * 52, y: handRect.top + handRect.height / 2 };
  }
  const last = cards[cards.length - 1].getBoundingClientRect();
  if (cards.length === 1) {
    return {
      x: last.left + 52 * (offset + 1) + last.width / 2,
      y: last.top + last.height / 2,
    };
  }
  const previous = cards[cards.length - 2].getBoundingClientRect();
  const step = last.left - previous.left;
  return {
    x: last.left + step * (offset + 1) + last.width / 2,
    y: last.top + last.height / 2,
  };
}

function seatPoint(seat: Seat): { x: number; y: number } | null {
  return queryPoint(`[data-seat="${seat}"]`);
}

function dealSlotPoint(seat: Seat, index: number, viewerSeat: Seat): { x: number; y: number } | null {
  if (seat === viewerSeat) {
    return queryPoint(`[data-hand] .hand-card[data-deal-index="${index}"]`);
  }
  return queryPoint(`[data-seat="${seat}"] .mini-back[data-deal-index="${index}"]`);
}

function cardsFor(
  record: Readonly<Record<string, readonly Card[]>> | undefined,
  seat: Seat,
): readonly Card[] {
  return record?.[String(seat)] ?? [];
}

const DEAL_TOTAL_MS = 5_700;

export function OnlineGame({
  room,
  game,
  system,
  onLeave,
}: {
  room: RoomView;
  game: GameView;
  system: RoomSystem;
  onLeave: () => void;
}) {
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [sortMode, setSortMode] = useState<SortMode>('rank');
  const [confirmLeave, setConfirmLeave] = useState(false);
  const [now, setNow] = useState(Date.now());
  const [flights, setFlights] = useState<Flight[]>([]);
  const [dealCounts, setDealCounts] = useState<number[]>([0, 0, 0, 0]);
  const [dealRemaining, setDealRemaining] = useState(0);
  const [dealDone, setDealDone] = useState(
    !(game.setup?.phase === 'deal' || game.setup?.phase === 'confirm'),
  );
  const [handSettled, setHandSettled] = useState(
    !(game.setup?.phase === 'deal' || game.setup?.phase === 'confirm'),
  );
  const [announcement, setAnnouncement] = useState<string | null>(null);
  const [passFlash, setPassFlash] = useState<Seat | null>(null);
  const [resultReady, setResultReady] = useState(false);
  const [hiddenHandIds, setHiddenHandIds] = useState<Set<string>>(new Set());
  const [autoPick, setAutoPick] = useState<{ cards: Card[]; player: Seat; at: number } | null>(null);
  const [autoPickPhase, setAutoPickPhase] = useState<'preview' | 'hand' | 'fade'>('preview');
  const [trackerOpen, setTrackerOpen] = useState(false);
  const [rulesOpen, setRulesOpen] = useState(false);
  const [scoreOpen, setScoreOpen] = useState(false);
  const lastPickAt = useRef(0);
  const [playSources, setPlaySources] = useState<Record<string, { x: number; y: number }>>({});
  const [giveSources, setGiveSources] = useState<Record<string, { x: number; y: number }>>({});
  const [returnSources, setReturnSources] = useState<Record<string, { x: number; y: number }>>({});
  const previousPool = useRef<string[]>([]);
  const previousPending = useRef<Record<string, number>>({});
  const flightId = useRef(0);
  const flightSeats = useRef(new Map<number, Seat>());
  const pendingDeal = useRef([0, 0, 0, 0]);
  const landedDeal = useRef([0, 0, 0, 0]);
  const dealKey = useRef('');
  const dealTimers = useRef<number[]>([]);
  const prevRevealed = useRef(false);

  const setup = game.setup;
  const tribute = setup?.tribute ?? null;
  const showDealing = setup?.phase === 'deal'
    || (setup?.phase === 'confirm' && !dealDone);
  const receivedFor = (seat: Seat): Card[] => sortHand(cardsFor(tribute?.received, seat), 'rank');
  const givenFor = (seat: Seat): Card[] => sortHand(cardsFor(tribute?.given, seat), 'rank');
  const preCount = (seat: Seat): number => {
    const player = game.players.find((current) => current.seat === seat);
    if (!player) return 0;
    if (!tribute) return player.handCount;
    return player.handCount - receivedFor(seat).length + givenFor(seat).length;
  };
  const receivedIds = new Set(receivedFor(game.viewerSeat).map((card) => card.id));
  const givenForViewer = givenFor(game.viewerSeat);
  const preHand = [
    ...game.hand.filter((card) => !receivedIds.has(card.id)),
    ...givenForViewer,
  ];
  const giving = setup?.phase === 'give';
  const transferring = setup?.phase === 'distribute' || setup?.phase === 'receive';
  const confirmedGivenIds = new Set(
    (setup?.givenSeats ?? []).flatMap((seat) => givenFor(seat)).map((card) => card.id),
  );
  const baseDisplayHand = tribute && giving
    ? preHand.filter((card) => !confirmedGivenIds.has(card.id))
    : tribute && transferring
    ? game.hand.filter((card) => !receivedIds.has(card.id))
    : tribute
    ? preHand
    : game.hand;
  const displayHand = baseDisplayHand;
  const displayCount = (seat: Seat): number => {
    if (showDealing) return dealCounts[seat] ?? 0;
    if (!setup) {
      return game.players.find((player) => player.seat === seat)?.handCount ?? 0;
    }
    const pre = preCount(seat);
    if (giving) {
      return setup.givenSeats.includes(seat)
        ? pre - givenFor(seat).length
        : pre;
    }
    if (transferring) return pre - givenFor(seat).length;
    return pre;
  };

  const names = useMemo(() => playerNames(room), [room]);
  const positions = useMemo(() => positionsFor(game.viewerSeat), [game.viewerSeat]);
  const view = useMemo(() => toGameState(game), [game]);
  const me = game.players.find((player) => player.isYou);
  const actor = game.actor;
  const roundEnd = game.phase === 'roundOver' || game.phase === 'matchOver';
  const yourTurn = !setup && game.phase === 'playing' && actor === game.viewerSeat;
  const yourReturn = !setup
    && game.phase === 'returning'
    && (game.inter?.yourNeed ?? 0) > 0;
  const pickHeld = game.phase === 'picking'
    && game.pickHoldUntil !== null
    && game.pickHoldUntil > Date.now();
  const canPick = !setup && game.phase === 'picking' && actor === game.viewerSeat && !pickHeld;
  const canAct = yourTurn || yourReturn;
  const secondsLeft = game.deadline === null
    ? null
    : Math.max(0, Math.ceil((game.deadline - now) / 1000));
  const nextSeconds = game.nextRound
    ? Math.max(0, Math.ceil((game.nextRound.deadline - now) / 1000))
    : null;
  const humanCount = game.players.filter((player) => !player.isAI).length;
  const playedByRank = useMemo(() => {
    const map = new Map<string, Set<string>>();
    for (const play of game.round.history) {
      for (const card of play.cards) {
        const suits = map.get(card.rank) ?? new Set<string>();
        suits.add(card.suit);
        map.set(card.rank, suits);
      }
    }
    return map;
  }, [game.round.history]);
  const hintCards = useMemo(() => {
    if (!yourTurn || !view.round) return null;
    const decision = new AiPlayer(game.viewerSeat).choosePlay(view.round);
    return decision && 'play' in decision ? decision.play.cards : null;
  }, [yourTurn, view, game.viewerSeat]);
  const centerSetup = setup && setup.phase !== 'deal' && !showDealing
    ? { phase: setup.phase, pile: [], pileSources: {} }
    : null;  const setupAction = (() => {
    if (!setup || showDealing) return null;
    if (setup.phase === 'confirm' && !setup.youConfirmed) {
      return {
        label: '确认手牌',
        onClick: () => {
          void system.gameAction({ type: 'CONFIRM_HAND' });
        },
      };
    }
    if (
      setup.phase === 'give'
      && setup.giver === game.viewerSeat
      && !setup.givenSeats.includes(game.viewerSeat)
    ) {
      return {
        label: '确认贡牌',
        onClick: () => {
          void system.gameAction({ type: 'GIVE_CONFIRM' });
        },
      };
    }
    const received = receivedFor(game.viewerSeat);
    if (
      setup.phase === 'receive'
      && received.length > 0
      && !setup.youReceiveConfirmed
    ) {
      return {
        label: '确认收牌',
        onClick: () => {
          void system.gameAction({ type: 'RECEIVE_CONFIRM' });
        },
      };
    }
    return null;
  })();
  const showClock = showDealing
    ? false
    : setup
    ? setup.phase === 'confirm'
      ? !setup.youConfirmed
      : setup.phase === 'give'
      ? setup.giver === game.viewerSeat && !setup.givenSeats.includes(game.viewerSeat)
      : setup.phase === 'receive'
      ? receivedFor(game.viewerSeat).length > 0 && !setup.youReceiveConfirmed
      : false
    : yourTurn || yourReturn || canPick;  const handSeconds = showClock ? secondsLeft : null;

  useEffect(() => {
    setSelected(new Set());
  }, [game.roundNumber, game.phase, game.round.turn, game.inter?.pickIndex]);

  useEffect(() => {
    setReturnSources({});
  }, [game.roundNumber]);



  useEffect(() => {
    if (setup?.phase === 'deal') setGiveSources({});
  }, [setup?.startedAt]);

  useEffect(() => {
    const pick = game.lastPick;
    if (!pick) {
      setAutoPick(null);
      setHiddenHandIds(new Set());
      return undefined;
    }
    if (pick.at <= lastPickAt.current || Date.now() - pick.at > 1500) {
      return undefined;
    }
    lastPickAt.current = pick.at;
    const cards = sortHand(pick.cards, 'rank');
    setAutoPick({ cards, player: pick.player, at: pick.at });
    setAutoPickPhase('preview');
    setHiddenHandIds(pick.player === game.viewerSeat
      ? new Set(cards.map((card) => card.id))
      : new Set());
    const toHand = window.setTimeout(() => setAutoPickPhase('hand'), 560);
    const fade = window.setTimeout(() => setAutoPickPhase('fade'), 900);
    const done = window.setTimeout(() => {
      setAutoPick(null);
      setHiddenHandIds(new Set());
    }, 1180);
    return () => {
      window.clearTimeout(toHand);
      window.clearTimeout(fade);
      window.clearTimeout(done);
    };
  }, [game.lastPick?.at]);

  useEffect(() => {
    const pool = game.inter?.returnPool ?? [];
    const pending = game.inter?.pendingReturn ?? {};
    const known = new Set(previousPool.current);
    const added = pool.filter((card) => !known.has(card.id));
    const changed = [0, 1, 2, 3].filter((seat) => (
      (previousPending.current[seat] ?? 0) > (pending[seat] ?? 0)
    ));
    if (added.length > 0 && changed.length > 0) {
      const sources: Record<string, { x: number; y: number }> = {};
      for (const seat of changed) {
        const point = seatPoint(seat as Seat);
        if (!point) continue;
        for (const card of added) {
          if (!sources[card.id]) sources[card.id] = point;
        }
      }
      setReturnSources((previous) => {
        const next = { ...previous };
        for (const [id, point] of Object.entries(sources)) {
          if (!next[id]) next[id] = point;
        }
        return next;
      });
    }
    previousPool.current = pool.map((card) => card.id);
    previousPending.current = { ...pending };
  }, [game.inter?.returnPool, game.inter?.pendingReturn, game.viewerSeat]);


  const tributeStageCards: StageCard[] = (() => {
    if (!setup || !tribute) return [];
    const receiverByCard = new Map<string, Seat>();
    for (const seat of [0, 1, 2, 3] as const) {
      for (const card of receivedFor(seat)) receiverByCard.set(card.id, seat);
    }
    const cards: StageCard[] = [];
    for (const seat of setup.givenSeats ?? []) {
      for (const card of givenFor(seat)) {
        const source = giveSources[card.id]
          ?? (seat === game.viewerSeat ? handEndPoint() : seatPoint(seat));
        const receiver = receiverByCard.get(card.id);
        cards.push({
          card,
          source: source ?? undefined,
          target: setup.phase === 'give' || receiver === undefined
            ? { type: 'pile' }
            : { type: 'anchor', selector: `[data-received-card="${card.id}"]` },
        });
      }
    }
    return cards;
  })();

  const returnStageCards: StageCard[] = (() => {
    if (game.phase !== 'returning') return [];
    return (game.inter?.returnPool ?? []).map((card) => ({
      card,
      target: { type: 'pile' },
      source: returnSources[card.id],
    }));
  })();

  const autoPickStageCards: StageCard[] = (() => {
    if (!autoPick) return [];
    const relative = (autoPick.player - game.viewerSeat + 4) % 4;
    const direction: FanDirection = relative === 1
      ? 'right'
      : relative === 2
      ? 'top'
      : relative === 3
      ? 'left'
      : 'bottom';
    const origin = autoPick.player === game.viewerSeat
      ? pointOf(document.querySelector('[data-hand]'))
      : seatPoint(autoPick.player);
    if (!origin) return [];
    const previewOrigin = direction === 'bottom'
      ? { x: origin.x, y: origin.y - 150 }
      : direction === 'top'
      ? { x: origin.x, y: origin.y + 150 }
      : direction === 'left'
      ? { x: origin.x + 150, y: origin.y }
      : { x: origin.x - 150, y: origin.y };
    const previewPoints = fanLayout(previewOrigin, autoPick.cards.length, direction);
    const source = queryPoint('[data-card-stage-return]')
      ?? queryPoint('[data-center]')
      ?? origin;
    return autoPick.cards.map((card, index) => {
      const handPoint = autoPick.player === game.viewerSeat
        ? pointOf(document.querySelector(`[data-hand] [data-card-id="${card.id}"]`))
        : null;
      const target = autoPickPhase !== 'preview' && handPoint
        ? handPoint
        : { x: previewPoints[index].x, y: previewPoints[index].y };
      return {
        card,
        source,
        target: { type: 'point', x: target.x, y: target.y },
        zIndex: autoPickPhase === 'preview' ? previewPoints[index].zIndex : index + 1,
      };
    });
  })();

  const viewerGiving = setup?.phase === 'give' && setup.giver === game.viewerSeat;
  const viewerGivenKey = viewerGiving
    ? givenFor(game.viewerSeat).map((card) => card.id).join('|')
    : '';

  useEffect(() => {
    if (!viewerGiving) return;
    setSelected(new Set(givenFor(game.viewerSeat).map((card) => card.id)));
  }, [viewerGiving, viewerGivenKey]);
  useEffect(() => {
    const phase = game.setup?.phase;
    if (phase !== 'deal' && phase !== 'confirm') return undefined;
    const key = `${room.code}:${game.roundNumber}:${game.setup?.startedAt ?? 0}`;
    if (dealKey.current === key) return undefined;
    dealKey.current = key;
    for (const timer of dealTimers.current) window.clearTimeout(timer);
    dealTimers.current = [];
    setFlights([]);
    flightSeats.current.clear();
    pendingDeal.current = [0, 0, 0, 0];
    landedDeal.current = [0, 0, 0, 0];
    setDealCounts([0, 0, 0, 0]);
    setDealRemaining(52);
    setDealDone(false);
    setHandSettled(false);

    for (let index = 0; index < 52; index += 1) {
      const seat = (index % 4) as Seat;
      const timer = window.setTimeout(() => {
        const deck = queryPoint('[data-deck]') ?? queryPoint('[data-center]') ?? { x: 0, y: 0 };
        const index = landedDeal.current[seat] + pendingDeal.current[seat];
        pendingDeal.current[seat] += 1;
        const target = dealSlotPoint(seat, index, game.viewerSeat) ?? deck;
        flightId.current += 1;
        const id = flightId.current;
        flightSeats.current.set(id, seat);
        setFlights((previous) => [...previous, {
          id,
          cardId: null,
          from: deck,
          to: target,
          duration: 420,
          spin: seat % 2 === 0 ? 360 : -360,
        }]);
        setDealRemaining((previous) => Math.max(0, previous - 1));
      }, 60 + index * 100);
      dealTimers.current.push(timer);
    }
    const finish = window.setTimeout(() => setDealDone(true), DEAL_TOTAL_MS);
    dealTimers.current.push(finish);
    return () => {
      for (const timer of dealTimers.current) window.clearTimeout(timer);
      dealTimers.current = [];
    };
  }, [game.roundNumber, room.code, game.viewerSeat, game.setup?.startedAt]);

  useEffect(() => {
    const phase = game.setup?.phase;
    if (!game.setup || (phase !== 'deal' && phase !== 'confirm')) {
      setDealDone(true);
      for (const timer of dealTimers.current) window.clearTimeout(timer);
      dealTimers.current = [];
      flightSeats.current.clear();
      pendingDeal.current = [0, 0, 0, 0];
      landedDeal.current = [0, 0, 0, 0];
      setDealRemaining(0);
      setFlights([]);
    }
  }, [game.setup?.phase, game.setup]);

  useEffect(() => {
    if (showDealing) {
      setHandSettled(false);
    } else if (!game.setup) {
      setHandSettled(true);
    }
  }, [game.roundNumber, game.setup?.phase, game.setup]);

  useEffect(() => {
    if (!roundEnd) {
      setResultReady(false);
      return undefined;
    }
    setResultReady(false);
    const timer = window.setTimeout(() => setResultReady(true), RESULT_DELAY_MS);
    return () => window.clearTimeout(timer);
  }, [roundEnd, game.roundNumber]);

  const needsClock = showClock || game.nextRound !== null;
  useEffect(() => {
    if (!needsClock) return undefined;
    const timer = window.setInterval(() => setNow(Date.now()), 250);
    return () => window.clearInterval(timer);
  }, [needsClock, game.nextRound?.deadline]);

  useEffect(() => {
    const lastPass = game.lastPass;
    if (!lastPass) {
      setPassFlash(null);
      return undefined;
    }
    if (Date.now() - lastPass.at > 1500) return undefined;
    setPassFlash(lastPass.seat);
    const timer = window.setTimeout(() => setPassFlash(null), 900);
    return () => window.clearTimeout(timer);
  }, [game.lastPass?.at, game.lastPass?.seat]);


  useEffect(() => {
    if (game.round.revealedSolo && !prevRevealed.current) {
      const seat = game.round.revealedSoloSeat;
      const playerName = seat === null ? null : playerNames(room)[seat];
      setAnnouncement(seat === null || !playerName
        ? '独食公布：本局取消贡牌'
        : `${playerName} 公布独食：本局取消贡牌`);
      prevRevealed.current = true;
      const timer = window.setTimeout(() => setAnnouncement(null), 1000);
      return () => window.clearTimeout(timer);
    }
    prevRevealed.current = game.round.revealedSolo;
    return undefined;
  }, [game.round.revealedSolo, game.round.revealedSoloSeat]);

  const act = async (action: ClientAction): Promise<void> => {
    const preGiveSources: Record<string, { x: number; y: number }> = {};

    if (action.type === 'PLAY') {
      const sources: Record<string, { x: number; y: number }> = {};
      for (const id of action.cards) {
        const point = pointOf(document.querySelector<HTMLElement>(`[data-card-id="${id}"]`));
        if (point) sources[id] = point;
      }
      setPlaySources(sources);
    }

    if (action.type === 'GIVE_CONFIRM') {
      for (const card of givenFor(game.viewerSeat)) {
        const point = pointOf(document.querySelector<HTMLElement>(`[data-card-id="${card.id}"]`));
        if (point) preGiveSources[card.id] = point;
      }
      setGiveSources((previous) => ({ ...previous, ...preGiveSources }));
    }

    if (action.type === 'RETURN') {
      const sources: Record<string, { x: number; y: number }> = {};
      for (const id of action.cards) {
        const point = pointOf(document.querySelector<HTMLElement>(`[data-card-id="${id}"]`));
        if (point) sources[id] = point;
      }
      setReturnSources((previous) => ({ ...previous, ...sources }));
    }

    const next = await system.gameAction(action);
    if (next) setSelected(new Set());
  };

  const handleHandSettled = useCallback((): void => {
    setHandSettled(true);
  }, []);


  const removeFlight = useCallback((id: number): void => {
    const seat = flightSeats.current.get(id);
    if (seat !== undefined) {
      flightSeats.current.delete(id);
      pendingDeal.current[seat] = Math.max(0, pendingDeal.current[seat] - 1);
      landedDeal.current[seat] += 1;
      setDealCounts((previous) => {
        const next = [...previous];
        next[seat] = (next[seat] ?? 0) + 1;
        return next;
      });
    }
    setFlights((previous) => previous.filter((flight) => flight.id !== id));
  }, []);

  const leave = async (): Promise<void> => {
    const next = await system.leaveRoom();
    if (next) {
      setConfirmLeave(false);
      onLeave();
    }
  };

  const toggle = (cardId: string): void => {
    setSelected((previous) => {
      const next = new Set(previous);
      if (next.has(cardId)) {
        next.delete(cardId);
      } else {
        if (yourReturn) {
          const card = game.hand.find((current) => current.id === cardId);
          if (!card || isReturnForbidden(card)) return previous;
          if (next.size >= (game.inter?.yourNeed ?? 0)) return previous;
        }
        next.add(cardId);
      }
      return next;
    });
  };

  const selectCards = (ids: readonly string[]): void => {
    if (!yourReturn) {
      setSelected(new Set(ids));
      return;
    }
    const max = game.inter?.yourNeed ?? 0;
    const allowed = ids.filter((id) => {
      const card = game.hand.find((current) => current.id === id);
      return card ? !isReturnForbidden(card) : false;
    });
    setSelected(new Set(allowed.slice(0, max)));
  };

  return (
    <div className="app online-game-app game-screen">
      <div className="online-topbar">
        <div className="online-topbar-actions">
          <button type="button" className="secondary" onClick={() => setScoreOpen(true)}>
            计分表
          </button>
          <button type="button" className="secondary" onClick={() => setRulesOpen(true)}>
            规则
          </button>
          <button type="button" className="danger" onClick={() => setConfirmLeave(true)}>
            退出房间
          </button>
        </div>
      </div>

      {rulesOpen && (
        <div className="rules-overlay" role="presentation">
          <div className="rules-panel" role="dialog" aria-modal="true" aria-labelledby="rules-title">
            <div className="rules-head">
              <h2 id="rules-title">A3 规则</h2>
              <button type="button" className="ghost" onClick={() => setRulesOpen(false)}>关闭</button>
            </div>
            <div className="rules-body">
              {RULE_SECTIONS.map(([title, text]) => (
                <section key={title}>
                  <h3>{title}</h3>
                  <p>{text}</p>
                </section>
              ))}
            </div>
          </div>
        </div>
      )}

      {scoreOpen && (
        <div className="rules-overlay" role="presentation">
          <div className="rules-panel" role="dialog" aria-modal="true" aria-labelledby="score-title">
            <div className="rules-head">
              <h2 id="score-title">计分 / 贡牌</h2>
              <button type="button" className="ghost" onClick={() => setScoreOpen(false)}>关闭</button>
            </div>
            <div className="rules-body">
              <h3>无独食（按第一名所在队视角）</h3>
              <table className="score-table">
                <thead><tr><th>名次</th><th>计分</th><th>对方每人贡牌 X</th></tr></thead>
                <tbody>
                  <tr><td>1, 2</td><td>(2, 2), (0, 0)</td><td>2</td></tr>
                  <tr><td>1, 3</td><td>(2, 1), (1, 0)</td><td>1</td></tr>
                  <tr><td>1, 4</td><td>(1, 1), (1, 1)</td><td>0</td></tr>
                </tbody>
              </table>
              <h3>有独食（按独食视角）</h3>
              <table className="score-table">
                <thead><tr><th>名次</th><th>计分</th><th>下一局每人贡牌 X（括号为公布值）</th></tr></thead>
                <tbody>
                  <tr><td>1</td><td>(4), (0, 0, 0)</td><td>对方 2 (3)</td></tr>
                  <tr><td>2</td><td>(3), (2, 0, 0)</td><td>对方 1 (2)</td></tr>
                  <tr><td>3</td><td>(1), (2, 2, 0)</td><td>自己 3 (6)</td></tr>
                  <tr><td>4</td><td>(0), (2, 2, 2)</td><td>自己 6 (9)</td></tr>
                </tbody>
              </table>
              <p>“对方 N”表示对方每人给 N 张；“自己 N”表示独食自己给 N 张。X 是下一局每名输家给出的张数，贡牌池为输家人数 × X。局中打出 ♠A/♠3 只公开身份，不算主动公布。</p>
            </div>
          </div>
        </div>
      )}

      {system.error && (
        <div className="online-error">
          <span>{system.error}</span>
          <button type="button" className="ghost" onClick={system.clearError}>关闭</button>
        </div>
      )}

      <div className="table-layout">
        {game.players.filter((player) => !player.isYou).map((player) => (
          <SeatPanel
            key={player.seat}
            seat={player.seat}
            position={positions[player.seat]}
            name={names[player.seat]}
            game={view}
            actor={setup ? null : actor}
            humanSeat={game.viewerSeat}
            handSeat={null}
            showAll={roundEnd && !player.finished}
            passFlash={passFlash}
            identity={player.identity.label}
            tone={player.identity.tone}
            countOverride={showDealing ? preCount(player.seat) : displayCount(player.seat)}
            dealLanded={showDealing ? dealCounts[player.seat] : undefined}
            received={transferring ? receivedFor(player.seat) : undefined}
            stageReceived={transferring}
            hideBacks={autoPick?.player === player.seat}
            confirmed={setup?.phase === 'confirm' && setup.confirmed.includes(player.seat)}
            arrived
            revealed={player.identity.revealed}
          />
        ))}

        <TableCenter
          game={view}
          dealing={showDealing}
          deckRemaining={showDealing ? dealRemaining : 0}
          canPick={canPick}
          playSources={playSources}
          setup={centerSetup}
          names={names}
          positions={positions}
          playKeyOverride={game.round.trick.lastPlay
            ? `${game.round.trick.lastPlay.player}-${game.round.historyLength}`
            : undefined}
          activeSeat={setup ? null : actor}
          pickHold={pickHeld}
          stagePile={Boolean(setup && !showDealing)}
          stageReturn={game.phase === 'returning'}
          onPick={(cardId) => {
            if (canPick) void act({ type: 'PICK', card: cardId });
          }}
        />

        {roundEnd && resultReady && (
          <div className="result-overlay">
            <div className="round-summary">
              <ResultPanel game={view} names={names} />
              <div className="round-next">
                {game.phase === 'roundOver' ? (
                  <>
                    <span className="hint">下一局 {nextSeconds ?? 0}s 后自动开始</span>
                    {game.nextRound && !game.nextRound.youConfirmed && (
                      <button
                        type="button"
                        className="primary"
                        disabled={system.busy}
                        onClick={() => void system.confirmNextRound()}
                      >
                        确认下一局
                      </button>
                    )}
                    {game.nextRound?.youConfirmed && (
                      <span className="hint">
                        已确认，等待其他人（{game.nextRound.confirmed}/{humanCount}）
                      </span>
                    )}
                  </>
                ) : room.isHost ? (
                  <button
                    type="button"
                    className="primary"
                    disabled={system.busy}
                    onClick={() => void system.resetRoom()}
                  >
                    回到等待，再开一场
                  </button>
                ) : (
                  <span className="hint">等待房主开始新的一场</span>
                )}
              </div>
            </div>
          </div>
        )}
      </div>

      <ActiveHand
        game={view}
        seat={game.viewerSeat}
        hand={displayHand}
        selected={selected}
        identity={handSettled ? me?.identity.label ?? null : null}
        tone={me?.identity.tone ?? 'unknown'}
        onToggle={toggle}
        onSelect={selectCards}
        sortMode={sortMode}
        onSort={setSortMode}
        dealing={showDealing}
        canAct={canAct}
        canReveal={game.canReveal}
        setupAction={setupAction}
        received={transferring ? receivedFor(game.viewerSeat) : undefined}
        inserted={[]}
        secondsLeft={handSeconds}
        stageReceived={transferring}
        revealed={handSettled && (me?.identity.revealed ?? false)}
        hintCards={hintCards}
        showdown={roundEnd}
        dealLanded={showDealing ? dealCounts[game.viewerSeat] : undefined}
        onSettled={handleHandSettled}
        onReveal={() => void act({ type: 'REVEAL' })}
        onPlay={(cards) => void act({ type: 'PLAY', cards })}
        onPass={() => void act({ type: 'PASS' })}
        onReturn={(cards) => void act({ type: 'RETURN', cards })}
        onClear={() => setSelected(new Set())}
        hiddenCards={hiddenHandIds}
      />

      <CardStage cards={tributeStageCards} pileSelector="[data-card-stage-pile]" />
      <CardStage cards={returnStageCards} pileSelector="[data-card-stage-return]" />
      <CardStage cards={autoPickStageCards} fadeOut={autoPickPhase === 'fade'} />
      <FlightLayer flights={flights} onDone={removeFlight} />

      <button type="button" className="tracker-toggle" onClick={() => setTrackerOpen((open) => !open)}>
        {trackerOpen ? '收起记牌器' : '记牌器'}
      </button>
      {trackerOpen && (
        <aside className="tracker-panel">
          <div className="tracker-head">
            <strong>记牌器</strong>
            <button type="button" className="ghost small" onClick={() => setTrackerOpen(false)}>收起</button>
          </div>
          {game.tribute && (
            <section className="tracker-block">
              <h3>贡牌 / 回牌</h3>
              {([0, 1, 2, 3] as const).map((seat) => {
                const given = game.tribute?.given[String(seat)] ?? [];
                const received = game.tribute?.received[String(seat)] ?? [];
                if (given.length === 0 && received.length === 0) return null;
                return (
                  <div key={seat} className="tracker-line">
                    <b>{names[seat]}</b>
                    {given.length > 0 && (
                      <span>
                        贡 {given.map((card) => `${card.rank}${SUIT_SYMBOL[card.suit]}`).join(' ')}
                        {' · '}
                        {game.setup
                          ? game.setup.givenSeats.includes(seat) ? '已交' : '待交'
                          : '已完成'}
                      </span>
                    )}
                    {received.length > 0 && (
                      <span>
                        收 {received.map((card) => `${card.rank}${SUIT_SYMBOL[card.suit]}`).join(' ')}
                        {' · '}
                        {game.setup
                          ? game.setup.receiveConfirmed.includes(seat) ? '已领取' : '待领取'
                          : '已领取'}
                      </span>
                    )}
                  </div>
                );
              })}
            </section>
          )}
          {game.inter && (
            <section className="tracker-block">
              <h3>回牌</h3>
              <div className="tracker-line">
                <b>待回</b>
                <span>
                  {[0, 1, 2, 3].map((seat) => {
                    const count = game.inter?.pendingReturn[String(seat)] ?? 0;
                    return count > 0 ? `${names[seat]} ${count}` : null;
                  }).filter(Boolean).join(' · ') || '无'}
                </span>
              </div>
              <div className="tracker-line">
                <b>池</b>
                <span>
                  {game.inter.returnPool.length > 0
                    ? game.inter.returnPool.map((card) => `${card.rank}${SUIT_SYMBOL[card.suit]}`).join(' ')
                    : '无'}
                </span>
              </div>
            </section>
          )}
          {game.returnInfo && (
            <section className="tracker-block">
              <h3>回牌 / 领取</h3>
              {([0, 1, 2, 3] as const).map((seat) => {
                const returned = game.returnInfo?.returned[String(seat)] ?? [];
                const picked = game.returnInfo?.picked[String(seat)] ?? [];
                if (returned.length === 0 && picked.length === 0) return null;
                return (
                  <div key={seat} className="tracker-line">
                    <b>{names[seat]}</b>
                    {returned.length > 0 && (
                      <span>回 {returned.map((card) => `${card.rank}${SUIT_SYMBOL[card.suit]}`).join(' ')}</span>
                    )}
                    {picked.length > 0 && (
                      <span>领 {picked.map((card) => `${card.rank}${SUIT_SYMBOL[card.suit]}`).join(' ')}</span>
                    )}
                  </div>
                );
              })}
            </section>
          )}
          <section className="tracker-block">
            <h3>已出牌</h3>
            {TRACKER_RANKS.map((rank) => {
              const suits = playedByRank.get(rank);
              if (!suits || suits.size === 0) return null;
              return (
                <div key={rank} className="tracker-row">
                  <b>{rank}</b>
                  <span>{[...suits].map((suit) => SUIT_SYMBOL[suit as keyof typeof SUIT_SYMBOL]).join(' ')}</span>
                </div>
              );
            })}
            {playedByRank.size === 0 && <p className="subtle">还没有出牌。</p>}
          </section>
        </aside>
      )}

      <LeaveModal
        open={confirmLeave}
        busy={system.busy}
        onCancel={() => setConfirmLeave(false)}
        onConfirm={() => void leave()}
      />
      {announcement && <div className="table-announcement">{announcement}</div>}
    </div>
  );
}











































