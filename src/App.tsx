import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { AiPlayer } from './ai/AiPlayer';
import {
  applyGameAction,
  createGame,
  type Card as GameCard,
  type GameAction,
  type GameState,
  type Seat,
} from './game';
import { ActiveHand } from './ui/ActiveHand';
import { FlightLayer, type Flight } from './ui/FlightLayer';
import { ResultPanel } from './ui/ResultPanel';
import { SeatPanel } from './ui/SeatPanel';
import { TableCenter } from './ui/TableCenter';
import {
  HUMAN_SEAT,
  PHASE_LABEL,
  PRACTICE_TARGETS,
  RESULT_DELAY_MS,
  currentActor,
  identityView,
  playerName,
  randomSeed,
  seatPosition,
  type SortMode,
} from './ui/shared';

type SetupPhase = 'deal' | 'confirm' | 'give' | 'distribute' | 'receive';

interface SetupState {
  active: boolean;
  phase: SetupPhase;
  visible: number[];
  preHand: GameCard[];
  confirmed: Seat[];
  giver: Seat | null;
  givenSeats: Seat[];
  pile: GameCard[];
  pileSources: Record<string, { x: number; y: number }>;
  groups: Array<{ seat: Seat; cards: GameCard[] }>;
  distributeIndex: number;
  arrived: Seat[];
}

interface PlaySource {
  id: string;
  from: { x: number; y: number };
}


function pointOf(element: Element | null): { x: number; y: number } | null {
  if (!element) return null;
  const rect = element.getBoundingClientRect();
  return { x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 };
}

function deckPoint(): { x: number; y: number } | null {
  return pointOf(document.querySelector('[data-deck]'));
}

function seatPoint(seat: Seat): { x: number; y: number } | null {
  return pointOf(document.querySelector(`[data-seat="${seat}"]`));
}

function handPoint(): { x: number; y: number } | null {
  return pointOf(document.querySelector('[data-hand]'));
}

function handEndPoint(): { x: number; y: number } | null {
  const hand = document.querySelector('[data-hand]');
  if (!hand) return null;
  const cards = hand.querySelectorAll('.hand-card');
  if (cards.length === 0) return pointOf(hand);
  const last = cards[cards.length - 1].getBoundingClientRect();
  if (cards.length === 1) {
    return { x: last.left + last.width / 2, y: last.top + last.height / 2 };
  }
  const previous = cards[cards.length - 2].getBoundingClientRect();
  const step = last.left - previous.left;
  return { x: last.left + step + last.width / 2, y: last.top + last.height / 2 };
}

function seatHandEndPoint(seat: Seat): { x: number; y: number } | null {
  const seatEl = document.querySelector(`[data-seat="${seat}"]`);
  if (!seatEl) return null;
  const hand = seatEl.querySelector('.seat-hand');
  const backs = seatEl.querySelectorAll('.seat-hand .mini-back');
  if (backs.length === 0) return pointOf(hand);
  const last = backs[backs.length - 1].getBoundingClientRect();
  const position = seatPosition(seat);
  const vertical = position === 'left' || position === 'right';

  if (backs.length === 1) {
    return {
      x: last.left + last.width / 2,
      y: last.top + last.height / 2,
    };
  }

  const previous = backs[backs.length - 2].getBoundingClientRect();
  if (vertical) {
    const step = last.top - previous.top;
    return {
      x: last.left + last.width / 2,
      y: last.top + step + last.height / 2,
    };
  }
  const step = last.left - previous.left;
  return {
    x: last.left + step + last.width / 2,
    y: last.top + last.height / 2,
  };
}

function centerPoint(): { x: number; y: number } | null {
  return pointOf(document.querySelector('[data-center]'));
}

function handCardPoint(id: string): { x: number; y: number } | null {
  return pointOf(document.querySelector(`.hand-card[data-card-id="${id}"]`));
}

function poolCardPoint(id: string): { x: number; y: number } | null {
  return pointOf(document.querySelector(`[data-pool-card="${id}"]`));
}


function capturePlaySources(
  action: Extract<GameAction, { type: 'PLAY' }>,
): PlaySource[] {
  const count = action.cards.length;
  if (action.player === HUMAN_SEAT) {
    return action.cards.map((id) => ({
      id,
      from: handCardPoint(id) ?? handPoint() ?? centerPoint() ?? { x: 0, y: 0 },
    }));
  }

  const seatEl = document.querySelector(`[data-seat="${action.player}"]`);
  const backs = seatEl
    ? [...seatEl.querySelectorAll<HTMLElement>('.seat-hand .mini-back')]
    : [];
  const start = Math.max(0, Math.floor((backs.length - count) / 2));
  const originals = backs.slice(start, start + count);
  return action.cards.map((id, index) => ({
    id,
    from: pointOf(originals[index] ?? originals[originals.length - 1] ?? null)
      ?? seatPoint(action.player)
      ?? centerPoint()
      ?? { x: 0, y: 0 },
  }));
}

function makeActionFlights(
  state: GameState,
  action: GameAction,
): Array<Omit<Flight, 'id'>> {
  const center = centerPoint();
  if (!center) return [];

  if (action.type === 'PLAY' && state.round) {
    const actor = action.player;
    const n = action.cards.length;
    if (actor === HUMAN_SEAT) {
      return action.cards.map((id, index) => {
        const from = handCardPoint(id) ?? handPoint() ?? seatPoint(actor) ?? center;
        return {
          cardId: id,
          from,
          to: { x: center.x + (index - (n - 1) / 2) * 20, y: center.y },
          duration: 340,
        };
      });
    }
    const seatEl = document.querySelector(`[data-seat="${actor}"]`);
    const backs = seatEl
      ? [...seatEl.querySelectorAll<HTMLElement>('.seat-hand .mini-back')]
      : [];
    const start = Math.max(0, Math.floor((backs.length - n) / 2));
    const originals = backs.slice(start, start + n);
    return action.cards.map((id, index) => ({
      cardId: id,
      from: pointOf(originals[index] ?? originals[originals.length - 1] ?? null)
        ?? seatPoint(actor)
        ?? center,
      to: { x: center.x + (index - (n - 1) / 2) * 20, y: center.y },
      duration: 340,
    }));
  }

  if (action.type === 'RETURN' && state.round) {
    const actor = action.player;
    if (actor === HUMAN_SEAT) {
      return action.cards.map((id) => {
        const from = handCardPoint(id) ?? handPoint() ?? center;
        return { cardId: id, from, to: center, duration: 320 };
      });
    }
    const from = seatPoint(actor) ?? center;
    return action.cards.map((id) => ({
      cardId: id,
      from,
      to: center,
      duration: 320,
    }));
  }

  if (action.type === 'PICK') {
    const from = poolCardPoint(action.card) ?? center;
    const to = action.player === HUMAN_SEAT
      ? (handPoint() ?? center)
      : (seatPoint(action.player) ?? center);
    return [{ cardId: action.card, from, to, duration: 340 }];
  }

  return [];
}

export default function App() {
  const [target, setTarget] = useState(5);
  const [game, setGame] = useState<GameState>(() => createGame({
    target: 5,
    seed: randomSeed(),
  }));
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [sortMode, setSortMode] = useState<SortMode>('rank');
  const [error, setError] = useState<string | null>(null);
  const [passFlash, setPassFlash] = useState<Seat | null>(null);
  const [setup, setSetup] = useState<SetupState | null>(null);
  const [returnDrafts, setReturnDrafts] = useState<Partial<Record<Seat, string[]>>>({});
  const [returnReady, setReturnReady] = useState<Seat[]>([]);
  const [handInsert, setHandInsert] = useState<string[]>([]);
  const [setupDeadline, setSetupDeadline] = useState<number | null>(null);
  const [actionDeadline, setActionDeadline] = useState<number | null>(null);
  const [clock, setClock] = useState<number>(() => Date.now());
  const [resultReady, setResultReady] = useState(false);
  const [announcement, setAnnouncement] = useState<{ id: number; text: string } | null>(null);
  const [flights, setFlights] = useState<Flight[]>([]);
  const [playSources, setPlaySources] = useState<Record<string, { x: number; y: number }>>({});
  const [handSettled, setHandSettled] = useState(false);

  const flightSeq = useRef(0);
  const setupTimers = useRef<number[]>([]);
  const announcementSeq = useRef(0);
  const announcementTimer = useRef<number | null>(null);

  const showAnnouncement = useCallback((text: string): void => {
    announcementSeq.current += 1;
    const id = announcementSeq.current;
    setAnnouncement({ id, text });
    if (announcementTimer.current !== null) {
      window.clearTimeout(announcementTimer.current);
    }
    announcementTimer.current = window.setTimeout(() => {
      setAnnouncement((previous) => (previous && previous.id === id ? null : previous));
    }, 1000);
  }, []);
  const aiPlayers = useMemo(
    () => ([1, 2, 3] as const).map((seat) => new AiPlayer(seat)),
    [],
  );
  const humanPolicy = useMemo(() => new AiPlayer(HUMAN_SEAT), []);

  const addFlights = useCallback((items: Array<Omit<Flight, 'id'>>): void => {
    if (items.length === 0) return;
    setFlights((previous) => [
      ...previous,
      ...items.map((item) => ({ ...item, id: (flightSeq.current += 1) })),
    ]);
  }, []);

  const removeFlight = useCallback((id: number): void => {
    setFlights((previous) => previous.filter((flight) => flight.id !== id));
  }, []);

  const clearSetupTimers = useCallback((): void => {
    for (const timer of setupTimers.current) window.clearTimeout(timer);
    setupTimers.current = [];
  }, []);

  useEffect(() => {
    setSelected(new Set());
  }, [game]);

  useEffect(() => {
    if (passFlash === null) return undefined;
    const timer = window.setTimeout(() => setPassFlash(null), 900);
    return () => window.clearTimeout(timer);
  }, [passFlash]);

  useEffect(() => () => {
    clearSetupTimers();
  }, [clearSetupTimers]);


  const setupRef = useRef<SetupState | null>(null);
  const gameRef = useRef<GameState>(game);

  useEffect(() => {
    setupRef.current = setup;
  }, [setup]);

  useEffect(() => {
    gameRef.current = game;
  }, [game]);

  const beginSetup = useCallback((state: GameState): void => {
    clearSetupTimers();
    setFlights([]);
    setPlaySources({});
    setSelected(new Set());
    setReturnDrafts({});
    setReturnReady([]);
    setHandInsert([]);
    setHandSettled(false);

    const round = state.round;
    if (!round) {
      setSetup(null);
      return;
    }

    const given = state.lastTribute?.given[HUMAN_SEAT] ?? [];
    const received = state.lastTribute?.received[HUMAN_SEAT] ?? [];
    const receivedIds = new Set(received.map((card) => card.id));
    const postHand = round.players[HUMAN_SEAT].hand;
    const preHand = [
      ...postHand.filter((card) => !receivedIds.has(card.id)),
      ...given,
    ];

    const counts = [0, 0, 0, 0];
    setSetup({
      active: true,
      phase: 'deal',
      visible: [0, 0, 0, 0],
      preHand,
      confirmed: [],
      giver: null,
      givenSeats: [],
      pile: [],
      pileSources: {},
      groups: [],
      distributeIndex: 0,
      arrived: [],
    });

    for (let i = 0; i < 52; i += 1) {
      const seat = (i % 4) as Seat;
      const timer = window.setTimeout(() => {
        const deck = deckPoint();
        const dest = seat === HUMAN_SEAT ? handEndPoint() : seatHandEndPoint(seat);
        if (deck && dest) {
          addFlights([{
            cardId: null,
            from: deck,
            to: dest,
            duration: 420,
            spin: seat % 2 === 0 ? 360 : -360,
          }]);
        }
        counts[seat] += 1;
        setSetup((previous) => (previous
          ? {
              ...previous,
              visible: previous.visible.map((value, current) => (
                current === seat ? counts[current] : value
              )),
            }
          : previous));
      }, 60 + i * 100);
      setupTimers.current.push(timer);
    }

    const dealEnd = 60 + 52 * 100 + 440;
    const timer = window.setTimeout(() => {
      setSetup((previous) => (previous && previous.phase === 'deal'
        ? { ...previous, phase: 'confirm', visible: [13, 13, 13, 13] }
        : previous));
    }, dealEnd);
    setupTimers.current.push(timer);
  }, [addFlights, clearSetupTimers]);
  const finishReceive = useCallback((): void => {
    const current = setupRef.current;
    const tribute = gameRef.current.lastTribute;
    if (!current || !tribute) return;
    const flightsToAdd: Array<Omit<Flight, 'id'>> = [];
    current.groups.forEach((group) => {
      const landing = group.seat === HUMAN_SEAT ? handPoint() : seatPoint(group.seat);
      if (!landing) return;
      group.cards.forEach((card) => {
        const node = document.querySelector<HTMLElement>(`[data-received-card="${card.id}"]`);
        const from = pointOf(node) ?? centerPoint() ?? { x: 0, y: 0 };
        flightsToAdd.push({ cardId: card.id, from, to: landing, duration: 320 });
      });
    });
    const humanGroup = current.groups.find((group) => group.seat === HUMAN_SEAT);
    addFlights(flightsToAdd);
    setSetup((previous) => (previous && previous.phase === 'receive'
      ? { ...previous, groups: [] }
      : previous));
    const settleTimer = window.setTimeout(() => {
      if (humanGroup) setHandInsert(humanGroup.cards.map((card) => card.id));
      setSetup(null);
    }, flightsToAdd.length > 0 ? 340 : 0);
    setupTimers.current.push(settleTimer);
  }, [addFlights]);

  const handleHandSettled = useCallback((): void => {
    setHandSettled(true);
  }, []);

  const startDistribute = useCallback((): void => {
    const tribute = gameRef.current.lastTribute;
    const current = setupRef.current;
    if (!tribute || !current || current.phase !== 'give' || current.giver !== null) {
      return;
    }
    const groups = (Object.entries(tribute.received) as Array<[string, GameCard[]]>)
      .map(([seat, cards]) => ({ seat: Number(seat) as Seat, cards }))
      .filter((group) => group.cards.length > 0);
    setSetup({
      ...current,
      phase: 'distribute',
      groups,
      distributeIndex: 0,
      arrived: [],
    });
  }, []);
  const confirmGiver = useCallback((giver: Seat): void => {
    const tribute = gameRef.current.lastTribute;
    const current = setupRef.current;
    if (!tribute || !current || current.phase !== 'give' || current.giver !== giver) {
      return;
    }
    const given = tribute.given[giver] ?? [];
    const sources: Record<string, { x: number; y: number }> = {};
    if (giver === HUMAN_SEAT) {
      for (const card of given) {
        const point = handCardPoint(card.id) ?? handPoint();
        if (point) sources[card.id] = point;
      }
      setSelected(new Set());
    } else {
      const seatElement = document.querySelector<HTMLElement>(`[data-seat="${giver}"] .seat-hand`);
      const originals = seatElement
        ? [...seatElement.querySelectorAll<HTMLElement>('.mini-back')]
        : [];
      given.forEach((card, index) => {
        const origin = originals[Math.min(
          originals.length - 1,
          Math.floor(originals.length / 2) + index,
        )];
        const point = pointOf(origin) ?? seatPoint(giver);
        if (point) sources[card.id] = point;
      });
    }
    setSetup((previous) => {
      if (!previous || previous.phase !== 'give') return previous;
      const givers = tribute.plan.givers;
      const index = givers.indexOf(giver);
      return {
        ...previous,
        visible: previous.visible.map((count, seat) => (
          seat === giver ? Math.max(0, count - given.length) : count
        )),
        givenSeats: [...new Set([...previous.givenSeats, giver])],
        pile: [...previous.pile, ...given],
        pileSources: { ...previous.pileSources, ...sources },
        giver: givers[index + 1] ?? null,
      };
    });
  }, []);

  const startGiveOrFinish = useCallback((): void => {
    const current = setupRef.current;
    if (!current || current.phase !== 'confirm') {
      return;
    }
    const tribute = gameRef.current.lastTribute;
    const givers = tribute ? tribute.plan.givers : [];
    if (givers.length === 0) {
      setSetup(null);
      return;
    }
    const given = tribute?.given[HUMAN_SEAT] ?? [];
    setSelected(new Set(given.map((card) => card.id)));
    setSetup((previous) => (previous && previous.phase === 'confirm'
      ? {
          ...previous,
          phase: 'give',
          giver: givers[0],
          givenSeats: [],
          pile: [],
          pileSources: {},
          groups: [],
          distributeIndex: 0,
          arrived: [],
          confirmed: [],
        }
      : previous));
  }, []);
  useEffect(() => {
    if (!setup || setup.phase !== 'confirm') return undefined;
    const timer = window.setTimeout(() => {
      setSetup((previous) => (previous && previous.phase === 'confirm'
        ? { ...previous, confirmed: [...new Set<Seat>([...previous.confirmed, 1, 2, 3])] }
        : previous));
    }, 800);
    return () => window.clearTimeout(timer);
  }, [setup?.phase]);

  useEffect(() => {
    if (!setup || setup.phase !== 'confirm' || setup.confirmed.length < 4 || !handSettled) {
      return;
    }
    startGiveOrFinish();
  }, [setup?.phase, setup?.confirmed.length, handSettled, startGiveOrFinish]);

  useEffect(() => {
    if (!setup || setup.phase !== 'give' || setup.giver === null || setup.giver === HUMAN_SEAT) return undefined;
    const giver = setup.giver;
    const timer = window.setTimeout(() => confirmGiver(giver), 900);
    return () => window.clearTimeout(timer);
  }, [setup?.phase, setup?.giver, confirmGiver]);

  useEffect(() => {
    if (!setup || setup.phase !== 'give' || setup.giver !== null) return;
    startDistribute();
  }, [setup?.phase, setup?.giver, startDistribute]);

  useEffect(() => {
    if (!setup || setup.phase !== 'distribute') return undefined;

    if (setup.distributeIndex >= setup.groups.length) {
      const timer = window.setTimeout(() => {
        setSetup((previous) => (previous && previous.phase === 'distribute'
          ? { ...previous, phase: 'receive', confirmed: [] }
          : previous));
      }, 450);
      setupTimers.current.push(timer);
      return () => window.clearTimeout(timer);
    }

    const group = setup.groups[setup.distributeIndex];
    const timer = window.setTimeout(() => {
      const flightsToAdd: Array<Omit<Flight, 'id'>> = [];
      for (const card of group.cards) {
        const sourceNode = document.querySelector<HTMLElement>(`[data-tribute-card="${card.id}"]`);
        const targetNode = document.querySelector<HTMLElement>(`[data-received-card="${card.id}"]`);
        const from = pointOf(sourceNode);
        const to = pointOf(targetNode);
        if (from && to) {
          flightsToAdd.push({ cardId: card.id, from, to, duration: 300 });
        }
      }
      addFlights(flightsToAdd);

      setSetup((previous) => {
        if (!previous || previous.phase !== 'distribute') return previous;
        const ids = new Set(group.cards.map((card) => card.id));
        return {
          ...previous,
          pile: previous.pile.filter((card) => !ids.has(card.id)),
          distributeIndex: previous.distributeIndex + 1,
          confirmed: [],
        };
      });

      const arriveTimer = window.setTimeout(() => {
        setSetup((previous) => (previous && previous.phase === 'distribute'
          ? {
              ...previous,
              arrived: [...new Set<Seat>([...previous.arrived, group.seat])],
            }
          : previous));
      }, 300);
      setupTimers.current.push(arriveTimer);
    }, 360);
    setupTimers.current.push(timer);

    return () => {
      window.clearTimeout(timer);
    };
  }, [setup?.phase, setup?.distributeIndex, setup?.groups.length, addFlights]);
  useEffect(() => {
    if (!setup || setup.phase !== 'receive') return undefined;
    const timer = window.setTimeout(() => {
      setSetup((previous) => (previous && previous.phase === 'receive'
        ? { ...previous, confirmed: [...new Set<Seat>([...previous.confirmed, 1, 2, 3])] }
        : previous));
    }, 700);
    return () => window.clearTimeout(timer);
  }, [setup?.phase]);

  useEffect(() => {
    if (!setup || setup.phase !== 'receive' || setup.confirmed.length < 4) return;
    finishReceive();
  }, [setup?.phase, setup?.confirmed.length, finishReceive]);

  useEffect(() => {
    if (setup !== null || game.phase !== 'returning' || !game.inter || !game.round) return undefined;
    const pending = game.inter.pendingReturn;
    const receivers = Object.keys(pending)
      .map((value) => Number(value) as Seat)
      .filter((seat) => (pending[seat] ?? 0) > 0)
      .filter((seat) => seat !== HUMAN_SEAT && !returnReady.includes(seat));
    if (receivers.length === 0) return undefined;
    const timers = receivers.map((seat) => window.setTimeout(() => {
      const player = aiPlayers.find((current) => current.seat === seat);
      const cards = player?.chooseReturn(game) ?? null;
      if (!cards) return;
      setReturnDrafts((previous) => ({ ...previous, [seat]: cards }));
      setReturnReady((previous) => (previous.includes(seat) ? previous : [...previous, seat]));
    }, 900));
    return () => {
      for (const timer of timers) window.clearTimeout(timer);
    };
  }, [game, setup, returnReady]);

  useEffect(() => {
    if (setup !== null || game.phase !== 'returning' || !game.inter || !game.round) return;
    const pending = game.inter.pendingReturn;
    const receivers = Object.keys(pending)
      .map((value) => Number(value) as Seat)
      .filter((seat) => (pending[seat] ?? 0) > 0);
    if (receivers.length === 0) return;
    const allReady = receivers.every((seat) => (
      returnReady.includes(seat) && (returnDrafts[seat]?.length ?? 0) > 0
    ));
    if (!allReady) return;

    const landing = centerPoint();
    const flightsToAdd: Array<Omit<Flight, 'id'>> = [];
    if (landing) {
      for (const seat of receivers) {
        const cards = returnDrafts[seat] ?? [];
        if (seat === HUMAN_SEAT) {
          for (const id of cards) {
            flightsToAdd.push({
              cardId: id,
              from: handCardPoint(id) ?? handPoint() ?? landing,
              to: landing,
              duration: 340,
            });
          }
        } else {
          const seatElement = document.querySelector<HTMLElement>(`[data-seat="${seat}"] .seat-hand`);
          const backs = seatElement
            ? [...seatElement.querySelectorAll<HTMLElement>('.mini-back')]
            : [];
          cards.forEach((id, index) => {
            const origin = backs[Math.min(
              backs.length - 1,
              Math.floor(backs.length / 2) + index,
            )];
            flightsToAdd.push({
              cardId: id,
              from: pointOf(origin) ?? seatPoint(seat) ?? landing,
              to: landing,
              duration: 340,
            });
          });
        }
      }
      addFlights(flightsToAdd);
    }

    let next = game;
    for (const seat of receivers) {
      const result = applyGameAction(next, {
        type: 'RETURN',
        player: seat,
        cards: returnDrafts[seat] ?? [],
      });
      if (!result.ok) {
        setError(result.error);
        return;
      }
      next = result.state;
    }
    setReturnDrafts({});
    setReturnReady([]);
    setGame(next);
    setSelected(new Set());
    setError(null);
  }, [game, setup, returnReady, returnDrafts, addFlights]);

  const dispatch = (action: GameAction): boolean => {
    if (action.type === 'START_ROUND') {
      const result = applyGameAction(game, action);
      if (!result.ok) {
        setError(result.error);
        return false;
      }
      setGame(result.state);
      setError(null);
      beginSetup(result.state);
      return true;
    }

    if (action.type === 'PLAY') {
      const sources = capturePlaySources(action);
      const playResult = applyGameAction(game, action);
      if (!playResult.ok) {
        setError(playResult.error);
        return false;
      }
      setPlaySources(Object.fromEntries(sources.map((source) => [source.id, source.from])));
      setGame(playResult.state);
      setError(null);
      return true;
    }

    const actionFlights = makeActionFlights(game, action);
    const result = applyGameAction(game, action);
    if (!result.ok) {
      setError(result.error);
      return false;
    }

    if (action.type === 'PASS') setPassFlash(action.player);
    if (actionFlights.length > 0) addFlights(actionFlights);

    setGame(result.state);
    setError(null);
    return true;
  };
  const dispatchRef = useRef(dispatch);
  dispatchRef.current = dispatch;

  useEffect(() => {
    if (!setup || setup.phase !== 'confirm') return undefined;
    const soloSeat = game.round?.teams.soloSeat;
    if (soloSeat === undefined || soloSeat === HUMAN_SEAT || game.round?.revealedSolo) {
      return undefined;
    }
    const ai = aiPlayers.find((player) => player.seat === soloSeat);
    const timer = window.setTimeout(() => {
      if (ai?.shouldRevealSolo(game)) {
        dispatchRef.current({ type: 'REVEAL', player: soloSeat });
      }
    }, 300);
    return () => window.clearTimeout(timer);
  }, [setup?.phase, game, aiPlayers]);

  useEffect(() => {
    if (setup !== null) return undefined;
    if (game.phase === 'lobby' || game.phase === 'roundOver' || game.phase === 'matchOver') {
      return undefined;
    }
    if (game.phase === 'returning') return undefined;
    const actor = currentActor(game);
    if (actor === null || actor === HUMAN_SEAT) return undefined;

    const ai = aiPlayers.find((player) => player.seat === actor);
    const timer = window.setTimeout(() => {
      const action = ai?.chooseAction(game) ?? null;
      if (!action) {
        setError(`电脑 ${playerName(actor)} 无法行动`);
        return;
      }
      dispatch(action);
    }, 1200);

    return () => window.clearTimeout(timer);
  }, [game, setup]);

  const revealedSolo = game.round?.revealedSolo ?? false;
  const revealedSoloSeat = game.round?.teams.soloSeat;
  const hadRevealed = useRef(false);

  useEffect(() => {
    if (revealedSolo && !hadRevealed.current && revealedSoloSeat !== undefined) {
      showAnnouncement(`${playerName(revealedSoloSeat)} 公布独食：本局取消贡牌`);
      hadRevealed.current = true;
    }
    if (!revealedSolo) hadRevealed.current = false;
  }, [revealedSolo, revealedSoloSeat, showAnnouncement]);

  const startMatch = (): void => {
    clearSetupTimers();
    setSetup(null);
    setFlights([]);
    setPlaySources({});
    const fresh = createGame({ target, seed: randomSeed() });
    const started = applyGameAction(fresh, { type: 'START_ROUND' });
    if (!started.ok) {
      setError(started.error);
      return;
    }
    setGame(started.state);
    setSelected(new Set());
    setError(null);
    beginSetup(started.state);
  };

  const backToLobby = (): void => {
    clearSetupTimers();
    setSetup(null);
    setFlights([]);
    setPlaySources({});
    setGame(createGame({ target, seed: randomSeed() }));
    setSelected(new Set());
    setError(null);
  };

  const toggleCard = (id: string, max?: number): void => {
    setSelected((previous) => {
      const next = new Set(previous);
      if (next.has(id)) next.delete(id);
      else if (max === undefined || next.size < max) next.add(id);
      return next;
    });
  };

  const selectCards = (ids: readonly string[]): void => {
    setSelected(new Set(ids));
  };

  const stageHumanReturn = useCallback((cards: readonly string[]): void => {
    if (setup !== null || game.phase !== 'returning') return;
    const need = game.inter?.pendingReturn[HUMAN_SEAT] ?? 0;
    if (need === 0 || cards.length !== need) return;
    setReturnDrafts((previous) => ({ ...previous, [HUMAN_SEAT]: [...cards] }));
    setReturnReady((previous) => (previous.includes(HUMAN_SEAT)
      ? previous
      : [...previous, HUMAN_SEAT]));
    setSelected(new Set());
  }, [game, setup]);

  const activeDeadline = setupDeadline ?? actionDeadline;

  useEffect(() => {
    if (activeDeadline === null) return undefined;
    setClock(Date.now());
    const timer = window.setInterval(() => setClock(Date.now()), 250);
    return () => window.clearInterval(timer);
  }, [activeDeadline]);

  const secondsLeft = activeDeadline === null
    ? null
    : Math.max(0, Math.ceil((activeDeadline - clock) / 1000));

  const actor = setup ? null : currentActor(game);
  const round = game.round;
  const phase = game.phase;
  const handVisible = phase === 'playing' || phase === 'returning' || phase === 'picking'
    || phase === 'roundOver' || phase === 'matchOver';
  const roundEnd = phase === 'roundOver' || phase === 'matchOver';
  const handSeat: Seat | null = handVisible || setup?.active ? HUMAN_SEAT : null;
  const hand = round?.players[HUMAN_SEAT].hand ?? [];
  const setupGivenIds = new Set(
    (setup?.givenSeats ?? []).flatMap((seat) => (
      game.lastTribute?.given[seat] ?? []
    )).map((card) => card.id),
  );
  const displayHand = setup?.active
    ? (setup.phase === 'deal'
        ? setup.preHand.slice(0, setup.visible[HUMAN_SEAT])
        : setup.preHand.filter((card) => !setupGivenIds.has(card.id)))
    : hand;
  const humanReturnNeed = game.inter?.pendingReturn[HUMAN_SEAT] ?? 0;
  const canReturn = setup === null
    && phase === 'returning'
    && humanReturnNeed > 0
    && !returnReady.includes(HUMAN_SEAT);
  const canAct = setup === null && (
    (phase === 'playing' && actor === HUMAN_SEAT)
    || canReturn
  );
  const canReveal = setup?.phase === 'confirm'
    && round?.teams.solo === true
    && round.teams.soloSeat === HUMAN_SEAT
    && !round.revealedSolo
    && !round.firstPlayMade;

  const canPick = setup === null && phase === 'picking' && actor === HUMAN_SEAT;
  useEffect(() => {
    if (setup !== null) return undefined;
    const playTurn = phase === 'playing' && actor === HUMAN_SEAT;
    const pickTurn = canPick;
    const returnTurn = canReturn;
    if (!playTurn && !pickTurn && !returnTurn) {
      setActionDeadline(null);
      return undefined;
    }

    setActionDeadline(Date.now() + 20000);
    const timer = window.setTimeout(() => {
      if (playTurn) {
        const action = humanPolicy.chooseAction(game);
        if (action) dispatchRef.current(action);
      } else if (pickTurn) {
        const card = humanPolicy.choosePick(game);
        if (card) dispatchRef.current({ type: 'PICK', player: HUMAN_SEAT, card });
      } else if (returnTurn) {
        const cards = humanPolicy.chooseReturn(game);
        if (cards) stageHumanReturn(cards);
      }
    }, 20000);

    return () => {
      window.clearTimeout(timer);
      setActionDeadline(null);
    };
  }, [setup, phase, actor, canPick, canReturn, game, stageHumanReturn]);

  const humanSetupConfirmed = setup?.confirmed.includes(HUMAN_SEAT) ?? false;

  useEffect(() => {
    if (!setup) return undefined;
    const confirmHand = (): void => {
      setSetup((previous) => (previous && previous.phase === 'confirm'
        ? {
            ...previous,
            confirmed: [...new Set<Seat>([...previous.confirmed, HUMAN_SEAT])],
          }
        : previous));
    };
    const confirmReceive = (): void => {
      setSetup((previous) => (previous && previous.phase === 'receive'
        ? {
            ...previous,
            confirmed: [...new Set<Seat>([...previous.confirmed, HUMAN_SEAT])],
          }
        : previous));
    };

    let timer: number | null = null;
    if (setup.phase === 'confirm' && !humanSetupConfirmed) {
      setSetupDeadline(Date.now() + 10000);
      timer = window.setTimeout(confirmHand, 10000);
    } else if (setup.phase === 'give' && setup.giver === HUMAN_SEAT) {
      setSetupDeadline(Date.now() + 5000);
      timer = window.setTimeout(() => confirmGiver(HUMAN_SEAT), 5000);
    } else if (setup.phase === 'receive' && !humanSetupConfirmed) {
      setSetupDeadline(Date.now() + 5000);
      timer = window.setTimeout(confirmReceive, 5000);
    } else {
      setSetupDeadline(null);
    }

    return () => {
      if (timer !== null) window.clearTimeout(timer);
      setSetupDeadline(null);
    };
  }, [setup?.phase, setup?.giver, humanSetupConfirmed, confirmGiver]);
  useEffect(() => {
    if (phase !== 'roundOver' && phase !== 'matchOver') {
      setResultReady(false);
      return undefined;
    }
    setResultReady(false);
    const timer = window.setTimeout(() => setResultReady(true), RESULT_DELAY_MS);
    return () => window.clearTimeout(timer);
  }, [phase]);
  const hintCards = canAct && phase === 'playing' && round
    ? (() => {
        const decision = humanPolicy.choosePlay(round);
        return decision && 'play' in decision ? decision.play.cards : null;
      })()
    : null;
  const humanIdentity = identityView(game, HUMAN_SEAT);
  const setupAction = (() => {
    if (!setup?.active) return null;
    if (setup.phase === 'confirm' && !setup.confirmed.includes(HUMAN_SEAT)) {
      return {
        label: '确认手牌',
        onClick: () => setSetup((previous) => (previous && previous.phase === 'confirm'
          ? { ...previous, confirmed: [...new Set([...previous.confirmed, HUMAN_SEAT])] }
          : previous)),
      };
    }
    if (setup.phase === 'give' && setup.giver === HUMAN_SEAT) {
      return { label: '确认贡牌', onClick: () => confirmGiver(HUMAN_SEAT) };
    }

    if (setup.phase === 'receive' && !setup.confirmed.includes(HUMAN_SEAT)) {
      return {
        label: '确认收牌',
        onClick: () => setSetup((previous) => (previous && previous.phase === 'receive'
          ? { ...previous, confirmed: [...new Set([...previous.confirmed, HUMAN_SEAT])] }
          : previous)),
      };
    }
    return null;
  })();
  const receivedFor = (seat: Seat): GameCard[] | undefined => (
    setup?.groups.find((group) => group.seat === seat)?.cards
  );
  const dealing = setup?.active === true && setup.phase === 'deal';
  const deckRemaining = dealing && setup
    ? 52 - setup.visible.reduce((total, value) => total + value, 0)
    : 0;

  return (
    <div className={`app ${phase === 'lobby' ? '' : 'game-screen'}`}>
      <header className="topbar">
        <div>
          <h1>A3 Cards · 长局</h1>
          <p className="sub">
            {phase === 'lobby'
              ? '4 人 · 52 张 · 你坐下方，其余三家电脑自动出牌'
              : `第 ${game.roundNumber} 局 · ${PHASE_LABEL[phase]} · 目标 ${game.target} 分`}
          </p>
        </div>
        {phase !== 'lobby' && (
          <div className="top-meta">
            <span className="phase-badge">{PHASE_LABEL[phase]}</span>
            <span className="hint">种子 {game.seed}</span>
          </div>
        )}
      </header>

      {error && (
        <div className="error">
          <span>{error}</span>
          <button type="button" onClick={() => setError(null)}>关闭</button>
        </div>
      )}

      {phase === 'lobby' ? (
        <section className="lobby">
          <h2>开始一场长局</h2>
          <p>
            4 人、52 张牌；♠A 与 ♠3 同队，同手为“独食”。
            先出完的队伍结束本局，随后计分、贡牌，直到有人达到目标分。
          </p>
          <p className="hint">
            你固定在下方；其余三家电脑自动出牌，策略是“出最小的能出的牌组，要不起就过”。
            每局第一手必须包含 ♦4。
          </p>
          <div className="lobby-actions">
            <label>
              目标分
              <select value={target} onChange={(event) => setTarget(Number(event.target.value))}>
                {PRACTICE_TARGETS.map((value) => (
                  <option key={value} value={value}>{value}</option>
                ))}
              </select>
            </label>
            <button type="button" className="primary" onClick={startMatch}>
              开始长局
            </button>
          </div>
        </section>
      ) : (
        <>
          <div className={`table-layout ${dealing ? 'dealing' : ''}`}>
            {([1, 2, 3] as const).map((seat) => {
              const identity = identityView(game, seat);
              const finished = round?.players[seat].finished ?? false;
              return (
                <SeatPanel
                  key={seat}
                  seat={seat}
                  position={seatPosition(seat)}
                  game={game}
                  actor={actor}
                  humanSeat={HUMAN_SEAT}
                  handSeat={null}
                  showAll={roundEnd && !finished}
                  passFlash={passFlash}
                  identity={identity.label}
                  tone={identity.tone}
                  countOverride={setup?.active ? setup.visible[seat] : undefined}
                  received={setup?.phase === 'distribute' || setup?.phase === 'receive'
                    ? receivedFor(seat)
                    : undefined}
                  arrived={setup?.arrived.includes(seat) ?? true}
                  confirmed={setup?.confirmed.includes(seat) === true}
                  revealed={identity.revealed}
                />
              );
            })}

            <TableCenter
              game={game}
              dealing={dealing}
              deckRemaining={deckRemaining}
              canPick={canPick}
              playSources={playSources}
              activeSeat={actor}
              setup={setup && setup.phase !== 'deal' ? { phase: setup.phase, pile: setup.pile, pileSources: setup.pileSources } : null}
              onPick={(cardId) => {
                if (canPick) {
                  dispatch({ type: 'PICK', player: HUMAN_SEAT, card: cardId });
                }
              }}
            />

            {(phase === 'roundOver' || phase === 'matchOver') && resultReady && (
              <div className="result-overlay">
                <ResultPanel game={game} />
              </div>
            )}
          </div>

          {handSeat !== null && (
            <ActiveHand
              game={game}
              seat={handSeat}
              hand={displayHand}
              selected={selected}
              identity={handSettled ? humanIdentity.label : null}
              tone={humanIdentity.tone}
              onToggle={toggleCard}
              onSelect={selectCards}
              sortMode={sortMode}
              onSort={setSortMode}
              dealing={dealing}
              canAct={canAct}
              canReveal={canReveal}
              received={receivedFor(HUMAN_SEAT)}
              setupAction={setupAction}
              inserted={handInsert}
              secondsLeft={secondsLeft}
              receivedArrived={setup?.arrived.includes(HUMAN_SEAT) ?? true}
              revealed={handSettled && humanIdentity.revealed}
              hintCards={hintCards}
              showdown={roundEnd}
              onSettled={handleHandSettled}
              onReveal={() => dispatch({ type: 'REVEAL', player: HUMAN_SEAT })}
              onPlay={(cards) => {
                if (canAct) {
                  dispatch({ type: 'PLAY', player: HUMAN_SEAT, cards });
                }
              }}
              onPass={() => {
                if (canAct) dispatch({ type: 'PASS', player: HUMAN_SEAT });
              }}
              onReturn={(cards) => {
                if (canReturn) stageHumanReturn(cards);
              }}
              onClear={() => setSelected(new Set())}
            />
          )}

          {phase === 'roundOver' && setup === null && resultReady && (
            <section className="table-controls">
              <button
                type="button"
                className="primary"
                onClick={() => dispatch({ type: 'START_ROUND' })}
              >
                下一局
              </button>
            </section>
          )}

          {phase === 'matchOver' && resultReady && (
            <section className="table-controls">
              <button type="button" className="primary" onClick={startMatch}>
                再来一场
              </button>
              <button type="button" className="secondary" onClick={backToLobby}>
                回到准备
              </button>
            </section>
          )}


        </>
      )}

            {announcement && (
        <div key={announcement.id} className="table-announcement">
          {announcement.text}
        </div>
      )}
<FlightLayer flights={flights} onDone={removeFlight} />
    </div>
  );
}









































