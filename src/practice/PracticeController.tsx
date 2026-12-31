import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { JSX, PointerEvent as ReactPointerEvent } from 'react';
import { AiPlayer } from '../ai/AiPlayer';
import {
  applyGameAction,
  canFollow,
  classify,
  createGame,
  hasLegalPlay,
  isReturnForbidden,
  planTribute,
  scoreRound,
  type Card as GameCard,
  type GameAction,
  type GameState,
  type Seat,
} from '../game';
import { ResultPanel } from '../table/ResultPanel';
import { Table } from '../table/Table';
import { TrackerPanel, type TrackerSection } from '../table/panels/TrackerPanel';
import { useHandInteraction } from '../table/useHandInteraction';
import {
  DEFAULT_NAMES,
  KIND_LABEL,
  PHASE_LABEL,
  seatPosition,
  type TableCard,
  type TablePhase,
  type TableSeat,
  type TableView,
} from '../table/view';
import {
  HUMAN_SEAT,
  PRACTICE_TARGETS,
  RESULT_DELAY_MS,
  currentActor,
  identityView,
  randomSeed,
  sortHand,
  type SortMode,
} from './shared';
import './practice.css';

type SetupPhase = 'deal' | 'confirm' | 'give' | 'distribute' | 'receive';

interface SetupState {
  active: boolean;
  phase: SetupPhase;
  visible: number[];
  confirmed: Seat[];
  giver: Seat | null;
  givenSeats: Seat[];
  pile: GameCard[];
  groups: Array<{ seat: Seat; cards: GameCard[] }>;
  distributeIndex: number;
  arrived: Seat[];
}

const ALL_SEATS: readonly Seat[] = [0, 1, 2, 3];
const DECK_CARD_ID = 'deck';
const DEAL_STEP_MS = 40;
const AI_THINK_MS = 1200;
const AI_SETUP_MS = 900;
const ACTION_TIMEOUT_MS = 20000;
const CONFIRM_TIMEOUT_MS = 10000;
const GIVE_TIMEOUT_MS = 5000;
const RECEIVE_TIMEOUT_MS = 5000;
const PASS_FLASH_MS = 900;
const BANNER_MS = 4200;

export function PracticeController({ onExit }: { onExit: () => void }): JSX.Element {
  const [target, setTarget] = useState<number>(5);
  const [game, setGame] = useState<GameState>(() => createGame({
    target: 5,
    seed: randomSeed(),
  }));
  const [selected, setSelected] = useState<ReadonlySet<string>>(new Set());
  const [sortMode, setSortMode] = useState<SortMode>('rank');
  const [manualOrder, setManualOrder] = useState<string[]>([]);
  const [manual, setManual] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [setup, setSetup] = useState<SetupState | null>(null);
  const [returnDrafts, setReturnDrafts] = useState<Partial<Record<Seat, string[]>>>({});
  const [returnReady, setReturnReady] = useState<Seat[]>([]);
  const [setupDeadline, setSetupDeadline] = useState<number | null>(null);
  const [actionDeadline, setActionDeadline] = useState<number | null>(null);
  const [clock, setClock] = useState<number>(() => Date.now());
  const [resultReady, setResultReady] = useState(false);
  const [banner, setBanner] = useState<string | null>(null);
  const [passSeat, setPassSeat] = useState<Seat | null>(null);
  const [reorderMode, setReorderMode] = useState(false);
  // 窄屏（≤900px）侧栏会变成覆盖在舞台上的抽屉，默认收起，避免永久遮挡出牌区与右侧座位。
  const [trackerOpen, setTrackerOpen] = useState<boolean>(() => (
    typeof window === 'undefined' || !window.matchMedia('(max-width: 900px)').matches
  ));

  const interaction = useHandInteraction();
  const gameRef = useRef<GameState>(game);
  const setupRef = useRef<SetupState | null>(setup);
  const dragRef = useRef<string | null>(null);
  const aiPlayers = useMemo(() => ([1, 2, 3] as const).map((seat) => new AiPlayer(seat)), []);
  const humanPolicy = useMemo(() => new AiPlayer(HUMAN_SEAT), []);

  const setGameState = useCallback((next: GameState): void => {
    gameRef.current = next;
    setGame(next);
  }, []);

  const dispatch = useCallback((action: GameAction): boolean => {
    const result = applyGameAction(gameRef.current, action);
    if (!result.ok) {
      setError(result.error);
      return false;
    }
    if (action.type === 'PASS') setPassSeat(action.player);
    setGameState(result.state);
    setError(null);
    return true;
  }, [setGameState]);

  useEffect(() => {
    setupRef.current = setup;
  }, [setup]);

  useEffect(() => {
    if (passSeat === null) return undefined;
    const timer = window.setTimeout(() => setPassSeat(null), PASS_FLASH_MS);
    return () => window.clearTimeout(timer);
  }, [passSeat]);

  useEffect(() => {
    if (banner === null) return undefined;
    const timer = window.setTimeout(() => setBanner(null), BANNER_MS);
    return () => window.clearTimeout(timer);
  }, [banner]);

  // 视口跨过 900px 断点时按默认开合，避免窄屏下抽屉一直盖住牌桌。
  useEffect(() => {
    const media = window.matchMedia('(max-width: 900px)');
    const sync = (): void => setTrackerOpen(!media.matches);
    media.addEventListener('change', sync);
    return () => media.removeEventListener('change', sync);
  }, []);

  const beginSetup = useCallback((state: GameState): void => {
    if (!state.round) {
      setSetup(null);
      return;
    }
    setSetup({
      active: true,
      phase: 'deal',
      visible: [0, 0, 0, 0],
      confirmed: [],
      giver: null,
      givenSeats: [],
      pile: [],
      groups: [],
      distributeIndex: 0,
      arrived: [],
    });
    setSelected(new Set());
    setReturnDrafts({});
    setReturnReady([]);
  }, []);

  useEffect(() => {
    if (!setup || setup.phase !== 'deal') return undefined;
    const counts: [number, number, number, number] = [0, 0, 0, 0];
    const timers: number[] = [];
    for (let index = 0; index < 52; index += 1) {
      const seat = (index % 4) as Seat;
      const timer = window.setTimeout(() => {
        counts[seat] += 1;
        setSetup((previous) => (previous && previous.phase === 'deal'
          ? {
            ...previous,
            visible: previous.visible.map(
              (value, current) => (current === seat ? counts[current] : value),
            ),
          }
          : previous));
      }, DEAL_STEP_MS + index * DEAL_STEP_MS);
      timers.push(timer);
    }
    const end = window.setTimeout(() => {
      setSetup((previous) => (previous && previous.phase === 'deal'
        ? { ...previous, phase: 'confirm', visible: [13, 13, 13, 13] }
        : previous));
    }, DEAL_STEP_MS + 52 * DEAL_STEP_MS + 280);
    timers.push(end);
    return () => {
      for (const timer of timers) window.clearTimeout(timer);
    };
  }, [setup?.phase]);

  const confirmGiver = useCallback((giver: Seat): void => {
    const tribute = gameRef.current.lastTribute;
    const current = setupRef.current;
    if (!tribute || !current || current.phase !== 'give' || current.giver !== giver) {
      return;
    }
    const given = tribute.given[giver] ?? [];
    if (giver === HUMAN_SEAT) setSelected(new Set());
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
        giver: givers[index + 1] ?? null,
      };
    });
  }, []);

  const startGiveOrFinish = useCallback((): void => {
    const current = setupRef.current;
    if (!current || current.phase !== 'confirm') return;
    const tribute = gameRef.current.lastTribute;
    const givers = tribute ? tribute.plan.givers : [];
    if (givers.length === 0) {
      setSetup(null);
      setSelected(new Set());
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
        ? {
          ...previous,
          confirmed: [...new Set<Seat>([...previous.confirmed, 1, 2, 3])],
        }
        : previous));
    }, 800);
    return () => window.clearTimeout(timer);
  }, [setup?.phase]);

  useEffect(() => {
    if (!setup || setup.phase !== 'confirm' || setup.confirmed.length < 4) return;
    startGiveOrFinish();
  }, [setup?.phase, setup?.confirmed.length, startGiveOrFinish]);

  useEffect(() => {
    if (!setup || setup.phase !== 'give' || setup.giver === null || setup.giver === HUMAN_SEAT) {
      return undefined;
    }
    const giver = setup.giver;
    const timer = window.setTimeout(() => confirmGiver(giver), AI_SETUP_MS);
    return () => window.clearTimeout(timer);
  }, [setup?.phase, setup?.giver, confirmGiver]);

  useEffect(() => {
    if (!setup || setup.phase !== 'give' || setup.giver !== null) return;
    const tribute = gameRef.current.lastTribute;
    if (!tribute) {
      setSetup(null);
      return;
    }
    const groups = (Object.entries(tribute.received) as Array<[string, GameCard[]]>)
      .map(([seat, cards]) => ({ seat: Number(seat) as Seat, cards }))
      .filter((group) => group.cards.length > 0);
    setSetup((previous) => (previous && previous.phase === 'give'
      ? { ...previous, phase: 'distribute', groups, distributeIndex: 0, arrived: [] }
      : previous));
  }, [setup?.phase, setup?.giver]);

  useEffect(() => {
    if (!setup || setup.phase !== 'distribute') return undefined;
    if (setup.distributeIndex >= setup.groups.length) {
      const timer = window.setTimeout(() => {
        setSetup((previous) => (previous && previous.phase === 'distribute'
          ? { ...previous, phase: 'receive', confirmed: [] }
          : previous));
      }, 450);
      return () => window.clearTimeout(timer);
    }

    const group = setup.groups[setup.distributeIndex];
    const moveTimer = window.setTimeout(() => {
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
    }, 360);

    const arriveTimer = window.setTimeout(() => {
      setSetup((previous) => (previous && previous.phase === 'distribute'
        ? {
          ...previous,
          arrived: [...new Set<Seat>([...previous.arrived, group.seat])],
        }
        : previous));
    }, 660);

    return () => {
      window.clearTimeout(moveTimer);
      window.clearTimeout(arriveTimer);
    };
  }, [setup?.phase, setup?.distributeIndex, setup?.groups.length]);

  useEffect(() => {
    if (!setup || setup.phase !== 'receive') return undefined;
    const timer = window.setTimeout(() => {
      setSetup((previous) => (previous && previous.phase === 'receive'
        ? {
          ...previous,
          confirmed: [...new Set<Seat>([...previous.confirmed, 1, 2, 3])],
        }
        : previous));
    }, 700);
    return () => window.clearTimeout(timer);
  }, [setup?.phase]);

  useEffect(() => {
    if (!setup || setup.phase !== 'receive' || setup.confirmed.length < 4) return;
    setSetup(null);
    setSelected(new Set());
  }, [setup?.phase, setup?.confirmed.length]);

  const revealedSolo = game.round?.revealedSolo ?? false;
  const revealedSoloSeat = game.round?.teams.soloSeat;
  const hadRevealed = useRef(false);

  useEffect(() => {
    if (revealedSolo && !hadRevealed.current && revealedSoloSeat !== undefined) {
      setBanner(`${DEFAULT_NAMES[revealedSoloSeat]} 公布独食：本局取消贡牌`);
      hadRevealed.current = true;
    }
    if (!revealedSolo) hadRevealed.current = false;
  }, [revealedSolo, revealedSoloSeat]);

  useEffect(() => {
    if (!setup || setup.phase !== 'confirm') return undefined;
    const soloSeat = game.round?.teams.soloSeat;
    if (soloSeat === undefined || soloSeat === HUMAN_SEAT || game.round?.revealedSolo) {
      return undefined;
    }
    const ai = aiPlayers.find((player) => player.seat === soloSeat);
    const timer = window.setTimeout(() => {
      if (ai?.shouldRevealSolo(gameRef.current)) {
        dispatch({ type: 'REVEAL', player: soloSeat });
      }
    }, 300);
    return () => window.clearTimeout(timer);
  }, [setup?.phase, game, aiPlayers, dispatch]);

  const stageHumanReturn = useCallback((cards: readonly string[]): void => {
    const state = gameRef.current;
    if (setupRef.current !== null || state.phase !== 'returning') return;
    const need = state.inter?.pendingReturn[HUMAN_SEAT] ?? 0;
    if (need === 0 || cards.length !== need) return;
    setReturnDrafts((previous) => ({ ...previous, [HUMAN_SEAT]: [...cards] }));
    setReturnReady((previous) => (
      previous.includes(HUMAN_SEAT) ? previous : [...previous, HUMAN_SEAT]
    ));
    setSelected(new Set());
  }, []);

  useEffect(() => {
    if (setup !== null) return undefined;
    const state = gameRef.current;
    if (state.phase !== 'returning' || !state.inter || !state.round) return undefined;
    const pending = state.inter.pendingReturn;
    const receivers = Object.keys(pending)
      .map((value) => Number(value) as Seat)
      .filter((seat) => (pending[seat] ?? 0) > 0)
      .filter((seat) => seat !== HUMAN_SEAT && !returnReady.includes(seat));
    if (receivers.length === 0) return undefined;
    const timers = receivers.map((seat) => window.setTimeout(() => {
      const player = aiPlayers.find((current) => current.seat === seat);
      const cards = player?.chooseReturn(gameRef.current) ?? null;
      if (!cards) return;
      setReturnDrafts((previous) => ({ ...previous, [seat]: cards }));
      setReturnReady((previous) => (
        previous.includes(seat) ? previous : [...previous, seat]
      ));
    }, AI_SETUP_MS));
    return () => {
      for (const timer of timers) window.clearTimeout(timer);
    };
  }, [game, setup, returnReady, aiPlayers]);

  useEffect(() => {
    if (setup !== null) return undefined;
    const state = gameRef.current;
    if (state.phase !== 'returning' || !state.inter || !state.round) return;
    const pending = state.inter.pendingReturn;
    const receivers = Object.keys(pending)
      .map((value) => Number(value) as Seat)
      .filter((seat) => (pending[seat] ?? 0) > 0);
    if (receivers.length === 0) return;
    const allReady = receivers.every((seat) => (
      returnReady.includes(seat) && (returnDrafts[seat]?.length ?? 0) > 0
    ));
    if (!allReady) return;

    let next = state;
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
    setGameState(next);
    setSelected(new Set());
    setError(null);
  }, [game, setup, returnReady, returnDrafts, setGameState]);

  useEffect(() => {
    if (setup !== null) return undefined;
    const state = gameRef.current;
    if (
      state.phase === 'lobby'
      || state.phase === 'roundOver'
      || state.phase === 'matchOver'
      || state.phase === 'returning'
    ) {
      return undefined;
    }
    const actor = currentActor(state);
    if (actor === null || actor === HUMAN_SEAT) return undefined;
    const ai = aiPlayers.find((player) => player.seat === actor);
    const timer = window.setTimeout(() => {
      const action = ai?.chooseAction(gameRef.current) ?? null;
      if (!action) {
        setError(`电脑 ${DEFAULT_NAMES[actor]} 无法行动`);
        return;
      }
      dispatch(action);
    }, AI_THINK_MS);
    return () => window.clearTimeout(timer);
  }, [game, setup, aiPlayers, dispatch]);

  const actor = setup ? null : currentActor(game);
  const phase = game.phase;
  const round = game.round;
  const humanReturnNeed = game.inter?.pendingReturn[HUMAN_SEAT] ?? 0;
  const canReturn = setup === null
    && phase === 'returning'
    && humanReturnNeed > 0
    && !returnReady.includes(HUMAN_SEAT);
  const canAct = setup === null && (
    (phase === 'playing' && actor === HUMAN_SEAT) || canReturn
  );
  const canPick = setup === null && phase === 'picking' && actor === HUMAN_SEAT;
  const pickHold = setup === null
    && phase === 'picking'
    && Object.values(game.inter?.pendingReturn ?? {}).some((count) => count > 0);

  useEffect(() => {
    if (setup !== null) {
      setActionDeadline(null);
      return undefined;
    }
    const playTurn = phase === 'playing' && actor === HUMAN_SEAT;
    const pickTurn = canPick;
    const returnTurn = canReturn;
    if (!playTurn && !pickTurn && !returnTurn) {
      setActionDeadline(null);
      return undefined;
    }
    setActionDeadline(Date.now() + ACTION_TIMEOUT_MS);
    const timer = window.setTimeout(() => {
      if (playTurn) {
        const action = humanPolicy.chooseAction(gameRef.current);
        if (action) dispatch(action);
      } else if (pickTurn) {
        const card = humanPolicy.choosePick(gameRef.current);
        if (card) dispatch({ type: 'PICK', player: HUMAN_SEAT, card });
      } else if (returnTurn) {
        const cards = humanPolicy.chooseReturn(gameRef.current);
        if (cards) stageHumanReturn(cards);
      }
    }, ACTION_TIMEOUT_MS);
    return () => {
      window.clearTimeout(timer);
      setActionDeadline(null);
    };
  }, [setup, phase, actor, canPick, canReturn, dispatch, humanPolicy, stageHumanReturn]);

  const humanSetupConfirmed = setup?.confirmed.includes(HUMAN_SEAT) ?? false;

  useEffect(() => {
    if (!setup) return undefined;
    let timer: number | null = null;
    if (setup.phase === 'confirm' && !humanSetupConfirmed) {
      setSetupDeadline(Date.now() + CONFIRM_TIMEOUT_MS);
      timer = window.setTimeout(() => {
        setSetup((previous) => (previous && previous.phase === 'confirm'
          ? {
            ...previous,
            confirmed: [...new Set<Seat>([...previous.confirmed, HUMAN_SEAT])],
          }
          : previous));
      }, CONFIRM_TIMEOUT_MS);
    } else if (setup.phase === 'give' && setup.giver === HUMAN_SEAT) {
      setSetupDeadline(Date.now() + GIVE_TIMEOUT_MS);
      timer = window.setTimeout(() => confirmGiver(HUMAN_SEAT), GIVE_TIMEOUT_MS);
    } else if (setup.phase === 'receive' && !humanSetupConfirmed) {
      setSetupDeadline(Date.now() + RECEIVE_TIMEOUT_MS);
      timer = window.setTimeout(() => {
        setSetup((previous) => (previous && previous.phase === 'receive'
          ? {
            ...previous,
            confirmed: [...new Set<Seat>([...previous.confirmed, HUMAN_SEAT])],
          }
          : previous));
      }, RECEIVE_TIMEOUT_MS);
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

  const seatHands = useMemo((): GameCard[][] => {
    const result: GameCard[][] = [[], [], [], []];
    const tribute = game.lastTribute;
    for (const seat of ALL_SEATS) {
      const engineHand = game.round?.players[seat].hand ?? [];
      const received = tribute?.received[seat] ?? [];
      const given = tribute?.given[seat] ?? [];
      const receivedIds = new Set(received.map((card) => card.id));
      const base = engineHand.filter((card) => !receivedIds.has(card.id));
      const original = [...base, ...given];
      if (!setup) {
        result[seat] = engineHand;
        continue;
      }
      if (setup.phase === 'deal') {
        result[seat] = original.slice(0, setup.visible[seat]);
        continue;
      }
      const givenLeft = setup.givenSeats.includes(seat) ? [] : given;
      const arrived = setup.arrived.includes(seat) ? received : [];
      result[seat] = [...base, ...givenLeft, ...arrived];
    }
    return result;
  }, [game, setup]);

  const orderedHand = useMemo((): GameCard[] => {
    const source = seatHands[HUMAN_SEAT];
    if (!manual) return sortHand(source, sortMode);
    const byId = new Map(source.map((card) => [card.id, card]));
    const ids = manualOrder.filter((id) => byId.has(id));
    const seen = new Set(ids);
    for (const card of source) {
      if (seen.has(card.id)) continue;
      ids.push(card.id);
      seen.add(card.id);
    }
    return ids
      .map((id) => byId.get(id))
      .filter((card): card is GameCard => card !== undefined);
  }, [seatHands, manual, manualOrder, sortMode]);

  useEffect(() => {
    const range = interaction.range;
    if (!range) return;
    const start = orderedHand.findIndex((card) => card.id === range.startId);
    const end = orderedHand.findIndex((card) => card.id === range.endId);
    if (start < 0 || end < 0) return;
    const low = Math.min(start, end);
    const high = Math.max(start, end);
    const slice = orderedHand.slice(low, high + 1);
    setSelected((previous) => {
      const next = new Set(previous);
      const allSelected = slice.every((card) => previous.has(card.id));
      for (const card of slice) {
        if (allSelected) {
          next.delete(card.id);
          continue;
        }
        if (phase === 'returning' && isReturnForbidden(card)) continue;
        next.add(card.id);
      }
      return next;
    });
  }, [interaction.range, orderedHand, phase]);

  const toggleCard = useCallback((id: string): void => {
    const max = phase === 'returning' ? humanReturnNeed : undefined;
    const card = orderedHand.find((current) => current.id === id);
    if (!card) return;
    if (phase === 'returning' && isReturnForbidden(card)) return;
    setSelected((previous) => {
      const next = new Set(previous);
      if (next.has(id)) {
        next.delete(id);
        return next;
      }
      if (max !== undefined && max > 0 && next.size >= max) return next;
      next.add(id);
      return next;
    });
  }, [orderedHand, phase, humanReturnNeed]);

  const handleCardClick = useCallback((cardId: string): void => {
    if (canPick) {
      const inPool = (game.inter?.returnPool ?? []).some((card) => card.id === cardId);
      if (inPool) {
        dispatch({ type: 'PICK', player: HUMAN_SEAT, card: cardId });
        return;
      }
    }
    if (reorderMode) return;
    toggleCard(cardId);
  }, [canPick, game.inter, dispatch, reorderMode, toggleCard]);

  const handlePointerDown = useCallback((
    cardId: string,
    event: ReactPointerEvent,
  ): void => {
    if (event.pointerType === 'mouse' && event.button !== 0) return;
    if (reorderMode) {
      dragRef.current = cardId;
      return;
    }
    interaction.startPointerDown(cardId, event);
    const target = event.currentTarget;
    if (target.hasPointerCapture?.(event.pointerId)) {
      target.releasePointerCapture(event.pointerId);
    }
  }, [interaction, reorderMode]);

  const handlePointerEnter = useCallback((cardId: string): void => {
    if (reorderMode) {
      const dragging = dragRef.current;
      if (!dragging || dragging === cardId) return;
      setManualOrder((previous) => {
        const ids = previous.filter((id) => id !== dragging);
        const index = ids.indexOf(cardId);
        if (index < 0) return previous;
        ids.splice(index, 0, dragging);
        return ids;
      });
      return;
    }
    interaction.pointerEnter(cardId);
  }, [interaction, reorderMode]);

  const handlePointerUp = useCallback((): void => {
    interaction.pointerUp();
    dragRef.current = null;
  }, [interaction]);

  // 触屏/笔没有 pointerenter，改由 CardLayer 按坐标命中后回调。
  const handlePointerMove = useCallback((cardId: string | null): void => {
    if (cardId === null) return;
    handlePointerEnter(cardId);
  }, [handlePointerEnter]);

  useEffect(() => {
    const onPointerUp = (): void => {
      interaction.pointerUp();
      dragRef.current = null;
    };
    window.addEventListener('pointerup', onPointerUp);
    window.addEventListener('pointercancel', onPointerUp);
    window.addEventListener('blur', onPointerUp);
    return () => {
      window.removeEventListener('pointerup', onPointerUp);
      window.removeEventListener('pointercancel', onPointerUp);
      window.removeEventListener('blur', onPointerUp);
    };
  }, [interaction]);

  const chooseSort = (mode: SortMode): void => {
    setManual(false);
    setSortMode(mode);
  };

  const toggleReorder = (): void => {
    if (reorderMode) {
      setReorderMode(false);
      setManual(false);
      setSelected(new Set());
      return;
    }
    setReorderMode(true);
    setManual(true);
    setSelected(new Set());
    setManualOrder(orderedHand.map((card) => card.id));
  };

  const startMatch = (): void => {
    const fresh = createGame({ target, seed: randomSeed() });
    const started = applyGameAction(fresh, { type: 'START_ROUND' });
    if (!started.ok) {
      setError(started.error);
      return;
    }
    setGameState(started.state);
    setSelected(new Set());
    setError(null);
    beginSetup(started.state);
  };

  const startNextRound = (): void => {
    const started = applyGameAction(gameRef.current, { type: 'START_ROUND' });
    if (!started.ok) {
      setError(started.error);
      return;
    }
    setGameState(started.state);
    setSelected(new Set());
    setError(null);
    beginSetup(started.state);
  };

  const backToLobby = (): void => {
    setGameState(createGame({ target, seed: randomSeed() }));
    setSetup(null);
    setSelected(new Set());
    setError(null);
  };

  const selectedCards = orderedHand.filter((card) => selected.has(card.id));
  const selectedCombo = selectedCards.length > 0 ? classify(selectedCards) : null;
  const includesDiamondFour = selectedCards.some(
    (card) => card.rank === '4' && card.suit === 'D',
  );
  const firstPlayOk = round?.firstPlayMade !== false || includesDiamondFour;
  const lastPlayRecord = round?.trick.lastPlay ?? null;
  const canSubmit = selectedCombo !== null
    && firstPlayOk
    && (!lastPlayRecord || canFollow(lastPlayRecord.combo, selectedCombo));
  const noPlay = phase === 'playing'
    && lastPlayRecord !== null
    && canAct
    && round !== null
    && !hasLegalPlay(round, HUMAN_SEAT);
  const hintCards = canAct && phase === 'playing' && round
    ? (() => {
      const decision = humanPolicy.choosePlay(round);
      return decision && 'play' in decision ? decision.play.cards : null;
    })()
    : null;
  const canReveal = setup?.phase === 'confirm'
    && round?.teams.solo === true
    && round.teams.soloSeat === HUMAN_SEAT
    && !round.revealedSolo
    && !round.firstPlayMade;

  const setupAction = ((): { label: string; onClick: () => void } | null => {
    if (!setup?.active) return null;
    if (setup.phase === 'confirm' && !setup.confirmed.includes(HUMAN_SEAT)) {
      return {
        label: '确认手牌',
        onClick: () => setSetup((previous) => (previous && previous.phase === 'confirm'
          ? {
            ...previous,
            confirmed: [...new Set<Seat>([...previous.confirmed, HUMAN_SEAT])],
          }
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
          ? {
            ...previous,
            confirmed: [...new Set<Seat>([...previous.confirmed, HUMAN_SEAT])],
          }
          : previous)),
      };
    }
    return null;
  })();

  const tablePhase: TablePhase = ((): TablePhase => {
    if (setup) {
      if (setup.phase === 'deal') return 'deal';
      if (setup.phase === 'confirm') return 'confirm';
      if (setup.phase === 'give') return 'give';
      if (setup.phase === 'distribute') return 'distribute';
      if (setup.phase === 'receive') return 'receive';
    }
    return phase;
  })();

  const roundEnd = phase === 'roundOver' || phase === 'matchOver';
  const tribute = game.lastTribute;
  const poolCards = game.inter?.returnPool ?? [];
  const deckRemaining = setup?.phase === 'deal'
    ? Math.max(0, 52 - setup.visible.reduce((total, value) => total + value, 0))
    : 0;

  const cards: TableCard[] = [];
  const used = new Set<string>();
  const push = (card: TableCard): void => {
    if (used.has(card.id)) return;
    used.add(card.id);
    cards.push(card);
  };

  orderedHand.forEach((card, index) => {
    push({
      id: card.id,
      rank: card.rank,
      suit: card.suit,
      zone: 'hand',
      seat: HUMAN_SEAT,
      index,
      faceUp: true,
      selected: selected.has(card.id),
      forbidden: phase === 'returning' && isReturnForbidden(card),
      hidden: false,
      enterFrom: setup?.phase === 'deal' ? 'deck' : null,
    });
  });

  for (const seat of ALL_SEATS) {
    if (seat === HUMAN_SEAT) continue;
    const player = round?.players[seat];
    const finished = player?.finished ?? false;
    const open = roundEnd && !finished ? seatHands[seat] : null;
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
    const count = seatHands[seat].length;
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

  if (lastPlayRecord) {
    lastPlayRecord.cards.forEach((card, index) => {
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

  poolCards.forEach((card, index) => {
    push({
      id: card.id,
      rank: card.rank,
      suit: card.suit,
      zone: 'pool',
      seat: null,
      index,
      faceUp: true,
      selected: false,
      forbidden: false,
      hidden: false,
      enterFrom: 'center',
    });
  });

  (setup?.pile ?? []).forEach((card, index) => {
    push({
      id: card.id,
      rank: card.rank,
      suit: card.suit,
      zone: 'tribute',
      seat: null,
      index,
      faceUp: true,
      selected: false,
      forbidden: false,
      hidden: false,
      enterFrom: 'hand',
    });
  });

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
    const identity = identityView(game, seat);
    const received = (tribute?.received[seat] ?? []).map(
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
    const openHand = (roundEnd && !(round?.players[seat].finished ?? false)
      ? seatHands[seat]
      : []
    ).map(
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
      position: seatPosition(HUMAN_SEAT, seat),
      name: DEFAULT_NAMES[seat],
      score: game.scores[seat] ?? 0,
      remaining: seatHands[seat].length,
      identity: identity.label,
      identityTone: identity.tone,
      isYou: seat === HUMAN_SEAT,
      isAI: seat !== HUMAN_SEAT,
      active: actor === seat,
      confirmed: setup?.confirmed.includes(seat) ?? false,
      revealed: identity.revealed,
      finished: round?.players[seat].finished ?? false,
      received,
      openHand,
    };
  });

  const caption = ((): string | null => {
    if (setup) {
      if (setup.phase === 'deal') return '正在发牌';
      if (setup.phase === 'confirm') return '请确认手牌；独食可在此阶段公布';
      if (setup.phase === 'give') return '按顺序确认贡牌';
      if (setup.phase === 'distribute') return '贡牌正在分配';
      if (setup.phase === 'receive') return '确认后收入手牌';
    }
    if (phase === 'playing') return lastPlayRecord ? null : '自由领牌';
    if (phase === 'returning') {
      return actor === null ? '等待回牌' : `${DEFAULT_NAMES[actor]} 正在回牌`;
    }
    if (phase === 'picking') {
      if (pickHold) return '回牌收齐，稍后开始选牌';
      if (canPick) return '轮到你选牌';
      return actor === null ? '等待选牌' : `${DEFAULT_NAMES[actor]} 正在选牌`;
    }
    return null;
  })();

  const view: TableView = {
    phase: tablePhase,
    phaseLabel: PHASE_LABEL[tablePhase],
    seats,
    cards,
    deckRemaining,
    lastPlay: lastPlayRecord
      ? {
        seat: lastPlayRecord.player,
        label: `${DEFAULT_NAMES[lastPlayRecord.player]} 出了 ${KIND_LABEL[lastPlayRecord.combo.kind]}`,
        cardIds: lastPlayRecord.cards.map((card) => card.id),
      }
      : null,
    caption,
    poolTitle: phase === 'returning'
      ? '回牌'
      : phase === 'picking'
        ? '选回牌'
        : null,
    canPick,
    pickHold,
    deadline: activeDeadline,
    banner,
    passSeat,
    result: game.previousResult,
    standings: game.standings,
    scores: [...game.scores],
    target: game.target,
    roundNumber: game.roundNumber,
  };

  const result = game.previousResult;
  const summary = ((): {
    places: Array<{ label: string; name: string; detail: string }>;
    note: string;
  } | null => {
    if (!result) return null;
    const delta = scoreRound(result);
    const nextPlan = planTribute(result);
    const places = result.places.map((seat, index) => ({
      label: `第 ${index + 1} 名`,
      name: DEFAULT_NAMES[seat],
      detail: `本局 +${delta[seat] ?? 0} · 累计 ${game.scores[seat]} 分`,
    }));
    const noteParts: string[] = [];
    if (result.solo && result.soloSeat !== undefined) {
      noteParts.push(
        `独食：${DEFAULT_NAMES[result.soloSeat]}，第 ${result.soloPlace} 名${result.revealed ? '（已主动公布）' : '（未主动公布）'}`,
      );
    }
    if (phase !== 'matchOver') {
      noteParts.push(nextPlan
        ? `下一局贡牌：每名输家 ${nextPlan.x} 张（${nextPlan.givers.map((seat) => DEFAULT_NAMES[seat]).join('、')} → ${nextPlan.receivers.map((seat) => DEFAULT_NAMES[seat]).join('、')}）${nextPlan.revealed ? '，按公布值' : ''}`
        : '下一局无贡牌');
    }
    return { places, note: noteParts.join(' ') };
  })();
  const standingsEntries = game.standings
    ? game.standings.map((entry) => ({
      rank: `第 ${entry.rank} 名`,
      name: DEFAULT_NAMES[entry.seat],
      score: `${entry.score} 分`,
    }))
    : null;

  const trackerSections: TrackerSection[] = [
    {
      title: '本局',
      lines: [
        { label: '阶段', text: PHASE_LABEL[tablePhase] },
        { label: '目标分', text: `${game.target} 分` },
        {
          label: '独食',
          text: round?.teams.solo && round.teams.soloSeat !== undefined
            ? `${DEFAULT_NAMES[round.teams.soloSeat]}${round.revealedSolo ? '（已公布）' : ''}`
            : '无',
        },
        { label: '你的余牌', text: `${orderedHand.length} 张` },
      ],
    },
    {
      title: '贡牌',
      lines: [
        {
          label: '计划',
          text: tribute
            ? `${tribute.plan.givers.map((seat) => DEFAULT_NAMES[seat]).join('、')} → ${tribute.plan.receivers.map((seat) => DEFAULT_NAMES[seat]).join('、')}，每人 ${tribute.plan.x} 张`
            : '无',
        },
        { label: '牌堆', text: `${setup?.pile.length ?? 0} 张` },
      ],
    },
    {
      title: '回牌池',
      lines: [
        { label: '待领', text: `${poolCards.length} 张` },
        { label: '待回', text: `${humanReturnNeed} 张` },
      ],
    },
    {
      title: '最近出牌',
      lines: [
        {
          label: '牌型',
          text: lastPlayRecord
            ? `${DEFAULT_NAMES[lastPlayRecord.player]} 出了 ${KIND_LABEL[lastPlayRecord.combo.kind]}`
            : '自由领牌',
        },
      ],
    },
  ];

  if (phase === 'lobby') {
    return (
      <div className="practice">
        <div className="practice-lobby">
          <h2>开始一场长局</h2>
          <p>
            4 人、52 张牌；♠A 与 ♠3 同队，同手为“独食”。
            先出完的队伍结束本局，随后计分、贡牌，直到有人达到目标分。
          </p>
          <p className="hint">
            你固定在下方；其余三家电脑自动出牌，策略是“出最小的能出的牌组，要不起就过”。
            每局第一手必须包含 ♦4。
          </p>
          <div className="practice-lobby-actions">
            <label>
              目标分
              <select
                value={target}
                onChange={(event) => setTarget(Number(event.target.value))}
              >
                {PRACTICE_TARGETS.map((value) => (
                  <option key={value} value={value}>{value}</option>
                ))}
              </select>
            </label>
            <button type="button" className="btn btn-primary" onClick={startMatch}>
              开始长局
            </button>
            <button type="button" className="btn btn-ghost" onClick={onExit}>
              返回大厅
            </button>
          </div>
          {error && (
            <p className="practice-error">
              <span>{error}</span>
              <button type="button" className="btn btn-sm" onClick={() => setError(null)}>
                关闭
              </button>
            </p>
          )}
        </div>
      </div>
    );
  }

  const top = (
    <div className="practice-top">
      <div className="practice-top-main">
        <strong>第 {game.roundNumber} 局 · {PHASE_LABEL[tablePhase]}</strong>
        <span className="hint">
          目标 {game.target} 分 · 种子 {game.seed} · 你的身份 {identityView(game, HUMAN_SEAT).label}
        </span>
      </div>
      <div className="practice-top-scores">
        {game.scores.map((score, seat) => (
          <span key={seat} className={`chip ${seat === HUMAN_SEAT ? 'chip-accent' : ''}`}>
            {DEFAULT_NAMES[seat]} {score}
          </span>
        ))}
        <button type="button" className="btn btn-ghost btn-sm" onClick={onExit}>
          返回大厅
        </button>
      </div>
    </div>
  );

  const actions = (
    <div className="practice-actions">
      {secondsLeft !== null && (
        <span className={`countdown ${secondsLeft <= 3 ? 'is-urgent' : ''}`}>
          {secondsLeft}s
        </span>
      )}

      {setupAction && (
        <button type="button" className="btn btn-primary" onClick={setupAction.onClick}>
          {setupAction.label}
        </button>
      )}

      {canReveal && (
        <button
          type="button"
          className="btn"
          onClick={() => dispatch({ type: 'REVEAL', player: HUMAN_SEAT })}
        >
          公布独食
        </button>
      )}

      {canAct && phase === 'playing' && (
        <>
          {hintCards && (
            <button
              type="button"
              className="btn"
              onClick={() => setSelected(new Set(hintCards))}
            >
              提示
            </button>
          )}
          {noPlay ? (
            <button type="button" className="btn" disabled>要不起</button>
          ) : (
            <button
              type="button"
              className="btn btn-primary"
              disabled={!canSubmit}
              onClick={() => dispatch({
                type: 'PLAY',
                player: HUMAN_SEAT,
                cards: selectedCards.map((card) => card.id),
              })}
            >
              出牌
            </button>
          )}
          {lastPlayRecord && (
            <button
              type="button"
              className="btn"
              onClick={() => dispatch({ type: 'PASS', player: HUMAN_SEAT })}
            >
              过
            </button>
          )}
          <button
            type="button"
            className="btn btn-ghost"
            disabled={selected.size === 0}
            onClick={() => setSelected(new Set())}
          >
            清空
          </button>
        </>
      )}

      {canReturn && (
        <>
          <button
            type="button"
            className="btn btn-primary"
            disabled={selected.size !== humanReturnNeed}
            onClick={() => stageHumanReturn(selectedCards.map((card) => card.id))}
          >
            确认回牌 {humanReturnNeed}
          </button>
          <button
            type="button"
            className="btn btn-ghost"
            disabled={selected.size === 0}
            onClick={() => setSelected(new Set())}
          >
            清空
          </button>
        </>
      )}

      <span className="spacer" />

      <button
        type="button"
        className={`btn btn-sm ${!manual && sortMode === 'rank' ? 'btn-on' : ''}`}
        onClick={() => chooseSort('rank')}
      >
        数字
      </button>
      <button
        type="button"
        className={`btn btn-sm ${!manual && sortMode === 'suit' ? 'btn-on' : ''}`}
        onClick={() => chooseSort('suit')}
      >
        花色
      </button>
      <button
        type="button"
        className={`btn btn-sm ${reorderMode ? 'btn-on' : ''}`}
        onClick={toggleReorder}
      >
        {reorderMode ? '拖动排序中' : '拖动排序'}
      </button>
      <button
        type="button"
        className={`btn btn-sm ${trackerOpen ? 'btn-on' : ''}`}
        onClick={() => setTrackerOpen((open) => !open)}
      >
        {trackerOpen ? '收起记牌器' : '记牌器'}
      </button>
      {manual && (
        <span className="hint">手动顺序已生效</span>
      )}
      {error && (
        <span className="practice-error-inline">
          {error}
          <button type="button" className="btn btn-sm" onClick={() => setError(null)}>
            关闭
          </button>
        </span>
      )}
    </div>
  );

  const overlays = resultReady && summary && (phase === 'roundOver' || phase === 'matchOver')
    ? (
      <div className="result-overlay">
        <ResultPanel
          title={phase === 'matchOver' ? '长局结束' : '本局结束'}
          places={summary.places}
          note={summary.note}
          standings={standingsEntries}
        >
          <div className="practice-result-actions">
            {phase === 'roundOver' && (
              <button type="button" className="btn btn-primary" onClick={startNextRound}>
                下一局
              </button>
            )}
            {phase === 'matchOver' && (
              <>
                <button type="button" className="btn btn-primary" onClick={startMatch}>
                  再来一场
                </button>
                <button type="button" className="btn" onClick={backToLobby}>
                  回到准备
                </button>
              </>
            )}
          </div>
        </ResultPanel>
      </div>
    )
    : null;

  return (
    <div className="practice">
      <Table
        view={view}
        top={top}
        actions={actions}
        side={trackerOpen ? (
          <TrackerPanel sections={trackerSections} onClose={() => setTrackerOpen(false)} />
        ) : null}
        overlays={overlays}
        onCardClick={handleCardClick}
        onHandPointerDown={handlePointerDown}
        onHandPointerEnter={handlePointerEnter}
        onHandPointerMove={handlePointerMove}
        onHandPointerUp={handlePointerUp}
      />
    </div>
  );
}
