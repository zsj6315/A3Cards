import { createDeck, DECK, findCard, type Card } from './cards';
import {
  createRound,
  pass as passRound,
  play as playRound,
  revealSolo,
  withHands,
  type RoundResult,
  type RoundState,
  type Seat,
} from './round';
import { rankByScore, scoreRound, type Standing } from './scoring';
import {
  applyTribute,
  isReturnForbidden,
  makePickOrder,
  makePickSequence,
  type TributePlan,
} from './tribute';
import { hashSeed, mulberry32, shuffle } from './rng';

export type GamePhase =
  | 'lobby'
  | 'returning'
  | 'picking'
  | 'playing'
  | 'roundOver'
  | 'matchOver';

export interface InterRoundState {
  readonly plan: TributePlan;
  readonly pendingReturn: Record<number, number>;
  readonly returnPool: Card[];
  readonly pickSequence: Seat[];
  readonly pickIndex: number;
}

export interface GameState {
  readonly phase: GamePhase;
  readonly target: number;
  readonly scores: number[];
  readonly roundNumber: number;
  readonly seed: number;
  readonly round: RoundState | null;
  readonly previousResult: RoundResult | null;
  readonly inter: InterRoundState | null;
  readonly history: RoundResult[];
  readonly standings: Standing[] | null;
  readonly lastTribute: {
    readonly plan: TributePlan;
    readonly given: Record<number, Card[]>;
    readonly received: Record<number, Card[]>;
  } | null;
}

export type GameResult<T> =
  | { readonly ok: true; readonly state: T }
  | { readonly ok: false; readonly error: string };

function fail<T>(error: string): GameResult<T> {
  return { ok: false, error };
}

export interface GameOptions {
  readonly target?: number;
  readonly seed?: number | string;
}

export function createGame(options: GameOptions = {}): GameState {
  const seed = typeof options.seed === 'number'
    ? options.seed
    : hashSeed(options.seed ?? 'a3');

  return {
    phase: 'lobby',
    target: options.target ?? 5,
    scores: [0, 0, 0, 0],
    roundNumber: 0,
    seed,
    round: null,
    previousResult: null,
    inter: null,
    history: [],
    standings: null,
    lastTribute: null,
  };
}

function toRecord(map: ReadonlyMap<Seat, Card[]>): Record<number, Card[]> {
  const result: Record<number, Card[]> = {};
  for (const [seat, cards] of map) result[seat] = cards;
  return result;
}

function validateDeck(deck: readonly Card[]): string | null {
  if (deck.length !== 52) return 'Deck must contain exactly 52 cards';
  const ids = new Set(deck.map((card) => card.id));
  if (ids.size !== 52) return 'Deck contains duplicate cards';
  if (DECK.some((card) => !ids.has(card.id))) {
    return 'Deck must be the standard 52-card deck';
  }
  return null;
}

export function startRound(
  state: GameState,
  deck?: readonly Card[],
): GameResult<GameState> {
  if (state.phase !== 'lobby' && state.phase !== 'roundOver') {
    return fail('Cannot start a round in the current phase');
  }

  const roundNumber = state.roundNumber + 1;
  const cards = deck
    ? [...deck]
    : shuffle(createDeck(), mulberry32(state.seed + roundNumber * 7919));

  const deckError = validateDeck(cards);
  if (deckError) return fail(deckError);

  const hands = [0, 1, 2, 3].map((seat) => (
    cards.slice(seat * 13, seat * 13 + 13)
  ));

  let round = createRound(hands, roundNumber);
  let inter: InterRoundState | null = null;
  let lastTribute: GameState['lastTribute'] = null;
  let phase: GamePhase = 'playing';

  if (state.previousResult) {
    const applied = applyTribute(hands, state.previousResult);
    if (applied) {
      round = withHands(round, applied.hands);

      const holder = findCard(applied.hands, '4', 'D');
      if (holder && holder.seat !== round.turn) {
        round = {
          ...round,
          turn: holder.seat as Seat,
          trick: { ...round.trick, leader: holder.seat as Seat },
        };
      }


      const pendingReturn: Record<number, number> = {};
      for (const [seat, cardsReceived] of applied.received) {
        if (cardsReceived.length > 0) pendingReturn[seat] = cardsReceived.length;
      }

      const { order, counts } = makePickOrder(applied.given);
      const pickSequence = makePickSequence(order, counts);
      const hasReturns = Object.values(pendingReturn).some((count) => count > 0);

      if (hasReturns) phase = 'returning';
      else if (pickSequence.length > 0) phase = 'picking';
      else phase = 'playing';

      inter = {
        plan: applied.plan,
        pendingReturn,
        returnPool: [],
        pickSequence,
        pickIndex: 0,
      };
      lastTribute = {
        plan: applied.plan,
        given: toRecord(applied.given),
        received: toRecord(applied.received),
      };
    }
  }

  return {
    ok: true,
    state: {
      ...state,
      phase,
      roundNumber,
      round,
      inter,
      lastTribute,
    },
  };
}

export function returnCards(
  state: GameState,
  player: Seat,
  cardIds: readonly string[],
): GameResult<GameState> {
  if (state.phase !== 'returning' || !state.inter || !state.round) {
    return fail('Not in the return phase');
  }

  const need = state.inter.pendingReturn[player] ?? 0;
  if (need === 0) return fail('This player does not need to return cards');
  if (cardIds.length !== need) {
    return fail(`Must return exactly ${need} card(s)`);
  }
  if (new Set(cardIds).size !== cardIds.length) {
    return fail('Duplicate cards selected');
  }

  const hand = state.round.players[player].hand;
  const selected = new Set(cardIds);
  const cards = hand.filter((card) => selected.has(card.id));
  if (cards.length !== cardIds.length) return fail('Cards are not in hand');
  if (cards.some(isReturnForbidden)) {
    return fail('Cannot return ♦4, ♠A or ♠3');
  }

  const newHand = hand.filter((card) => !selected.has(card.id));
  const hands = state.round.players.map((current) => (
    current.id === player ? newHand : current.hand
  ));
  const round = withHands(state.round, hands);
  const returnPool = [...state.inter.returnPool, ...cards];
  const pendingReturn = { ...state.inter.pendingReturn, [player]: 0 };
  const allReturned = Object.values(pendingReturn).every((count) => count === 0);

  if (!allReturned) {
    return {
      ok: true,
      state: {
        ...state,
        round,
        inter: { ...state.inter, pendingReturn, returnPool },
      },
    };
  }

  if (returnPool.length === 0) {
    return {
      ok: true,
      state: { ...state, phase: 'playing', round, inter: null },
    };
  }

  return {
    ok: true,
    state: {
      ...state,
      phase: 'picking',
      round,
      inter: { ...state.inter, pendingReturn, returnPool },
    },
  };
}

export function pickCard(
  state: GameState,
  player: Seat,
  cardId: string,
): GameResult<GameState> {
  if (state.phase !== 'picking' || !state.inter || !state.round) {
    return fail('Not in the picking phase');
  }

  const expected = state.inter.pickSequence[state.inter.pickIndex];
  if (expected === undefined) return fail('No picks remaining');
  if (expected !== player) return fail('Not this player pick');

  const index = state.inter.returnPool.findIndex((card) => card.id === cardId);
  if (index < 0) return fail('Card is not in the return pool');

  const card = state.inter.returnPool[index];
  const returnPool = state.inter.returnPool.filter((_, i) => i !== index);
  const hands = state.round.players.map((current) => (
    current.id === player ? [...current.hand, card] : current.hand
  ));
  const round = withHands(state.round, hands);
  const pickIndex = state.inter.pickIndex + 1;
  const done = pickIndex >= state.inter.pickSequence.length
    || returnPool.length === 0;

  if (done) {
    return {
      ok: true,
      state: { ...state, phase: 'playing', round, inter: null },
    };
  }

  return {
    ok: true,
    state: {
      ...state,
      phase: 'picking',
      round,
      inter: { ...state.inter, returnPool, pickIndex },
    },
  };
}

function finishOrContinue(
  state: GameState,
  round: RoundState,
): GameResult<GameState> {
  if (round.phase !== 'over' || !round.result) {
    return { ok: true, state: { ...state, round } };
  }

  const result = round.result;
  const delta = scoreRound(result);
  const scores = state.scores.map((score, seat) => score + (delta[seat] ?? 0));
  const matchOver = scores.some((score) => score >= state.target);
  const standings = matchOver ? rankByScore(scores) : null;

  return {
    ok: true,
    state: {
      ...state,
      phase: matchOver ? 'matchOver' : 'roundOver',
      round,
      scores,
      standings,
      previousResult: result,
      history: [...state.history, result],
      inter: null,
    },
  };
}

export type GameAction =
  | { readonly type: 'START_ROUND'; readonly deck?: readonly Card[] }
  | { readonly type: 'REVEAL'; readonly player: Seat }
  | { readonly type: 'PLAY'; readonly player: Seat; readonly cards: readonly string[] }
  | { readonly type: 'PASS'; readonly player: Seat }
  | { readonly type: 'RETURN'; readonly player: Seat; readonly cards: readonly string[] }
  | { readonly type: 'PICK'; readonly player: Seat; readonly card: string };

function revealAllowedBeforeTribute(state: GameState): boolean {
  if (state.phase === 'playing') return state.lastTribute === null;
  if (state.phase !== 'returning' || !state.inter) return false;
  if (state.inter.returnPool.length > 0) return false;
  return Object.values(state.inter.pendingReturn).every((count) => count > 0);
}

export function applyGameAction(
  state: GameState,
  action: GameAction,
): GameResult<GameState> {
  switch (action.type) {
    case 'START_ROUND':
      return startRound(state, action.deck);

    case 'REVEAL': {
      if (!state.round) return fail('No active round');
      if (!revealAllowedBeforeTribute(state)) {
        return fail('Reveal must happen before tribute starts');
      }
      const result = revealSolo(state.round, action.player);
      if (!result.ok) return fail(result.error);

      if (
        state.lastTribute
        && !state.round.firstPlayMade
        && (state.phase === 'returning' || state.phase === 'picking')
      ) {
        const { given, received } = state.lastTribute;
        const receivedIds = new Set(
          Object.values(received).flat().map((card) => card.id),
        );
        const hands = state.round.players.map((player) => [
          ...player.hand.filter((card) => !receivedIds.has(card.id)),
          ...(given[player.id] ?? []),
        ]);
        return {
          ok: true,
          state: {
            ...state,
            round: withHands(result.state, hands),
            inter: null,
            phase: 'playing',
            lastTribute: null,
          },
        };
      }

      return { ok: true, state: { ...state, round: result.state } };
    }

    case 'PLAY': {
      if (!state.round || state.phase !== 'playing') {
        return fail('Not in the playing phase');
      }
      const result = playRound(state.round, action.player, action.cards);
      if (!result.ok) return fail(result.error);
      return finishOrContinue(state, result.state);
    }

    case 'PASS': {
      if (!state.round || state.phase !== 'playing') {
        return fail('Not in the playing phase');
      }
      const result = passRound(state.round, action.player);
      if (!result.ok) return fail(result.error);
      return finishOrContinue(state, result.state);
    }

    case 'RETURN':
      return returnCards(state, action.player, action.cards);

    case 'PICK':
      return pickCard(state, action.player, action.card);

    default:
      return fail('Unknown action');
  }
}

