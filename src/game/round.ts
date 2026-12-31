import { findCard, type Card } from './cards';
import { canFollow, classify, type Combo } from './combos';

export type Seat = 0 | 1 | 2 | 3;
export const SEATS: readonly Seat[] = [0, 1, 2, 3];

export interface PlayerState {
  readonly id: Seat;
  readonly hand: Card[];
  readonly finished: boolean;
  readonly place?: number;
}

export interface Teams {
  readonly solo: boolean;
  readonly soloSeat?: Seat;
  readonly groups: readonly (readonly Seat[])[];
}

export interface PlayRecord {
  readonly player: Seat;
  readonly cards: Card[];
  readonly combo: Combo;
}

export interface Trick {
  readonly leader: Seat;
  readonly lastPlay: PlayRecord | null;
  readonly lastPlayer: Seat | null;
  readonly passes: number;
}

export interface RoundResult {
  /** 下标 0 为第 1 名。 */
  readonly places: Seat[];
  readonly solo: boolean;
  readonly soloSeat?: Seat;
  readonly soloPlace?: number;
  readonly revealed: boolean;
  readonly groups: readonly (readonly Seat[])[];
}

export interface RoundState {
  readonly roundNumber: number;
  readonly players: PlayerState[];
  readonly teams: Teams;
  readonly turn: Seat;
  readonly trick: Trick;
  readonly finishOrder: Seat[];
  readonly phase: 'playing' | 'over';
  readonly revealedSolo: boolean;
  readonly firstPlayMade: boolean;
  readonly history: PlayRecord[];
  readonly result: RoundResult | null;
}

export type Result<T> =
  | { readonly ok: true; readonly state: T }
  | { readonly ok: false; readonly error: string };

function fail<T>(error: string): Result<T> {
  return { ok: false, error };
}

export function createRound(
  hands: readonly (readonly Card[])[],
  roundNumber = 1,
): RoundState {
  if (hands.length !== 4) throw new Error('Exactly four hands are required');

  const ace = findCard(hands, 'A', 'S');
  const three = findCard(hands, '3', 'S');
  const four = findCard(hands, '4', 'D');
  if (!ace || !three) throw new Error('Hands must contain ♠A and ♠3');
  if (!four) throw new Error('Hands must contain ♦4');

  const all = [...SEATS];
  const solo = ace.seat === three.seat;
  const soloSeat = solo ? (ace.seat as Seat) : undefined;
  const firstGroup: Seat[] = solo
    ? [ace.seat as Seat]
    : [ace.seat as Seat, three.seat as Seat];
  const firstSet = new Set(firstGroup);
  const secondGroup = all.filter((seat) => !firstSet.has(seat));

  const teams: Teams = {
    solo,
    soloSeat,
    groups: [firstGroup, secondGroup],
  };

  const players: PlayerState[] = hands.map((hand, seat) => ({
    id: seat as Seat,
    hand: [...hand],
    finished: false,
  }));

  return {
    roundNumber,
    players,
    teams,
    turn: four.seat as Seat,
    trick: {
      leader: four.seat as Seat,
      lastPlay: null,
      lastPlayer: null,
      passes: 0,
    },
    finishOrder: [],
    phase: 'playing',
    revealedSolo: false,
    firstPlayMade: false,
    history: [],
    result: null,
  };
}

function nextActiveFrom(players: readonly PlayerState[], from: Seat): Seat {
  for (let step = 1; step <= 4; step += 1) {
    const seat = ((from + step) % 4) as Seat;
    if (!players[seat].finished) return seat;
  }
  throw new Error('No active player');
}

export function nextActive(state: RoundState, from: Seat): Seat {
  return nextActiveFrom(state.players, from);
}

export function activeCount(state: RoundState): number {
  return state.players.filter((player) => !player.finished).length;
}

export function activePlayers(state: RoundState): PlayerState[] {
  return state.players.filter((player) => !player.finished);
}

function isTeamComplete(
  players: readonly PlayerState[],
  groups: readonly (readonly Seat[])[],
): boolean {
  return groups.some((group) => group.every((seat) => players[seat].finished));
}

function finalize(
  state: RoundState,
  players: readonly PlayerState[],
  finishOrder: readonly Seat[],
): RoundState {
  const places = [...finishOrder];
  for (const seat of SEATS) {
    if (!players[seat].finished && !places.includes(seat)) places.push(seat);
  }

  const withPlaces: PlayerState[] = players.map((player) => ({
    ...player,
    place: player.place ?? places.indexOf(player.id) + 1,
  }));

  const soloPlace = state.teams.soloSeat === undefined
    ? undefined
    : places.indexOf(state.teams.soloSeat) + 1;

  const result: RoundResult = {
    places,
    solo: state.teams.solo,
    soloSeat: state.teams.soloSeat,
    soloPlace,
    revealed: state.revealedSolo,
    groups: state.teams.groups,
  };

  return {
    ...state,
    players: withPlaces,
    phase: 'over',
    result,
  };
}

export function play(
  state: RoundState,
  player: Seat,
  cardIds: readonly string[],
): Result<RoundState> {
  if (state.phase !== 'playing') return fail('Round is already over');
  if (state.turn !== player) return fail('Not this player turn');
  if (state.players[player].finished) return fail('Player already finished');
  if (cardIds.length === 0) return fail('No cards selected');
  if (new Set(cardIds).size !== cardIds.length) return fail('Duplicate cards selected');

  const playerState = state.players[player];
  const selected = new Set(cardIds);
  const cards = playerState.hand.filter((card) => selected.has(card.id));
  if (cards.length !== cardIds.length) return fail('Cards are not in hand');

  const combo = classify(cards);
  if (!combo) return fail('Invalid combo');

  if (!state.firstPlayMade && !cards.some((card) => card.rank === '4' && card.suit === 'D')) {
    return fail('The first play must include ♦4');
  }

  if (state.trick.lastPlay && !canFollow(state.trick.lastPlay.combo, combo)) {
    return fail('Combo does not beat the last play');
  }

  const hand = playerState.hand.filter((card) => !selected.has(card.id));
  const finished = hand.length === 0;
  const finishOrder = finished
    ? [...state.finishOrder, player]
    : [...state.finishOrder];

  const players = state.players.map((current) => (
    current.id === player
      ? {
          ...current,
          hand,
          finished,
          place: finished ? finishOrder.length : current.place,
        }
      : current
  ));

  const record: PlayRecord = { player, cards, combo };
  const nextState: RoundState = {
    ...state,
    players,
    finishOrder,
    firstPlayMade: true,
    history: [...state.history, record],
  };

  if (isTeamComplete(players, state.teams.groups)) {
    return {
      ok: true,
      state: finalize(
        {
          ...nextState,
          trick: {
            ...state.trick,
            lastPlay: record,
            lastPlayer: player,
            passes: 0,
          },
        },
        players,
        finishOrder,
      ),
    };
  }

  return {
    ok: true,
    state: {
      ...nextState,
      turn: nextActiveFrom(players, player),
      trick: {
        leader: state.trick.leader,
        lastPlay: record,
        lastPlayer: player,
        passes: 0,
      },
    },
  };
}

export function pass(state: RoundState, player: Seat): Result<RoundState> {
  if (state.phase !== 'playing') return fail('Round is already over');
  if (state.turn !== player) return fail('Not this player turn');
  if (state.players[player].finished) return fail('Player already finished');
  if (!state.trick.lastPlay) return fail('Leader must play');

  const lastPlayer = state.trick.lastPlayer;
  if (lastPlayer === null) return fail('No last player');

  const passes = state.trick.passes + 1;
  const active = activeCount(state);
  const lastActive = !state.players[lastPlayer].finished;
  const responders = active - (lastActive ? 1 : 0);

  if (passes >= responders) {
    const leader = lastActive
      ? lastPlayer
      : nextActiveFrom(state.players, lastPlayer);
    return {
      ok: true,
      state: {
        ...state,
        turn: leader,
        trick: { leader, lastPlay: null, lastPlayer: null, passes: 0 },
      },
    };
  }

  return {
    ok: true,
    state: {
      ...state,
      turn: nextActiveFrom(state.players, player),
      trick: { ...state.trick, passes },
    },
  };
}

export function revealSolo(state: RoundState, player: Seat): Result<RoundState> {
  if (state.phase !== 'playing') return fail('Round is already over');
  if (!state.teams.solo || state.teams.soloSeat !== player) {
    return fail('Only the solo player can reveal');
  }
  if (state.revealedSolo) return fail('Identity already revealed');
  if (state.firstPlayMade) return fail('Reveal must happen before the first play');
  return { ok: true, state: { ...state, revealedSolo: true } };
}

export function withHands(
  state: RoundState,
  hands: readonly (readonly Card[])[],
): RoundState {
  if (hands.length !== 4) throw new Error('Exactly four hands are required');
  return {
    ...state,
    players: state.players.map((player) => ({
      ...player,
      hand: [...hands[player.id]],
    })),
  };
}

export function handOf(state: RoundState, seat: Seat): Card[] {
  return state.players[seat].hand;
}

