import { describe, expect, it } from 'vitest';
import { createDeck, type Card } from './cards';
import {
  applyGameAction,
  createGame,
  type GameAction,
  type GameState,
} from './game';
import { createRound } from './round';
import { buildHands, cards, deckOf, returnable } from './testSupport';

function stateWithRound(hands: Card[][], target = 5): GameState {
  const game = createGame({ target });
  return {
    ...game,
    phase: 'playing',
    roundNumber: 1,
    round: createRound(hands, 1),
  };
}

function act(state: GameState, action: GameAction): GameState {
  const result = applyGameAction(state, action);
  expect(result.ok).toBe(true);
  if (!result.ok) throw new Error(result.error);
  return result.state;
}

const ONE_TWO_HANDS: Card[][] = [
  cards('S-A', 'H-A', 'D-4'),
  cards('S-3'),
  cards('C-5'),
  cards('C-6'),
];

function playOneTwo(state: GameState): GameState {
  let next = act(state, { type: 'PLAY', player: 0, cards: ['D-4'] });
  for (const seat of [1, 2, 3] as const) {
    next = act(next, { type: 'PASS', player: seat });
  }
  next = act(next, { type: 'PLAY', player: 0, cards: ['S-A', 'H-A'] });
  for (const seat of [1, 2, 3] as const) {
    next = act(next, { type: 'PASS', player: seat });
  }
  return act(next, { type: 'PLAY', player: 1, cards: ['S-3'] });
}

describe('game flow', () => {
  it('scores a round and applies the 1,2 tribute into the next deal', () => {
    let state = playOneTwo(stateWithRound(ONE_TWO_HANDS));

    expect(state.phase).toBe('roundOver');
    expect(state.scores).toEqual([2, 2, 0, 0]);
    expect(state.previousResult?.places).toEqual([0, 1, 2, 3]);

    const nextHands = buildHands([
      ['S-A'],
      [],
      ['S-3'],
      ['D-4'],
    ]);
    state = act(state, { type: 'START_ROUND', deck: deckOf(nextHands) });

    expect(state.phase).toBe('returning');
    expect(state.roundNumber).toBe(2);
    expect(state.lastTribute?.plan.x).toBe(2);
    expect(state.inter?.pendingReturn).toMatchObject({ 0: 2, 1: 2 });
    expect(state.round?.teams.groups).toEqual([[0, 2], [1, 3]]);
    expect(state.round?.turn).toBe(3);
    expect(state.round?.players.map((player) => player.hand.length))
      .toEqual([15, 15, 11, 11]);

    const return0 = returnable(state.round?.players[0].hand ?? [], 2);
    state = act(state, {
      type: 'RETURN',
      player: 0,
      cards: return0.map((card) => card.id),
    });
    const return1 = returnable(state.round?.players[1].hand ?? [], 2);
    state = act(state, {
      type: 'RETURN',
      player: 1,
      cards: return1.map((card) => card.id),
    });

    expect(state.phase).toBe('picking');
    expect(state.inter?.returnPool).toHaveLength(4);
    expect(state.inter?.pickSequence).toHaveLength(4);

    let guard = 0;
    while (state.phase === 'picking' && guard < 10) {
      guard += 1;
      const inter = state.inter;
      if (!inter) break;
      const seat = inter.pickSequence[inter.pickIndex];
      const card = inter.returnPool[0];
      state = act(state, { type: 'PICK', player: seat, card: card.id });
    }

    expect(state.phase).toBe('playing');
    expect(state.round?.players.map((player) => player.hand.length))
      .toEqual([13, 13, 13, 13]);
    expect(state.round?.turn).toBe(3);
    const ids = state.round?.players.flatMap((player) => player.hand.map((card) => card.id)) ?? [];
    expect(new Set(ids).size).toBe(52);
  });

  it('keeps the final play visible when a team goes out', () => {
    const state = playOneTwo(stateWithRound(ONE_TWO_HANDS));
    expect(state.phase).toBe('roundOver');
    expect(state.round?.trick.lastPlay?.player).toBe(1);
    expect(state.round?.trick.lastPlay?.cards.map((card) => card.id)).toEqual(['S-3']);
  });
  it('uses revealed values for the next tribute after a revealed solo', () => {
    let state = stateWithRound([
      cards('S-A', 'S-3', 'D-4'),
      cards('C-5'),
      cards('C-6'),
      cards('C-7'),
    ]);

    state = act(state, { type: 'REVEAL', player: 0 });

    for (const id of ['D-4', 'S-3', 'S-A'] as const) {
      state = act(state, { type: 'PLAY', player: 0, cards: [id] });
      if (state.phase === 'roundOver' || state.phase === 'matchOver') break;
      for (const seat of [1, 2, 3] as const) {
        state = act(state, { type: 'PASS', player: seat });
      }
    }

    expect(state.phase).toBe('roundOver');
    expect(state.previousResult?.revealed).toBe(true);

    const nextHands = buildHands([
      [],
      ['S-A'],
      ['S-3'],
      ['D-4'],
    ]);
    state = act(state, { type: 'START_ROUND', deck: deckOf(nextHands) });

    expect(state.phase).toBe('returning');
    expect(state.lastTribute?.plan.x).toBe(3);
    expect(state.inter?.pendingReturn).toMatchObject({ 0: 9 });
    expect(state.round?.players.map((player) => player.hand.length))
      .toEqual([22, 10, 10, 10]);
    expect(state.round?.teams.groups).toEqual([[1, 2], [0, 3]]);
    expect(state.round?.turn).toBe(3);

    const returned = returnable(state.round?.players[0].hand ?? [], 9);
    state = act(state, {
      type: 'RETURN',
      player: 0,
      cards: returned.map((card) => card.id),
    });
    expect(state.phase).toBe('picking');

    let guard = 0;
    while (state.phase === 'picking' && guard < 20) {
      guard += 1;
      const inter = state.inter;
      if (!inter) break;
      const seat = inter.pickSequence[inter.pickIndex];
      const card = inter.returnPool[0];
      state = act(state, { type: 'PICK', player: seat, card: card.id });
    }

    expect(state.phase).toBe('playing');
    expect(state.round?.players.map((player) => player.hand.length))
      .toEqual([13, 13, 13, 13]);
  });

  it('cancels the current tribute when the solo reveals before the first play', () => {
    let state = playOneTwo(stateWithRound(ONE_TWO_HANDS));

    const nextHands = buildHands([
      [],
      ['S-A', 'S-3'],
      [],
      ['D-4'],
    ]);
    state = act(state, { type: 'START_ROUND', deck: deckOf(nextHands) });

    expect(state.phase).toBe('returning');
    expect(state.lastTribute).not.toBeNull();
    expect(state.inter?.pendingReturn).toMatchObject({ 0: 2, 1: 2 });
    expect(state.round?.players.map((player) => player.hand.length))
      .toEqual([15, 15, 11, 11]);

    state = act(state, { type: 'REVEAL', player: 1 });

    expect(state.phase).toBe('playing');
    expect(state.lastTribute).toBeNull();
    expect(state.inter).toBeNull();
    expect(state.round?.players.map((player) => player.hand.length))
      .toEqual([13, 13, 13, 13]);
    expect(state.round?.teams.soloSeat).toBe(1);
    expect(state.round?.revealedSolo).toBe(true);
  });
  it('rejects solo reveal once tribute returns begin', () => {
    let state = playOneTwo(stateWithRound(ONE_TWO_HANDS));

    const nextHands = buildHands([
      [],
      ['S-A', 'S-3'],
      [],
      ['D-4'],
    ]);
    state = act(state, { type: 'START_ROUND', deck: deckOf(nextHands) });
    expect(state.phase).toBe('returning');

    const return0 = returnable(state.round?.players[0].hand ?? [], 2);
    state = act(state, {
      type: 'RETURN',
      player: 0,
      cards: return0.map((card) => card.id),
    });
    expect(applyGameAction(state, { type: 'REVEAL', player: 1 }).ok).toBe(false);

    const return1 = returnable(state.round?.players[1].hand ?? [], 2);
    state = act(state, {
      type: 'RETURN',
      player: 1,
      cards: return1.map((card) => card.id),
    });
    expect(state.phase).toBe('picking');
    expect(applyGameAction(state, { type: 'REVEAL', player: 1 }).ok).toBe(false);

    let guard = 0;
    while (state.phase === 'picking' && guard < 10) {
      guard += 1;
      const inter = state.inter;
      if (!inter) break;
      const seat = inter.pickSequence[inter.pickIndex];
      const card = inter.returnPool[0];
      state = act(state, { type: 'PICK', player: seat, card: card.id });
    }

    expect(state.phase).toBe('playing');
    expect(applyGameAction(state, { type: 'REVEAL', player: 1 }).ok).toBe(false);
  });

  it('ends the match at the target and ranks ties together', () => {
    let state = stateWithRound(ONE_TWO_HANDS, 1);
    state = playOneTwo(state);

    expect(state.phase).toBe('matchOver');
    expect(state.scores).toEqual([2, 2, 0, 0]);
    expect(state.standings?.filter((entry) => entry.rank === 1).map((entry) => entry.seat))
      .toEqual([0, 1]);
    expect(state.standings?.filter((entry) => entry.rank === 3).map((entry) => entry.seat))
      .toEqual([2, 3]);
  });

  it('deals a normal first round from a full deck', () => {
    const hands = buildHands([[], [], [], []]);
    const state = act(createGame(), {
      type: 'START_ROUND',
      deck: deckOf(hands),
    });

    expect(state.phase).toBe('playing');
    expect(state.roundNumber).toBe(1);
    expect(state.round?.players.map((player) => player.hand.length))
      .toEqual([13, 13, 13, 13]);
    const fourSeat = hands.findIndex((hand) => hand.some((card) => card.id === 'D-4'));
    expect(state.round?.turn).toBe(fourSeat);
    expect(state.scores).toEqual([0, 0, 0, 0]);
  });

  it('skips tribute after a 1,4 round', () => {
    let state = stateWithRound([
      cards('D-4', 'S-A', 'C-7'),
      cards('S-3', 'C-6'),
      cards('C-8'),
      cards('C-9'),
    ]);

    state = act(state, { type: 'PLAY', player: 0, cards: ['D-4'] });
    for (const seat of [1, 2, 3] as const) {
      state = act(state, { type: 'PASS', player: seat });
    }
    state = act(state, { type: 'PLAY', player: 0, cards: ['S-A'] });
    for (const seat of [1, 2, 3] as const) {
      state = act(state, { type: 'PASS', player: seat });
    }
    state = act(state, { type: 'PLAY', player: 0, cards: ['C-7'] });
    state = act(state, { type: 'PASS', player: 1 });
    state = act(state, { type: 'PLAY', player: 2, cards: ['C-8'] });
    state = act(state, { type: 'PLAY', player: 3, cards: ['C-9'] });

    expect(state.phase).toBe('roundOver');
    expect(state.scores).toEqual([1, 1, 1, 1]);
    expect(state.previousResult?.places).toEqual([0, 2, 3, 1]);

    const next = buildHands([
      [],
      ['S-A'],
      ['S-3'],
      ['D-4'],
    ]);
    state = act(state, { type: 'START_ROUND', deck: deckOf(next) });

    expect(state.phase).toBe('playing');
    expect(state.lastTribute).toBeNull();
    expect(state.inter).toBeNull();
    expect(state.roundNumber).toBe(2);
    expect(state.round?.turn).toBe(3);
  });

  it('validates returns and picks', () => {
    let state = playOneTwo(stateWithRound(ONE_TWO_HANDS));
    const next = buildHands([
      ['S-A'],
      [],
      ['S-3'],
      ['D-4'],
    ]);
    state = act(state, { type: 'START_ROUND', deck: deckOf(next) });

    const hand0 = state.round?.players[0].hand ?? [];
    const one = returnable(hand0, 1);
    expect(applyGameAction(state, {
      type: 'RETURN',
      player: 0,
      cards: one.map((card) => card.id),
    }).ok).toBe(false);

    const protectedCard = hand0.find((card) => card.id === 'S-A');
    expect(protectedCard).toBeDefined();
    const two = returnable(hand0, 2);
    const withProtected = [protectedCard as Card, two[0]];
    expect(applyGameAction(state, {
      type: 'RETURN',
      player: 0,
      cards: withProtected.map((card) => card.id),
    }).ok).toBe(false);

    expect(applyGameAction(state, {
      type: 'PICK',
      player: 0,
      card: hand0[0].id,
    }).ok).toBe(false);

    state = act(state, {
      type: 'RETURN',
      player: 0,
      cards: two.map((card) => card.id),
    });
    const hand1 = state.round?.players[1].hand ?? [];
    const two1 = returnable(hand1, 2);
    state = act(state, {
      type: 'RETURN',
      player: 1,
      cards: two1.map((card) => card.id),
    });

    expect(state.phase).toBe('picking');
    const inter = state.inter;
    if (!inter) throw new Error('missing inter-round state');
    const expected = inter.pickSequence[inter.pickIndex];
    const wrong = ([0, 1, 2, 3] as const).find((seat) => seat !== expected);
    expect(applyGameAction(state, {
      type: 'PICK',
      player: wrong as 0 | 1 | 2 | 3,
      card: inter.returnPool[0].id,
    }).ok).toBe(false);
    expect(applyGameAction(state, {
      type: 'PICK',
      player: expected,
      card: 'D-4',
    }).ok).toBe(false);
  });

  it('rejects an invalid deck and starting a round while playing', () => {
    const shortDeck = createDeck().slice(0, 51);
    expect(applyGameAction(createGame(), { type: 'START_ROUND', deck: shortDeck }).ok)
      .toBe(false);

    const state = stateWithRound(ONE_TWO_HANDS);
    expect(applyGameAction(state, { type: 'START_ROUND' }).ok).toBe(false);
  });

  it('rejects a reveal after the first play', () => {
    let state = stateWithRound([
      cards('S-A', 'S-3', 'D-4'),
      cards('C-5'),
      cards('C-6'),
      cards('C-7'),
    ]);
    state = act(state, { type: 'PLAY', player: 0, cards: ['D-4'] });
    expect(applyGameAction(state, { type: 'REVEAL', player: 0 }).ok).toBe(false);
  });
});




