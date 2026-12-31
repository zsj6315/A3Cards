import { describe, expect, it } from 'vitest';
import { AiPlayer } from './AiPlayer';
import { getCard, type Card } from '../game';
import { classify, hasLegalPlay } from '../game';
import { applyGameAction, createGame, type GameAction, type GameState } from '../game';
import { createRound, type PlayRecord, type RoundState, type Seat } from '../game';

const hand = (...ids: string[]): Card[] => ids.map((id) => getCard(id));

function aiRound(hands: Card[][], turn: Seat): RoundState {
  const round = createRound(hands);
  return {
    ...round,
    turn,
    firstPlayMade: true,
    trick: {
      leader: turn,
      lastPlay: null,
      lastPlayer: null,
      passes: 0,
    },
  };
}

function single(player: Seat, id: string): PlayRecord {
  const cards = hand(id);
  const combo = classify(cards);
  if (!combo) throw new Error('bad test single');
  return { player, cards, combo };
}

function actorOf(state: GameState): Seat | null {
  if (state.phase === 'playing') return state.round?.turn ?? null;
  if (state.phase === 'returning' && state.inter) {
    const entry = Object.entries(state.inter.pendingReturn)
      .find(([, count]) => count > 0);
    return entry ? (Number(entry[0]) as Seat) : null;
  }
  if (state.phase === 'picking' && state.inter) {
    return state.inter.pickSequence[state.inter.pickIndex] ?? null;
  }
  return null;
}

function apply(state: GameState, action: GameAction): GameState {
  const result = applyGameAction(state, action);
  if (!result.ok) throw new Error(result.error);
  return result.state;
}

describe('AI play strategy', () => {
  it('plays ♦4 on the first play of the round', () => {
    const round = createRound([
      hand('D-4', 'S-K', 'C-7'),
      hand('S-A'),
      hand('S-3'),
      hand('C-8'),
    ]);
    const decision = new AiPlayer(0).choosePlay(round);
    expect(decision).not.toBeNull();
    if (decision && 'play' in decision) {
      expect(decision.play.cards).toEqual(['D-4']);
    }
  });

  it('leads the smallest single after the first play', () => {
    const round = aiRound([
      hand('C-5', 'S-7', 'D-9'),
      hand('D-4', 'S-A', 'C-2'),
      hand('S-3'),
      hand('C-8'),
    ], 0);
    const decision = new AiPlayer(0).choosePlay(round);
    expect(decision).not.toBeNull();
    if (decision && 'play' in decision) {
      expect(decision.play.cards).toEqual(['C-5']);
    }
  });

  it('follows a single with the smallest higher single', () => {
    const round = aiRound([
      hand('C-6', 'D-7', 'S-8'),
      hand('D-4', 'S-A'),
      hand('S-3'),
      hand('C-9'),
    ], 0);
    const state: RoundState = {
      ...round,
      trick: {
        leader: 1,
        lastPlay: single(1, 'C-5'),
        lastPlayer: 1,
        passes: 0,
      },
    };
    const decision = new AiPlayer(0).choosePlay(state);
    expect(decision).not.toBeNull();
    if (decision && 'play' in decision) {
      expect(decision.play.cards).toEqual(['C-6']);
    }
  });

  it('passes when it cannot beat a single', () => {
    const round = aiRound([
      hand('C-4', 'D-4', 'S-4'),
      hand('D-4', 'S-A'),
      hand('S-3'),
      hand('C-9'),
    ], 0);
    const state: RoundState = {
      ...round,
      trick: {
        leader: 1,
        lastPlay: single(1, 'C-5'),
        lastPlayer: 1,
        passes: 0,
      },
    };
    const decision = new AiPlayer(0).choosePlay(state);
    expect(decision).toEqual({ pass: true });
  });

  it('follows a pair with the smallest higher pair', () => {
    const round = aiRound([
      hand('C-6', 'D-6', 'S-7', 'H-7'),
      hand('D-4', 'S-A'),
      hand('S-3'),
      hand('C-9'),
    ], 0);
    const lastCards = hand('C-5', 'D-5');
    const lastCombo = classify(lastCards);
    if (!lastCombo) throw new Error('bad pair');
    const state: RoundState = {
      ...round,
      trick: {
        leader: 1,
        lastPlay: { player: 1, cards: lastCards, combo: lastCombo },
        lastPlayer: 1,
        passes: 0,
      },
    };
    const decision = new AiPlayer(0).choosePlay(state);
    expect(decision).not.toBeNull();
    if (decision && 'play' in decision) {
      expect(new Set(decision.play.cards)).toEqual(new Set(['C-6', 'D-6']));
    }
  });

  it('leads a loose card instead of breaking a pair', () => {
    const round = aiRound([
      hand('C-6', 'D-7', 'S-7'),
      hand('D-4', 'S-A', 'C-5'),
      hand('S-3'),
      hand('C-8'),
    ], 0);
    const decision = new AiPlayer(0).choosePlay(round);
    expect(decision).not.toBeNull();
    if (decision && 'play' in decision) {
      expect(decision.play.cards).toEqual(['C-6']);
    }
  });

  it('follows with the card that preserves a pair', () => {
    const round = aiRound([
      hand('C-5', 'D-5', 'C-6'),
      hand('D-4', 'S-A', 'C-4'),
      hand('S-3'),
      hand('C-8'),
    ], 0);
    const state: RoundState = {
      ...round,
      trick: {
        leader: 1,
        lastPlay: single(1, 'C-4'),
        lastPlayer: 1,
        passes: 0,
      },
    };
    const decision = new AiPlayer(0).choosePlay(state);
    expect(decision).not.toBeNull();
    if (decision && 'play' in decision) {
      expect(decision.play.cards).toEqual(['C-6']);
    }
  });

  it('identifies a teammate and still takes a cheap low card', () => {
    const round = aiRound([
      hand('S-A', 'C-6', 'D-7'),
      hand('D-4', 'C-8'),
      hand('C-9'),
      hand('S-3', 'C-5', 'C-10'),
    ], 0);
    const state: RoundState = {
      ...round,
      history: [single(3, 'S-3')],
      trick: {
        leader: 3,
        lastPlay: single(3, 'C-5'),
        lastPlayer: 3,
        passes: 0,
      },
    };
    const decision = new AiPlayer(0).choosePlay(state);
    expect(decision).not.toEqual({ pass: true });
    if (decision && 'play' in decision) {
      expect(decision.play.cards).toEqual(['C-6']);
    }
    expect(hasLegalPlay(state, 0)).toBe(true);

    const unknown: RoundState = {
      ...state,
      history: [],
    };
    expect(new AiPlayer(0).choosePlay(unknown)).not.toEqual({ pass: true });
  });

  it('passes on a known teammate who is about to finish', () => {
    const round = aiRound([
      hand('S-A', 'C-6', 'D-7'),
      hand('D-4', 'C-8'),
      hand('C-9'),
      hand('S-3', 'C-5'),
    ], 0);
    const state: RoundState = {
      ...round,
      history: [single(3, 'S-3')],
      trick: {
        leader: 3,
        lastPlay: single(3, 'C-5'),
        lastPlayer: 3,
        passes: 0,
      },
    };
    expect(new AiPlayer(0).choosePlay(state)).toEqual({ pass: true });
  });

  it('passes on a strong teammate play', () => {
    const round = aiRound([
      hand('S-A', 'C-6', 'D-7'),
      hand('D-4', 'C-8'),
      hand('C-9'),
      hand('S-3', 'C-Q', 'C-10'),
    ], 0);
    const state: RoundState = {
      ...round,
      history: [single(3, 'S-3')],
      trick: {
        leader: 3,
        lastPlay: single(3, 'C-Q'),
        lastPlayer: 3,
        passes: 0,
      },
    };
    expect(new AiPlayer(0).choosePlay(state)).toEqual({ pass: true });
  });

  it('passes when the only beat would spend a control card', () => {
    const round = aiRound([
      hand('S-A', 'H-2'),
      hand('D-4', 'C-8'),
      hand('C-9'),
      hand('S-3', 'C-5', 'C-10'),
    ], 0);
    const state: RoundState = {
      ...round,
      history: [single(3, 'S-3')],
      trick: {
        leader: 3,
        lastPlay: single(3, 'C-5'),
        lastPlayer: 3,
        passes: 0,
      },
    };
    expect(new AiPlayer(0).choosePlay(state)).toEqual({ pass: true });
  });

  it('plays on a known opponent small card', () => {
    const round = aiRound([
      hand('C-6', 'D-7'),
      hand('S-A', 'C-5', 'C-8'),
      hand('S-3'),
      hand('D-4', 'C-9'),
    ], 0);
    const state: RoundState = {
      ...round,
      history: [single(1, 'S-A')],
      trick: {
        leader: 1,
        lastPlay: single(1, 'C-5'),
        lastPlayer: 1,
        passes: 0,
      },
    };
    const decision = new AiPlayer(0).choosePlay(state);
    expect(decision).not.toEqual({ pass: true });
    if (decision && 'play' in decision) {
      expect(decision.play.cards).toEqual(['C-6']);
    }
  });
  it('decides solo reveal by its own hand, not always', () => {
    const strongRound = createRound([
      hand('S-A', 'S-3', 'H-2', 'D-2', 'C-3', 'D-3', 'C-K', 'H-K'),
      hand('D-4'),
      hand('C-8'),
      hand('C-9'),
    ]);
    const strong: GameState = {
      ...createGame({ seed: 1 }),
      phase: 'playing',
      roundNumber: 1,
      round: strongRound,
    };
    expect(new AiPlayer(0).shouldRevealSolo(strong)).toBe(true);

    const weakRound = createRound([
      hand('S-A', 'S-3', 'C-6', 'D-7', 'C-8', 'D-9', 'C-10', 'D-J', 'C-Q'),
      hand('D-4'),
      hand('C-5'),
      hand('C-K'),
    ]);
    const weak: GameState = {
      ...createGame({ seed: 1 }),
      phase: 'playing',
      roundNumber: 1,
      round: weakRound,
    };
    expect(new AiPlayer(0).shouldRevealSolo(weak)).toBe(false);
  });

  it('plays out its whole hand when it can finish', () => {
    const round = aiRound([
      hand('D-4', 'C-5', 'H-6', 'S-7', 'D-8'),
      hand('S-A'),
      hand('S-3'),
      hand('C-9'),
    ], 0);
    const decision = new AiPlayer(0).choosePlay(round);
    expect(decision).not.toBeNull();
    if (decision && 'play' in decision) {
      expect(new Set(decision.play.cards)).toEqual(new Set([
        'D-4', 'C-5', 'H-6', 'S-7', 'D-8',
      ]));
      expect(decision.play.combo.kind).toBe('straight');
    }
  });

  it('returns the least useful card without breaking a pair', () => {
    const round = createRound([
      hand('C-5', 'D-5', 'C-6', 'H-2'),
      hand('D-4', 'S-A'),
      hand('S-3'),
      hand('C-7'),
    ]);
    const state: GameState = {
      ...createGame({ seed: 1 }),
      phase: 'returning',
      roundNumber: 1,
      round,
      inter: {
        plan: {
          givers: [2, 3],
          receivers: [0, 1],
          x: 1,
          baseX: 1,
          revealedX: 1,
          revealed: false,
          poolSize: 2,
        },
        pendingReturn: { 0: 1 },
        returnPool: [],
        pickSequence: [],
        pickIndex: 0,
      },
    };
    expect(new AiPlayer(0).chooseReturn(state)).toEqual(['C-6']);
  });

  it('picks the card that completes a structure', () => {
    const round = createRound([
      hand('D-5', 'C-7'),
      hand('D-4', 'S-A'),
      hand('S-3'),
      hand('C-8'),
    ]);
    const state: GameState = {
      ...createGame({ seed: 1 }),
      phase: 'picking',
      roundNumber: 1,
      round,
      inter: {
        plan: {
          givers: [2, 3],
          receivers: [0, 1],
          x: 1,
          baseX: 1,
          revealedX: 1,
          revealed: false,
          poolSize: 2,
        },
        pendingReturn: {},
        returnPool: hand('C-5', 'C-10', 'S-K'),
        pickSequence: [0],
        pickIndex: 0,
      },
    };
    expect(new AiPlayer(0).choosePick(state)).toBe('C-5');
  });

  it('follows a straight with the smallest higher straight', () => {
    const round = aiRound([
      hand('D-4', 'C-5', 'H-6', 'S-7', 'D-8'),
      hand('S-A'),
      hand('S-3'),
      hand('C-9'),
    ], 0);
    const lastCards = hand('D-3', 'C-4', 'H-5', 'S-6', 'D-7');
    const lastCombo = classify(lastCards);
    if (!lastCombo) throw new Error('bad straight');
    const state: RoundState = {
      ...round,
      trick: {
        leader: 1,
        lastPlay: { player: 1, cards: lastCards, combo: lastCombo },
        lastPlayer: 1,
        passes: 0,
      },
    };
    const decision = new AiPlayer(0).choosePlay(state);
    expect(decision).not.toBeNull();
    if (decision && 'play' in decision) {
      expect(new Set(decision.play.cards)).toEqual(
        new Set(['D-4', 'C-5', 'H-6', 'S-7', 'D-8']),
      );
      expect(decision.play.combo.kind).toBe('straight');
    }
  });

  it('can play a full all-AI round without getting stuck', () => {
    const players = [0, 1, 2, 3].map((seat) => new AiPlayer(seat as Seat));
    let state = createGame({ target: 1, seed: 11 });
    state = apply(state, { type: 'START_ROUND' });

    for (let step = 0; step < 2000 && state.phase !== 'matchOver'; step += 1) {
      if (state.phase === 'roundOver') {
        state = apply(state, { type: 'START_ROUND' });
        continue;
      }
      const seat = actorOf(state);
      if (seat === null) break;
      const action = players[seat].chooseAction(state);
      if (!action) break;
      state = apply(state, action);
    }

    expect(state.phase).toBe('matchOver');
    expect(state.scores.some((score) => score >= 1)).toBe(true);
  });});






