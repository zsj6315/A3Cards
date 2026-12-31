import { describe, expect, it } from 'vitest';
import { getCard, type Card } from './cards';
import {
  createRound,
  pass,
  play,
  revealSolo,
  type PlayRecord,
  type Result,
  type RoundState,
  type Seat,
} from './round';
import { scoreRound } from './scoring';

const hand = (...ids: string[]): Card[] => ids.map((id) => getCard(id));

function ok(result: Result<RoundState>): RoundState {
  expect(result.ok).toBe(true);
  if (!result.ok) throw new Error(result.error);
  return result.state;
}

function afterFirstPlay(
  round: RoundState,
  turn: Seat,
  lastPlay: PlayRecord | null = null,
): RoundState {
  return {
    ...round,
    firstPlayMade: true,
    turn,
    trick: {
      ...round.trick,
      leader: lastPlay?.player ?? turn,
      lastPlay,
      lastPlayer: lastPlay?.player ?? null,
      passes: 0,
    },
  };
}

describe('round setup', () => {
  it('deals teams by ♠A/♠3 and starts with the ♦4 holder', () => {
    const round = createRound([
      hand('S-A', 'D-4'),
      hand('S-3'),
      hand('C-5'),
      hand('C-6'),
    ]);

    expect(round.turn).toBe(0);
    expect(round.trick.leader).toBe(0);
    expect(round.teams.solo).toBe(false);
    expect(round.teams.groups).toEqual([[0, 1], [2, 3]]);
    expect(round.players[0].hand).toHaveLength(2);
  });

  it('detects a solo hand when ♠A and ♠3 are together', () => {
    const round = createRound([
      hand('S-A', 'S-3'),
      hand('D-4'),
      hand('C-5'),
      hand('C-6'),
    ]);

    expect(round.teams.solo).toBe(true);
    expect(round.teams.soloSeat).toBe(0);
    expect(round.teams.groups).toEqual([[0], [1, 2, 3]]);
    expect(round.turn).toBe(1);
  });
});

describe('turns and tricks', () => {
  it('requires the first play of the round to include ♦4', () => {
    const round = createRound([
      hand('S-A', 'H-A', 'D-4'),
      hand('S-3'),
      hand('C-5'),
      hand('C-6'),
    ]);

    const without = play(round, 0, ['S-A', 'H-A']);
    expect(without.ok).toBe(false);
    if (!without.ok) expect(without.error).toMatch(/♦4/);

    const withFour = play(round, 0, ['D-4']);
    expect(withFour.ok).toBe(true);
  });

  it('rejects a pass by the leader and plays by the wrong player', () => {
    const round = createRound([
      hand('S-A', 'D-4'),
      hand('S-3'),
      hand('C-5'),
      hand('C-6'),
    ]);

    expect(pass(round, 0).ok).toBe(false);
    expect(play(round, 1, ['S-3']).ok).toBe(false);
    expect(play(round, 0, ['C-5']).ok).toBe(false);
    expect(play(round, 0, ['S-A', 'D-4']).ok).toBe(false);
  });

  it('allows an equal low single to follow', () => {
    const round = afterFirstPlay(createRound([
      hand('S-A', 'D-4', 'D-6'),
      hand('S-3', 'S-6'),
      hand('C-5'),
      hand('C-7'),
    ]), 0);

    let state = ok(play(round, 0, ['D-6']));
    state = ok(play(state, 1, ['S-6']));
    expect(state.trick.lastPlayer).toBe(1);
    expect(state.turn).toBe(2);
  });

  it('rejects a lower card', () => {
    const round = afterFirstPlay(createRound([
      hand('D-4', 'S-K'),
      hand('C-5'),
      hand('S-A'),
      hand('S-3'),
    ]), 0);

    const state = ok(play(round, 0, ['S-K']));
    const result = play(state, 1, ['C-5']);
    expect(result.ok).toBe(false);
    if (!result.ok) expect(result.error).toMatch(/beat/i);
  });

  it('resets the trick after every active player passes', () => {
    const round = afterFirstPlay(createRound([
      hand('S-A', 'H-A', 'D-4'),
      hand('S-3'),
      hand('C-5'),
      hand('C-6'),
    ]), 0);

    let state = ok(play(round, 0, ['S-A', 'H-A']));
    for (const seat of [1, 2, 3] as const) state = ok(pass(state, seat));

    expect(state.turn).toBe(0);
    expect(state.trick.lastPlay).toBeNull();
    expect(state.trick.passes).toBe(0);
  });

  it('skips a finished player and lets the next active player lead after all pass', () => {
    const round = afterFirstPlay(createRound([
      hand('S-A', 'H-A', 'D-4'),
      hand('S-3', 'C-5'),
      hand('C-6'),
      hand('C-7'),
    ]), 0);

    let state = ok(play(round, 0, ['S-A', 'H-A']));
    for (const seat of [1, 2, 3] as const) state = ok(pass(state, seat));
    state = ok(play(state, 0, ['D-4']));

    expect(state.players[0].finished).toBe(true);
    expect(state.phase).toBe('playing');
    expect(state.turn).toBe(1);

    for (const seat of [1, 2, 3] as const) state = ok(pass(state, seat));
    expect(state.turn).toBe(1);
    expect(state.trick.lastPlay).toBeNull();
  });

  it('lets the finisher last play be beaten before the trick ends', () => {
    const round = afterFirstPlay(createRound([
      hand('S-A', 'H-A', 'D-4'),
      hand('S-3'),
      hand('C-5'),
      hand('C-6'),
    ]), 0);

    let state = ok(play(round, 0, ['S-A', 'H-A']));
    for (const seat of [1, 2, 3] as const) state = ok(pass(state, seat));
    state = ok(play(state, 0, ['D-4']));
    state = ok(play(state, 1, ['S-3']));

    expect(state.phase).toBe('over');
    expect(state.result?.places).toEqual([0, 1, 2, 3]);
    expect(scoreRound(state.result!)).toEqual([2, 2, 0, 0]);
  });
});

describe('round end and scoring', () => {
  it('ends with 1,4 when the other team completes at third place', () => {
    const round = afterFirstPlay(createRound([
      hand('S-A', 'H-A', 'D-4'),
      hand('S-3', 'C-7'),
      hand('C-5'),
      hand('C-6'),
    ]), 0);

    let state = ok(play(round, 0, ['S-A', 'H-A']));
    for (const seat of [1, 2, 3] as const) state = ok(pass(state, seat));
    state = ok(play(state, 0, ['D-4']));
    state = ok(pass(state, 1));
    state = ok(play(state, 2, ['C-5']));
    state = ok(play(state, 3, ['C-6']));

    expect(state.phase).toBe('over');
    expect(state.result?.places).toEqual([0, 2, 3, 1]);
    expect(scoreRound(state.result!)).toEqual([1, 1, 1, 1]);
  });

  it('ends solo 4th when all three opponents finish', () => {
    const round = createRound([
      hand('S-A', 'S-3'),
      hand('D-4'),
      hand('C-5'),
      hand('C-6'),
    ]);

    let state = ok(play(round, 1, ['D-4']));
    state = ok(play(state, 2, ['C-5']));
    state = ok(play(state, 3, ['C-6']));

    expect(state.phase).toBe('over');
    expect(state.result?.solo).toBe(true);
    expect(state.result?.soloPlace).toBe(4);
    expect(scoreRound(state.result!)).toEqual([0, 2, 2, 2]);
  });

  it('ends solo 1st and records the reveal', () => {
    const round = createRound([
      hand('S-A', 'S-3', 'D-4'),
      hand('C-5'),
      hand('C-6'),
      hand('C-7'),
    ]);

    let state = ok(revealSolo(round, 0));
    expect(state.revealedSolo).toBe(true);
    expect(revealSolo(state, 0).ok).toBe(false);

    for (const id of ['D-4', 'S-3', 'S-A'] as const) {
      state = ok(play(state, 0, [id]));
      if (state.phase === 'over') break;
      for (const seat of [1, 2, 3] as const) state = ok(pass(state, seat));
    }

    expect(state.phase).toBe('over');
    expect(state.result?.soloPlace).toBe(1);
    expect(state.result?.revealed).toBe(true);
    expect(scoreRound(state.result!)).toEqual([4, 0, 0, 0]);
  });

  it('only the solo player can reveal, and only before the first play', () => {
    const teamRound = createRound([
      hand('S-A', 'H-A', 'D-4'),
      hand('S-3'),
      hand('C-5'),
      hand('C-6'),
    ]);
    expect(revealSolo(teamRound, 0).ok).toBe(false);

    const soloRound = createRound([
      hand('S-A', 'S-3', 'D-4'),
      hand('C-5'),
      hand('C-6'),
      hand('C-7'),
    ]);
    const afterPlay = ok(play(soloRound, 0, ['D-4']));
    expect(revealSolo(afterPlay, 0).ok).toBe(false);
  });
});
