import { describe, expect, it } from 'vitest';
import { rankByScore, scoreRound } from './scoring';
import type { RoundResult, Seat } from './round';

const ALL: Seat[] = [0, 1, 2, 3];

function teamResult(places: Seat[]): RoundResult {
  return {
    places,
    solo: false,
    revealed: false,
    groups: [[0, 1], [2, 3]],
  };
}

function soloResult(soloSeat: Seat, soloPlace: number): RoundResult {
  const opponents = ALL.filter((seat) => seat !== soloSeat);
  const places = [
    ...opponents.slice(0, soloPlace - 1),
    soloSeat,
    ...opponents.slice(soloPlace - 1),
  ];
  return {
    places,
    solo: true,
    soloSeat,
    soloPlace,
    revealed: false,
    groups: [[soloSeat], opponents],
  };
}

describe('2v2 scoring', () => {
  it('1,2 gives (2,2) to the first team and (0,0) to the other', () => {
    expect(scoreRound(teamResult([0, 1, 2, 3]))).toEqual([2, 2, 0, 0]);
  });

  it('1,3 gives (2,1) and (1,0)', () => {
    expect(scoreRound(teamResult([0, 2, 1, 3]))).toEqual([2, 1, 1, 0]);
  });

  it('1,4 gives everyone 1', () => {
    expect(scoreRound(teamResult([0, 2, 3, 1]))).toEqual([1, 1, 1, 1]);
  });
});

describe('solo scoring', () => {
  it('solo 1st: (4) vs (0,0,0)', () => {
    expect(scoreRound(soloResult(0, 1))).toEqual([4, 0, 0, 0]);
  });

  it('solo 2nd: (3) vs (2,0,0)', () => {
    expect(scoreRound(soloResult(0, 2))).toEqual([3, 2, 0, 0]);
  });

  it('solo 3rd: (1) vs (2,2,0)', () => {
    expect(scoreRound(soloResult(0, 3))).toEqual([1, 2, 2, 0]);
  });

  it('solo 4th: (0) vs (2,2,2)', () => {
    expect(scoreRound(soloResult(0, 4))).toEqual([0, 2, 2, 2]);
  });
});

describe('rankByScore', () => {
  it('sorts by score and shares rank on ties', () => {
    const standings = rankByScore([10, 10, 8, 5]);
    expect(standings.map((entry) => `${entry.seat}:${entry.score}:${entry.rank}`))
      .toEqual(['0:10:1', '1:10:1', '2:8:3', '3:5:4']);
  });

  it('all equal scores share rank 1', () => {
    expect(rankByScore([5, 5, 5, 5]).map((entry) => entry.rank))
      .toEqual([1, 1, 1, 1]);
  });
});
