import type { RoundResult, Seat } from './round';

const SOLO_SCORES = [4, 3, 1, 0] as const;
const SOLO_OPPONENT_SCORES = [
  [0, 0, 0],
  [2, 0, 0],
  [2, 2, 0],
  [2, 2, 2],
] as const;

const TEAM_SCORES: Readonly<Record<
  '1,2' | '1,3' | '1,4',
  readonly [readonly [number, number], readonly [number, number]]
>> = {
  '1,2': [[2, 2], [0, 0]],
  '1,3': [[2, 1], [1, 0]],
  '1,4': [[1, 1], [1, 1]],
};

/** 返回按座位索引的 4 人本局得分。 */
export function scoreRound(result: RoundResult): number[] {
  const scores = [0, 0, 0, 0];
  const { places } = result;

  if (result.solo && result.soloSeat !== undefined && result.soloPlace !== undefined) {
    scores[result.soloSeat] = SOLO_SCORES[result.soloPlace - 1] ?? 0;
    const opponents = places.filter((seat) => seat !== result.soloSeat);
    const opponentScores = SOLO_OPPONENT_SCORES[result.soloPlace - 1] ?? [0, 0, 0];
    opponents.forEach((seat, index) => {
      scores[seat] = opponentScores[index] ?? 0;
    });
    return scores;
  }

  const firstSeat = places[0];
  const firstGroup = result.groups.find((group) => group.includes(firstSeat));
  const otherGroup = result.groups.find((group) => group !== firstGroup);
  if (!firstGroup || !otherGroup) {
    throw new Error('2v2 result is missing team groups');
  }

  const placesOf = (group: readonly Seat[]): number[] =>
    group.map((seat) => places.indexOf(seat) + 1).sort((a, b) => a - b);

  const firstPlaces = placesOf(firstGroup);
  const key = firstPlaces.join(',') as '1,2' | '1,3' | '1,4';
  const row = TEAM_SCORES[key];
  if (!row) throw new Error(`Unexpected 2v2 places: ${key}`);

  const assign = (group: readonly Seat[], values: readonly number[]): void => {
    const sorted = [...group].sort(
      (a, b) => places.indexOf(a) - places.indexOf(b),
    );
    sorted.forEach((seat, index) => {
      scores[seat] = values[index] ?? 0;
    });
  };

  assign(firstGroup, row[0]);
  assign(otherGroup, row[1]);
  return scores;
}

export interface Standing {
  readonly seat: Seat;
  readonly score: number;
  readonly rank: number;
}

/** 按累计分降序；同分同序，后一名次跳号（1,1,3）。 */
export function rankByScore(scores: readonly number[]): Standing[] {
  const entries = scores.map((score, seat) => ({
    seat: seat as Seat,
    score,
  }));
  entries.sort((a, b) => b.score - a.score || a.seat - b.seat);

  let previousScore: number | null = null;
  let previousRank = 0;
  return entries.map((entry, index) => {
    const rank = previousScore !== null && entry.score === previousScore
      ? previousRank
      : index + 1;
    previousScore = entry.score;
    previousRank = rank;
    return { ...entry, rank };
  });
}
