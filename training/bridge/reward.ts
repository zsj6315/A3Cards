import { type GameState, type Seat } from '../../src/game/index.ts';
import { structureScore } from './legalActions.ts';

function clamp(value: number, low: number, high: number): number {
  return Math.max(low, Math.min(high, value));
}

/**
 * Dense heuristic position value for reward shaping.
 *
 * This is only a training label. It is not exposed to the model as a hidden
 * observation and it never reads hidden opponents' hands.
 */
export function positionValue(
  game: GameState,
  seat: Seat,
  sideSeats: readonly Seat[],
): number {
  const round = game.round;
  if (!round) return 0;

  const player = round.players[seat];
  const hand = player.hand;
  const side: readonly Seat[] = sideSeats.length > 0 ? sideSeats : [seat];
  const opponents = ([0, 1, 2, 3] as Seat[])
    .filter((current) => !side.includes(current));

  const selfCards = hand.length / 13;
  const controls = hand.filter((card) => card.rank === '2' || card.rank === '3').length / 4;
  const structure = clamp(structureScore(hand) / 80, -1, 1);
  const teamCards = side.reduce<number>(
    (sum, current: Seat) => sum + round.players[current].hand.length,
    0,
  ) / (13 * side.length);
  const opponentMin = opponents.length > 0
    ? Math.min(...opponents.map((current) => round.players[current].hand.length)) / 13
    : 0;
  const finished = side.filter((current) => round.players[current].finished).length
    / side.length;

  return (
    0.30 * (1 - selfCards)
    + 0.15 * (1 - teamCards)
    + 0.15 * controls
    + 0.20 * structure
    + 0.10 * (1 - opponentMin)
    + 0.10 * finished
  );
}

export function stepReward(
  before: number,
  after: number,
): number {
  // Position deltas are small per action; scale so the reward head sees a
  // useful range while staying inside tanh's [-1, 1].
  return clamp((after - before) * 4, -1, 1);
}
