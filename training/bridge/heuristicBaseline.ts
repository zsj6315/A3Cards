/**
 * Heuristic-only control run for the strength benchmark.
 *
 * Plays the same games as training/bridge/benchmark.ts, but the designated
 * "model" seat is played by the heuristic AI instead of the trained model.
 * The result is the baseline the trained model has to beat.
 */

import {
  createGame,
  rankByScore,
  type Seat,
} from '../../src/game/index.ts';
import {
  ACTION_TYPE,
  canReveal,
  toGameAction,
} from './legalActions.ts';
import { buildObservation } from './observation.ts';
import { heuristicIndex } from './teacher.ts';
import { actorFor, applyOrThrow, phaseFor } from './gameLoop.ts';
import { numArg } from './cli.ts';

function runGame(
  gameIndex: number,
  trackedSeat: Seat,
  target: number,
  maxRounds: number,
  seed: number,
): { rank: number; scoreDiff: number } {
  let game = applyOrThrow(
    createGame({ target, seed: seed + gameIndex * 101 }),
    { type: 'START_ROUND' },
    'benchmark',
  );
  let revealConsidered = false;
  let roundsStarted = 1;
  let steps = 0;

  while (game.phase !== 'matchOver' && steps < 5000) {
    steps += 1;

    if (game.phase === 'lobby') {
      game = applyOrThrow(game, { type: 'START_ROUND' });
      revealConsidered = false;
      roundsStarted += 1;
      continue;
    }

    if (game.phase === 'roundOver') {
      if (roundsStarted >= maxRounds) break;
      game = applyOrThrow(game, { type: 'START_ROUND' });
      revealConsidered = false;
      roundsStarted += 1;
      continue;
    }

    const round = game.round;
    if (!round) break;

    if (
      !revealConsidered
      && round.teams.solo
      && round.teams.soloSeat !== undefined
      && !round.revealedSolo
      && canReveal(game, round.teams.soloSeat)
    ) {
      const soloSeat = round.teams.soloSeat;
      const observation = buildObservation(game, soloSeat, 'reveal');
      if (observation) {
        const index = heuristicIndex(game, soloSeat, 'reveal', observation.actions);
        const action = observation.actions[index] ?? observation.actions[0];
        if (action.type === ACTION_TYPE.REVEAL) {
          game = applyOrThrow(game, { type: 'REVEAL', player: soloSeat });
        }
      }
      revealConsidered = true;
      continue;
    }

    const seat = actorFor(game);
    const phase = phaseFor(game);
    if (seat === null || phase === null) break;
    const observation = buildObservation(game, seat, phase);
    if (!observation) break;
    const index = heuristicIndex(game, seat, phase, observation.actions);
    const action = observation.actions[index] ?? observation.actions[0];
    const gameAction = toGameAction(seat, action);
    if (!gameAction) break;
    game = applyOrThrow(game, gameAction);
  }

  const standings = rankByScore(game.scores);
  const trackedRank = standings.find((standing) => standing.seat === trackedSeat)?.rank ?? 4;
  const otherScores = ([0, 1, 2, 3] as Seat[])
    .filter((seat) => seat !== trackedSeat)
    .map((seat) => game.scores[seat]);
  return {
    rank: trackedRank,
    scoreDiff: game.scores[trackedSeat] - Math.max(...otherScores),
  };
}

function main(): void {
  const games = Math.max(1, numArg('games', 8));
  const target = Math.max(1, numArg('target', 5));
  const maxRounds = Math.max(1, numArg('max-rounds', 8));
  const seed = Math.max(1, numArg('seed', 1));

  let wins = 0;
  let top2 = 0;
  let rankSum = 0;
  let scoreDiffSum = 0;
  const ranks: number[] = [];
  const scoreDiffs: number[] = [];

  for (let gameIndex = 0; gameIndex < games; gameIndex += 1) {
    const trackedSeat = (gameIndex % 4) as Seat;
    const result = runGame(gameIndex, trackedSeat, target, maxRounds, seed);
    wins += result.rank === 1 ? 1 : 0;
    top2 += result.rank <= 2 ? 1 : 0;
    rankSum += result.rank;
    scoreDiffSum += result.scoreDiff;
    ranks.push(result.rank);
    scoreDiffs.push(result.scoreDiff);
    console.error(
      `[baseline] game ${gameIndex + 1}/${games} seat=${trackedSeat} `
      + `rank=${result.rank} scoreDiff=${result.scoreDiff.toFixed(2)}`,
    );
  }

  console.log(JSON.stringify({
    games,
    wins,
    win_rate: wins / games,
    top2_rate: top2 / games,
    avg_rank: rankSum / games,
    avg_score_diff: scoreDiffSum / games,
    source: 'heuristic',
    seed,
    target,
    max_rounds: maxRounds,
    ranks,
    score_diffs: scoreDiffs,
  }));
}

main();
