/**
 * Heuristic-only control run for the strength benchmark.
 *
 * Plays the same games as training/bridge/benchmark.ts, but the designated
 * "model" seat is played by the heuristic AI instead of the trained model.
 * The result is the baseline the trained model has to beat.
 */

import { AiPlayer } from '../../src/ai/AiPlayer.ts';
import {
  applyGameAction,
  createGame,
  rankByScore,
  type GameAction,
  type GameState,
  type Seat,
} from '../../src/game/index.ts';
import {
  ACTION_TYPE,
  canReveal,
  findActionIndex,
  toGameAction,
  type BridgeAction,
  type BridgePhase,
} from './legalActions.ts';
import { buildObservation } from './observation.ts';

function actionKey(type: number, cards: readonly string[] = []): string {
  return `${type}:${[...cards].sort().join(',')}`;
}

function resolveIndex(
  actions: readonly BridgeAction[],
  key: string,
): number {
  const index = findActionIndex(actions, key);
  return index >= 0 ? index : 0;
}

function heuristicIndex(
  game: GameState,
  seat: Seat,
  phase: BridgePhase,
  actions: readonly BridgeAction[],
): number {
  const ai = new AiPlayer(seat);
  if (phase === 'play') {
    const decision = ai.choosePlay(game.round!);
    if (!decision) return 0;
    if ('pass' in decision) {
      return resolveIndex(actions, actionKey(ACTION_TYPE.PASS));
    }
    return resolveIndex(
      actions,
      actionKey(ACTION_TYPE.PLAY, decision.play.cards),
    );
  }
  if (phase === 'return') {
    const cards = ai.chooseReturn(game);
    return cards
      ? resolveIndex(actions, actionKey(ACTION_TYPE.RETURN, cards))
      : 0;
  }
  if (phase === 'pick') {
    const card = ai.choosePick(game);
    return card
      ? resolveIndex(actions, actionKey(ACTION_TYPE.PICK, [card]))
      : 0;
  }
  return ai.shouldRevealSolo(game)
    ? resolveIndex(actions, actionKey(ACTION_TYPE.REVEAL))
    : resolveIndex(actions, actionKey(ACTION_TYPE.DECLINE_REVEAL));
}

function actorFor(game: GameState): Seat | null {
  if (game.phase === 'playing') return game.round?.turn ?? null;
  if (game.phase === 'returning' && game.inter) {
    const entry = Object.entries(game.inter.pendingReturn)
      .find(([, count]) => count > 0);
    return entry ? Number(entry[0]) as Seat : null;
  }
  if (game.phase === 'picking' && game.inter) {
    return game.inter.pickSequence[game.inter.pickIndex] ?? null;
  }
  return null;
}

function phaseFor(game: GameState): BridgePhase | null {
  if (game.phase === 'playing') return 'play';
  if (game.phase === 'returning') return 'return';
  if (game.phase === 'picking') return 'pick';
  return null;
}

function applyOrThrow(game: GameState, action: GameAction): GameState {
  const result = applyGameAction(game, action);
  if (!result.ok) throw new Error(`benchmark action failed: ${result.error}`);
  return result.state;
}

function arg(name: string, fallback: string): string {
  const index = process.argv.indexOf(`--${name}`);
  if (index < 0) return fallback;
  return process.argv[index + 1] ?? fallback;
}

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
  const games = Math.max(1, Number(arg('games', '8')));
  const target = Math.max(1, Number(arg('target', '5')));
  const maxRounds = Math.max(1, Number(arg('max-rounds', '8')));
  const seed = Math.max(1, Number(arg('seed', '1')));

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
