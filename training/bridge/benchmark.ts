/**
 * 模型 vs 启发式基线的强度基准。
 *
 * 对局逻辑全部走 harness.ts（与 duel.ts 共用），保证三种口径
 * 「模型 vs 启发式」「模型 A vs 模型 B」「搜索自博弈」完全一致。
 */

import type { Seat } from '../../src/game/index.ts';
import { ModelClient } from './modelClient.ts';
import { playHarnessGame } from './harness.ts';
import { arg, numArg, searchConfig } from './cli.ts';

let modelErrors = 0;

async function main(): Promise<void> {
  const modelUrl = arg('model-url', 'http://127.0.0.1:8766/predict');
  const client = new ModelClient(modelUrl);
  const games = Math.max(1, numArg('games', 8));
  const target = Math.max(1, numArg('target', 5));
  const maxRounds = Math.max(1, numArg('max-rounds', 8));
  const seed = Math.max(1, numArg('seed', 1));

  const search = searchConfig('search');

  let wins = 0;
  let top2 = 0;
  let rankSum = 0;
  let scoreDiffSum = 0;
  let modelMs = 0;
  let searchMs = 0;
  let decisions = 0;
  const ranks: number[] = [];
  const scoreDiffs: number[] = [];

  for (let gameIndex = 0; gameIndex < games; gameIndex += 1) {
    const modelSeat = (gameIndex % 4) as Seat;
    const models = new Map<Seat, ModelClient>([[modelSeat, client]]);
    let outcome;
    try {
      outcome = await playHarnessGame({
        target,
        maxRounds,
        seed: seed + gameIndex * 101,
        search,
        models,
      });
    } catch (error) {
      modelErrors += 1;
      throw error;
    }
    const rank = outcome.ranks[modelSeat];
    const otherScores = ([0, 1, 2, 3] as Seat[])
      .filter((seat) => seat !== modelSeat)
      .map((seat) => outcome.scores[seat]);
    const scoreDiff = outcome.scores[modelSeat] - Math.max(...otherScores);
    wins += rank === 1 ? 1 : 0;
    top2 += rank <= 2 ? 1 : 0;
    rankSum += rank;
    scoreDiffSum += scoreDiff;
    modelMs += outcome.timing.modelMs;
    searchMs += outcome.timing.searchMs;
    decisions += outcome.timing.decisions;
    ranks.push(rank);
    scoreDiffs.push(scoreDiff);
    console.error(
      `[benchmark] game ${gameIndex + 1}/${games} seat=${modelSeat} `
      + `rank=${rank} scoreDiff=${scoreDiff.toFixed(2)}`,
    );
  }

  const payload = {
    games,
    wins,
    win_rate: wins / games,
    top2_rate: top2 / games,
    avg_rank: rankSum / games,
    avg_score_diff: scoreDiffSum / games,
    model_errors: modelErrors,
    model_url: modelUrl,
    seed,
    target,
    max_rounds: maxRounds,
    search,
    timing: {
      decisions,
      model_ms: modelMs,
      search_ms: searchMs,
      model_ms_per_decision: decisions > 0 ? modelMs / decisions : 0,
      search_ms_per_decision: decisions > 0 ? searchMs / decisions : 0,
    },
    ranks,
    score_diffs: scoreDiffs,
  };
  console.log(JSON.stringify(payload));
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
