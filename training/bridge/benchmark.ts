/**
 * 模型 vs 启发式基线的强度基准。
 *
 * 对局逻辑全部走 harness.ts（与 duel.ts 共用），保证三种口径
 * 「模型 vs 启发式」「模型 A vs 模型 B」「搜索自博弈」完全一致。
 */

import type { Seat } from '../../src/game/index.ts';
import { ModelClient } from './modelClient.ts';
import { playHarnessGame, type SearchConfig } from './harness.ts';

let modelErrors = 0;

function arg(name: string, fallback: string): string {
  const index = process.argv.indexOf(`--${name}`);
  if (index < 0) return fallback;
  return process.argv[index + 1] ?? fallback;
}

async function main(): Promise<void> {
  const modelUrl = arg('model-url', 'http://127.0.0.1:8766/predict');
  const client = new ModelClient(modelUrl);
  const games = Math.max(1, Number(arg('games', '8')));
  const target = Math.max(1, Number(arg('target', '5')));
  const maxRounds = Math.max(1, Number(arg('max-rounds', '8')));
  const seed = Math.max(1, Number(arg('seed', '1')));

  const searchRollouts = Math.max(0, Number(arg('search-rollouts', '0')));
  const search: SearchConfig | null = searchRollouts > 0
    ? {
      rollouts: searchRollouts,
      topK: Math.max(2, Number(arg('search-topk', '6'))),
      priorWeight: Number(arg('search-prior', '0.15')),
      maxActions: Math.max(2, Number(arg('search-max-actions', '24'))),
    }
    : null;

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
