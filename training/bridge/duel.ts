/**
 * 模型 vs 模型的直接配对：两个模型坐同桌，其余座位走启发式。
 *
 * 与 benchmark.ts 的区别：基准不是「全启发式」，而是另一个模型。这样才能回答
 * 「M2 是否真的比 M1 强」——只跟启发式比无法区分「更强」与「只是没那么弱」。
 *
 * 座位安排：第 i 局 A 坐 i%4，B 坐 (i+1)%4，四局覆盖全部有序座位对。
 */

import type { Seat } from '../../src/game/index.ts';
import { ModelClient } from './modelClient.ts';
import { playHarnessGame } from './harness.ts';
import { arg, numArg, searchConfig, type SearchConfig } from './cli.ts';

async function main(): Promise<void> {
  const urlA = arg('model-a-url', 'http://127.0.0.1:8777/predict');
  const urlB = arg('model-b-url', 'http://127.0.0.1:8778/predict');
  const games = Math.max(1, numArg('games', 8));
  const target = Math.max(1, numArg('target', 5));
  const maxRounds = Math.max(1, numArg('max-rounds', 4));
  const seed = Math.max(1, numArg('seed', 1));
  // 座位安排是 A 坐 i%4、B 坐 (i+1)%4，只有局数是 4 的倍数时两种模型才各自
  // 覆盖全部四个座位；否则结论里带着座位偏置，所以直接拒绝。
  if (games % 4 !== 0) {
    throw new Error(
      `--games must be a multiple of 4 so that both models play every seat, got ${games}`,
    );
  }
  const searchA = searchConfig('search-a');
  const searchB = searchConfig('search-b');

  const clientA = new ModelClient(urlA);
  const clientB = new ModelClient(urlB);

  const ranksA: number[] = [];
  const ranksB: number[] = [];
  const scoreDiffs: number[] = [];
  const timingA = { modelMs: 0, searchMs: 0, decisions: 0 };
  const timingB = { modelMs: 0, searchMs: 0, decisions: 0 };
  let modelMs = 0;
  let searchMs = 0;
  let decisions = 0;

  for (let gameIndex = 0; gameIndex < games; gameIndex += 1) {
    const seatA = (gameIndex % 4) as Seat;
    const seatB = ((gameIndex + 1) % 4) as Seat;
    const models = new Map<Seat, ModelClient>([
      [seatA, clientA],
      [seatB, clientB],
    ]);
    const searchBySeat = new Map<Seat, SearchConfig>();
    if (searchA) searchBySeat.set(seatA, searchA);
    if (searchB) searchBySeat.set(seatB, searchB);
    const outcome = await playHarnessGame({
      target,
      maxRounds,
      seed: seed + gameIndex * 101,
      search: null,
      searchBySeat,
      models,
    });
    modelMs += outcome.timing.modelMs;
    searchMs += outcome.timing.searchMs;
    decisions += outcome.timing.decisions;
    // 耗时按座位归属：A、B 都是模型，合并统计看不出是谁慢。
    const seatTimingA = outcome.timingBySeat.get(seatA);
    const seatTimingB = outcome.timingBySeat.get(seatB);
    if (seatTimingA) {
      timingA.modelMs += seatTimingA.modelMs;
      timingA.searchMs += seatTimingA.searchMs;
      timingA.decisions += seatTimingA.decisions;
    }
    if (seatTimingB) {
      timingB.modelMs += seatTimingB.modelMs;
      timingB.searchMs += seatTimingB.searchMs;
      timingB.decisions += seatTimingB.decisions;
    }
    ranksA.push(outcome.ranks[seatA]);
    ranksB.push(outcome.ranks[seatB]);
    scoreDiffs.push(outcome.scores[seatA] - outcome.scores[seatB]);
    console.error(
      `[duel] game ${gameIndex + 1}/${games} seatA=${seatA} seatB=${seatB} `
      + `rankA=${outcome.ranks[seatA]} rankB=${outcome.ranks[seatB]} `
      + `scoreDiff=${(outcome.scores[seatA] - outcome.scores[seatB]).toFixed(2)}`,
    );
  }

  console.log(JSON.stringify({
    games,
    model_a_url: urlA,
    model_b_url: urlB,
    search_a: searchA,
    search_b: searchB,
    seed,
    target,
    max_rounds: maxRounds,
    timing: {
      decisions,
      model_ms: modelMs,
      search_ms: searchMs,
      model_ms_per_decision: decisions > 0 ? modelMs / decisions : 0,
      search_ms_per_decision: decisions > 0 ? searchMs / decisions : 0,
      a: {
        decisions: timingA.decisions,
        model_ms: timingA.modelMs,
        search_ms: timingA.searchMs,
        model_ms_per_decision: timingA.decisions > 0
          ? timingA.modelMs / timingA.decisions
          : 0,
        search_ms_per_decision: timingA.decisions > 0
          ? timingA.searchMs / timingA.decisions
          : 0,
      },
      b: {
        decisions: timingB.decisions,
        model_ms: timingB.modelMs,
        search_ms: timingB.searchMs,
        model_ms_per_decision: timingB.decisions > 0
          ? timingB.modelMs / timingB.decisions
          : 0,
        search_ms_per_decision: timingB.decisions > 0
          ? timingB.searchMs / timingB.decisions
          : 0,
      },
    },
    ranks_a: ranksA,
    ranks_b: ranksB,
    score_diffs: scoreDiffs,
  }));
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
