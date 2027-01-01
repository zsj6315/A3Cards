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
import { playHarnessGame, type SearchConfig } from './harness.ts';

function arg(name: string, fallback: string): string {
  const index = process.argv.indexOf(`--${name}`);
  if (index < 0) return fallback;
  return process.argv[index + 1] ?? fallback;
}

function searchConfig(prefix: string): SearchConfig | null {
  const rollouts = Math.max(0, Number(arg(`${prefix}-rollouts`, '0')));
  if (rollouts <= 0) return null;
  return {
    rollouts,
    topK: Math.max(2, Number(arg(`${prefix}-topk`, '6'))),
    priorWeight: Number(arg(`${prefix}-prior`, '0.15')),
    maxActions: Math.max(2, Number(arg(`${prefix}-max-actions`, '24'))),
  };
}

async function main(): Promise<void> {
  const urlA = arg('model-a-url', 'http://127.0.0.1:8777/predict');
  const urlB = arg('model-b-url', 'http://127.0.0.1:8778/predict');
  const games = Math.max(1, Number(arg('games', '8')));
  const target = Math.max(1, Number(arg('target', '5')));
  const maxRounds = Math.max(1, Number(arg('max-rounds', '4')));
  const seed = Math.max(1, Number(arg('seed', '1')));
  const searchA = searchConfig('search-a');
  const searchB = searchConfig('search-b');

  const clientA = new ModelClient(urlA);
  const clientB = new ModelClient(urlB);

  const ranksA: number[] = [];
  const ranksB: number[] = [];
  const scoreDiffs: number[] = [];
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
