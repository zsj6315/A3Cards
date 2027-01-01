/**
 * 推理侧搜索：模型策略给出候选，rollout 评估做最终选择。
 *
 * 纯策略网络即使模仿得很好，argmax 也会在约 15% 的决策上偏离教师；而 rollout
 * 改进（对候选动作取期望得分 argmax）在期望意义上不弱于 rollout 基础策略
 * （默认是启发式教师，也可以换成更强的模型）。两者结合既保留模型的先验，
 * 又用搜索纠正系统性偏差。
 *
 * 用法见 benchmark.ts 的 --search-* 参数。
 */

import type { GameState, Seat } from '../../src/game/index.ts';
import {
  ACTION_TYPE,
  selectActionsForModel,
  type BridgeAction,
  type BridgePhase,
} from './legalActions.ts';
import {
  evaluateInWorlds,
  sampleWorlds,
  teacherRolloutPolicy,
  type RolloutPolicy,
} from './rollout.ts';

export interface SearchPolicyOptions {
  readonly topK: number;
  readonly rollouts: number;
  readonly maxActions: number;
  /** 模型先验的权重：score = Q(a) + priorWeight * log(policy(a))。 */
  readonly priorWeight: number;
  readonly seed: number;
  /** rollout 基础策略，默认启发式教师。 */
  readonly rolloutPolicy?: RolloutPolicy;
}

export interface SearchDecision {
  readonly index: number;
  readonly candidates: readonly number[];
  readonly values: readonly (number | null)[];
  readonly priorIndex: number;
}

/** 取模型策略的前 K 个候选，并始终包含启发式教师的动作与过牌。 */
export function candidateIndices(
  actions: readonly BridgeAction[],
  policy: readonly number[],
  teacher: number,
  options: SearchPolicyOptions,
): number[] {
  const chosen = new Set<number>();
  if (teacher >= 0 && teacher < actions.length) chosen.add(teacher);
  const passIndex = actions.findIndex((action) => action.type === ACTION_TYPE.PASS);
  if (passIndex >= 0) chosen.add(passIndex);

  const ranked = policy
    .map((value, index) => ({ index, value }))
    .filter((entry) => !chosen.has(entry.index))
    .sort((a, b) => b.value - a.value || a.index - b.index);
  for (const entry of ranked) {
    if (chosen.size >= options.topK) break;
    chosen.add(entry.index);
  }
  return [...chosen];
}

/**
 * 在候选动作上做 rollout 评估并选择得分最高的动作。
 *
 * `policy` 必须与 `actions` 等长（调用方负责按 MODEL_ACTION_CAP 裁剪并映射回原始
 * 下标）。
 */
export async function searchChoose(
  game: GameState,
  seat: Seat,
  actions: readonly BridgeAction[],
  policy: readonly number[],
  teacher: number,
  options: SearchPolicyOptions,
): Promise<SearchDecision> {
  const priorIndex = policy.reduce(
    (best, value, index) => (value > policy[best] ? index : best),
    0,
  );

  if (!game.round || actions.length < 2 || actions.length > options.maxActions) {
    return { index: priorIndex, candidates: [priorIndex], values: [null], priorIndex };
  }

  const candidates = candidateIndices(actions, policy, teacher, options);
  if (candidates.length < 2) {
    return { index: priorIndex, candidates, values: [], priorIndex };
  }

  let seed = options.seed >>> 0;
  const rng = (): number => {
    seed = (seed + 0x6d2b79f5) >>> 0;
    let t = seed;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };

  const values: (number | null)[] = [];
  let bestIndex = priorIndex;
  let bestScore = Number.NEGATIVE_INFINITY;

  // 所有候选共享同一批确定化世界（common random numbers），Q 差值方差更小。
  const worlds = sampleWorlds(game, seat, options.rollouts, rng);
  if (worlds.length === 0) {
    return { index: priorIndex, candidates, values, priorIndex };
  }

  const makeRolloutPolicy = options.rolloutPolicy
    ? () => options.rolloutPolicy as RolloutPolicy
    : () => teacherRolloutPolicy;
  for (const index of candidates) {
    const mean = await evaluateInWorlds(worlds, seat, actions[index], makeRolloutPolicy);
    values.push(mean);

    const prior = Math.log(Math.max(1e-9, policy[index] ?? 0));
    const score = (mean ?? Number.NEGATIVE_INFINITY) + options.priorWeight * prior;
    if (score > bestScore) {
      bestScore = score;
      bestIndex = index;
    }
  }

  return { index: bestIndex, candidates, values, priorIndex };
}

/** 供 harness 使用：把动作裁剪到模型可承受的规模。 */
export function prepareModelActions(actions: readonly BridgeAction[]): {
  readonly subset: BridgeAction[];
  readonly indexMap: number[];
} {
  return selectActionsForModel(actions);
}

export function isSearchPhase(game: GameState, phase: BridgePhase): boolean {
  return phase === 'play' && game.round !== null && game.round.phase === 'playing';
}
