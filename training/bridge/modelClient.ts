/**
 * 模型服务的共享 HTTP 客户端。
 *
 * 强度评估（benchmark.ts）与搜索改进数据生成（searchSelfplay.ts）都要向同一个
 * /predict 服务提问，这里把请求格式、动作裁剪与 argmax 提取集中在一处，避免两边
 * 的口径漂移。
 */

import {
  MODEL_ACTION_CAP,
  selectActionsForModel,
  type BridgeAction,
} from './legalActions.ts';
import type { BridgeObservation } from './observation.ts';

export interface ModelPrediction {
  /** 实际发给模型的合法动作子集。 */
  readonly subset: BridgeAction[];
  /** subset[i] 在原始合法动作列表中的下标。 */
  readonly indexMap: number[];
  /** 与 subset 等长的策略概率。 */
  readonly policy: number[];
  readonly valueTeam: number;
  readonly valueScore: number;
}

export interface PredictOptions {
  /** 必须保留在子集里的动作下标（例如启发式教师的动作）。 */
  readonly mustInclude?: number;
  /** 动作上限，超出时按代理分数裁剪。 */
  readonly cap?: number;
  /** 网络错误时的重试次数。 */
  readonly retries?: number;
}

export class ModelClient {
  private readonly url: string;

  constructor(url: string) {
    this.url = url;
  }

  get endpoint(): string {
    return this.url;
  }

  async predict(
    observation: BridgeObservation,
    options: PredictOptions = {},
  ): Promise<ModelPrediction> {
    const cap = options.cap ?? MODEL_ACTION_CAP;
    const retries = options.retries ?? 2;
    const { subset, indexMap } = selectActionsForModel(
      observation.actions,
      cap,
      options.mustInclude ?? -1,
    );

    const body = JSON.stringify({
      phase: observation.phase,
      global: observation.global,
      cards: observation.cards,
      players: observation.players,
      actions: subset.map((action) => ({
        type: action.type,
        cards: action.cards,
        feats: action.feats,
        legal: action.legal,
      })),
    });

    let payload: {
      policy?: number[];
      value_team?: number;
      value_score?: number;
    } | null = null;
    let lastError: unknown = null;
    for (let attempt = 0; attempt <= retries; attempt += 1) {
      try {
        const response = await fetch(this.url, {
          method: 'POST',
          headers: { 'content-type': 'application/json' },
          body,
        });
        if (!response.ok) {
          throw new Error(
            `model server HTTP ${response.status}: ${await response.text()}`,
          );
        }
        payload = await response.json() as typeof payload;
        lastError = null;
        break;
      } catch (error) {
        lastError = error;
        await new Promise((resolve) => setTimeout(resolve, 200 * (attempt + 1)));
      }
    }
    if (payload === null) {
      throw lastError instanceof Error
        ? lastError
        : new Error(`model request failed: ${String(lastError)}`);
    }

    const policy = payload.policy;
    if (!Array.isArray(policy) || policy.length !== subset.length) {
      throw new Error(
        `model policy length mismatch: got ${policy?.length}, expected ${subset.length}`,
      );
    }

    return {
      subset,
      indexMap,
      policy: policy.map((value) => Number(value)),
      valueTeam: Number(payload.value_team ?? 0),
      valueScore: Number(payload.value_score ?? 0),
    };
  }

  /** 取策略概率最高的合法动作，返回它在原始合法动作列表中的下标。 */
  async bestIndex(
    observation: BridgeObservation,
    options: PredictOptions = {},
  ): Promise<number> {
    const prediction = await this.predict(observation, options);
    const local = policyArgmax(prediction.policy, prediction.subset);
    return prediction.indexMap[local] ?? 0;
  }
}

/** 取概率最高的合法动作在子集中的下标。 */
export function policyArgmax(
  policy: readonly number[],
  subset: readonly BridgeAction[],
): number {
  let bestIndex = -1;
  let bestValue = Number.NEGATIVE_INFINITY;
  for (let index = 0; index < policy.length; index += 1) {
    if (!subset[index]?.legal) continue;
    const value = policy[index];
    if (Number.isFinite(value) && value > bestValue) {
      bestValue = value;
      bestIndex = index;
    }
  }
  return bestIndex >= 0 ? bestIndex : 0;
}
