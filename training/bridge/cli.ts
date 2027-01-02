/**
 * 共享的命令行解析与推理侧搜索超参。
 *
 * 搜索超参（rollouts / topK / priorWeight / maxActions）此前在 benchmark.ts、
 * duel.ts、compare_models.py、run_strength_suite.py 各写一份，改一处就要改四处，
 * 很容易出现「文档里是 6/6/0.15/24、脚本里是别的值」这种口径漂移。现在唯一的
 * 事实来源是 training/configs/search.defaults.json，TypeScript 与 Python 两侧
 * 都从那里读。
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

export interface SearchConfig {
  readonly rollouts: number;
  readonly topK: number;
  readonly priorWeight: number;
  readonly maxActions: number;
}

const here = path.dirname(fileURLToPath(import.meta.url));
const defaultsPath = path.resolve(here, '..', 'configs', 'search.defaults.json');

/** 文档与评估口径使用的搜索超参。 */
export const SEARCH_DEFAULTS: SearchConfig = JSON.parse(
  fs.readFileSync(defaultsPath, 'utf8'),
) as SearchConfig;

/**
 * `--<prefix>-rollouts` 的默认值。
 *
 * 0 表示不启用推理侧搜索：普通基准跑的是纯策略网络，只有显式打开搜索才走
 * rollout 评估。
 */
export const SEARCH_ROLLOUTS_DISABLED = 0;

/** 读取 `--<name>` 参数，缺省时返回 fallback。 */
export function arg(name: string, fallback: string): string {
  const index = process.argv.indexOf(`--${name}`);
  if (index < 0) return fallback;
  return process.argv[index + 1] ?? fallback;
}

/** 读取 `--<name>` 数值参数；不是有限数值时报错而不是静默用 NaN。 */
export function numArg(name: string, fallback: number): number {
  const raw = arg(name, String(fallback));
  const value = Number(raw);
  if (!Number.isFinite(value)) {
    throw new Error(`--${name} must be a number, got ${JSON.stringify(raw)}`);
  }
  return value;
}

/**
 * 解析一组带前缀的搜索参数（`--search-*` / `--search-a-*` / `--search-b-*`）。
 *
 * rollouts 为 0 时返回 null，表示这侧不启用推理侧搜索。
 */
export function searchConfig(prefix: string): SearchConfig | null {
  const rollouts = Math.max(
    0,
    numArg(`${prefix}-rollouts`, SEARCH_ROLLOUTS_DISABLED),
  );
  if (rollouts <= 0) return null;
  return {
    rollouts,
    topK: Math.max(2, numArg(`${prefix}-topk`, SEARCH_DEFAULTS.topK)),
    priorWeight: numArg(`${prefix}-prior`, SEARCH_DEFAULTS.priorWeight),
    maxActions: Math.max(
      2,
      numArg(`${prefix}-max-actions`, SEARCH_DEFAULTS.maxActions),
    ),
  };
}
