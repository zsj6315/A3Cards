/**
 * 对局循环里的纯函数工具。
 *
 * 对局状态机（谁该出牌、当前是什么阶段、动作怎么落到状态上）在
 * heuristicBaseline.ts、harness.ts、searchSelfplay.ts 里各写了一份。三份实现
 * 必须完全一致，否则「基线对局」「基准对局」「数据生成对局」就不是同一个游戏，
 * 强度对比也就失去意义。因此只保留一份。
 */

import {
  applyGameAction,
  type GameAction,
  type GameState,
  type Seat,
} from '../../src/game/index.ts';
import type { BridgePhase } from './legalActions.ts';

/** 当前该行动（或揭示）的座位。 */
export function actorFor(game: GameState): Seat | null {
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

/** 当前阶段对应的桥接阶段。 */
export function phaseFor(game: GameState): BridgePhase | null {
  if (game.phase === 'playing') return 'play';
  if (game.phase === 'returning') return 'return';
  if (game.phase === 'picking') return 'pick';
  return null;
}

/** 施加动作；失败时抛出带上下文的错误。 */
export function applyOrThrow(
  game: GameState,
  action: GameAction,
  label = 'game',
): GameState {
  const result = applyGameAction(game, action);
  if (!result.ok) throw new Error(`${label} action failed: ${result.error}`);
  return result.state;
}
