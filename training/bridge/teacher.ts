/**
 * 启发式教师的动作解析。
 *
 * 推理侧（harness.ts）与数据生成侧（searchSelfplay.ts）都要把「启发式教师在当前
 * 局面会选哪个合法动作」映射成动作下标。两边的口径必须逐字一致：蒸馏目标里的
 * 教师动作一旦和推理时的教师动作不是同一个，模型学到的就是另一个策略。因此
 * 实现只保留一份，两边都从这里取。
 */

import { AiPlayer } from '../../src/ai/AiPlayer.ts';
import type { GameState, Seat } from '../../src/game/index.ts';
import {
  ACTION_TYPE,
  findActionIndex,
  type BridgeAction,
  type BridgePhase,
} from './legalActions.ts';

export function actionKey(type: number, cards: readonly string[] = []): string {
  return `${type}:${[...cards].sort().join(',')}`;
}

export interface TeacherResolution {
  /** 教师动作在合法动作列表中的下标（找不到时回退到 0）。 */
  readonly index: number;
  /** true 表示教师动作没能在合法动作列表里找到，已回退到下标 0。 */
  readonly fallback: boolean;
}

/** 解析启发式教师在当前局面的动作。 */
export function resolveTeacherIndex(
  game: GameState,
  seat: Seat,
  phase: BridgePhase,
  actions: readonly BridgeAction[],
): TeacherResolution {
  const ai = new AiPlayer(seat);
  const resolve = (key: string): TeacherResolution => {
    const index = findActionIndex(actions, key);
    return index >= 0
      ? { index, fallback: false }
      : { index: 0, fallback: true };
  };

  if (phase === 'play') {
    const decision = ai.choosePlay(game.round!);
    if (!decision) return { index: 0, fallback: false };
    if ('pass' in decision) {
      return resolve(actionKey(ACTION_TYPE.PASS));
    }
    return resolve(actionKey(ACTION_TYPE.PLAY, decision.play.cards));
  }
  if (phase === 'return') {
    const cards = ai.chooseReturn(game);
    return cards
      ? resolve(actionKey(ACTION_TYPE.RETURN, cards))
      : { index: 0, fallback: false };
  }
  if (phase === 'pick') {
    const card = ai.choosePick(game);
    return card
      ? resolve(actionKey(ACTION_TYPE.PICK, [card]))
      : { index: 0, fallback: false };
  }
  if (phase === 'reveal') {
    return ai.shouldRevealSolo(game)
      ? resolve(actionKey(ACTION_TYPE.REVEAL))
      : resolve(actionKey(ACTION_TYPE.DECLINE_REVEAL));
  }
  return { index: 0, fallback: false };
}

/** 启发式教师的动作下标（找不到时回退到 0）。 */
export function heuristicIndex(
  game: GameState,
  seat: Seat,
  phase: BridgePhase,
  actions: readonly BridgeAction[],
): number {
  return resolveTeacherIndex(game, seat, phase, actions).index;
}
