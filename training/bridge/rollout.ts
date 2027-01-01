/**
 * 确定化 + 启发式 rollout：搜索改进与推理侧搜索共用的评估核心。
 *
 * - 确定化只用公开信息（自己的手牌 + 已出牌历史）重排未知牌，并按公开信息推断
 *   ♠A/♠3 的持有者来重建队伍，因此评估不会依赖模型看不到的隐藏信息。
 * - rollout 策略就是启发式教师（AiPlayer），所以「对候选动作取 argmax 期望得分」
 *   在期望意义上不弱于教师。
 */

import { AiPlayer } from '../../src/ai/AiPlayer.ts';
import {
  DECK,
  mulberry32,
  pass as passRound,
  play as playRound,
  scoreRound,
  shuffle,
  type Card,
  type RoundState,
  type Seat,
  type Teams,
} from '../../src/game/index.ts';
import { ACTION_TYPE, type BridgeAction } from './legalActions.ts';

const SEATS: readonly Seat[] = [0, 1, 2, 3];
const AI_PLAYERS = SEATS.map((seat) => new AiPlayer(seat));

export const rolloutStats = {
  rollouts: 0,
  aborted: 0,
};

export function publicIdentityHolders(
  round: RoundState,
  seat: Seat,
): Map<string, Seat> {
  const holders = new Map<string, Seat>();
  for (const card of round.players[seat].hand) {
    if (card.id === 'S-A' || card.id === 'S-3') holders.set(card.id, seat);
  }
  for (const record of round.history) {
    for (const card of record.cards) {
      if (card.id === 'S-A' || card.id === 'S-3') holders.set(card.id, record.player);
    }
  }
  return holders;
}

export function teamsFromHolders(holders: ReadonlyMap<string, Seat>): Teams | null {
  const ace = holders.get('S-A');
  const three = holders.get('S-3');
  if (ace === undefined || three === undefined) return null;
  if (ace === three) {
    return {
      solo: true,
      soloSeat: ace,
      groups: [[ace], SEATS.filter((current) => current !== ace)],
    };
  }
  const first: Seat[] = [ace, three];
  return {
    solo: false,
    groups: [first, SEATS.filter((current) => !first.includes(current))],
  };
}

export function determinize(
  round: RoundState,
  seat: Seat,
  rng: () => number,
): RoundState | null {
  const known = new Set<string>();
  for (const card of round.players[seat].hand) known.add(card.id);
  for (const record of round.history) {
    for (const card of record.cards) known.add(card.id);
  }

  const pool = shuffle(DECK.filter((card) => !known.has(card.id)), rng);
  const hands: Card[][] = [[], [], [], []];
  hands[seat] = [...round.players[seat].hand];

  let cursor = 0;
  for (const other of SEATS) {
    if (other === seat) continue;
    const size = round.players[other].hand.length;
    if (cursor + size > pool.length) return null;
    hands[other] = pool.slice(cursor, cursor + size);
    cursor += size;
  }
  if (cursor !== pool.length) return null;

  const holders = publicIdentityHolders(round, seat);
  for (const current of SEATS) {
    for (const card of hands[current]) {
      if (card.id === 'S-A' || card.id === 'S-3') holders.set(card.id, current);
    }
  }
  const teams = teamsFromHolders(holders);
  if (!teams) return null;

  return {
    ...round,
    players: round.players.map((player, index) => ({
      ...player,
      hand: hands[index],
    })),
    teams,
  };
}

/** 在一个已经确定化的世界里执行候选动作并用启发式策略打到本局结束。 */
export function rolloutInWorld(
  world: RoundState,
  seat: Seat,
  action: BridgeAction,
): number | null {
  const applied = action.type === ACTION_TYPE.PASS
    ? passRound(world, seat)
    : playRound(world, seat, action.cards);
  if (!applied.ok) return null;

  let state = applied.state;
  let guard = 0;
  while (state.phase === 'playing' && guard < 400) {
    guard += 1;
    const actor = state.turn;
    const decision = AI_PLAYERS[actor].choosePlay(state);
    if (!decision) return null;
    const next = 'pass' in decision
      ? passRound(state, actor)
      : playRound(state, actor, decision.play.cards);
    if (!next.ok) return null;
    state = next.state;
  }

  if (!state.result) return null;
  return scoreRound(state.result)[seat];
}

/** 在一个确定化世界里执行候选动作并用启发式策略打到本局结束，返回本座位得分。 */
export function rolloutValue(
  round: RoundState,
  seat: Seat,
  action: BridgeAction,
  rng: () => number,
): number | null {
  rolloutStats.rollouts += 1;
  const world = determinize(round, seat, rng);
  if (!world) {
    rolloutStats.aborted += 1;
    return null;
  }
  const value = rolloutInWorld(world, seat, action);
  if (value === null) rolloutStats.aborted += 1;
  return value;
}

/**
 * 采样若干确定化世界，供所有候选动作共享（common random numbers）。
 *
 * 候选之间用同一批世界评估，Q 差值的方差大幅下降，同样的 rollout 预算下
 * 比较更可靠。
 */
export function sampleWorlds(
  round: RoundState,
  seat: Seat,
  count: number,
  rng: () => number,
): RoundState[] {
  const worlds: RoundState[] = [];
  for (let index = 0; index < count; index += 1) {
    const world = determinize(round, seat, rng);
    if (world) worlds.push(world);
  }
  return worlds;
}

/** 在共享世界上评估一个候选动作的平均得分。 */
export function evaluateInWorlds(
  worlds: readonly RoundState[],
  seat: Seat,
  action: BridgeAction,
): number | null {
  let sum = 0;
  let seen = 0;
  for (const world of worlds) {
    rolloutStats.rollouts += 1;
    const value = rolloutInWorld(world, seat, action);
    if (value === null) {
      rolloutStats.aborted += 1;
      continue;
    }
    sum += value;
    seen += 1;
  }
  return seen > 0 ? sum / seen : null;
}

export function makeRng(seed: number): () => number {
  return mulberry32(seed * 2654435761);
}
