/**
 * 确定化 + rollout：搜索改进与推理侧搜索共用的评估核心。
 *
 * - 确定化只用公开信息（自己的手牌 + 已出牌历史）重排未知牌，并按公开信息推断
 *   ♠A/♠3 的持有者来重建队伍，因此评估不会依赖模型看不到的隐藏信息。
 * - rollout 的基础策略是可插拔的：默认是启发式教师（AiPlayer），也可以换成策略
 *   网络。基础策略越强，「对候选动作取 argmax 期望得分」的改进下界越高，这是
 *   策略迭代（用 M1 教 M2）的主要增益通道之一。
 * - 世界里保留了真实对局的分数、轮次等上下文，只有手牌被重排，因此模型在 rollout
 *   里看到的观测分布与真实对局一致。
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
  type GameState,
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

/** 一个确定化世界：真实对局上下文 + 被重排过的手牌。 */
export interface RolloutWorld {
  readonly game: GameState;
  readonly round: RoundState;
}

/** rollout 中某个座位选择的下一步。 */
export type RolloutChoice =
  | { readonly kind: 'play'; readonly cards: string[] }
  | { readonly kind: 'pass' };

export type RolloutPolicy = (
  world: RolloutWorld,
  seat: Seat,
) => RolloutChoice | null | Promise<RolloutChoice | null>;

/**
 * rollout 基础策略的工厂。
 *
 * 每个世界单独新建一份策略，模型策略的调用预算因此按世界计算：候选之间、
 * 世界之间待遇一致，Q 值可比。传 () => teacherRolloutPolicy 时等价于原来的
 * 共享策略（启发式教师是无状态的）。
 */
export type RolloutPolicyFactory = () => RolloutPolicy;

/** 启发式教师作为 rollout 基础策略。 */
export const teacherRolloutPolicy: RolloutPolicy = (world, seat) => {
  const decision = AI_PLAYERS[seat].choosePlay(world.round);
  if (!decision) return null;
  if ('pass' in decision) return { kind: 'pass' };
  return { kind: 'play', cards: [...decision.play.cards] };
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

/** 把确定化后的轮次接回真实对局上下文。 */
export function makeWorld(game: GameState, round: RoundState): RolloutWorld {
  return {
    game: { ...game, phase: 'playing', round, inter: null },
    round,
  };
}

export function determinizeWorld(
  game: GameState,
  seat: Seat,
  rng: () => number,
): RolloutWorld | null {
  if (!game.round) return null;
  const round = determinize(game.round, seat, rng);
  if (!round) return null;
  return makeWorld(game, round);
}

/** 在一个已经确定化的世界里执行候选动作并用基础策略打到本局结束。 */
export async function rolloutInWorld(
  world: RolloutWorld,
  seat: Seat,
  action: BridgeAction,
  policy: RolloutPolicy,
): Promise<number | null> {
  const applied = action.type === ACTION_TYPE.PASS
    ? passRound(world.round, seat)
    : playRound(world.round, seat, action.cards);
  if (!applied.ok) return null;

  let round = applied.state;
  let guard = 0;
  while (round.phase === 'playing' && guard < 400) {
    guard += 1;
    const actor = round.turn;
    const choice = await policy(makeWorld(world.game, round), actor);
    if (!choice) return null;
    const next = choice.kind === 'pass'
      ? passRound(round, actor)
      : playRound(round, actor, choice.cards);
    if (!next.ok) return null;
    round = next.state;
  }

  if (!round.result) return null;
  return scoreRound(round.result)[seat];
}

/**
 * 采样若干确定化世界，供所有候选动作共享（common random numbers）。
 *
 * 候选之间用同一批世界评估，Q 差值的方差大幅下降，同样的 rollout 预算下
 * 比较更可靠。
 */
export function sampleWorlds(
  game: GameState,
  seat: Seat,
  count: number,
  rng: () => number,
): RolloutWorld[] {
  const worlds: RolloutWorld[] = [];
  for (let index = 0; index < count; index += 1) {
    const world = determinizeWorld(game, seat, rng);
    if (world) worlds.push(world);
  }
  return worlds;
}

/**
 * 在共享世界上评估一个候选动作的平均得分。
 *
 * 各世界并发评估：世界之间互不影响（各自的世界状态、各自的策略实例），并发
 * 才能让模型服务把多个 rollout 的推理请求合并成一次前向。串行评估时服务端
 * 合批完全失效，模型 rollout 的数据生成会慢一个数量级。
 */
export async function evaluateInWorlds(
  worlds: readonly RolloutWorld[],
  seat: Seat,
  action: BridgeAction,
  makePolicy: RolloutPolicyFactory,
): Promise<number | null> {
  const values = await Promise.all(worlds.map(async (world) => {
    rolloutStats.rollouts += 1;
    const value = await rolloutInWorld(world, seat, action, makePolicy());
    if (value === null) rolloutStats.aborted += 1;
    return value;
  }));
  let sum = 0;
  let seen = 0;
  for (const value of values) {
    if (value === null) continue;
    sum += value;
    seen += 1;
  }
  return seen > 0 ? sum / seen : null;
}

export function makeRng(seed: number): () => number {
  return mulberry32(seed * 2654435761);
}
