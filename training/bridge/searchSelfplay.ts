/**
 * 搜索改进的自博弈数据生成（rollout policy improvement）。
 *
 * 与 selfplay.ts 的区别：出牌阶段的策略目标不再直接模仿启发式教师，而是对
 * 候选动作做「确定化 + rollout」评估，用 Q 值的 softmax 作为软目标。
 * rollout 策略默认是教师本身，所以改进后的目标在期望意义上不弱于教师，
 * 这是纯模仿（上限 = 教师）之外唯一能超越基线的路径。
 *
 * 关键点：
 * - 确定化只使用公开信息（自己的手牌 + 已出牌历史）重排未知牌，身份牌持有者
 *   按公开信息推断，因此目标不会依赖模型看不到的隐藏信息。
 * - 行为策略可选 teacher / search / model / model-search：
 *   - teacher      启发式教师（v2/v3/v4 的口径）
 *   - search       搜索软目标的 argmax
 *   - model        策略网络 argmax（M1-net）
 *   - model-search 模型候选 + rollout 评估的 argmax（M1-sys）
 *   后两种让数据落在模型自己的状态分布上（on-policy），这是「用 M1 教 M2」
 *   能否生效的前提。
 * - rollout 基础策略可选 teacher / model：把模型放进 rollout 会提高策略改进
 *   的下界（策略迭代的第二个增益通道）。
 *
 * 用法：
 *   npx tsx training/bridge/searchSelfplay.ts \
 *     --matches 20 --target 5 --max-rounds 8 --max-samples 20000 \
 *     --rollouts 6 --max-candidates 6 --out training/data/search.jsonl
 *
 *   npx tsx training/bridge/searchSelfplay.ts \
 *     --behavior model-search --teacher model --rollout-policy teacher \
 *     --model-url http://127.0.0.1:8777/predict \
 *     --matches 200 --max-samples 20000 --out training/data/m2.jsonl
 */

import fs from 'node:fs';
import path from 'node:path';

import { AiPlayer } from '../../src/ai/AiPlayer.ts';
import {
  applyGameAction,
  createGame,
  rankByScore,
  scoreRound,
  type GameAction,
  type GameState,
  type RoundResult,
  type Seat,
  type Standing,
} from '../../src/game/index.ts';
import {
  ACTION_TYPE,
  canReveal,
  findActionIndex,
  proxyScore,
  toGameAction,
  type BridgeAction,
  type BridgePhase,
} from './legalActions.ts';
import {
  buildObservation,
  identityTarget,
  sideSeats,
  type BridgeObservation,
} from './observation.ts';
import { ModelClient, policyArgmax } from './modelClient.ts';
import {
  evaluateInWorlds,
  makeRng,
  rolloutStats,
  sampleWorlds,
  teacherRolloutPolicy,
  type RolloutPolicy,
} from './rollout.ts';
import { positionValue, stepReward as computeStepReward } from './reward.ts';

const SEATS: readonly Seat[] = [0, 1, 2, 3];

type BehaviorMode = 'teacher' | 'search' | 'model' | 'model-search';
type TeacherMode = 'heuristic' | 'model';
type RolloutMode = 'teacher' | 'model';

interface SearchOptions {
  readonly rollouts: number;
  readonly maxCandidates: number;
  readonly maxActions: number;
  readonly temperature: number;
  readonly teacherMix: number;
  readonly minMargin: number;
  readonly priorWeight: number;
  /**
   * rollout 基础策略工厂：每个候选动作评估时新建一份，让模型策略的调用预算
   * 按候选独立计算。
   */
  readonly rolloutPolicy: () => RolloutPolicy;
}

interface RawSample {
  phase: BridgePhase;
  observation: BridgeObservation;
  policy: number[];
  seat: Seat;
  sideSeats: Seat[];
  identity: number[][];
  roundNumber: number;
  roundReward: number;
  stepReward: number;
  value: number;
  score: number;
  rank: number;
}

const stats = {
  searched: 0,
  improved: 0,
  rollouts: 0,
  aborted: 0,
  fallbacks: 0,
  qGainSum: 0,
  modelCalls: 0,
};

function actionKey(type: number, cards: readonly string[] = []): string {
  return `${type}:${[...cards].sort().join(',')}`;
}

function resolveIndex(actions: readonly BridgeAction[], key: string): number {
  const index = findActionIndex(actions, key);
  if (index < 0) stats.fallbacks += 1;
  return index >= 0 ? index : 0;
}

function teacherIndex(
  game: GameState,
  seat: Seat,
  phase: BridgePhase,
  actions: readonly BridgeAction[],
): number {
  const ai = new AiPlayer(seat);
  if (phase === 'play') {
    const decision = ai.choosePlay(game.round!);
    if (!decision) return 0;
    if ('pass' in decision) {
      return resolveIndex(actions, actionKey(ACTION_TYPE.PASS));
    }
    return resolveIndex(
      actions,
      actionKey(ACTION_TYPE.PLAY, decision.play.cards),
    );
  }
  if (phase === 'return') {
    const cards = ai.chooseReturn(game);
    return cards
      ? resolveIndex(actions, actionKey(ACTION_TYPE.RETURN, cards))
      : 0;
  }
  if (phase === 'pick') {
    const card = ai.choosePick(game);
    return card
      ? resolveIndex(actions, actionKey(ACTION_TYPE.PICK, [card]))
      : 0;
  }
  if (phase === 'reveal') {
    return ai.shouldRevealSolo(game)
      ? resolveIndex(actions, actionKey(ACTION_TYPE.REVEAL))
      : resolveIndex(actions, actionKey(ACTION_TYPE.DECLINE_REVEAL));
  }
  return 0;
}

/* ------------------------------------------------------------------ */
/* 搜索改进的策略目标                                                   */
/* ------------------------------------------------------------------ */

/**
 * 用策略网络作为 rollout 基础策略。
 *
 * 模型推理是网络往返，比启发式慢两个数量级，因此每次 rollout 只允许前
 * ``callBudget`` 个决策用模型，之后回落到启发式教师——rollout 的价值主要来自
 * 前几次决策，之后的局面往往已经定型。
 */
function modelRolloutPolicy(client: ModelClient, callBudget: number): RolloutPolicy {
  let calls = 0;
  return async (world, seat) => {
    if (calls >= callBudget) return teacherRolloutPolicy(world, seat);
    calls += 1;
    const observation = buildObservation(world.game, seat, 'play');
    if (!observation || observation.actions.length === 0) return null;
    const actions = observation.actions;
    const teacher = teacherIndex(world.game, seat, 'play', actions);
    const view = await client.predict(observation, { mustInclude: teacher });
    const index = view.indexMap[policyArgmax(view.policy, view.subset)] ?? 0;
    const action = actions[index] ?? actions[0];
    if (action.type === ACTION_TYPE.PASS) return { kind: 'pass' };
    return { kind: 'play', cards: action.cards };
  };
}

/**
 * 候选集：启发式教师的动作 ∪ 过牌 ∪ （模型的 top-K 或代理分数 top-K）。
 *
 * 有模型策略时用模型 top-K，因为模型的先验比代理分数可靠得多；这也正是推理侧
 * 搜索（M1-sys）实际评估的候选集。
 */
function candidateIndices(
  actions: readonly BridgeAction[],
  teacher: number,
  modelPolicy: readonly number[] | null,
  maxCandidates: number,
): number[] {
  const chosen = new Set<number>([teacher]);
  const passIndex = actions.findIndex((action) => action.type === ACTION_TYPE.PASS);
  if (passIndex >= 0) chosen.add(passIndex);

  const others = modelPolicy
    ? actions
      .map((_, index) => ({ index, score: modelPolicy[index] ?? 0 }))
      .filter((entry) => !chosen.has(entry.index))
      .sort((a, b) => b.score - a.score || a.index - b.index)
    : actions
      .map((action, index) => ({ index, score: proxyScore(action) }))
      .filter((entry) => !chosen.has(entry.index))
      .sort((a, b) => b.score - a.score || a.index - b.index);

  for (const entry of others) {
    if (chosen.size >= maxCandidates) break;
    chosen.add(entry.index);
  }
  return [...chosen];
}

function oneHot(index: number, length: number): number[] {
  const values = new Array<number>(length).fill(0);
  if (index >= 0 && index < length) values[index] = 1;
  return values;
}

/** 把模型返回的子集概率铺回完整合法动作列表。 */
function policyOverActions(
  actions: readonly BridgeAction[],
  indexMap: readonly number[],
  policy: readonly number[],
): number[] {
  const full = new Array<number>(actions.length).fill(0);
  for (let index = 0; index < indexMap.length; index += 1) {
    const original = indexMap[index];
    if (original >= 0 && original < full.length) {
      full[original] = policy[index] ?? 0;
    }
  }
  return full;
}

interface SearchOutcome {
  /** 候选动作的 Q 值（rollout 期望得分）。 */
  readonly values: Map<number, number>;
  /** 候选动作的最终分数（Q + 先验奖励）。 */
  readonly scores: Map<number, number>;
  /** Q 值最高的候选下标。 */
  readonly bestIndex: number;
  /** 最终分数最高的候选下标（推理侧搜索 M1-sys 的决策）。 */
  readonly bestScoreIndex: number;
  readonly teacherValue: number | undefined;
  readonly bestValue: number;
}

async function evaluateCandidates(
  game: GameState,
  seat: Seat,
  actions: readonly BridgeAction[],
  candidates: readonly number[],
  modelPolicy: readonly number[] | null,
  options: SearchOptions,
  rng: () => number,
): Promise<SearchOutcome | null> {
  // 所有候选共享同一批确定化世界（common random numbers），Q 差值更可信。
  const worlds = sampleWorlds(game, seat, options.rollouts, rng);
  if (worlds.length === 0) return null;

  const values = new Map<number, number>();
  const rolloutPolicy = options.rolloutPolicy();
  for (const index of candidates) {
    const mean = await evaluateInWorlds(
      worlds,
      seat,
      actions[index],
      rolloutPolicy,
    );
    if (mean !== null) values.set(index, mean);
  }
  if (values.size < 2) return null;

  const scores = new Map<number, number>();
  for (const [index, value] of values) {
    const prior = modelPolicy
      ? options.priorWeight * Math.log(Math.max(1e-9, modelPolicy[index] ?? 0))
      : 0;
    scores.set(index, value + prior);
  }

  let bestIndex = candidates[0];
  let bestValue = Number.NEGATIVE_INFINITY;
  for (const [index, value] of values) {
    if (value > bestValue) {
      bestValue = value;
      bestIndex = index;
    }
  }

  let bestScoreIndex = bestIndex;
  let bestScore = Number.NEGATIVE_INFINITY;
  for (const [index, score] of scores) {
    if (score > bestScore) {
      bestScore = score;
      bestScoreIndex = index;
    }
  }

  return {
    values,
    scores,
    bestIndex,
    bestScoreIndex,
    teacherValue: values.get(candidates[0]),
    bestValue,
  };
}

/**
 * 由搜索结果构造软目标。
 *
 * - teacherMode = 'heuristic'：与 v3/v4 一致，软目标是 softmax(Q/τ)，并向教师的
 *   one-hot 混入 teacherMix；搜索增益不足 minMargin 时退回教师 one-hot。
 * - teacherMode = 'model'：参考动作是「模型候选 + rollout 评估」选出的动作
 *   （即 M1-sys 的决策），软目标是 softmax((Q + 先验奖励)/τ) 并向该参考动作混入
 *   teacherMix。这就是在蒸馏 M1-sys 的决策分布。
 */
function softTarget(
  count: number,
  outcome: SearchOutcome,
  reference: number,
  options: SearchOptions,
  teacherMode: TeacherMode,
): number[] {
  if (teacherMode === 'heuristic') {
    const teacherValue = outcome.teacherValue;
    if (
      teacherValue !== undefined
      && outcome.bestIndex !== reference
      && outcome.bestValue - teacherValue < options.minMargin
    ) {
      return oneHot(reference, count);
    }
  }

  let total = 0;
  const weights = new Map<number, number>();
  let best = Number.NEGATIVE_INFINITY;
  for (const value of outcome.scores.values()) {
    if (value > best) best = value;
  }
  for (const [index, value] of outcome.scores) {
    const weight = Math.exp((value - best) / Math.max(1e-6, options.temperature));
    weights.set(index, weight);
    total += weight;
  }

  const policy = new Array<number>(count).fill(0);
  for (const [index, weight] of weights) {
    policy[index] = (1 - options.teacherMix) * (weight / total);
  }
  policy[reference] += options.teacherMix;
  return policy;
}

/* ------------------------------------------------------------------ */
/* 对局循环                                                            */
/* ------------------------------------------------------------------ */

interface Decision {
  readonly observation: BridgeObservation;
  readonly index: number;
  readonly policy: number[];
  readonly action: BridgeAction;
}

async function decide(
  game: GameState,
  seat: Seat,
  phase: BridgePhase,
  options: SearchOptions,
  rng: () => number,
  behavior: BehaviorMode,
  teacherMode: TeacherMode,
  client: ModelClient | null,
): Promise<Decision | null> {
  const observation = buildObservation(game, seat, phase);
  if (!observation) return null;
  const actions = observation.actions;
  const teacher = teacherIndex(game, seat, phase, actions);

  let modelPolicy: number[] | null = null;
  let modelIndex = teacher;
  if (client) {
    stats.modelCalls += 1;
    const view = await client.predict(observation, { mustInclude: teacher });
    modelPolicy = policyOverActions(actions, view.indexMap, view.policy);
    modelIndex = view.indexMap[policyArgmax(view.policy, view.subset)] ?? teacher;
  }

  const searchable = phase === 'play'
    && game.round !== null
    && actions.length >= 2
    && actions.length <= options.maxActions;

  let outcome: SearchOutcome | null = null;
  if (searchable) {
    const candidates = candidateIndices(
      actions,
      teacher,
      modelPolicy,
      options.maxCandidates,
    );
    if (candidates.length >= 2) {
      outcome = await evaluateCandidates(
        game,
        seat,
        actions,
        candidates,
        modelPolicy,
        options,
        rng,
      );
      if (outcome) {
        stats.searched += 1;
        const teacherValue = outcome.teacherValue;
        if (teacherValue !== undefined) {
          stats.qGainSum += outcome.bestValue - teacherValue;
          if (
            outcome.bestIndex !== teacher
            && outcome.bestValue - teacherValue >= options.minMargin
          ) {
            stats.improved += 1;
          }
        }
      }
    }
  }

  // 参考动作：蒸馏目标里混入的 one-hot。
  const reference = teacherMode === 'model'
    ? (outcome?.bestScoreIndex ?? modelIndex)
    : teacher;

  const policy = outcome
    ? softTarget(actions.length, outcome, reference, options, teacherMode)
    : oneHot(reference, actions.length);

  let index = teacher;
  if (behavior === 'search') {
    index = policyArgmax(policy, actions);
  } else if (behavior === 'model' && modelPolicy) {
    index = modelIndex;
  } else if (behavior === 'model-search') {
    if (outcome) {
      // M1-sys 的决策：先验 + rollout 期望得分最高的候选。
      index = outcome.bestScoreIndex;
    } else if (modelPolicy) {
      // 非出牌阶段没有搜索，直接按模型的动作走，保证状态分布是模型的。
      index = modelIndex;
    }
  }

  return {
    observation,
    index,
    policy,
    action: actions[index] ?? actions[0],
  };
}

function pushSample(
  samples: RawSample[],
  game: GameState,
  seat: Seat,
  phase: BridgePhase,
  decision: Decision,
): RawSample | null {
  const round = game.round;
  if (!round) return null;
  const sample: RawSample = {
    phase,
    observation: decision.observation,
    policy: decision.policy,
    seat,
    sideSeats: sideSeats(round, seat),
    identity: identityTarget(round),
    roundNumber: game.roundNumber,
    roundReward: 0,
    stepReward: 0,
    value: 0,
    score: 0,
    rank: 0,
  };
  samples.push(sample);
  return sample;
}

function actorFor(game: GameState): Seat | null {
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

function phaseFor(game: GameState): BridgePhase | null {
  if (game.phase === 'playing') return 'play';
  if (game.phase === 'returning') return 'return';
  if (game.phase === 'picking') return 'pick';
  return null;
}

function applyOrThrow(game: GameState, action: GameAction): GameState {
  const result = applyGameAction(game, action);
  if (!result.ok) {
    throw new Error(`search self-play action failed: ${result.error}`);
  }
  return result.state;
}

function finalizeSamples(
  samples: RawSample[],
  scores: readonly number[],
  target: number,
  standings: readonly Standing[],
  history: readonly RoundResult[],
): void {
  const rankOf = new Map<Seat, number>();
  for (const standing of standings) rankOf.set(standing.seat, standing.rank);

  for (const sample of samples) {
    const side = new Set(sample.sideSeats);
    const myScore = Math.max(...sample.sideSeats.map((seat) => scores[seat]));
    const opponents = SEATS.filter((seat) => !side.has(seat));
    const opponentScore = opponents.length > 0
      ? Math.max(...opponents.map((seat) => scores[seat]))
      : myScore;
    sample.value = myScore > opponentScore ? 1 : myScore < opponentScore ? -1 : 0;
    sample.score = Math.max(
      -1,
      Math.min(1, (myScore - opponentScore) / Math.max(1, target)),
    );
    sample.rank = (rankOf.get(sample.seat) ?? 4) - 1;

    const result = history[sample.roundNumber - 1];
    if (result) {
      const roundScores = scoreRound(result);
      sample.roundReward = Math.max(
        0,
        Math.min(1, (roundScores[sample.seat] ?? 0) / 4),
      );
    }
  }
}

async function playMatch(
  target: number,
  seed: number,
  maxRounds: number,
  options: SearchOptions,
  behavior: BehaviorMode,
  teacherMode: TeacherMode,
  client: ModelClient | null,
): Promise<RawSample[]> {
  const rng = makeRng(seed);
  let game = applyOrThrow(createGame({ target, seed }), { type: 'START_ROUND' });
  const samples: RawSample[] = [];
  let revealConsidered = false;
  let roundsStarted = 1;
  let steps = 0;

  while (game.phase !== 'matchOver' && steps < 5000) {
    steps += 1;

    if (game.phase === 'lobby') {
      game = applyOrThrow(game, { type: 'START_ROUND' });
      revealConsidered = false;
      roundsStarted += 1;
      continue;
    }

    if (game.phase === 'roundOver') {
      if (roundsStarted >= maxRounds) break;
      game = applyOrThrow(game, { type: 'START_ROUND' });
      revealConsidered = false;
      roundsStarted += 1;
      continue;
    }

    const round = game.round;
    if (!round) break;

    if (
      !revealConsidered
      && round.teams.solo
      && round.teams.soloSeat !== undefined
      && !round.revealedSolo
      && canReveal(game, round.teams.soloSeat)
    ) {
      const soloSeat = round.teams.soloSeat;
      const decision = await decide(
        game,
        soloSeat,
        'reveal',
        options,
        rng,
        behavior,
        teacherMode,
        client,
      );
      if (decision) {
        const sample = pushSample(samples, game, soloSeat, 'reveal', decision);
        if (sample) {
          const before = positionValue(game, soloSeat, sample.sideSeats);
          if (decision.action.type === ACTION_TYPE.REVEAL) {
            game = applyOrThrow(game, { type: 'REVEAL', player: soloSeat });
            sample.stepReward = computeStepReward(
              before,
              positionValue(game, soloSeat, sample.sideSeats),
            );
          }
        }
      }
      revealConsidered = true;
      continue;
    }

    const seat = actorFor(game);
    const phase = phaseFor(game);
    if (seat === null || phase === null) break;

    const decision = await decide(
      game,
      seat,
      phase,
      options,
      rng,
      behavior,
      teacherMode,
      client,
    );
    if (!decision) break;
    const sample = pushSample(samples, game, seat, phase, decision);
    if (!sample) break;

    const action = toGameAction(seat, decision.action);
    if (!action) break;
    const before = positionValue(game, seat, sample.sideSeats);
    game = applyOrThrow(game, action);
    sample.stepReward = computeStepReward(
      before,
      positionValue(game, seat, sample.sideSeats),
    );
  }

  finalizeSamples(
    samples,
    game.scores,
    game.target,
    rankByScore(game.scores),
    game.history,
  );
  return samples;
}

function rounded(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return Number(value.toFixed(5));
}

function roundedArray(values: readonly number[]): number[] {
  return values.map(rounded);
}

function serialize(sample: RawSample): string {
  const observation = sample.observation;
  return JSON.stringify({
    phase: sample.phase,
    global: roundedArray(observation.global),
    cards: observation.cards.map(roundedArray),
    players: observation.players.map(roundedArray),
    actions: observation.actions.map((action) => ({
      type: action.type,
      cards: action.cards,
      feats: roundedArray(action.feats),
      legal: action.legal,
    })),
    policy: sample.policy.map(rounded),
    value: rounded(sample.value),
    score: rounded(sample.score),
    rank: sample.rank,
    round_reward: rounded(sample.roundReward),
    step_reward: rounded(sample.stepReward),
    identity: sample.identity,
  });
}

function arg(name: string, fallback: string): string {
  const index = process.argv.indexOf(`--${name}`);
  if (index < 0) return fallback;
  return process.argv[index + 1] ?? fallback;
}

async function main(): Promise<void> {
  const matches = Math.max(1, Number(arg('matches', '2')));
  const target = Math.max(1, Number(arg('target', '5')));
  const maxSamples = Math.max(1, Number(arg('max-samples', '2000')));
  const maxRounds = Math.max(1, Number(arg('max-rounds', '8')));
  const seed = Math.max(1, Number(arg('seed', '1')));
  const out = arg('out', 'training/data/search.jsonl');
  const modelUrl = arg('model-url', '');
  const behavior = arg('behavior', 'teacher') as BehaviorMode;
  const teacherMode = arg('teacher', 'heuristic') as TeacherMode;
  const rolloutMode = arg('rollout-policy', 'teacher') as RolloutMode;

  if (!['teacher', 'search', 'model', 'model-search'].includes(behavior)) {
    throw new Error(`unknown --behavior ${behavior}`);
  }
  if (!['heuristic', 'model'].includes(teacherMode)) {
    throw new Error(`unknown --teacher ${teacherMode}`);
  }
  if (!['teacher', 'model'].includes(rolloutMode)) {
    throw new Error(`unknown --rollout-policy ${rolloutMode}`);
  }

  const needsModel = behavior === 'model'
    || behavior === 'model-search'
    || teacherMode === 'model'
    || rolloutMode === 'model';
  if (needsModel && !modelUrl) {
    throw new Error('--model-url is required for the selected behavior/teacher/rollout policy');
  }
  const client = modelUrl ? new ModelClient(modelUrl) : null;

  const rolloutCallBudget = Math.max(0, Number(arg('rollout-model-calls', '3')));

  const options: SearchOptions = {
    rollouts: Math.max(1, Number(arg('rollouts', '6'))),
    maxCandidates: Math.max(2, Number(arg('max-candidates', '6'))),
    maxActions: Math.max(2, Number(arg('max-actions', '24'))),
    temperature: Math.max(0.05, Number(arg('temperature', '0.5'))),
    teacherMix: Math.min(1, Math.max(0, Number(arg('teacher-mix', '0.2')))),
    minMargin: Math.max(0, Number(arg('min-margin', '0.15'))),
    priorWeight: Number(arg('prior-weight', '0.15')),
    rolloutPolicy: rolloutMode === 'model'
      ? () => modelRolloutPolicy(client as ModelClient, rolloutCallBudget)
      : () => teacherRolloutPolicy,
  };

  const samples: RawSample[] = [];
  fs.mkdirSync(path.dirname(out), { recursive: true });
  // 增量落盘：每局写完就追加，中途失败也不会丢掉已经生成的数据。
  fs.writeFileSync(out, '', 'utf8');
  const handle = fs.openSync(out, 'a');
  for (let match = 0; match < matches && samples.length < maxSamples; match += 1) {
    const matchSamples = await playMatch(
      target,
      seed + match * 101,
      maxRounds,
      options,
      behavior,
      teacherMode,
      client,
    );
    samples.push(...matchSamples);
    const chunk = matchSamples.map(serialize).join('\n');
    if (chunk.length > 0) fs.writeSync(handle, `${chunk}\n`);
  }
  fs.closeSync(handle);

  if (samples.length === 0) {
    throw new Error('search self-play generated no samples');
  }

  const counts: Record<string, number> = {};
  for (const sample of samples) {
    counts[sample.phase] = (counts[sample.phase] ?? 0) + 1;
  }

  const meanGain = stats.searched > 0 ? stats.qGainSum / stats.searched : 0;
  console.log(`[search] wrote ${samples.length} samples to ${out}`);
  console.log(`[search] phases ${JSON.stringify(counts)}`);
  console.log(
    `[search] searched=${stats.searched} improved=${stats.improved} `
    + `rollouts=${rolloutStats.rollouts} aborted=${rolloutStats.aborted} `
    + `fallbacks=${stats.fallbacks} mean_q_gain=${meanGain.toFixed(4)} `
    + `model_calls=${stats.modelCalls}`,
  );
  console.log(
    `[search] rollouts=${options.rollouts} candidates=${options.maxCandidates} `
    + `max_actions=${options.maxActions} temperature=${options.temperature} `
    + `teacher_mix=${options.teacherMix} min_margin=${options.minMargin} `
    + `behavior=${behavior} teacher=${teacherMode} rollout_policy=${rolloutMode} `
    + `seed=${seed} matches=${matches}`,
  );
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
