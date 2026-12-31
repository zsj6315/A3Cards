/**
 * 搜索改进的自博弈数据生成（rollout policy improvement）。
 *
 * 与 selfplay.ts 的区别：出牌阶段的策略目标不再直接模仿启发式教师，而是对
 * 候选动作做「确定化 + 启发式 rollout」评估，用 Q 值的 softmax 作为软目标。
 * rollout 策略就是教师本身，所以改进后的目标在期望意义上不弱于教师，
 * 这是纯模仿（上限 = 教师）之外唯一能超越基线的路径。
 *
 * 关键点：
 * - 确定化只使用公开信息（自己的手牌 + 已出牌历史）重排未知牌，身份牌持有者
 *   按公开信息推断，因此目标不会依赖模型看不到的隐藏信息。
 * - 行为策略默认仍是教师（保持状态分布贴近教师），可通过 --behavior search 改为
 *   按搜索结果行动。
 *
 * 用法：
 *   npx tsx training/bridge/searchSelfplay.ts \
 *     --matches 20 --target 5 --max-rounds 8 --max-samples 20000 \
 *     --rollouts 6 --max-candidates 6 --out training/data/search.jsonl
 */

import fs from 'node:fs';
import path from 'node:path';

import { AiPlayer } from '../../src/ai/AiPlayer.ts';
import {
  DECK,
  applyGameAction,
  createGame,
  mulberry32,
  pass as passRound,
  play as playRound,
  rankByScore,
  scoreRound,
  shuffle,
  type Card,
  type GameAction,
  type GameState,
  type RoundResult,
  type RoundState,
  type Seat,
  type Standing,
  type Teams,
} from '../../src/game/index.ts';
import {
  ACTION_TYPE,
  canReveal,
  findActionIndex,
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
import { positionValue, stepReward as computeStepReward } from './reward.ts';

const SEATS: readonly Seat[] = [0, 1, 2, 3];
const AI_PLAYERS = SEATS.map((seat) => new AiPlayer(seat));

interface SearchOptions {
  readonly rollouts: number;
  readonly maxCandidates: number;
  readonly maxActions: number;
  readonly temperature: number;
  readonly teacherMix: number;
  readonly minMargin: number;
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
    return resolveIndex(actions, actionKey(ACTION_TYPE.PLAY, decision.play.cards));
  }
  if (phase === 'return') {
    const cards = ai.chooseReturn(game);
    return cards ? resolveIndex(actions, actionKey(ACTION_TYPE.RETURN, cards)) : 0;
  }
  if (phase === 'pick') {
    const card = ai.choosePick(game);
    return card ? resolveIndex(actions, actionKey(ACTION_TYPE.PICK, [card])) : 0;
  }
  if (phase === 'reveal') {
    return ai.shouldRevealSolo(game)
      ? resolveIndex(actions, actionKey(ACTION_TYPE.REVEAL))
      : resolveIndex(actions, actionKey(ACTION_TYPE.DECLINE_REVEAL));
  }
  return 0;
}

/* ------------------------------------------------------------------ */
/* 确定化（determinization）                                            */
/* ------------------------------------------------------------------ */

function publicIdentityHolders(round: RoundState, seat: Seat): Map<string, Seat> {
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

function teamsFromHolders(holders: ReadonlyMap<string, Seat>): Teams | null {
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

function determinize(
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

/* ------------------------------------------------------------------ */
/* Rollout                                                             */
/* ------------------------------------------------------------------ */

function rolloutValue(
  round: RoundState,
  seat: Seat,
  action: BridgeAction,
  rng: () => number,
): number | null {
  const world = determinize(round, seat, rng);
  if (!world) return null;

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

/* ------------------------------------------------------------------ */
/* 搜索改进的策略目标                                                   */
/* ------------------------------------------------------------------ */

function proxyScore(action: BridgeAction): number {
  if (action.type === ACTION_TYPE.PASS) return 0;
  const feats = action.feats;
  const cardsUsed = (feats[13] ?? 0) * 13;
  const structureDelta = (feats[20] ?? 0) * 50;
  const control = (feats[21] ?? 0) * 50;
  return cardsUsed * 6 + structureDelta * 1.5 - control * 0.8;
}

function candidateIndices(
  actions: readonly BridgeAction[],
  teacher: number,
  maxCandidates: number,
): number[] {
  const chosen = new Set<number>([teacher]);
  const passIndex = actions.findIndex((action) => action.type === ACTION_TYPE.PASS);
  if (passIndex >= 0) chosen.add(passIndex);

  const others = actions
    .map((action, index) => ({ index, score: proxyScore(action) }))
    .filter((entry) => !chosen.has(entry.index))
    .sort((a, b) => b.score - a.score);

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

function searchPolicy(
  round: RoundState,
  seat: Seat,
  actions: readonly BridgeAction[],
  teacher: number,
  options: SearchOptions,
  rng: () => number,
): number[] {
  const count = actions.length;
  if (count < 2 || count > options.maxActions) return oneHot(teacher, count);

  const candidates = candidateIndices(actions, teacher, options.maxCandidates);
  if (candidates.length < 2) return oneHot(teacher, count);

  const values = new Map<number, number>();
  for (const index of candidates) {
    let sum = 0;
    let seen = 0;
    for (let roll = 0; roll < options.rollouts; roll += 1) {
      stats.rollouts += 1;
      const value = rolloutValue(round, seat, actions[index], rng);
      if (value === null) {
        stats.aborted += 1;
        continue;
      }
      sum += value;
      seen += 1;
    }
    if (seen > 0) values.set(index, sum / seen);
  }
  if (values.size < 2) return oneHot(teacher, count);

  stats.searched += 1;
  let best = Number.NEGATIVE_INFINITY;
  let bestIndex = teacher;
  for (const [index, value] of values) {
    if (value > best) {
      best = value;
      bestIndex = index;
    }
  }

  const teacherValue = values.get(teacher);
  if (teacherValue !== undefined) {
    stats.qGainSum += best - teacherValue;
    if (bestIndex !== teacher && best - teacherValue >= options.minMargin) {
      stats.improved += 1;
    } else {
      bestIndex = teacher;
    }
  }
  if (bestIndex === teacher && options.teacherMix >= 1) return oneHot(teacher, count);

  let total = 0;
  const weights = new Map<number, number>();
  for (const [index, value] of values) {
    const weight = Math.exp((value - best) / Math.max(1e-6, options.temperature));
    weights.set(index, weight);
    total += weight;
  }

  const policy = new Array<number>(count).fill(0);
  for (const [index, weight] of weights) {
    policy[index] = (1 - options.teacherMix) * (weight / total);
  }
  policy[teacher] += options.teacherMix;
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

function decide(
  game: GameState,
  seat: Seat,
  phase: BridgePhase,
  options: SearchOptions,
  rng: () => number,
  behavior: 'teacher' | 'search',
): Decision | null {
  const observation = buildObservation(game, seat, phase);
  if (!observation) return null;
  const teacher = teacherIndex(game, seat, phase, observation.actions);
  const policy = phase === 'play' && game.round
    ? searchPolicy(game.round, seat, observation.actions, teacher, options, rng)
    : oneHot(teacher, observation.actions.length);

  let index = teacher;
  if (behavior === 'search') {
    let best = Number.NEGATIVE_INFINITY;
    for (let current = 0; current < policy.length; current += 1) {
      if (policy[current] > best) {
        best = policy[current];
        index = current;
      }
    }
  }

  return {
    observation,
    index,
    policy,
    action: observation.actions[index] ?? observation.actions[0],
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

function playMatch(
  target: number,
  seed: number,
  maxRounds: number,
  options: SearchOptions,
  behavior: 'teacher' | 'search',
): RawSample[] {
  const rng = mulberry32(seed * 2654435761);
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
      const decision = decide(game, soloSeat, 'reveal', options, rng, behavior);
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

    const decision = decide(game, seat, phase, options, rng, behavior);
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

function main(): void {
  const matches = Math.max(1, Number(arg('matches', '2')));
  const target = Math.max(1, Number(arg('target', '5')));
  const maxSamples = Math.max(1, Number(arg('max-samples', '2000')));
  const maxRounds = Math.max(1, Number(arg('max-rounds', '8')));
  const seed = Math.max(1, Number(arg('seed', '1')));
  const out = arg('out', 'training/data/search.jsonl');
  const behavior = arg('behavior', 'teacher') === 'search' ? 'search' : 'teacher';

  const options: SearchOptions = {
    rollouts: Math.max(1, Number(arg('rollouts', '6'))),
    maxCandidates: Math.max(2, Number(arg('max-candidates', '6'))),
    maxActions: Math.max(2, Number(arg('max-actions', '24'))),
    temperature: Math.max(0.05, Number(arg('temperature', '0.5'))),
    teacherMix: Math.min(1, Math.max(0, Number(arg('teacher-mix', '0.2')))),
    minMargin: Math.max(0, Number(arg('min-margin', '0.15'))),
  };

  const samples: RawSample[] = [];
  for (let match = 0; match < matches && samples.length < maxSamples; match += 1) {
    const matchSamples = playMatch(
      target,
      seed + match * 101,
      maxRounds,
      options,
      behavior,
    );
    samples.push(...matchSamples);
  }

  if (samples.length === 0) {
    throw new Error('search self-play generated no samples');
  }

  const counts: Record<string, number> = {};
  for (const sample of samples) {
    counts[sample.phase] = (counts[sample.phase] ?? 0) + 1;
  }

  fs.mkdirSync(path.dirname(out), { recursive: true });
  fs.writeFileSync(out, `${samples.map(serialize).join('\n')}\n`, 'utf8');

  const meanGain = stats.searched > 0 ? stats.qGainSum / stats.searched : 0;
  console.log(`[search] wrote ${samples.length} samples to ${out}`);
  console.log(`[search] phases ${JSON.stringify(counts)}`);
  console.log(
    `[search] searched=${stats.searched} improved=${stats.improved} `
    + `rollouts=${stats.rollouts} aborted=${stats.aborted} `
    + `fallbacks=${stats.fallbacks} mean_q_gain=${meanGain.toFixed(4)}`,
  );
  console.log(
    `[search] rollouts=${options.rollouts} candidates=${options.maxCandidates} `
    + `max_actions=${options.maxActions} temperature=${options.temperature} `
    + `teacher_mix=${options.teacherMix} min_margin=${options.minMargin} `
    + `behavior=${behavior} seed=${seed} matches=${matches}`,
  );
}

try {
  main();
} catch (error) {
  console.error(error);
  process.exit(1);
}
