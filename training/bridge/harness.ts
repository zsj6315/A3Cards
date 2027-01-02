/**
 * 对局 harness：让「模型座位」和「启发式座位」同桌对局。
 *
 * benchmark.ts 用它测「模型 vs 全启发式基线」，duel.ts 用它测「模型 A vs 模型 B」，
 * 两种口径共用同一套对局逻辑，保证可比。
 */

import {
  createGame,
  rankByScore,
  type GameState,
  type Seat,
} from '../../src/game/index.ts';
import {
  ACTION_TYPE,
  canReveal,
  toGameAction,
  type BridgePhase,
} from './legalActions.ts';
import { buildObservation, type BridgeObservation } from './observation.ts';
import { ModelClient, policyArgmax } from './modelClient.ts';
import { searchChoose } from './searchPolicy.ts';
import { heuristicIndex } from './teacher.ts';
import { actorFor, applyOrThrow, phaseFor } from './gameLoop.ts';
import type { SearchConfig } from './cli.ts';

export type { SearchConfig } from './cli.ts';

export interface SeatTiming {
  decisions: number;
  modelMs: number;
  searchMs: number;
}

export interface HarnessGame {
  /** 每个座位的最终名次（1 最好）。 */
  readonly ranks: readonly number[];
  readonly scores: readonly number[];
  /** 模型决策的耗时统计（毫秒）。 */
  readonly timing: SeatTiming;
  /** 按座位拆分的耗时统计：duel 里 A/B 都是模型，只有分开才能归属。 */
  readonly timingBySeat: ReadonlyMap<Seat, SeatTiming>;
}

export async function modelIndex(
  observation: BridgeObservation,
  client: ModelClient,
  search: SearchConfig | null,
  game: GameState,
  seat: Seat,
  phase: BridgePhase,
  timing?: { modelMs: number; searchMs: number; decisions: number },
): Promise<number> {
  const teacher = heuristicIndex(game, seat, phase, observation.actions);
  const modelStarted = Date.now();
  const prediction = await client.predict(observation, { mustInclude: teacher });
  const { subset, indexMap, policy } = prediction;

  const priorIndex = policyArgmax(policy, subset);

  if (
    search
    && phase === 'play'
    && game.round
    && subset.length >= 2
    && subset.length <= search.maxActions
  ) {
    const teacherInSubset = indexMap.indexOf(teacher);
    const searchStarted = Date.now();
    const decision = await searchChoose(
      game,
      seat,
      subset,
      policy,
      teacherInSubset >= 0 ? teacherInSubset : priorIndex,
      {
        topK: search.topK,
        rollouts: search.rollouts,
        maxActions: search.maxActions,
        priorWeight: search.priorWeight,
        seed: game.roundNumber * 1009
          + seat * 131
          + game.round.history.length * 17
          + game.round.trick.passes * 7
          + game.round.players[seat].hand.length,
      },
    );
    if (timing) {
      timing.searchMs += Date.now() - searchStarted;
      timing.modelMs += Date.now() - modelStarted - (Date.now() - searchStarted);
      timing.decisions += 1;
    }
    return indexMap[decision.index] ?? 0;
  }

  if (timing) {
    timing.modelMs += Date.now() - modelStarted;
    timing.decisions += 1;
  }
  return indexMap[priorIndex] ?? 0;
}

export interface HarnessGameOptions {
  readonly target: number;
  readonly maxRounds: number;
  readonly seed: number;
  readonly search: SearchConfig | null;
  /** 按座位区分的搜索配置（duel 里 A/B 用不同搜索参数时使用）。 */
  readonly searchBySeat?: ReadonlyMap<Seat, SearchConfig>;
  /** 由模型控制的座位，其余座位走启发式。 */
  readonly models: ReadonlyMap<Seat, ModelClient>;
}

/** 跑完一整局，返回每个座位的名次与得分。 */
export async function playHarnessGame(
  options: HarnessGameOptions,
): Promise<HarnessGame> {
  const { target, maxRounds, seed, search, models } = options;
  const searchFor = (seat: Seat): SearchConfig | null =>
    options.searchBySeat?.get(seat) ?? search ?? null;
  let game = applyOrThrow(
    createGame({ target, seed }),
    { type: 'START_ROUND' },
    'harness',
  );
  let revealConsidered = false;
  let roundsStarted = 1;
  let steps = 0;
  const timingBySeat = new Map<Seat, SeatTiming>();
  const timingOf = (seat: Seat): SeatTiming => {
    let entry = timingBySeat.get(seat);
    if (!entry) {
      entry = { modelMs: 0, searchMs: 0, decisions: 0 };
      timingBySeat.set(seat, entry);
    }
    return entry;
  };

  while (game.phase !== 'matchOver' && steps < 5000) {
    steps += 1;

    if (game.phase === 'lobby') {
      game = applyOrThrow(game, { type: 'START_ROUND' }, 'harness');
      revealConsidered = false;
      roundsStarted += 1;
      continue;
    }
    if (game.phase === 'roundOver') {
      if (roundsStarted >= maxRounds) break;
      game = applyOrThrow(game, { type: 'START_ROUND' }, 'harness');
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
      const client = models.get(soloSeat);
      const observation = buildObservation(game, soloSeat, 'reveal');
      if (observation) {
        const index = client
          ? await modelIndex(
            observation,
            client,
            null,
            game,
            soloSeat,
            'reveal',
            timingOf(soloSeat),
          )
          : heuristicIndex(game, soloSeat, 'reveal', observation.actions);
        const action = observation.actions[index] ?? observation.actions[0];
        if (action.type === ACTION_TYPE.REVEAL) {
          game = applyOrThrow(game, { type: 'REVEAL', player: soloSeat }, 'harness');
        }
      }
      revealConsidered = true;
      continue;
    }

    const seat = actorFor(game);
    const phase = phaseFor(game);
    if (seat === null || phase === null) break;
    const observation = buildObservation(game, seat, phase);
    if (!observation) break;
    const client = models.get(seat);
    const index = client
      ? await modelIndex(
        observation,
        client,
        searchFor(seat),
        game,
        seat,
        phase,
        timingOf(seat),
      )
      : heuristicIndex(game, seat, phase, observation.actions);
    const action = observation.actions[index] ?? observation.actions[0];
    const gameAction = toGameAction(seat, action);
    if (!gameAction) break;
    game = applyOrThrow(game, gameAction, 'harness');
  }

  const standings = rankByScore(game.scores);
  const ranks: number[] = [];
  for (const standing of standings) {
    ranks[standing.seat] = standing.rank;
  }
  const timing = { modelMs: 0, searchMs: 0, decisions: 0 };
  for (const seatTiming of timingBySeat.values()) {
    timing.modelMs += seatTiming.modelMs;
    timing.searchMs += seatTiming.searchMs;
    timing.decisions += seatTiming.decisions;
  }
  return { ranks, scores: game.scores, timing, timingBySeat };
}
