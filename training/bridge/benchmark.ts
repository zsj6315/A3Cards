import { AiPlayer } from '../../src/ai/AiPlayer.ts';
import {
  applyGameAction,
  createGame,
  rankByScore,
  type GameAction,
  type GameState,
  type Seat,
} from '../../src/game/index.ts';
import {
  ACTION_TYPE,
  MODEL_ACTION_CAP,
  canReveal,
  findActionIndex,
  selectActionsForModel,
  toGameAction,
  type BridgeAction,
  type BridgePhase,
} from './legalActions.ts';
import { buildObservation, type BridgeObservation } from './observation.ts';
import { searchChoose } from './searchPolicy.ts';

let modelErrors = 0;

interface SearchConfig {
  readonly rollouts: number;
  readonly topK: number;
  readonly priorWeight: number;
  readonly maxActions: number;
}

function actionKey(type: number, cards: readonly string[] = []): string {
  return `${type}:${[...cards].sort().join(',')}`;
}

function resolveIndex(
  actions: readonly BridgeAction[],
  key: string,
): number {
  const index = findActionIndex(actions, key);
  return index >= 0 ? index : 0;
}

function heuristicIndex(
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
  return ai.shouldRevealSolo(game)
    ? resolveIndex(actions, actionKey(ACTION_TYPE.REVEAL))
    : resolveIndex(actions, actionKey(ACTION_TYPE.DECLINE_REVEAL));
}

async function modelIndex(
  observation: BridgeObservation,
  modelUrl: string,
  search: SearchConfig | null,
  game: GameState,
  seat: Seat,
  phase: BridgePhase,
): Promise<number> {
  const teacher = heuristicIndex(game, seat, phase, observation.actions);
  const { subset, indexMap } = selectActionsForModel(
    observation.actions,
    MODEL_ACTION_CAP,
    teacher,
  );
  const response = await fetch(modelUrl, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({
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
    }),
  });
  if (!response.ok) {
    modelErrors += 1;
    throw new Error(`model server HTTP ${response.status}: ${await response.text()}`);
  }
  const payload = await response.json() as { policy?: number[] };
  const policy = payload.policy;
  if (!Array.isArray(policy) || policy.length !== subset.length) {
    modelErrors += 1;
    throw new Error(
      `model policy length mismatch: got ${policy?.length}, expected ${subset.length}`,
    );
  }

  let bestIndex = -1;
  let bestValue = Number.NEGATIVE_INFINITY;
  for (let index = 0; index < policy.length; index += 1) {
    if (!subset[index].legal) continue;
    const value = Number(policy[index]);
    if (Number.isFinite(value) && value > bestValue) {
      bestValue = value;
      bestIndex = index;
    }
  }
  const priorIndex = bestIndex >= 0 ? bestIndex : 0;

  if (
    search
    && phase === 'play'
    && game.round
    && subset.length >= 2
    && subset.length <= search.maxActions
  ) {
    const teacherInSubset = indexMap.indexOf(teacher);
    const decision = searchChoose(
      game.round,
      seat,
      subset,
      policy as number[],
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
    return indexMap[decision.index] ?? 0;
  }

  return indexMap[priorIndex] ?? 0;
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
  if (!result.ok) throw new Error(`benchmark action failed: ${result.error}`);
  return result.state;
}

interface GameResult {
  win: boolean;
  top2: boolean;
  rank: number;
  scoreDiff: number;
}

async function runGame(
  gameIndex: number,
  modelSeat: Seat,
  modelUrl: string,
  target: number,
  maxRounds: number,
  seed: number,
  search: SearchConfig | null,
): Promise<GameResult> {
  let game = applyOrThrow(
    createGame({ target, seed: seed + gameIndex * 101 }),
    { type: 'START_ROUND' },
  );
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
      const observation = buildObservation(game, soloSeat, 'reveal');
      if (observation) {
        const index = soloSeat === modelSeat
          ? await modelIndex(observation, modelUrl, null, game, soloSeat, 'reveal')
          : heuristicIndex(game, soloSeat, 'reveal', observation.actions);
        const action = observation.actions[index] ?? observation.actions[0];
        if (action.type === ACTION_TYPE.REVEAL) {
          game = applyOrThrow(game, { type: 'REVEAL', player: soloSeat });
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
    const index = seat === modelSeat
      ? await modelIndex(observation, modelUrl, search, game, seat, phase)
      : heuristicIndex(game, seat, phase, observation.actions);
    const action = observation.actions[index] ?? observation.actions[0];
    const gameAction = toGameAction(seat, action);
    if (!gameAction) break;
    game = applyOrThrow(game, gameAction);
  }

  const standings = rankByScore(game.scores);
  const modelRank = standings.find((standing) => standing.seat === modelSeat)?.rank ?? 4;
  const otherScores = ([0, 1, 2, 3] as Seat[])
    .filter((seat) => seat !== modelSeat)
    .map((seat) => game.scores[seat]);
  return {
    win: modelRank === 1,
    top2: modelRank <= 2,
    rank: modelRank,
    scoreDiff: game.scores[modelSeat] - Math.max(...otherScores),
  };
}

function arg(name: string, fallback: string): string {
  const index = process.argv.indexOf(`--${name}`);
  if (index < 0) return fallback;
  return process.argv[index + 1] ?? fallback;
}

async function main(): Promise<void> {
  const modelUrl = arg('model-url', 'http://127.0.0.1:8766/predict');
  const games = Math.max(1, Number(arg('games', '8')));
  const target = Math.max(1, Number(arg('target', '5')));
  const maxRounds = Math.max(1, Number(arg('max-rounds', '8')));
  const seed = Math.max(1, Number(arg('seed', '1')));

  const searchRollouts = Math.max(0, Number(arg('search-rollouts', '0')));
  const search: SearchConfig | null = searchRollouts > 0
    ? {
      rollouts: searchRollouts,
      topK: Math.max(2, Number(arg('search-topk', '6'))),
      priorWeight: Number(arg('search-prior', '0.15')),
      maxActions: Math.max(2, Number(arg('search-max-actions', '24'))),
    }
    : null;

  let wins = 0;
  let top2 = 0;
  let rankSum = 0;
  let scoreDiffSum = 0;
  const ranks: number[] = [];
  const scoreDiffs: number[] = [];

  for (let gameIndex = 0; gameIndex < games; gameIndex += 1) {
    const modelSeat = (gameIndex % 4) as Seat;
    const result = await runGame(
      gameIndex,
      modelSeat,
      modelUrl,
      target,
      maxRounds,
      seed,
      search,
    );
    wins += result.win ? 1 : 0;
    top2 += result.top2 ? 1 : 0;
    rankSum += result.rank;
    scoreDiffSum += result.scoreDiff;
    ranks.push(result.rank);
    scoreDiffs.push(result.scoreDiff);
    console.error(
      `[benchmark] game ${gameIndex + 1}/${games} seat=${modelSeat} `
      + `rank=${result.rank} scoreDiff=${result.scoreDiff.toFixed(2)}`,
    );
  }

  const payload = {
    games,
    wins,
    win_rate: wins / games,
    top2_rate: top2 / games,
    avg_rank: rankSum / games,
    avg_score_diff: scoreDiffSum / games,
    model_errors: modelErrors,
    model_url: modelUrl,
    seed,
    target,
    max_rounds: maxRounds,
    search,
    ranks,
    score_diffs: scoreDiffs,
  };
  console.log(JSON.stringify(payload));
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
