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

interface RawSample {
  phase: BridgePhase;
  observation: BridgeObservation;
  chosenIndex: number;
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

let fallbackCount = 0;

function actionKey(type: number, cards: readonly string[] = []): string {
  return `${type}:${[...cards].sort().join(',')}`;
}

function resolveIndex(
  actions: readonly BridgeAction[],
  key: string,
): number {
  const index = findActionIndex(actions, key);
  if (index < 0) fallbackCount += 1;
  return index >= 0 ? index : 0;
}

function chooseIndex(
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

interface Decision {
  readonly observation: BridgeObservation;
  readonly index: number;
  readonly action: BridgeAction;
}

function decide(
  game: GameState,
  seat: Seat,
  phase: BridgePhase,
): Decision | null {
  const observation = buildObservation(game, seat, phase);
  if (!observation) return null;
  const index = chooseIndex(game, seat, phase, observation.actions);
  return {
    observation,
    index,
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
    chosenIndex: decision.index,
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
    throw new Error(`self-play action failed: ${result.error}`);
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
  const allSeats: Seat[] = [0, 1, 2, 3];

  for (const sample of samples) {
    const side = new Set(sample.sideSeats);
    const myScore = Math.max(...sample.sideSeats.map((seat) => scores[seat]));
    const opponents = allSeats.filter((seat) => !side.has(seat));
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
): RawSample[] {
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

    // The solo reveal decision is independent of the current actor.
    if (
      !revealConsidered
      && round.teams.solo
      && round.teams.soloSeat !== undefined
      && !round.revealedSolo
      && canReveal(game, round.teams.soloSeat)
    ) {
      const soloSeat = round.teams.soloSeat;
      const decision = decide(game, soloSeat, 'reveal');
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

    const decision = decide(game, seat, phase);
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

function oneHot(index: number, length: number): number[] {
  const values = new Array<number>(length).fill(0);
  if (index >= 0 && index < length) values[index] = 1;
  return values;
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
    policy: oneHot(sample.chosenIndex, observation.actions.length),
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
  const target = Math.max(1, Number(arg('target', '1')));
  const maxSamples = Math.max(1, Number(arg('max-samples', '200')));
  const maxRounds = Math.max(1, Number(arg('max-rounds', '10')));
  const seed = Math.max(1, Number(arg('seed', '1')));
  const out = arg('out', 'training/data/selfplay.jsonl');

  const samples: RawSample[] = [];
  for (let match = 0; match < matches && samples.length < maxSamples; match += 1) {
    const matchSamples = playMatch(target, seed + match * 101, maxRounds);
    samples.push(...matchSamples);
  }

  if (samples.length === 0) {
    throw new Error('self-play generated no samples');
  }

  const counts: Record<string, number> = {};
  for (const sample of samples) {
    counts[sample.phase] = (counts[sample.phase] ?? 0) + 1;
  }

  fs.mkdirSync(path.dirname(out), { recursive: true });
  fs.writeFileSync(out, `${samples.map(serialize).join('\n')}\n`, 'utf8');

  console.log(`[selfplay] wrote ${samples.length} samples to ${out}`);
  console.log(`[selfplay] phases ${JSON.stringify(counts)}`);
  console.log(`[selfplay] fallbacks=${fallbackCount}`);
  console.log(`[selfplay] target=${target} matches=${matches} seed=${seed}`);
}

try {
  main();
} catch (error) {
  console.error(error);
  process.exit(1);
}
