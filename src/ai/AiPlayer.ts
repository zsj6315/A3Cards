import {
  compareCardsFull,
  RANK_VALUE,
  type Card,
  type Rank,
  type Suit,
} from '../game';
import {
  canFollow,
  classify,
  comboRankValue,
  type Combo,
} from '../game';
import type { GameAction, GameState } from '../game';
import { nextActive, type RoundState, type Seat } from '../game';
import { isReturnForbidden } from '../game';

export interface AiPlay {
  readonly cards: string[];
  readonly combo: Combo;
}

export type AiPlayDecision = { readonly play: AiPlay } | { readonly pass: true };

const STRAIGHT_SEQUENCES: readonly (readonly Rank[])[] = [
  ['3', '4', '5', '6', '7'],
  ['4', '5', '6', '7', '8'],
  ['5', '6', '7', '8', '9'],
  ['6', '7', '8', '9', '10'],
  ['7', '8', '9', '10', 'J'],
  ['8', '9', '10', 'J', 'Q'],
  ['9', '10', 'J', 'Q', 'K'],
  ['10', 'J', 'Q', 'K', 'A'],
];

function combinations<T>(items: readonly T[], size: number): T[][] {
  if (size === 0) return [[]];
  if (items.length < size) return [];
  const [first, ...rest] = items;
  return [
    ...combinations(rest, size - 1).map((combo) => [first, ...combo]),
    ...combinations(rest, size),
  ];
}

function cardsKey(cards: readonly Card[]): string {
  return cards.map((card) => card.id).sort().join(',');
}

function rankCounts(hand: readonly Card[]): Map<Rank, number> {
  const counts = new Map<Rank, number>();
  for (const card of hand) {
    counts.set(card.rank, (counts.get(card.rank) ?? 0) + 1);
  }
  return counts;
}

/**
 * 粗略手牌结构分：对子/三张/炸弹、潜在顺子/同花、2/3 控制牌加分，散牌扣分。
 * 不追求精确覆盖，只用于比较“出牌后是否更整齐”。
 */
function structureScore(hand: readonly Card[]): number {
  const counts = rankCounts(hand);
  let score = 0;

  for (const [rank, count] of counts) {
    if (count === 2) score += 6;
    else if (count === 3) score += 14;
    else if (count >= 4) score += 30;
    else score -= 3;

    if (rank === '2' || rank === '3') score += 5;
    else if (rank === 'A') score += 2;
    else if (rank === 'K') score += 1;
  }

  for (const sequence of STRAIGHT_SEQUENCES) {
    if (sequence.every((rank) => counts.has(rank))) score += 7;
  }

  const suits = new Map<Suit, number>();
  for (const card of hand) {
    suits.set(card.suit, (suits.get(card.suit) ?? 0) + 1);
  }
  for (const count of suits.values()) {
    if (count >= 5) score += 5 + (count - 5);
  }

  return score;
}

function controlCost(combo: Combo): number {
  let cost = 0;
  for (const card of combo.cards) {
    if (card.rank === '2' || card.rank === '3') cost += 12;
    else if (card.rank === 'A') cost += 4;
    else if (RANK_VALUE[card.rank] >= 10) cost += 1.5;
  }

  switch (combo.kind) {
    case 'bomb':
      cost += 24;
      break;
    case 'straight-flush':
      cost += 30;
      break;
    case 'full-house':
      cost += 5;
      break;
    case 'flush':
      cost += 4;
      break;
    case 'straight':
      cost += 1;
      break;
    default:
      break;
  }

  return cost;
}

function comboStrength(combo: Combo): number {
  return comboRankValue(combo)
    + combo.classRank * 2
    + (combo.kind === 'bomb' ? 8 : 0)
    + (combo.kind === 'straight-flush' ? 12 : 0);
}

type KnownTeam = 'identity' | 'other';

interface PublicTeams {
  readonly own: KnownTeam;
  readonly teamOf: (seat: Seat) => KnownTeam | null;
}

function isIdentity(card: Card): boolean {
  return (card.rank === 'A' && card.suit === 'S')
    || (card.rank === '3' && card.suit === 'S');
}

/**
 * 只基于该 AI 自己的手牌、已打出的身份牌和独食公布情况推断队伍。
 * 不读取其他玩家的隐藏手牌，也不使用引擎的隐藏队伍分组。
 */
function publicTeams(state: RoundState, aiSeat: Seat): PublicTeams {
  const hand = state.players[aiSeat].hand;
  const ownIdentities = hand.filter(isIdentity).length;
  const own: KnownTeam = ownIdentities > 0 ? 'identity' : 'other';
  const soloByOwn = ownIdentities >= 2;

  const known = new Map<string, Seat>();
  for (const card of hand) {
    if (isIdentity(card)) known.set(card.id, aiSeat);
  }
  for (const play of state.history) {
    for (const card of play.cards) {
      if (isIdentity(card)) known.set(card.id, play.player);
    }
  }

  const count = known.size;
  const heldIdentityCount = new Map<Seat, number>();
  for (const holder of known.values()) {
    heldIdentityCount.set(holder, (heldIdentityCount.get(holder) ?? 0) + 1);
  }
  const soloByPlay = [...heldIdentityCount.values()].some((value) => value >= 2);
  const soloSeat = state.revealedSolo && state.teams.solo
    ? state.teams.soloSeat
    : undefined;

  const teamOf = (seat: Seat): KnownTeam | null => {
    if (seat === aiSeat) return own;
    if (soloSeat !== undefined) {
      return seat === soloSeat ? 'identity' : 'other';
    }
    if (soloByOwn) return 'other';
    if (soloByPlay) {
      return (heldIdentityCount.get(seat) ?? 0) >= 2 ? 'identity' : 'other';
    }
    if ([...known.values()].includes(seat)) return 'identity';
    if (count >= 2) return 'other';
    return null;
  };

  return { own, teamOf };
}

function remainingHand(hand: readonly Card[], play: AiPlay): Card[] {
  const ids = new Set(play.cards);
  return hand.filter((card) => !ids.has(card.id));
}
/** 拆开对子/三张等现成结构的代价。 */
function breakCost(hand: readonly Card[], play: AiPlay): number {
  const handCounts = rankCounts(hand);
  const playCounts = rankCounts(play.combo.cards);
  let cost = 0;
  for (const [rank, count] of handCounts) {
    if (count < 2) continue;
    const used = playCounts.get(rank) ?? 0;
    if (used > 0 && used < count) cost += 4;
  }
  return cost;
}

function playScore(
  state: RoundState,
  seat: Seat,
  hand: readonly Card[],
  handScore: number,
  play: AiPlay,
  teams: PublicTeams,
): number {
  const remaining = remainingHand(hand, play);
  const structureGain = structureScore(remaining) - handScore;
  let score = play.cards.length * 6
    + structureGain * 1.5
    - controlCost(play.combo) * 0.8;

  if (remaining.length === 0) score += 1000;
  else if (remaining.length <= 2) score += 6;

  const lastPlayer = state.trick.lastPlayer;

  if (lastPlayer === null) {
    const next = nextActive(state, seat);
    const nextCount = state.players[next].hand.length;
    const nextTeam = teams.teamOf(next);
    if (nextTeam === null) {
      // 身份未明，不按队友/对手处理
    } else if (nextTeam !== teams.own && nextCount <= 2) {
      score += comboStrength(play.combo) * 1.2;
    } else if (nextTeam === teams.own && nextCount <= 2) {
      score -= comboStrength(play.combo) * 1.2;
    }
  } else {
    const lastTeam = teams.teamOf(lastPlayer);
    if (lastTeam === teams.own && state.players[lastPlayer].hand.length > 2) {
      score -= comboStrength(play.combo) * 0.8;
    }
  }

  return score;
}

function bestPlay(
  state: RoundState,
  seat: Seat,
  hand: readonly Card[],
  candidates: readonly AiPlay[],
  teams: PublicTeams,
): AiPlay | null {
  const handScore = structureScore(hand);
  let best: AiPlay | null = null;
  let bestScore = Number.NEGATIVE_INFINITY;

  for (const play of candidates) {
    const score = playScore(state, seat, hand, handScore, play, teams);
    if (
      score > bestScore
      || (score === bestScore && best !== null
        && cardsKey(play.combo.cards).localeCompare(cardsKey(best.combo.cards)) < 0)
    ) {
      best = play;
      bestScore = score;
    }
  }

  return best;
}

function leadCandidates(hand: readonly Card[]): AiPlay[] {
  const plays: AiPlay[] = [];
  for (const size of [1, 2, 3, 5]) {
    for (const cards of combinations(hand, size)) {
      const combo = classify(cards);
      if (!combo) continue;
      plays.push({ cards: cards.map((card) => card.id), combo });
    }
  }
  return plays;
}

function followCandidates(
  hand: readonly Card[],
  last: Combo,
): AiPlay[] {
  const plays: AiPlay[] = [];
  for (const cards of combinations(hand, last.size)) {
    const combo = classify(cards);
    if (!combo || !canFollow(last, combo)) continue;
    plays.push({ cards: cards.map((card) => card.id), combo });
  }
  return plays;
}

function finishPlay(hand: readonly Card[], last: Combo | null): AiPlay | null {
  const combo = classify(hand);
  if (!combo) return null;
  if (last && !canFollow(last, combo)) return null;
  return { cards: hand.map((card) => card.id), combo };
}

/**
 * 简单策略：结构优先，弃弱留强；能走完就走完；队友的牌默认不压，
 * 对手余牌少时主动压制；控制牌（2/3、炸弹、同花顺）尽量保留。
 */
function choosePlayFor(
  state: RoundState,
  seat: Seat,
): AiPlayDecision | null {
  if (state.phase !== 'playing' || state.turn !== seat) return null;
  const hand = state.players[seat].hand;
  if (hand.length === 0) return null;

  if (!state.firstPlayMade) {
    const diamondFour = hand.find(
      (card) => card.rank === '4' && card.suit === 'D',
    );
    if (!diamondFour) return null;
    const combo = classify([diamondFour]);
    return combo ? { play: { cards: [diamondFour.id], combo } } : null;
  }

  const last = state.trick.lastPlay;
  const lastPlayer = state.trick.lastPlayer;
  const teams = publicTeams(state, seat);

  if (!last) {
    const finish = finishPlay(hand, null);
    if (finish) return { play: finish };

    const candidates = leadCandidates(hand);
    const best = bestPlay(state, seat, hand, candidates, teams);
    return best ? { play: best } : { pass: true };
  }

  const candidates = followCandidates(hand, last.combo);
  if (candidates.length === 0) return { pass: true };

  const finish = candidates.find((play) => play.cards.length === hand.length);
  if (finish) return { play: finish };

  if (lastPlayer !== null && lastPlayer !== seat && teams.teamOf(lastPlayer) === teams.own) {
    const teammateCount = state.players[lastPlayer].hand.length;

    // 队友快走完或已打出强牌：让牌
    if (teammateCount <= 2) return { pass: true };
    const lastStrength = comboRankValue(last.combo) + last.combo.classRank * 4;
    if (lastStrength >= 12 || last.combo.size >= 5) return { pass: true };

    // 队友出小牌时，只有用便宜且不拆结构的牌才接管；否则让牌
    const cheap = candidates.some((play) => (
      controlCost(play.combo) <= 2 && breakCost(hand, play) === 0
    ));
    if (!cheap) return { pass: true };
  }

  const best = bestPlay(state, seat, hand, candidates, teams);
  return best ? { play: best } : { pass: true };
}

function keepValue(card: Card, counts: ReadonlyMap<Rank, number>): number {
  const count = counts.get(card.rank) ?? 0;
  let value = RANK_VALUE[card.rank];
  if (count >= 2) value += 18;
  if (count >= 3) value += 12;
  if (count >= 4) value += 20;
  if (card.rank === '2' || card.rank === '3') value += 25;
  return value;
}

/** 回牌：回掉结构价值最低的牌，不拆对子/三张/炸弹，保留 2/3 控制牌。 */
function chooseReturnFor(state: GameState, seat: Seat): string[] | null {
  if (state.phase !== 'returning' || !state.round || !state.inter) return null;
  const need = state.inter.pendingReturn[seat] ?? 0;
  if (need === 0) return null;

  const hand = state.round.players[seat].hand;
  const counts = rankCounts(hand);
  const eligible = hand.filter((card) => !isReturnForbidden(card));
  if (eligible.length < need) return null;

  eligible.sort((a, b) => (
    keepValue(a, counts) - keepValue(b, counts)
    || compareCardsFull(a, b)
  ));

  return eligible.slice(0, need).map((card) => card.id);
}

/** 领回：优先拿能补成对子/顺子/同花或形成控制的牌，平手时拿最大。 */
function choosePickFor(state: GameState, seat: Seat): string | null {
  if (state.phase !== 'picking' || !state.inter) return null;
  if (state.inter.pickSequence[state.inter.pickIndex] !== seat) return null;
  if (state.inter.returnPool.length === 0) return null;

  const hand = state.round?.players[seat].hand ?? [];
  let best = state.inter.returnPool[0];
  let bestScore = Number.NEGATIVE_INFINITY;

  for (const card of state.inter.returnPool) {
    const score = structureScore([...hand, card]) + RANK_VALUE[card.rank] * 0.1;
    if (
      score > bestScore
      || (score === bestScore && compareCardsFull(card, best) > 0)
    ) {
      best = card;
      bestScore = score;
    }
  }

  return best.id;
}

function chooseActionFor(state: GameState, seat: Seat): GameAction | null {
  if (state.phase === 'playing' && state.round) {
    const decision = choosePlayFor(state.round, seat);
    if (!decision) return null;
    if ('pass' in decision) return { type: 'PASS', player: seat };
    return { type: 'PLAY', player: seat, cards: decision.play.cards };
  }

  if (state.phase === 'returning') {
    const cards = chooseReturnFor(state, seat);
    return cards ? { type: 'RETURN', player: seat, cards } : null;
  }

  if (state.phase === 'picking') {
    const card = choosePickFor(state, seat);
    return card ? { type: 'PICK', player: seat, card } : null;
  }

  return null;
}

export class AiPlayer {
  readonly seat: Seat;

  constructor(seat: Seat) {
    this.seat = seat;
  }

  choosePlay(state: RoundState): AiPlayDecision | null {
    return choosePlayFor(state, this.seat);
  }

  chooseReturn(state: GameState): string[] | null {
    return chooseReturnFor(state, this.seat);
  }

  choosePick(state: GameState): string | null {
    return choosePickFor(state, this.seat);
  }

  chooseAction(state: GameState): GameAction | null {
    return chooseActionFor(state, this.seat);
  }

  shouldRevealSolo(state: GameState): boolean {
    const round = state.round;
    if (!round || round.revealedSolo || round.firstPlayMade) return false;
    if (state.phase !== 'returning' && state.phase !== 'picking' && state.phase !== 'playing') {
      return false;
    }

    const hand = round.players[this.seat].hand;
    const identities = hand.filter(isIdentity).length;
    if (identities < 2) return false;

    const controls = hand.filter((card) => card.rank === '2' || card.rank === '3').length;
    return structureScore(hand) >= 26 && controls >= 2;
  }
}


