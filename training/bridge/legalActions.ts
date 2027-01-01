import {
  RANK_VALUE,
  RANKS,
  SUITS,
  SUIT_VALUE,
  canFollow,
  classify,
  isReturnForbidden,
  type Card,
  type Combo,
  type ComboKind,
  type GameAction,
  type GameState,
  type RoundState,
  type Seat,
} from '../../src/game/index.ts';

export const GLOBAL_FEAT_DIM = 48;
export const CARD_FEAT_DIM = 32;
export const PLAYER_FEAT_DIM = 24;
export const ACTION_FEAT_DIM = 25;

export type BridgePhase = 'play' | 'return' | 'pick' | 'reveal';

export const ACTION_TYPE = {
  PLAY: 0,
  PASS: 1,
  RETURN: 2,
  PICK: 3,
  REVEAL: 4,
  DECLINE_REVEAL: 5,
} as const;

type ActionType = typeof ACTION_TYPE[keyof typeof ACTION_TYPE];

export interface BridgeAction {
  readonly type: ActionType;
  readonly cards: string[];
  readonly feats: number[];
  readonly legal: boolean;
  readonly combo?: Combo;
}

const COMBO_KIND_INDEX: Readonly<Record<ComboKind, number>> = {
  single: 0,
  pair: 1,
  triple: 2,
  straight: 3,
  flush: 4,
  'full-house': 5,
  bomb: 6,
  'straight-flush': 7,
};

const PLAY_SIZES = [1, 2, 3, 5] as const;

function combinations<T>(items: readonly T[], size: number): T[][] {
  if (size === 0) return [[]];
  if (items.length < size) return [];
  const [first, ...rest] = items;
  return [
    ...combinations(rest, size - 1).map((combo) => [first, ...combo]),
    ...combinations(rest, size),
  ];
}

function rankCounts(cards: readonly Card[]): Map<string, number> {
  const counts = new Map<string, number>();
  for (const card of cards) {
    counts.set(card.rank, (counts.get(card.rank) ?? 0) + 1);
  }
  return counts;
}

export function structureScore(hand: readonly Card[]): number {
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
  const suits = new Map<string, number>();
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

function breakCost(hand: readonly Card[], cards: readonly Card[]): number {
  const handCounts = rankCounts(hand);
  const playCounts = rankCounts(cards);
  let cost = 0;
  for (const [rank, count] of handCounts) {
    if (count < 2) continue;
    const used = playCounts.get(rank) ?? 0;
    if (used > 0 && used < count) cost += 4;
  }
  return cost;
}

function isDiamondFour(card: Card): boolean {
  return card.rank === '4' && card.suit === 'D';
}

function isIdentityCard(card: Card): boolean {
  return (card.rank === 'A' && card.suit === 'S')
    || (card.rank === '3' && card.suit === 'S');
}

function buildActionFeats(input: {
  type: ActionType;
  combo?: Combo;
  beatsLast: boolean;
  cardsUsed: number;
  remainingCount: number;
  structureDelta: number;
  control: number;
  breaksStructure: boolean;
  identityUsed: boolean;
  diamondFourUsed: boolean;
}): number[] {
  const feats = new Array<number>(ACTION_FEAT_DIM).fill(0);
  if (input.combo) {
    feats[COMBO_KIND_INDEX[input.combo.kind]] = 1;
    feats[8] = input.combo.size / 5;
    feats[9] = input.combo.classRank / 8;
    feats[10] = RANK_VALUE[input.combo.rep.rank] / 16;
    feats[11] = SUIT_VALUE[input.combo.rep.suit] / 4;
  }
  feats[12] = input.beatsLast ? 1 : 0;
  feats[13] = input.cardsUsed / 13;
  feats[14] = input.remainingCount / 13;
  feats[15] = input.type === ACTION_TYPE.PASS ? 1 : 0;
  feats[16] = input.type === ACTION_TYPE.RETURN ? 1 : 0;
  feats[17] = input.type === ACTION_TYPE.PICK ? 1 : 0;
  feats[18] = input.type === ACTION_TYPE.REVEAL ? 1 : 0;
  feats[19] = input.type === ACTION_TYPE.DECLINE_REVEAL ? 1 : 0;
  feats[20] = Math.max(-1, Math.min(1, input.structureDelta / 50));
  feats[21] = Math.max(0, Math.min(1, input.control / 50));
  feats[22] = input.breaksStructure ? 1 : 0;
  feats[23] = input.identityUsed ? 1 : 0;
  feats[24] = input.diamondFourUsed ? 1 : 0;
  return feats;
}

function makePlayAction(
  hand: readonly Card[],
  cards: readonly Card[],
  combo: Combo,
  beatsLast: boolean,
): BridgeAction {
  const remaining = hand.length - cards.length;
  const ids = cards.map((card) => card.id);
  return {
    type: ACTION_TYPE.PLAY,
    cards: ids,
    feats: buildActionFeats({
      type: ACTION_TYPE.PLAY,
      combo,
      beatsLast,
      cardsUsed: cards.length,
      remainingCount: remaining,
      structureDelta: structureScore(hand.filter((card) => !ids.includes(card.id)))
        - structureScore(hand),
      control: controlCost(combo),
      breaksStructure: breakCost(hand, cards) > 0,
      identityUsed: cards.some(isIdentityCard),
      diamondFourUsed: cards.some(isDiamondFour),
    }),
    legal: true,
    combo,
  };
}

function makePassAction(): BridgeAction {
  return {
    type: ACTION_TYPE.PASS,
    cards: [],
    feats: buildActionFeats({
      type: ACTION_TYPE.PASS,
      beatsLast: false,
      cardsUsed: 0,
      remainingCount: 0,
      structureDelta: 0,
      control: 0,
      breaksStructure: false,
      identityUsed: false,
      diamondFourUsed: false,
    }),
    legal: true,
  };
}

function sortActions(actions: BridgeAction[]): BridgeAction[] {
  return actions.sort((a, b) => (
    a.type - b.type
    || a.cards.join(',').localeCompare(b.cards.join(','))
  ));
}

export function enumeratePlayActions(
  round: RoundState,
  seat: Seat,
): BridgeAction[] {
  if (round.phase !== 'playing' || round.turn !== seat) return [];
  const hand = round.players[seat].hand;
  if (hand.length === 0) return [];
  const last = round.trick.lastPlay;
  const actions: BridgeAction[] = [];

  if (!round.firstPlayMade) {
    for (const size of PLAY_SIZES) {
      for (const cards of combinations(hand, size)) {
        if (!cards.some(isDiamondFour)) continue;
        const combo = classify(cards);
        if (!combo) continue;
        actions.push(makePlayAction(hand, cards, combo, false));
      }
    }
    return sortActions(actions);
  }

  if (!last) {
    for (const size of PLAY_SIZES) {
      for (const cards of combinations(hand, size)) {
        const combo = classify(cards);
        if (!combo) continue;
        actions.push(makePlayAction(hand, cards, combo, false));
      }
    }
    return sortActions(actions);
  }

  if (last.combo.size <= hand.length) {
    for (const cards of combinations(hand, last.combo.size)) {
      const combo = classify(cards);
      if (!combo || !canFollow(last.combo, combo)) continue;
      actions.push(makePlayAction(hand, cards, combo, true));
    }
  }
  actions.push(makePassAction());
  return sortActions(actions);
}

export function enumerateReturnActions(
  game: GameState,
  seat: Seat,
): BridgeAction[] {
  if (game.phase !== 'returning' || !game.round || !game.inter) return [];
  const need = game.inter.pendingReturn[seat] ?? 0;
  if (need <= 0) return [];
  const hand = game.round.players[seat].hand;
  const eligible = hand.filter((card) => !isReturnForbidden(card));
  if (eligible.length < need) return [];

  const actions: BridgeAction[] = [];
  for (const cards of combinations(eligible, need)) {
    const ids = cards.map((card) => card.id);
    actions.push({
      type: ACTION_TYPE.RETURN,
      cards: ids,
      feats: buildActionFeats({
        type: ACTION_TYPE.RETURN,
        beatsLast: false,
        cardsUsed: need,
        remainingCount: hand.length - need,
        structureDelta: structureScore(hand.filter((card) => !ids.includes(card.id)))
          - structureScore(hand),
        control: 0,
        breaksStructure: breakCost(hand, cards) > 0,
        identityUsed: cards.some(isIdentityCard),
        diamondFourUsed: cards.some(isDiamondFour),
      }),
      legal: true,
    });
  }
  return sortActions(actions);
}

export function enumeratePickActions(
  game: GameState,
  seat: Seat,
): BridgeAction[] {
  if (game.phase !== 'picking' || !game.inter) return [];
  if (game.inter.pickSequence[game.inter.pickIndex] !== seat) return [];
  const actions: BridgeAction[] = [];
  for (const card of game.inter.returnPool) {
    actions.push({
      type: ACTION_TYPE.PICK,
      cards: [card.id],
      feats: buildActionFeats({
        type: ACTION_TYPE.PICK,
        beatsLast: false,
        cardsUsed: 1,
        remainingCount: 0,
        structureDelta: 0,
        control: 0,
        breaksStructure: false,
        identityUsed: isIdentityCard(card),
        diamondFourUsed: isDiamondFour(card),
      }),
      legal: true,
    });
  }
  return sortActions(actions);
}

export function canReveal(game: GameState, seat: Seat): boolean {
  const round = game.round;
  if (!round) return false;
  if (round.phase !== 'playing') return false;
  if (!round.teams.solo || round.teams.soloSeat !== seat) return false;
  if (round.revealedSolo || round.firstPlayMade) return false;
  if (game.phase === 'playing') return game.lastTribute === null;
  if (game.phase === 'returning' && game.inter) {
    return game.inter.returnPool.length === 0
      && Object.values(game.inter.pendingReturn).every((count) => count > 0);
  }
  return false;
}

export function enumerateRevealActions(
  game: GameState,
  seat: Seat,
): BridgeAction[] {
  if (!canReveal(game, seat)) return [];
  return [
    {
      type: ACTION_TYPE.REVEAL,
      cards: [],
      feats: buildActionFeats({
        type: ACTION_TYPE.REVEAL,
        beatsLast: false,
        cardsUsed: 0,
        remainingCount: game.round?.players[seat].hand.length ?? 0,
        structureDelta: 0,
        control: 0,
        breaksStructure: false,
        identityUsed: false,
        diamondFourUsed: false,
      }),
      legal: true,
    },
    {
      type: ACTION_TYPE.DECLINE_REVEAL,
      cards: [],
      feats: buildActionFeats({
        type: ACTION_TYPE.DECLINE_REVEAL,
        beatsLast: false,
        cardsUsed: 0,
        remainingCount: game.round?.players[seat].hand.length ?? 0,
        structureDelta: 0,
        control: 0,
        breaksStructure: false,
        identityUsed: false,
        diamondFourUsed: false,
      }),
      legal: true,
    },
  ];
}

export function legalActions(
  game: GameState,
  seat: Seat,
  phase: BridgePhase,
): BridgeAction[] {
  switch (phase) {
    case 'play':
      return game.round ? enumeratePlayActions(game.round, seat) : [];
    case 'return':
      return enumerateReturnActions(game, seat);
    case 'pick':
      return enumeratePickActions(game, seat);
    case 'reveal':
      return enumerateRevealActions(game, seat);
    default:
      return [];
  }
}

export function actionKey(action: BridgeAction): string {
  return `${action.type}:${[...action.cards].sort().join(',')}`;
}

/** 动作的廉价启发式分数（与 AiPlayer.playScore 的主干一致），用于超大动作空间的候选裁剪。 */
export function proxyScore(action: BridgeAction): number {
  if (action.type === ACTION_TYPE.PASS) return 0;
  const feats = action.feats;
  const cardsUsed = (feats[13] ?? 0) * 13;
  const structureDelta = (feats[20] ?? 0) * 50;
  const control = (feats[21] ?? 0) * 50;
  return cardsUsed * 6 + structureDelta * 1.5 - control * 0.8;
}

/**
 * 模型推理的动作数上限。
 *
 * 回牌阶段手牌可能超过 13 张（收到贡牌后），合法动作可达 C(22,9) ≈ 50 万，
 * 直接发给模型会让 collate 内存爆掉。这里按代理分数保留前 ``cap`` 个动作。
 */
export const MODEL_ACTION_CAP = 512;

export function selectActionsForModel(
  actions: readonly BridgeAction[],
  cap: number = MODEL_ACTION_CAP,
  mustInclude = -1,
): { readonly subset: BridgeAction[]; readonly indexMap: number[] } {
  if (actions.length <= cap) {
    return {
      subset: [...actions],
      indexMap: actions.map((_, index) => index),
    };
  }
  const scored = actions.map((action, index) => ({
    index,
    score: proxyScore(action),
  }));
  scored.sort((a, b) => b.score - a.score || a.index - b.index);
  const keep = new Set<number>(
    scored.slice(0, cap).map((entry) => entry.index),
  );
  if (mustInclude >= 0 && mustInclude < actions.length) keep.add(mustInclude);
  const ordered = [...keep].sort((a, b) => a - b);
  return {
    subset: ordered.map((index) => actions[index]),
    indexMap: ordered,
  };
}

export function findActionIndex(
  actions: readonly BridgeAction[],
  key: string,
): number {
  return actions.findIndex((action) => actionKey(action) === key);
}

export function toGameAction(
  seat: Seat,
  action: BridgeAction,
): GameAction | null {
  switch (action.type) {
    case ACTION_TYPE.PLAY:
      return { type: 'PLAY', player: seat, cards: action.cards };
    case ACTION_TYPE.PASS:
      return { type: 'PASS', player: seat };
    case ACTION_TYPE.RETURN:
      return { type: 'RETURN', player: seat, cards: action.cards };
    case ACTION_TYPE.PICK:
      return { type: 'PICK', player: seat, card: action.cards[0] };
    case ACTION_TYPE.REVEAL:
      return { type: 'REVEAL', player: seat };
    case ACTION_TYPE.DECLINE_REVEAL:
      return null;
    default:
      return null;
  }
}

export const BRIDGE_CARD_IDS: readonly string[] = RANKS.flatMap((rank) => (
  SUITS.map((suit) => `${suit}-${rank}`)
));
