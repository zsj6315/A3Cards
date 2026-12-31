import {
  compareCards,
  compareCardsFull,
  RANK_VALUE,
  SUIT_VALUE,
  type Card,
  type Rank,
  type Suit,
} from './cards';

export type ComboKind =
  | 'single'
  | 'pair'
  | 'triple'
  | 'straight'
  | 'flush'
  | 'full-house'
  | 'bomb'
  | 'straight-flush';

export interface Combo {
  readonly kind: ComboKind;
  readonly cards: readonly Card[];
  readonly size: number;
  readonly rep: Card;
  readonly classRank: number;
  readonly suit?: Suit;
  readonly straightTop?: Rank;
}

const STRAIGHT_RANKS: readonly (readonly Rank[])[] = [
  ['3', '4', '5', '6', '7'],
  ['4', '5', '6', '7', '8'],
  ['5', '6', '7', '8', '9'],
  ['6', '7', '8', '9', '10'],
  ['7', '8', '9', '10', 'J'],
  ['8', '9', '10', 'J', 'Q'],
  ['9', '10', 'J', 'Q', 'K'],
  ['10', 'J', 'Q', 'K', 'A'],
];

const FIVE_CLASS: Readonly<Record<
  'straight' | 'flush' | 'full-house' | 'bomb' | 'straight-flush',
  number
>> = {
  straight: 0,
  flush: 1,
  'full-house': 2,
  bomb: 3,
  'straight-flush': 4,
};

function highest(cards: readonly Card[]): Card {
  return cards.reduce((best, card) => {
    const cmp = compareCards(card, best);
    if (cmp > 0) return card;
    if (cmp === 0 && compareCardsFull(card, best) > 0) return card;
    return best;
  });
}

function findStraight(ranks: readonly Rank[]): readonly Rank[] | null {
  if (new Set(ranks).size !== 5) return null;
  const set = new Set(ranks);
  return STRAIGHT_RANKS.find((seq) => seq.every((rank) => set.has(rank))) ?? null;
}

function countRanks(cards: readonly Card[]): Map<Rank, number> {
  const counts = new Map<Rank, number>();
  for (const card of cards) {
    counts.set(card.rank, (counts.get(card.rank) ?? 0) + 1);
  }
  return counts;
}

export function classify(cards: readonly Card[]): Combo | null {
  if (new Set(cards.map((card) => card.id)).size !== cards.length) return null;

  if (cards.length === 1) {
    const card = cards[0];
    return { kind: 'single', cards: [...cards], size: 1, rep: card, classRank: 0 };
  }

  if (cards.length === 2) {
    if (cards[0].rank !== cards[1].rank) return null;
    return {
      kind: 'pair',
      cards: [...cards],
      size: 2,
      rep: highest(cards),
      classRank: 0,
    };
  }

  if (cards.length === 3) {
    if (!(cards[0].rank === cards[1].rank && cards[1].rank === cards[2].rank)) {
      return null;
    }
    return {
      kind: 'triple',
      cards: [...cards],
      size: 3,
      rep: highest(cards),
      classRank: 0,
    };
  }

  if (cards.length !== 5) return null;

  const counts = countRanks(cards);
  const ranks = [...counts.keys()];
  const straight = findStraight(ranks);
  const sameSuit = cards.every((card) => card.suit === cards[0].suit);

  if (straight) {
    const top = straight[straight.length - 1];
    const rep = cards.find((card) => card.rank === top);
    if (!rep) return null;
    if (sameSuit) {
      return {
        kind: 'straight-flush',
        cards: [...cards],
        size: 5,
        rep,
        classRank: FIVE_CLASS['straight-flush'],
        suit: cards[0].suit,
        straightTop: top,
      };
    }
    return {
      kind: 'straight',
      cards: [...cards],
      size: 5,
      rep,
      classRank: FIVE_CLASS.straight,
      straightTop: top,
    };
  }

  if (sameSuit) {
    return {
      kind: 'flush',
      cards: [...cards],
      size: 5,
      rep: highest(cards),
      classRank: FIVE_CLASS.flush,
      suit: cards[0].suit,
    };
  }

  const tripleRank = ranks.find((rank) => counts.get(rank) === 3);
  const pairRank = ranks.find((rank) => counts.get(rank) === 2);
  if (tripleRank && pairRank && ranks.length === 2) {
    const triple = cards.filter((card) => card.rank === tripleRank);
    return {
      kind: 'full-house',
      cards: [...cards],
      size: 5,
      rep: highest(triple),
      classRank: FIVE_CLASS['full-house'],
    };
  }

  const quadRank = ranks.find((rank) => counts.get(rank) === 4);
  if (quadRank) {
    const rep = cards.find((card) => card.rank === quadRank && card.suit === 'S');
    if (!rep) return null;
    return {
      kind: 'bomb',
      cards: [...cards],
      size: 5,
      rep,
      classRank: FIVE_CLASS.bomb,
    };
  }

  return null;
}

export function compareCombos(a: Combo, b: Combo): number {
  if (a.size !== b.size) {
    throw new Error('Cannot compare combos of different sizes');
  }

  if (a.size === 5 && a.classRank !== b.classRank) {
    return Math.sign(a.classRank - b.classRank);
  }

  if (
    a.size === 5
    && (a.kind === 'flush' || a.kind === 'straight-flush')
    && (b.kind === 'flush' || b.kind === 'straight-flush')
  ) {
    const suitDiff = SUIT_VALUE[a.suit as Suit] - SUIT_VALUE[b.suit as Suit];
    if (suitDiff !== 0) return Math.sign(suitDiff);
  }

  return compareCards(a.rep, b.rep);
}

/** 同张数，且不小于上一手（相等可以接）。 */
export function canFollow(previous: Combo, next: Combo): boolean {
  return previous.size === next.size && compareCombos(next, previous) >= 0;
}

export function comboLabel(combo: Combo): string {
  const kind: Readonly<Record<ComboKind, string>> = {
    single: '单牌',
    pair: '一对',
    triple: '三张',
    straight: '顺子',
    flush: '同花',
    'full-house': '一铺',
    bomb: '炸弹',
    'straight-flush': '同花顺',
  };
  return `${kind[combo.kind]}(${combo.cards.map((c) => c.id).join(',')})`;
}

export function comboRankValue(combo: Combo): number {
  return RANK_VALUE[combo.rep.rank];
}
