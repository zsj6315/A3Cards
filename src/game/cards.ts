export type Suit = 'D' | 'C' | 'H' | 'S';
export type Rank =
  | '4' | '5' | '6' | '7' | '8' | '9' | '10'
  | 'J' | 'Q' | 'K' | 'A' | '2' | '3';

export interface Card {
  readonly id: string;
  readonly rank: Rank;
  readonly suit: Suit;
}

export const SUITS: readonly Suit[] = ['D', 'C', 'H', 'S'];
export const RANKS: readonly Rank[] = [
  '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K', 'A', '2', '3',
];

export const RANK_VALUE: Readonly<Record<Rank, number>> = {
  '4': 4,
  '5': 5,
  '6': 6,
  '7': 7,
  '8': 8,
  '9': 9,
  '10': 10,
  J: 11,
  Q: 12,
  K: 13,
  A: 14,
  '2': 15,
  '3': 16,
};

export const SUIT_VALUE: Readonly<Record<Suit, number>> = {
  D: 0,
  C: 1,
  H: 2,
  S: 3,
};

export const SUIT_LABEL: Readonly<Record<Suit, string>> = {
  D: '♦',
  C: '♣',
  H: '♥',
  S: '♠',
};

/** 10 及以下不看花色。 */
export function isLowRank(rank: Rank): boolean {
  return RANK_VALUE[rank] <= 10;
}

/** 出牌比较：先数字；数字相同且 > 10 时看花色。 */
export function compareCards(a: Card, b: Card): number {
  const dr = RANK_VALUE[a.rank] - RANK_VALUE[b.rank];
  if (dr !== 0) return Math.sign(dr);
  if (isLowRank(a.rank)) return 0;
  return Math.sign(SUIT_VALUE[a.suit] - SUIT_VALUE[b.suit]);
}

/** 贡牌/回牌排序的严格全序：数字相同也看花色。 */
export function compareCardsFull(a: Card, b: Card): number {
  const dr = RANK_VALUE[a.rank] - RANK_VALUE[b.rank];
  if (dr !== 0) return Math.sign(dr);
  return Math.sign(SUIT_VALUE[a.suit] - SUIT_VALUE[b.suit]);
}

export const DECK: readonly Card[] = RANKS.flatMap((rank) =>
  SUITS.map((suit) => ({ id: `${suit}-${rank}`, rank, suit })),
);

export const CARD_BY_ID: ReadonlyMap<string, Card> = new Map(
  DECK.map((card) => [card.id, card]),
);

export function getCard(id: string): Card {
  const card = CARD_BY_ID.get(id);
  if (!card) throw new Error(`Unknown card id: ${id}`);
  return card;
}

export function createDeck(): Card[] {
  return [...DECK];
}

export function cardName(card: Card): string {
  return `${SUIT_LABEL[card.suit]}${card.rank}`;
}

export function sortByFullOrder(cards: readonly Card[]): Card[] {
  return [...cards].sort(compareCardsFull);
}

export function findCard(
  hands: readonly (readonly Card[])[],
  rank: Rank,
  suit: Suit,
): { seat: number; card: Card } | null {
  for (let seat = 0; seat < hands.length; seat += 1) {
    const card = hands[seat].find((c) => c.rank === rank && c.suit === suit);
    if (card) return { seat, card };
  }
  return null;
}
