import {
  RANK_VALUE,
  SUIT_VALUE,
  type Card,
  type Combo,
  type Rank,
} from '../game';

const STRAIGHT_ORDER: readonly Rank[] = [
  '3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K', 'A',
];

function straightValue(rank: Rank): number {
  return STRAIGHT_ORDER.indexOf(rank);
}

function byRankSuit(a: Card, b: Card): number {
  return RANK_VALUE[a.rank] - RANK_VALUE[b.rank]
    || SUIT_VALUE[a.suit] - SUIT_VALUE[b.suit];
}

function bySuit(a: Card, b: Card): number {
  return SUIT_VALUE[a.suit] - SUIT_VALUE[b.suit];
}

export function orderPlayCards(combo: Combo): Card[] {
  const cards = [...combo.cards];

  if (combo.kind === 'straight' || combo.kind === 'straight-flush') {
    return cards.sort((a, b) => straightValue(a.rank) - straightValue(b.rank));
  }

  if (combo.kind === 'flush') {
    return cards.sort(byRankSuit);
  }

  if (combo.kind === 'full-house' || combo.kind === 'bomb') {
    const targetCount = combo.kind === 'bomb' ? 4 : 3;
    const counts = new Map<Rank, number>();
    for (const card of cards) {
      counts.set(card.rank, (counts.get(card.rank) ?? 0) + 1);
    }
    const mainRank = [...counts.entries()]
      .find(([, count]) => count === targetCount)?.[0];
    if (!mainRank) return cards.sort(byRankSuit);
    const main = cards.filter((card) => card.rank === mainRank).sort(bySuit);
    const rest = cards.filter((card) => card.rank !== mainRank).sort(byRankSuit);
    return [...main, ...rest];
  }

  if (combo.kind === 'triple') {
    return cards.sort(bySuit);
  }

  if (combo.kind === 'pair') {
    return cards.sort(bySuit);
  }

  return cards;
}
