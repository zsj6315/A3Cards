import { DECK, getCard, type Card } from './cards';
import { isReturnForbidden } from './tribute';

export function cards(...ids: string[]): Card[] {
  return ids.map((id) => getCard(id));
}

/**
 * 把指定牌放进对应座位，再用剩余牌补到每人 13 张。
 * 仅用于测试，方便构造确定的牌局。
 */
export function buildHands(required: readonly (readonly string[])[]): Card[][] {
  if (required.length !== 4) throw new Error('Exactly four hands are required');

  const used = new Set<string>();
  const hands: Card[][] = required.map((ids) => ids.map((id) => {
    if (used.has(id)) throw new Error(`Duplicate card in test hands: ${id}`);
    used.add(id);
    return getCard(id);
  }));

  if (hands.some((hand) => hand.length > 13)) {
    throw new Error('A test hand cannot exceed 13 cards');
  }

  const pool = DECK.filter((card) => !used.has(card.id));
  let cursor = 0;
  for (const hand of hands) {
    while (hand.length < 13) {
      const card = pool[cursor];
      cursor += 1;
      if (!card) throw new Error('Not enough cards to fill hands');
      hand.push(card);
    }
  }

  if (cursor !== pool.length) {
    throw new Error('Unexpected leftover cards');
  }
  return hands;
}

export function deckOf(hands: readonly (readonly Card[])[]): Card[] {
  const deck = hands.flat();
  if (deck.length !== 52 || new Set(deck.map((card) => card.id)).size !== 52) {
    throw new Error('deckOf expects four 13-card hands with 52 unique cards');
  }
  return deck;
}

export function returnable(hand: readonly Card[], count: number): Card[] {
  const eligible = hand.filter((card) => !isReturnForbidden(card));
  if (eligible.length < count) {
    throw new Error(`Not enough returnable cards: need ${count}`);
  }
  return eligible.slice(0, count);
}
