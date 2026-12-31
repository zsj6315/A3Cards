import { describe, expect, it } from 'vitest';
import { compareCards, compareCardsFull, createDeck, getCard } from './cards';

describe('cards', () => {
  it('orders ranks 4 < 5 < ... < A < 2 < 3', () => {
    expect(compareCards(getCard('D-4'), getCard('D-5'))).toBeLessThan(0);
    expect(compareCards(getCard('D-A'), getCard('D-2'))).toBeLessThan(0);
    expect(compareCards(getCard('D-2'), getCard('D-3'))).toBeLessThan(0);
    expect(compareCards(getCard('D-3'), getCard('D-A'))).toBeGreaterThan(0);
  });

  it('ignores suits at 10 and below', () => {
    expect(compareCards(getCard('D-6'), getCard('S-6'))).toBe(0);
    expect(compareCards(getCard('D-10'), getCard('S-10'))).toBe(0);
    expect(compareCards(getCard('C-4'), getCard('H-4'))).toBe(0);
  });

  it('compares suits above 10', () => {
    expect(compareCards(getCard('D-K'), getCard('C-K'))).toBeLessThan(0);
    expect(compareCards(getCard('C-K'), getCard('H-K'))).toBeLessThan(0);
    expect(compareCards(getCard('H-K'), getCard('S-K'))).toBeLessThan(0);
    expect(compareCards(getCard('S-A'), getCard('D-A'))).toBeGreaterThan(0);
    expect(compareCards(getCard('D-2'), getCard('S-2'))).toBeLessThan(0);
  });

  it('breaks low-card ties by suit only in the full order', () => {
    expect(compareCardsFull(getCard('D-6'), getCard('S-6'))).toBeLessThan(0);
    expect(compareCardsFull(getCard('S-6'), getCard('D-6'))).toBeGreaterThan(0);
    expect(compareCards(getCard('D-6'), getCard('S-6'))).toBe(0);
  });

  it('builds a 52-card deck with unique ids', () => {
    const deck = createDeck();
    expect(deck).toHaveLength(52);
    expect(new Set(deck.map((card) => card.id)).size).toBe(52);
  });
});
