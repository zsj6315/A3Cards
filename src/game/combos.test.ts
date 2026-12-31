import { describe, expect, it } from 'vitest';
import { getCard } from './cards';
import { canFollow, classify, compareCombos, type Combo } from './combos';

const hand = (...ids: string[]): ReturnType<typeof getCard>[] =>
  ids.map((id) => getCard(id));

function combo(...ids: string[]): Combo {
  const result = classify(hand(...ids));
  expect(result).not.toBeNull();
  return result as Combo;
}

describe('combo classification', () => {
  it('recognizes single, pair and triple', () => {
    expect(combo('D-6').kind).toBe('single');
    expect(combo('D-6', 'S-6').kind).toBe('pair');
    expect(combo('D-6', 'C-6', 'S-6').kind).toBe('triple');
  });

  it('rejects malformed small combos', () => {
    expect(classify(hand('D-6', 'S-7'))).toBeNull();
    expect(classify(hand('D-6', 'C-6', 'S-7'))).toBeNull();
    expect(classify(hand('D-6', 'D-6'))).toBeNull();
  });

  it('recognizes the special 34567 straight and uses 7 as representative', () => {
    const result = combo('D-3', 'C-4', 'H-5', 'S-6', 'D-7');
    expect(result.kind).toBe('straight');
    expect(result.straightTop).toBe('7');
    expect(result.rep.rank).toBe('7');
  });

  it('recognizes 10JQKA and picks A as representative', () => {
    const result = combo('D-10', 'C-J', 'H-Q', 'S-K', 'D-A');
    expect(result.kind).toBe('straight');
    expect(result.straightTop).toBe('A');
    expect(result.rep.rank).toBe('A');
  });

  it('rejects straights containing 2/3 outside 34567', () => {
    expect(classify(hand('D-2', 'C-3', 'H-4', 'S-5', 'D-6'))).toBeNull();
    expect(classify(hand('D-Q', 'C-K', 'H-A', 'S-2', 'D-3'))).toBeNull();
    expect(classify(hand('D-3', 'C-4', 'H-5', 'S-6', 'D-8'))).toBeNull();
  });

  it('recognizes a flush and uses the highest single (3 is highest)', () => {
    const result = combo('H-3', 'H-4', 'H-5', 'H-6', 'H-8');
    expect(result.kind).toBe('flush');
    expect(result.rep.rank).toBe('3');
    expect(result.suit).toBe('H');
  });

  it('recognizes a full house, a bomb and a straight flush', () => {
    expect(combo('D-3', 'C-3', 'H-3', 'D-4', 'C-4').kind).toBe('full-house');
    const bomb = combo('D-4', 'C-4', 'H-4', 'S-4', 'D-2');
    expect(bomb.kind).toBe('bomb');
    expect(bomb.rep.suit).toBe('S');
    const straightFlush = combo('H-3', 'H-4', 'H-5', 'H-6', 'H-7');
    expect(straightFlush.kind).toBe('straight-flush');
    expect(straightFlush.rep.rank).toBe('7');
  });

  it('rejects unmatched five-card shapes', () => {
    expect(classify(hand('D-3', 'C-4', 'H-6', 'S-8', 'D-10'))).toBeNull();
  });
});

describe('combo comparison', () => {
  it('compares equal low straights by rank only', () => {
    const a = combo('D-4', 'C-5', 'H-6', 'S-7', 'S-8');
    const b = combo('S-4', 'H-5', 'D-6', 'C-7', 'D-8');
    expect(compareCombos(a, b)).toBe(0);
    expect(canFollow(a, b)).toBe(true);
  });

  it('compares straight flush suits first, then the straight top', () => {
    const hearts = combo('H-3', 'H-4', 'H-5', 'H-6', 'H-7');
    const spades = combo('S-3', 'S-4', 'S-5', 'S-6', 'S-7');
    const spadesHigher = combo('S-4', 'S-5', 'S-6', 'S-7', 'S-8');
    expect(compareCombos(spades, hearts)).toBeGreaterThan(0);
    expect(compareCombos(spadesHigher, spades)).toBeGreaterThan(0);
  });

  it('compares flushes by suit first', () => {
    const hearts = combo('H-Q', 'H-K', 'H-A', 'H-2', 'H-3');
    const spades = combo('S-4', 'S-5', 'S-6', 'S-7', 'S-9');
    expect(compareCombos(spades, hearts)).toBeGreaterThan(0);
    expect(canFollow(hearts, spades)).toBe(true);
    expect(canFollow(spades, hearts)).toBe(false);
  });

  it('compares full houses by the triple (3 is the highest rank)', () => {
    const threes = combo('D-3', 'C-3', 'H-3', 'D-4', 'C-4');
    const fours = combo('D-4', 'C-4', 'H-4', 'D-3', 'C-3');
    expect(compareCombos(threes, fours)).toBeGreaterThan(0);
  });

  it('compares bombs by the spade of the quad', () => {
    const fours = combo('D-4', 'C-4', 'H-4', 'S-4', 'D-2');
    const fives = combo('D-5', 'C-5', 'H-5', 'S-5', 'D-3');
    expect(compareCombos(fives, fours)).toBeGreaterThan(0);
  });

  it('compares a straight ending in A by the top card suit', () => {
    const spadeAce = combo('D-10', 'C-J', 'H-Q', 'S-K', 'S-A');
    const diamondAce = combo('S-10', 'H-J', 'D-Q', 'C-K', 'D-A');
    expect(compareCombos(spadeAce, diamondAce)).toBeGreaterThan(0);
  });

  it('ignores suits for low pairs but compares high pairs by suit', () => {
    const lowA = combo('D-6', 'S-6');
    const lowB = combo('C-6', 'H-6');
    expect(compareCombos(lowA, lowB)).toBe(0);
    expect(canFollow(lowA, lowB)).toBe(true);

    const highA = combo('D-K', 'C-K');
    const highB = combo('H-K', 'S-K');
    expect(compareCombos(highB, highA)).toBeGreaterThan(0);
  });

  it('ignores the kicker in bombs and the pair in full houses', () => {
    const bombA = combo('D-4', 'C-4', 'H-4', 'S-4', 'D-2');
    const bombB = combo('D-4', 'C-4', 'H-4', 'S-4', 'H-3');
    expect(compareCombos(bombA, bombB)).toBe(0);

    const fhA = combo('D-3', 'C-3', 'H-3', 'D-4', 'C-4');
    const fhB = combo('D-3', 'C-3', 'H-3', 'H-5', 'S-5');
    expect(compareCombos(fhA, fhB)).toBe(0);
  });
});

describe('following rules', () => {
  const straight = combo('D-4', 'C-5', 'H-6', 'S-7', 'D-8');
  const flush = combo('H-3', 'H-4', 'H-5', 'H-6', 'H-8');
  const fullHouse = combo('D-3', 'C-3', 'H-3', 'D-4', 'C-4');
  const bomb = combo('D-4', 'C-4', 'H-4', 'S-4', 'D-2');
  const straightFlush = combo('S-3', 'S-4', 'S-5', 'S-6', 'S-7');

  it('allows a higher five-card class to follow', () => {
    expect(canFollow(straight, flush)).toBe(true);
    expect(canFollow(flush, fullHouse)).toBe(true);
    expect(canFollow(fullHouse, bomb)).toBe(true);
    expect(canFollow(bomb, straightFlush)).toBe(true);
  });

  it('rejects a lower five-card class', () => {
    expect(canFollow(flush, straight)).toBe(false);
    expect(canFollow(fullHouse, flush)).toBe(false);
    expect(canFollow(bomb, fullHouse)).toBe(false);
    expect(canFollow(straightFlush, bomb)).toBe(false);
  });

  it('rejects different card counts, including bomb vs single', () => {
    const single = combo('D-4');
    expect(canFollow(single, bomb)).toBe(false);
    expect(canFollow(bomb, single)).toBe(false);
    expect(canFollow(single, combo('D-5'))).toBe(true);
  });

  it('allows equal combos', () => {
    const equal = combo('S-4', 'H-5', 'D-6', 'C-7', 'D-8');
    expect(compareCombos(straight, equal)).toBe(0);
    expect(canFollow(straight, equal)).toBe(true);
    expect(canFollow(equal, straight)).toBe(true);
  });
});
