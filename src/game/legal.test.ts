import { describe, expect, it } from 'vitest';
import { getCard, type Card } from './cards';
import { classify } from './combos';
import { hasLegalPlay } from './legal';
import { createRound, type PlayRecord, type RoundState } from './round';

const hand = (...ids: string[]): Card[] => ids.map((id) => getCard(id));

function single(player: number, id: string): PlayRecord {
  const cards = hand(id);
  const combo = classify(cards);
  if (!combo) throw new Error('bad test single');
  return { player: player as PlayRecord['player'], cards, combo };
}

function stateWithLast(id: string): RoundState {
  const round = createRound([
    hand('C-6', 'D-7'),
    hand('D-4', 'S-A'),
    hand('S-3'),
    hand('C-8'),
  ]);
  return {
    ...round,
    turn: 0,
    firstPlayMade: true,
    trick: {
      leader: 1,
      lastPlay: single(1, id),
      lastPlayer: 1,
      passes: 0,
    },
  };
}

describe('legal play check', () => {
  it('knows when the first play has ♦4', () => {
    const round = createRound([
      hand('C-6', 'D-7'),
      hand('D-4', 'S-A'),
      hand('S-3'),
      hand('C-8'),
    ]);
    expect(hasLegalPlay(round, 1)).toBe(true);
    expect(hasLegalPlay(round, 0)).toBe(false);
  });

  it('always allows the trick leader to lead', () => {
    const round = createRound([
      hand('C-6', 'D-7'),
      hand('D-4', 'S-A'),
      hand('S-3'),
      hand('C-8'),
    ]);
    expect(hasLegalPlay({
      ...round,
      turn: 0,
      firstPlayMade: true,
      trick: { leader: 0, lastPlay: null, lastPlayer: null, passes: 0 },
    }, 0)).toBe(true);
  });

  it('checks whether a follow exists without any AI opinion', () => {
    expect(hasLegalPlay(stateWithLast('C-5'), 0)).toBe(true);
    expect(hasLegalPlay(stateWithLast('C-9'), 0)).toBe(false);
  });

  it('returns false when it is not the seat turn', () => {
    expect(hasLegalPlay(stateWithLast('C-5'), 1)).toBe(false);
  });
});
