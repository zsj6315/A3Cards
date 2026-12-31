import { describe, expect, it } from 'vitest';
import { KIND_LABEL, PHASE_LABEL, SUIT_SYMBOL, seatPosition } from './view';

describe('seatPosition', () => {
  it('视角固定：自己永远在下方', () => {
    expect(seatPosition(0, 0)).toBe('bottom');
    expect(seatPosition(0, 1)).toBe('right');
    expect(seatPosition(0, 2)).toBe('top');
    expect(seatPosition(0, 3)).toBe('left');
  });

  it('换视角时按相对位置旋转', () => {
    expect(seatPosition(2, 2)).toBe('bottom');
    expect(seatPosition(2, 3)).toBe('right');
    expect(seatPosition(2, 0)).toBe('top');
    expect(seatPosition(2, 1)).toBe('left');
  });
});

describe('文案表', () => {
  it('阶段与牌型都有中文标签', () => {
    expect(PHASE_LABEL.playing).toBe('出牌');
    expect(PHASE_LABEL.picking).toBe('选回牌');
    expect(KIND_LABEL['straight-flush']).toBe('同花顺');
  });

  it('花色符号齐全', () => {
    expect(Object.keys(SUIT_SYMBOL).sort()).toEqual(['C', 'D', 'H', 'S']);
  });
});
