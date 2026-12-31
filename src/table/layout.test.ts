import { describe, expect, it } from 'vitest';
import { cardWidthFor, handHitAreas, layout } from './layout';
import type { TableCard, TableSeat, TableView } from './view';

const viewport = { width: 1280, height: 720 };

function seat(position: TableSeat['position'], seatId: 0 | 1 | 2 | 3): TableSeat {
  return {
    seat: seatId,
    position,
    name: `座位 ${seatId}`,
    score: 0,
    remaining: 0,
    identity: null,
    identityTone: 'unknown',
    isYou: seatId === 0,
    isAI: seatId !== 0,
    active: false,
    confirmed: false,
    revealed: false,
    finished: false,
    received: [],
    openHand: [],
  };
}

function card(id: string, zone: TableCard['zone'], index: number, extra: Partial<TableCard> = {}): TableCard {
  return {
    id,
    rank: '5',
    suit: 'S',
    zone,
    seat: null,
    index,
    faceUp: true,
    selected: false,
    forbidden: false,
    hidden: false,
    enterFrom: null,
    ...extra,
  };
}

function view(cards: TableCard[], seats: TableSeat[] = [seat('bottom', 0), seat('top', 2)]): TableView {
  return {
    phase: 'playing',
    phaseLabel: '出牌',
    seats,
    cards,
    deckRemaining: 0,
    lastPlay: null,
    caption: null,
    poolTitle: null,
    canPick: false,
    pickHold: false,
    deadline: null,
    banner: null,
    passSeat: null,
    result: null,
    standings: null,
    scores: [0, 0, 0, 0],
    target: 15,
    roundNumber: 1,
  };
}

describe('cardWidthFor', () => {
  it('按视口缩放并限制在可读区间', () => {
    expect(cardWidthFor({ width: 320, height: 240 })).toBe(44);
    expect(cardWidthFor({ width: 4000, height: 3000 })).toBe(96);
    const middle = cardWidthFor({ width: 1280, height: 720 });
    expect(middle).toBeGreaterThanOrEqual(44);
    expect(middle).toBeLessThanOrEqual(96);
  });
});

describe('layout', () => {
  it('手牌按 index 从左到右排列并围绕中线展开', () => {
    const cards = Array.from({ length: 7 }, (_, index) => card(`h${index}`, 'hand', index));
    const result = layout(view(cards), viewport);
    const xs = cards.map((item) => result.placements.get(item.id)!.x);
    expect(xs).toEqual([...xs].sort((a, b) => a - b));
    const first = result.placements.get('h0')!;
    const last = result.placements.get('h6')!;
    expect(first.x).toBeLessThan(viewport.width / 2);
    expect(last.x).toBeGreaterThan(viewport.width / 2);
    expect(last.x + result.cardWidth / 2).toBeLessThanOrEqual(viewport.width);
  });

  it('牌宽只来自布局引擎，组件不再硬编码', () => {
    const result = layout(view([card('c1', 'center', 0)]), viewport);
    expect(result.cardWidth).toBe(cardWidthFor(viewport));
    expect(result.cardHeight).toBeGreaterThan(result.cardWidth);
  });

  it('同样的输入得到同样的输出', () => {
    const cards = [card('a', 'hand', 0), card('b', 'center', 0)];
    expect(layout(view(cards), viewport).placements.get('a')).toEqual(
      layout(view(cards), viewport).placements.get('a'),
    );
  });

  it('对手牌背按座位方向排布', () => {
    const seats = [seat('bottom', 0), seat('right', 1), seat('top', 2), seat('left', 3)];
    const cards = [
      card('r1', 'seat', 0, { seat: 1 }),
      card('r2', 'seat', 1, { seat: 1, faceUp: false }),
      card('t1', 'seat', 0, { seat: 2, faceUp: false }),
      card('l1', 'seat', 0, { seat: 3, faceUp: false }),
    ];
    const result = layout(view(cards, seats), viewport);
    const right = result.placements.get('r1')!;
    const right2 = result.placements.get('r2')!;
    const top = result.placements.get('t1')!;
    const left = result.placements.get('l1')!;

    expect(right.x).toBeGreaterThan(viewport.width / 2);
    expect(right2.y).toBeGreaterThan(right.y);
    expect(top.y).toBeLessThan(viewport.height / 2);
    expect(left.x).toBeLessThan(viewport.width / 2);
  });

  it('中央出牌围绕中线排列', () => {
    const cards = [
      card('c1', 'center', 0),
      card('c2', 'center', 1),
      card('c3', 'center', 2),
    ];
    const result = layout(view(cards), viewport);
    const xs = cards.map((item) => result.placements.get(item.id)!.x);
    expect(xs[0]).toBeLessThan(viewport.width / 2);
    expect(xs[2]).toBeGreaterThan(viewport.width / 2);
    for (const item of cards) {
      const placement = result.placements.get(item.id)!;
      expect(placement.y).toBe(result.center.y);
    }
  });

  it('发牌中的牌带错峰延迟', () => {
    const cards = [
      card('d1', 'hand', 0, { enterFrom: 'deck' }),
      card('d2', 'hand', 1, { enterFrom: 'deck' }),
      card('d3', 'hand', 2, { enterFrom: 'deck' }),
    ];
    const result = layout(view(cards), viewport);
    expect(result.placements.get('d1')!.delay).toBe(0);
    expect(result.placements.get('d2')!.delay).toBeGreaterThan(0);
    expect(result.placements.get('d3')!.delay).toBeGreaterThan(
      result.placements.get('d2')!.delay,
    );
  });

  it('手牌命中区域覆盖每张手牌', () => {
    const cards = Array.from({ length: 5 }, (_, index) => card(`h${index}`, 'hand', index));
    const result = layout(view(cards), viewport);
    const areas = handHitAreas(view(cards), result);
    expect(areas.size).toBe(5);
    for (const item of cards) {
      const area = areas.get(item.id)!;
      expect(area.width).toBe(result.cardWidth);
    }
  });

  it('小屏（手机横屏）也能排下 13 张手牌', () => {
    const small = { width: 844, height: 390 };
    const cards = Array.from({ length: 13 }, (_, index) => card(`h${index}`, 'hand', index));
    const result = layout(view(cards), small);
    const last = result.placements.get('h12')!;
    expect(last.x + result.cardWidth / 2).toBeLessThanOrEqual(small.width);
    expect(result.placements.get('h0')!.x - result.cardWidth / 2).toBeGreaterThanOrEqual(0);
  });
});
