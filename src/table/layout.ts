import type { Seat } from '../game';
import type { CardZone, TableCard, TableView } from './view';

export interface Viewport {
  readonly width: number;
  readonly height: number;
}

export interface Placement {
  /** 牌中心在舞台内的坐标（px）。 */
  readonly x: number;
  readonly y: number;
  readonly rot: number;
  readonly scale: number;
  readonly z: number;
  /** 入场动画延迟（ms）。 */
  readonly delay: number;
  readonly faceUp: boolean;
}

export interface SeatAnchor {
  /** 座位徽标中心。 */
  readonly x: number;
  readonly y: number;
  /** 该座位牌背的起点中心。 */
  readonly cardX: number;
  readonly cardY: number;
}

export interface LayoutResult {
  readonly cardWidth: number;
  readonly cardHeight: number;
  readonly placements: ReadonlyMap<string, Placement>;
  readonly hand: { readonly x: number; readonly y: number };
  readonly center: { readonly x: number; readonly y: number };
  readonly deck: { readonly x: number; readonly y: number };
  readonly pool: { readonly x: number; readonly y: number };
  readonly tribute: { readonly x: number; readonly y: number };
  readonly seats: Readonly<Record<Seat, SeatAnchor>>;
}

export const CARD_RATIO = 111 / 80;

const Z_BASE: Record<CardZone, number> = {
  deck: 5,
  seat: 10,
  tribute: 30,
  pool: 40,
  center: 50,
  hand: 100,
};

const DEAL_STAGGER_MS = 18;

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

/** 牌宽是几何的唯一来源：随视口缩放，并限制在可读区间内。 */
export function cardWidthFor(viewport: Viewport): number {
  return clamp(Math.round(Math.min(viewport.width * 0.062, viewport.height * 0.155)), 44, 96);
}

function rowPositions(
  count: number,
  centerX: number,
  cardWidth: number,
  step: number,
): readonly number[] {
  if (count <= 0) return [];
  const span = cardWidth + step * (count - 1);
  const left = centerX - span / 2 + cardWidth / 2;
  return Array.from({ length: count }, (_, index) => left + index * step);
}

/**
 * 纯函数布局：把一份 TableView 映射成每张牌的坐标。
 * 不做任何 DOM 测量，动画由坐标变化 + CSS transition 表达。
 */
export function layout(view: TableView, viewport: Viewport): LayoutResult {
  const cardWidth = cardWidthFor(viewport);
  const cardHeight = Math.round(cardWidth * CARD_RATIO);
  const { width, height } = viewport;

  const handSpot = { x: width / 2, y: height - cardHeight * 0.58 };
  const centerSpot = { x: width / 2, y: height * 0.42 };
  const deckSpot = { x: width / 2, y: height * 0.22 };
  const poolSpot = { x: width / 2, y: height * 0.36 };
  const tributeSpot = { x: width / 2, y: height * 0.3 };

  const seats = {} as Record<Seat, SeatAnchor>;
  for (const seat of view.seats) {
    const position = seat.position;
    if (position === 'bottom') {
      seats[seat.seat] = {
        x: width / 2,
        y: height - 6,
        cardX: width / 2,
        cardY: handSpot.y,
      };
      continue;
    }
    if (position === 'top') {
      seats[seat.seat] = {
        x: width / 2,
        y: 18,
        cardX: width / 2,
        cardY: 18 + 16 + cardHeight / 2,
      };
      continue;
    }
    const side = position === 'left' ? 56 : width - 56;
    seats[seat.seat] = {
      x: side,
      y: height * 0.3,
      cardX: side,
      cardY: height * 0.3 + 16 + cardHeight / 2,
    };
  }

  const placements = new Map<string, Placement>();

  const put = (
    card: TableCard,
    x: number,
    y: number,
    options: { z?: number; delay?: number; scale?: number; rot?: number } = {},
  ): void => {
    placements.set(card.id, {
      x,
      y,
      rot: options.rot ?? 0,
      scale: options.scale ?? 1,
      z: options.z ?? Z_BASE[card.zone],
      delay: options.delay ?? 0,
      faceUp: card.faceUp,
    });
  };

  const byZone = new Map<CardZone, TableCard[]>();
  for (const card of view.cards) {
    const list = byZone.get(card.zone);
    if (list) list.push(card);
    else byZone.set(card.zone, [card]);
  }

  // 手牌：底部居中，重叠扇形
  const handCards = byZone.get('hand') ?? [];
  const handMax = Math.min(width * 0.66, 760);
  const handStep = handCards.length > 1
    ? Math.min(cardWidth * 0.62, (handMax - cardWidth) / (handCards.length - 1))
    : 0;
  const handXs = rowPositions(handCards.length, handSpot.x, cardWidth, Math.max(0, handStep));
  handCards.forEach((card, index) => {
    const lift = card.selected ? 14 : 0;
    put(card, handXs[index] ?? handSpot.x, handSpot.y - lift, {
      z: Z_BASE.hand + index + (card.selected ? 100 : 0),
      delay: card.enterFrom === 'deck' ? index * DEAL_STAGGER_MS : 0,
    });
  });

  // 对手牌背
  for (const seat of view.seats) {
    if (seat.position === 'bottom') continue;
    const anchor = seats[seat.seat];
    const backs = (byZone.get('seat') ?? []).filter((card) => card.seat === seat.seat);
    const vertical = seat.position === 'left' || seat.position === 'right';
    if (vertical) {
      backs.forEach((card, index) => {
        put(card, anchor.cardX, anchor.cardY + index * cardHeight * 0.24, {
          z: Z_BASE.seat + index,
          delay: card.enterFrom === 'deck' ? index * DEAL_STAGGER_MS : 0,
        });
      });
    } else {
      const step = backs.length > 1
        ? Math.min(cardWidth * 0.3, (Math.min(width * 0.42, 420) - cardWidth) / (backs.length - 1))
        : 0;
      const xs = rowPositions(backs.length, anchor.cardX, cardWidth, Math.max(0, step));
      backs.forEach((card, index) => {
        put(card, xs[index] ?? anchor.cardX, anchor.cardY, {
          z: Z_BASE.seat + index,
          delay: card.enterFrom === 'deck' ? index * DEAL_STAGGER_MS : 0,
        });
      });
    }
  }

  // 中央出牌
  const centerCards = byZone.get('center') ?? [];
  const centerStep = centerCards.length > 1
    ? Math.min(cardWidth * 0.62, (Math.min(width * 0.5, 460) - cardWidth) / (centerCards.length - 1))
    : 0;
  const centerXs = rowPositions(centerCards.length, centerSpot.x, cardWidth, Math.max(0, centerStep));
  centerCards.forEach((card, index) => {
    put(card, centerXs[index] ?? centerSpot.x, centerSpot.y, { z: Z_BASE.center + index });
  });

  // 回牌池
  const poolCards = byZone.get('pool') ?? [];
  const poolStep = poolCards.length > 1
    ? Math.min(cardWidth * 0.52, (Math.min(width * 0.56, 520) - cardWidth) / (poolCards.length - 1))
    : 0;
  const poolXs = rowPositions(poolCards.length, centerSpot.x, cardWidth, Math.max(0, poolStep));
  poolCards.forEach((card, index) => {
    put(card, poolXs[index] ?? centerSpot.x, poolSpot.y, { z: Z_BASE.pool + index });
  });

  // 贡牌堆
  const tributeCards = byZone.get('tribute') ?? [];
  const tributeStep = tributeCards.length > 1
    ? Math.min(cardWidth * 0.42, (Math.min(width * 0.42, 420) - cardWidth) / (tributeCards.length - 1))
    : 0;
  const tributeXs = rowPositions(tributeCards.length, centerSpot.x, cardWidth, Math.max(0, tributeStep));
  tributeCards.forEach((card, index) => {
    put(card, tributeXs[index] ?? centerSpot.x, tributeSpot.y, { z: Z_BASE.tribute + index });
  });

  // 发牌堆（只画一张牌背表示剩余张数）
  const deckCards = byZone.get('deck') ?? [];
  deckCards.forEach((card, index) => {
    put(card, deckSpot.x, deckSpot.y, { z: Z_BASE.deck + index });
  });

  return {
    cardWidth,
    cardHeight,
    placements,
    hand: handSpot,
    center: centerSpot,
    deck: deckSpot,
    pool: poolSpot,
    tribute: tributeSpot,
    seats,
  };
}

/** 入场起点：牌第一次出现时从哪里飞来。 */
export function enterPlacement(
  card: TableCard,
  result: LayoutResult,
): { x: number; y: number } {
  switch (card.enterFrom) {
    case 'deck':
      return result.deck;
    case 'seat':
      return card.seat !== null && result.seats[card.seat]
        ? { x: result.seats[card.seat].cardX, y: result.seats[card.seat].cardY }
        : result.deck;
    case 'hand':
      return result.hand;
    case 'center':
      return result.center;
    default:
      return { x: result.center.x, y: result.center.y };
  }
}

/** 手牌命中区域（用于点选 / 框选 / 拖动排序）。 */
export function handHitAreas(
  view: TableView,
  result: LayoutResult,
): ReadonlyMap<string, { x: number; y: number; width: number; height: number }> {
  const areas = new Map<string, { x: number; y: number; width: number; height: number }>();
  for (const card of view.cards) {
    if (card.zone !== 'hand') continue;
    const placement = result.placements.get(card.id);
    if (!placement) continue;
    areas.set(card.id, {
      x: placement.x - result.cardWidth / 2,
      y: placement.y - result.cardHeight / 2,
      width: result.cardWidth,
      height: result.cardHeight,
    });
  }
  return areas;
}
