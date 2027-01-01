export type FanDirection = 'bottom' | 'top' | 'left' | 'right';

export interface FanPoint {
  readonly x: number;
  readonly y: number;
  readonly zIndex: number;
}

export function fanLayout(
  origin: { x: number; y: number },
  count: number,
  direction: FanDirection,
  cardWidth = 80,
  cardHeight = 111,
): FanPoint[] {
  if (count <= 0) return [];
  const horizontal = direction === 'bottom' || direction === 'top';
  const available = horizontal
    ? Math.min(420, 80 + (count - 1) * 52)
    : Math.min(360, 111 + (count - 1) * 34);
  const size = horizontal ? cardWidth : cardHeight;
  const step = count > 1
    ? Math.min(horizontal ? 52 : 34, (available - size) / (count - 1))
    : 0;
  const span = size + step * (count - 1);

  return Array.from({ length: count }, (_, index) => ({
    x: horizontal ? origin.x - span / 2 + size / 2 + index * step : origin.x,
    y: horizontal ? origin.y : origin.y - span / 2 + size / 2 + index * step,
    zIndex: index + 1,
  }));
}

