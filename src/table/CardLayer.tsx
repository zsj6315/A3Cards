import { useEffect, useRef, useState } from 'react';
import { Card as MotionCard } from 'card-motion';
import { enterPlacement, type LayoutResult } from './layout';
import { SUIT_SYMBOL, type TableView } from './view';

export interface CardPreview {
  readonly id: string;
  readonly dx: number;
  readonly dy: number;
}

export interface CardLayerProps {
  view: TableView;
  result: LayoutResult;
  onCardClick?: (cardId: string) => void;
  onHandPointerDown?: (cardId: string, event: React.PointerEvent) => void;
  onHandPointerEnter?: (cardId: string) => void;
  onHandPointerUp?: () => void;
  preview?: CardPreview | null;
}

/**
 * 每张牌只渲染一个节点，位置完全由布局引擎给出。
 * 牌在区域之间移动时，坐标变化由 CSS transition 表达，不再需要 DOM 测量。
 */
export function CardLayer({
  view,
  result,
  onCardClick,
  onHandPointerDown,
  onHandPointerEnter,
  onHandPointerUp,
  preview,
}: CardLayerProps) {
  const [entered, setEntered] = useState<ReadonlySet<string>>(new Set());
  const frame = useRef(0);

  useEffect(() => {
    cancelAnimationFrame(frame.current);
    frame.current = requestAnimationFrame(() => {
      setEntered((previous) => {
        const next = new Set(previous);
        let changed = false;
        for (const card of view.cards) {
          if (next.has(card.id)) continue;
          next.add(card.id);
          changed = true;
        }
        return changed ? next : previous;
      });
    });
    return () => cancelAnimationFrame(frame.current);
  }, [view.cards]);

  return (
    <div className="card-layer">
      {view.cards.map((card) => {
        if (card.hidden) return null;
        const placement = result.placements.get(card.id);
        if (!placement) return null;
        const start = entered.has(card.id) ? null : enterPlacement(card, result);
        const x = start ? start.x : placement.x;
        const y = start ? start.y : placement.y;
        const drag = preview && preview.id === card.id ? ` translate(${preview.dx}px, ${preview.dy}px)` : '';
        const isHand = card.zone === 'hand';
        return (
          <div
            key={card.id}
            className={`tc ${card.selected ? 'is-selected' : ''} ${card.forbidden ? 'is-forbidden' : ''}`}
            data-card-id={card.id}
            data-zone={card.zone}
            onPointerDown={
              isHand && onHandPointerDown
                ? (event) => onHandPointerDown(card.id, event)
                : undefined
            }
            onPointerEnter={isHand && onHandPointerEnter ? () => onHandPointerEnter(card.id) : undefined}
            onPointerUp={isHand && onHandPointerUp ? onHandPointerUp : undefined}
            style={{
              width: result.cardWidth,
              height: result.cardHeight,
              transform: `translate3d(${x - result.cardWidth / 2}px, ${y - result.cardHeight / 2}px, 0) rotate(${placement.rot}deg) scale(${placement.scale})${drag}`,
              transitionDelay: `${placement.delay}ms`,
              zIndex: placement.z,
            }}
          >
            {card.faceUp ? (
              <MotionCard
                rank={card.rank}
                suit={SUIT_SYMBOL[card.suit]}
                width={result.cardWidth}
                tilt={false}
                selected={card.selected}
                interactive={onCardClick !== undefined}
                onClick={onCardClick ? () => onCardClick(card.id) : undefined}
              />
            ) : (
              <div className="tc-back" />
            )}
          </div>
        );
      })}
    </div>
  );
}
