import { useEffect, useState } from 'react';
import { Card as MotionCard } from 'card-motion';
import type { Card as GameCard } from '../game';
import { SUIT_SYMBOL } from './shared';

interface Point {
  x: number;
  y: number;
}

export type StageTarget =
  | { readonly type: 'pile' }
  | { readonly type: 'anchor'; readonly selector: string }
  | { readonly type: 'point'; readonly x: number; readonly y: number };

export interface StageCard {
  readonly card: GameCard;
  readonly target: StageTarget;
  readonly source?: Point;
  readonly zIndex?: number;
}

function pointOf(element: Element | null): Point | null {
  if (!element) return null;
  const rect = element.getBoundingClientRect();
  return { x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 };
}

export function CardStage({
  cards,
  pileSelector,
  className,
  step = 24,
  fadeOut = false,
}: {
  cards: readonly StageCard[];
  pileSelector?: string;
  className?: string;
  step?: number;
  fadeOut?: boolean;
}) {
  const [mounted, setMounted] = useState<Set<string>>(new Set());
  const pile = (pileSelector ? pointOf(document.querySelector(pileSelector)) : null) ?? {
    x: window.innerWidth / 2,
    y: window.innerHeight * 0.42,
  };
  const pileCards = cards.filter((item) => item.target.type === 'pile');

  useEffect(() => {
    const ids = cards.map((item) => item.card.id);
    if (ids.length === 0) {
      setMounted((previous) => (previous.size === 0 ? previous : new Set()));
      return;
    }
    setMounted((previous) => {
      if (ids.every((id) => previous.has(id))) return previous;
      const next = new Set(previous);
      for (const id of ids) next.add(id);
      return next;
    });
  }, [cards]);

  return (
    <div className={`card-stage ${className ?? ''} ${fadeOut ? 'fading' : ''}`} aria-hidden="true">
      {cards.map((item, index) => {
        const pileIndex = pileCards.findIndex((current) => current.card.id === item.card.id);
        const target = item.target.type === 'pile'
          ? {
              x: pile.x + (pileIndex - (pileCards.length - 1) / 2) * step,
              y: pile.y,
            }
          : item.target.type === 'anchor'
          ? pointOf(document.querySelector(item.target.selector)) ?? pile
          : { x: item.target.x, y: item.target.y };
        const shown = mounted.has(item.card.id) || !item.source ? target : item.source;
        return (
          <div
            key={item.card.id}
            className="card-stage-card"
            data-stage-card={item.card.id}
            style={{
              left: `${shown.x - 40}px`,
              top: `${shown.y - 55.5}px`,
              zIndex: item.zIndex ?? 1 + index,
            }}
          >
            <MotionCard
              rank={item.card.rank}
              suit={SUIT_SYMBOL[item.card.suit]}
              width={80}
              tilt={false}
            />
          </div>
        );
      })}
    </div>
  );
}

