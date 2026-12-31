import { useLayoutEffect, useRef } from 'react';
import { Card as MotionCard } from 'card-motion';
import type { Card as GameCard } from '../game';
import { SUIT_SYMBOL } from './shared';

interface Point {
  x: number;
  y: number;
}

interface Rect {
  left: number;
  top: number;
}

export function TributePile({
  cards,
  sources,
}: {
  cards: readonly GameCard[];
  sources: Readonly<Record<string, Point>>;
}) {
  const containerRef = useRef<HTMLDivElement>(null);
  const previous = useRef<Map<string, Rect>>(new Map());
  const key = cards.map((card) => card.id).join('|');

  useLayoutEffect(() => {
    const container = containerRef.current;
    if (!container) return;
    const nodes = [...container.querySelectorAll<HTMLElement>('[data-tribute-card]')];
    const next = new Map<string, Rect>();

    for (const node of nodes) {
      const id = node.dataset.tributeCard;
      if (!id) continue;
      const rect = node.getBoundingClientRect();
      next.set(id, { left: rect.left, top: rect.top });

      const before = previous.current.get(id);
      if (before) {
        const dx = before.left - rect.left;
        const dy = before.top - rect.top;
        if (dx !== 0 || dy !== 0) {
          node.animate(
            [
              { transform: `translate(${dx}px, ${dy}px)` },
              { transform: 'translate(0, 0)' },
            ],
            { duration: 320, easing: 'cubic-bezier(0.2, 0.7, 0.3, 1)' },
          );
        }
        continue;
      }

      const source = sources[id];
      if (!source) continue;
      const dx = source.x - (rect.left + rect.width / 2);
      const dy = source.y - (rect.top + rect.height / 2);
      node.animate(
        [
          { transform: `translate(${dx}px, ${dy}px)` },
          { transform: 'translate(0, 0)' },
        ],
        { duration: 340, easing: 'cubic-bezier(0.2, 0.7, 0.3, 1)' },
      );
    }

    previous.current = next;
  }, [key, sources]);

  return (
    <div className="tribute-pile" ref={containerRef}>
      {cards.map((card, index) => (
        <div
          key={card.id}
          data-tribute-card={card.id}
          className="tribute-pile-card"
          style={{ zIndex: index }}
        >
          <MotionCard
            rank={card.rank}
            suit={SUIT_SYMBOL[card.suit]}
            width={80}
            tilt={false}
          />
        </div>
      ))}
    </div>
  );
}
