import { useEffect, useRef } from 'react';
import { Card as MotionCard } from 'card-motion';
import { getCard, type Card as GameCard } from '../game';
import { SUIT_SYMBOL } from './shared';

export interface Flight {
  id: number;
  cardId: string | null;
  from: { x: number; y: number };
  to: { x: number; y: number };
  duration?: number;
  delay?: number;
  spin?: number;
}

function FlightItem({
  flight,
  onDone,
}: {
  flight: Flight;
  onDone: (id: number) => void;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const onDoneRef = useRef(onDone);

  useEffect(() => {
    onDoneRef.current = onDone;
  }, [onDone]);

  useEffect(() => {
    const element = ref.current;
    if (!element) return undefined;
    const dx = flight.to.x - flight.from.x;
    const dy = flight.to.y - flight.from.y;
    const spin = flight.spin ?? 0;
    const frames = spin === 0
      ? [
          { transform: 'translate(-50%, -50%)', opacity: 0.9 },
          {
            transform: `translate(calc(-50% + ${dx}px), calc(-50% + ${dy}px))`,
            opacity: 1,
          },
        ]
      : [
          { transform: 'translate(-50%, -50%) rotate(0deg)', opacity: 0.8 },
          {
            transform: `translate(calc(-50% + ${dx / 2}px), calc(-50% + ${dy / 2}px)) rotate(${spin / 2}deg)`,
            opacity: 1,
            offset: 0.55,
          },
          {
            transform: `translate(calc(-50% + ${dx}px), calc(-50% + ${dy}px)) rotate(${spin}deg)`,
            opacity: 1,
          },
        ];
    const animation = element.animate(
      frames,
      {
        duration: flight.duration ?? 320,
        delay: flight.delay ?? 0,
        easing: 'cubic-bezier(0.2, 0.7, 0.3, 1)',
        fill: 'both',
      },
    );
    animation.finished.then(() => onDoneRef.current(flight.id)).catch(() => {});
    return () => animation.cancel();
  }, [flight]);

  let face: GameCard | null = null;
  if (flight.cardId) {
    try {
      face = getCard(flight.cardId);
    } catch {
      face = null;
    }
  }

  return (
    <div
      ref={ref}
      className="flight-card"
      style={{ left: flight.from.x, top: flight.from.y }}
    >
      {face ? (
        <MotionCard
          rank={face.rank}
          suit={SUIT_SYMBOL[face.suit]}
          width={80}
          tilt={false}
        />
      ) : (
        <div className="flight-back" />
      )}
    </div>
  );
}

export function FlightLayer({
  flights,
  onDone,
}: {
  flights: readonly Flight[];
  onDone: (id: number) => void;
}) {
  return (
    <div className="flight-layer" aria-hidden="true">
      {flights.map((flight) => (
        <FlightItem key={flight.id} flight={flight} onDone={onDone} />
      ))}
    </div>
  );
}


