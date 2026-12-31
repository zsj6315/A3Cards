import { useEffect, useMemo, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { Card as MotionCard } from 'card-motion';
import type { Card as GameCard } from '../game';
import { CardStage, type StageCard } from '../ui/CardStage';
import { fanLayout, type FanDirection } from '../ui/fanLayout';
import { SUIT_SYMBOL, sortHand } from '../ui/shared';
import 'card-motion/styles.css';
import '../styles.css';
import './pick-demo.css';

const RANKS = ['3', '2', 'A', 'K', 'Q', 'J', '10', '9', '8', '7', '6', '5', '4'] as const;
const SUITS = ['S', 'H', 'C', 'D'] as const;
const SEATS = [
  { key: 'bottom', label: '下方', direction: 'bottom' },
  { key: 'right', label: '右侧', direction: 'right' },
  { key: 'top', label: '上方', direction: 'top' },
  { key: 'left', label: '左侧', direction: 'left' },
] as const;
type SeatKey = (typeof SEATS)[number]['key'];

function makeCards(prefix: string, count: number): GameCard[] {
  return Array.from({ length: count }, (_, index) => ({
    id: `${prefix}-${index}`,
    rank: RANKS[index % RANKS.length],
    suit: SUITS[index % SUITS.length],
  })) as GameCard[];
}

const BASE_HANDS = Object.fromEntries(
  SEATS.map((seat, seatIndex) => [seat.key, makeCards(`hand-${seat.key}-${seatIndex}`, 10)]),
) as Record<SeatKey, GameCard[]>;

function pointOf(node: Element | null): { x: number; y: number } | null {
  if (!node) return null;
  const rect = node.getBoundingClientRect();
  return { x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 };
}

function Hand({
  seat,
  cards,
  hiddenIds,
  faceDown,
}: {
  seat: SeatKey;
  cards: GameCard[];
  hiddenIds: ReadonlySet<string>;
  faceDown: boolean;
}) {
  return (
    <div className={`demo-hand ${seat}`} data-demo-hand={seat}>
      {cards.map((card) => (
        <div
          key={card.id}
          data-demo-card-id={card.id}
          className={`demo-card ${hiddenIds.has(card.id) ? 'hidden' : ''}`}
        >
          {faceDown
            ? <span className="demo-back" />
            : <MotionCard rank={card.rank} suit={SUIT_SYMBOL[card.suit]} width={64} tilt={false} />}
        </div>
      ))}
    </div>
  );
}

function Demo() {
  const [count, setCount] = useState(3);
  const [seat, setSeat] = useState<SeatKey>('bottom');
  const [tick, setTick] = useState(0);
  const [phase, setPhase] = useState<'preview' | 'hand' | 'fade' | 'done'>('preview');
  const direction = (SEATS.find((current) => current.key === seat)?.direction ?? 'bottom') as FanDirection;
  const selected = useMemo(() => sortHand(makeCards(`pick-${count}`, count), 'rank'), [count]);
  const previewOrigin = useMemo(() => {
    const x = window.innerWidth / 2;
    const y = window.innerHeight / 2;
    if (direction === 'bottom') return { x, y: window.innerHeight - 260 };
    if (direction === 'top') return { x, y: 190 };
    if (direction === 'left') return { x: 210, y };
    return { x: window.innerWidth - 210, y };
  }, [direction]);
  const previewFan = fanLayout(previewOrigin, selected.length, direction);
  const hiddenIds = phase === 'done' ? new Set<string>() : new Set(selected.map((card) => card.id));
  const central = pointOf(document.querySelector('[data-demo-center]')) ?? {
    x: window.innerWidth / 2,
    y: window.innerHeight / 2,
  };

  useEffect(() => {
    setPhase('preview');
    const toHand = window.setTimeout(() => setPhase('hand'), 560);
    const fade = window.setTimeout(() => setPhase('fade'), 900);
    const done = window.setTimeout(() => setPhase('done'), 1200);
    return () => {
      window.clearTimeout(toHand);
      window.clearTimeout(fade);
      window.clearTimeout(done);
    };
  }, [count, seat, tick]);

  const stageCards: StageCard[] = selected.flatMap((card, index) => {
    if (phase === 'done') return [];
    const handPoint = pointOf(
      document.querySelector(`[data-demo-hand="${seat}"] [data-demo-card-id="${card.id}"]`),
    );
    const target = phase !== 'preview' && handPoint
      ? handPoint
      : { x: previewFan[index].x, y: previewFan[index].y };
    return [{
      card,
      source: central,
      target: { type: 'point', x: target.x, y: target.y },
      zIndex: phase === 'preview' ? previewFan[index].zIndex : index + 1,
    }];
  });

  return (
    <div className="pick-demo">
      <header className="pick-demo-head">
        <div>
          <p className="eyebrow">A3 CARDS · PICK FAN DEMO</p>
          <h1>中央回牌 → 手牌展示</h1>
          <p>四方手牌、自适应间距、图层顺序和两段收回动画。</p>
        </div>
        <div className="pick-demo-controls">
          <div className="pick-demo-group">
            <span>张数</span>
            {[3, 6, 9].map((value) => (
              <button key={value} type="button" className={count === value ? 'on' : ''} onClick={() => { setCount(value); setTick((current) => current + 1); }}>
                {value}
              </button>
            ))}
          </div>
          <div className="pick-demo-group">
            <span>方位</span>
            {SEATS.map((current) => (
              <button key={current.key} type="button" className={seat === current.key ? 'on' : ''} onClick={() => { setSeat(current.key); setTick((current) => current + 1); }}>
                {current.label}
              </button>
            ))}
          </div>
          <button type="button" className="primary" onClick={() => setTick((current) => current + 1)}>
            重播动画
          </button>
        </div>
      </header>

      <div className="pick-demo-table">
        <div className="demo-center" data-demo-center>
          <span>中央回牌</span>
          <div className="demo-center-cards">
            {makeCards('center', 3).map((card) => (
              <MotionCard key={card.id} rank={card.rank} suit={SUIT_SYMBOL[card.suit]} width={64} tilt={false} />
            ))}
          </div>
        </div>
        {SEATS.map((current) => (
          <div key={current.key} className={`demo-seat-label ${current.key}`}>{current.label}</div>
        ))}
      </div>

      {SEATS.map((current) => (
        <Hand
          key={current.key}
          seat={current.key}
          cards={sortHand(
            current.key === seat ? [...BASE_HANDS[current.key], ...selected] : BASE_HANDS[current.key],
            'rank',
          )}
          hiddenIds={current.key === seat ? hiddenIds : new Set()}
          faceDown={current.key !== seat}
        />
      ))}

      <CardStage key={tick} cards={stageCards} fadeOut={phase === 'fade'} />
      <div className="pick-demo-status">
        {phase === 'preview' && '1/2 中央 → 手牌前方'}
        {phase === 'hand' && '2/2 前方 → 正式手牌'}
        {phase === 'fade' && '淡出，切回手牌'}
        {phase === 'done' && '已收回手牌'}
      </div>
    </div>
  );
}

createRoot(document.getElementById('root')!).render(<Demo />);


