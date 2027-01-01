import { useLayoutEffect, useRef } from 'react';
import { Card as MotionCard } from 'card-motion';
import type { Card as GameCard, GameState, Seat } from '../game';
import { playerName, sortHand, SUIT_SYMBOL, type IdentityTone, type Position } from './shared';



export function SeatPanel({
  seat,
  position,
  game,
  actor,
  humanSeat,
  handSeat,
  showAll,
  passFlash,
  identity,
  tone,
  name,
  countOverride,
  dealLanded,
  received,
  stageReceived,
  hideBacks,
  confirmed,
  arrived,
  revealed,
}: {
  seat: Seat;
  position: Position;
  game: GameState;
  actor: Seat | null;
  humanSeat: Seat;
  handSeat: Seat | null;
  showAll: boolean;
  passFlash: Seat | null;
  identity: string | null;
  tone: IdentityTone;
  name?: string;
  countOverride?: number;
  dealLanded?: number;
  received?: GameCard[];
  stageReceived?: boolean;
  hideBacks?: boolean;
  confirmed?: boolean;
  arrived?: boolean;
  revealed?: boolean;
}) {
  const backsRef = useRef<HTMLDivElement>(null);
  const prevBacks = useRef<Map<number, DOMRect> | null>(null);

  const round = game.round;
  const player = round?.players[seat];
  const count = countOverride ?? player?.hand.length ?? 0;
  const visibleCount = dealLanded ?? count;
  const score = game.scores[seat];
  const isActive = actor === seat;
  const hideHand = handSeat === seat;

  useLayoutEffect(() => {
    const root = backsRef.current;
    if (!root) return;
    const nodes = [...root.querySelectorAll<HTMLElement>('.mini-back')];
    const previous = prevBacks.current;
    const next = new Map<number, DOMRect>();

    nodes.forEach((node, index) => {
      const rect = node.getBoundingClientRect();
      next.set(index, rect);
      const before = previous?.get(index);
      if (!before) return;
      const dx = before.left - rect.left;
      const dy = before.top - rect.top;
      if (dx === 0 && dy === 0) return;
      node.animate(
        [
          { transform: `translate(${dx}px, ${dy}px)` },
          { transform: 'translate(0, 0)' },
        ],
        { duration: 220, easing: 'cubic-bezier(0.2, 0.7, 0.3, 1)' },
      );
    });

    prevBacks.current = next;
  }, [count]);

  const classes = [
    'seat',
    position,
    isActive ? 'active' : '',
  ].filter(Boolean).join(' ');

  return (
    <div className={classes} data-seat={seat}>
      {!hideHand && (
        <div className="seat-hand">
          {showAll ? (
            <div className="seat-backs seat-open-hand">
              {sortHand(player?.hand ?? [], 'rank').map((card) => (
                <div key={card.id} className="seat-open-card">
                  <MotionCard
                    rank={card.rank}
                    suit={SUIT_SYMBOL[card.suit]}
                    width={80}
                    tilt={false}
                  />
                </div>
              ))}
            </div>
          ) : (
            <div className={`seat-backs ${hideBacks ? 'stage-hidden' : ''}`} ref={backsRef}>
              {Array.from({ length: count }, (_, index) => (
                <span
                  key={index}
                  className={`mini-back ${dealLanded !== undefined && index >= dealLanded ? 'deal-pending' : ''}`}
                  data-deal-index={index}
                />
              ))}
            </div>
          )}
        </div>
      )}

      {received && received.length > 0 && (
        <div className="received-row seat-received">
          {received.map((card, index) => (
            <div
              key={card.id}
              data-received-card={card.id}
              style={{ zIndex: index + 1 }}
              className={`received-card-wrap ${arrived === false ? 'pending' : ''} ${stageReceived ? 'stage-hidden' : ''}`}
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
      )}

      <div className="seat-info">
        <div className="seat-name">
          <span>{name ?? playerName(seat)}</span>
          {identity && (
            <span className={`identity ${tone}`}>
              {identity}
            </span>
          )}
          {revealed && <span className="identity-reveal-tag">公布</span>}
        </div>
        <div className="seat-stats">
          <span className="score-wrap">
            <span key={score} className="score">{score}</span> 分
          </span>
          <span>余牌 {visibleCount}</span>
        </div>
        <div className="seat-tags">
          {isActive && (
            <span className={`turn-tag ${seat === humanSeat ? 'you' : 'ai'}`}>
              {seat === humanSeat ? '你的回合' : '思考中'}
            </span>
          )}
          {confirmed && <span className="confirm-tag">已确认</span>}
        </div>
      </div>

      {passFlash === seat && <span className="pass-bubble">过</span>}
    </div>
  );
}














