import type { TableSeat } from './view';

export interface SeatBadgeProps {
  seat: TableSeat;
  /** 牌背区在徽标下方的偏移说明（例如“余牌 12”）。 */
  showRemaining: boolean;
}

export function SeatBadge({ seat, showRemaining }: SeatBadgeProps) {
  return (
    <div className={`seat-badge ${seat.active ? 'is-active' : ''} ${seat.isYou ? 'is-you' : ''}`}>
      <div className="seat-badge-name">
        <span className="seat-badge-title">{seat.name}</span>
        {seat.isAI && <span className="seat-badge-ai">AI</span>}
        {seat.confirmed && <span className="seat-badge-ok">已确认</span>}
      </div>
      <div className="seat-badge-meta">
        {seat.identity && (
          <span className={`identity identity-${seat.identityTone}`}>{seat.identity}</span>
        )}
        <span>{seat.score} 分</span>
        {showRemaining && <span>余 {seat.remaining}</span>}
      </div>
      {seat.active && <span className="seat-badge-turn">{seat.isYou ? '你的回合' : '思考中'}</span>}
    </div>
  );
}
