import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { CardLayer, type CardPreview } from './CardLayer';
import { layout } from './layout';
import { SeatBadge } from './SeatBadge';
import type { TableView } from './view';
import './table.css';

export interface TableProps {
  view: TableView;
  /** 顶部信息条。 */
  top?: ReactNode;
  /** 底部操作条。 */
  actions?: ReactNode;
  /** 侧栏（记牌器等）。 */
  side?: ReactNode;
  /** 覆盖层（结算、弹窗）。 */
  overlays?: ReactNode;
  onCardClick?: (cardId: string) => void;
  onHandPointerDown?: (cardId: string, event: React.PointerEvent) => void;
  onHandPointerEnter?: (cardId: string) => void;
  /** 触屏/笔的坐标命中回调：指针下没有手牌时传 null。 */
  onHandPointerMove?: (cardId: string | null) => void;
  onHandPointerUp?: () => void;
  preview?: CardPreview | null;
}

/**
 * 牌桌：舞台 + 牌层 + 座位徽标 + 中央文案。
 * 舞台尺寸只测一次（ResizeObserver），所有坐标都由布局引擎算出。
 */
export function Table({
  view,
  top,
  actions,
  side,
  overlays,
  onCardClick,
  onHandPointerDown,
  onHandPointerEnter,
  onHandPointerMove,
  onHandPointerUp,
  preview,
}: TableProps) {
  const stageRef = useRef<HTMLDivElement>(null);
  const [size, setSize] = useState({ width: 0, height: 0 });

  useEffect(() => {
    const stage = stageRef.current;
    if (!stage) return undefined;
    const observer = new ResizeObserver((entries) => {
      const entry = entries[0];
      if (!entry) return;
      const { width, height } = entry.contentRect;
      setSize((previous) => (
        previous.width === width && previous.height === height ? previous : { width, height }
      ));
    });
    observer.observe(stage);
    return () => observer.disconnect();
  }, []);

  const result = useMemo(
    () => layout(view, { width: size.width, height: size.height }),
    [view, size.width, size.height],
  );

  const ready = size.width > 0 && size.height > 0;

  return (
    <div className="table">
      {top && <div className="table-top">{top}</div>}
      <div className="table-body">
        <div className="table-stage" ref={stageRef}>
          {ready && (
            <>
              <CardLayer
                view={view}
                result={result}
                onCardClick={onCardClick}
                onHandPointerDown={onHandPointerDown}
                onHandPointerEnter={onHandPointerEnter}
                onHandPointerMove={onHandPointerMove}
                onHandPointerUp={onHandPointerUp}
                preview={preview}
              />
              {view.seats.map((seat) => {
                if (seat.position === 'bottom') return null;
                const anchor = result.seats[seat.seat];
                if (!anchor) return null;
                return (
                  <div
                    key={seat.seat}
                    className={`seat-slot seat-slot-${seat.position}`}
                    style={{
                      left: anchor.x,
                      top: anchor.y,
                    }}
                  >
                    <SeatBadge seat={seat} showRemaining />
                  </div>
                );
              })}
              {view.caption && (
                <div
                  className="table-caption"
                  style={{
                    left: result.center.x,
                    top: result.center.y - result.cardHeight * 0.85,
                  }}
                >
                  {view.caption}
                </div>
              )}
              {view.poolTitle && (
                <div
                  className="table-caption"
                  style={{
                    left: result.pool.x,
                    top: result.pool.y - result.cardHeight * 0.85,
                  }}
                >
                  {view.poolTitle}
                </div>
              )}
              {view.passSeat !== null && (
                <div
                  className="table-pass"
                  style={{
                    left: result.seats[view.passSeat]?.x ?? result.center.x,
                    top: (result.seats[view.passSeat]?.y ?? result.center.y) + 28,
                  }}
                >
                  过
                </div>
              )}
            </>
          )}
          {view.banner && <div className="table-banner">{view.banner}</div>}
          {overlays}
        </div>
        {side && <aside className="table-side">{side}</aside>}
      </div>
      {actions && <div className="table-actions">{actions}</div>}
    </div>
  );
}
