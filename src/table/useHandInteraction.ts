import { useCallback, useEffect, useRef, useState } from 'react';

export interface HandDragRange {
  readonly startId: string;
  readonly endId: string;
}

export interface HandInteraction {
  /** 当前框选区间（未拖动时为 null）。 */
  readonly range: HandDragRange | null;
  readonly dragging: boolean;
  readonly startPointerDown: (cardId: string, event?: React.PointerEvent) => void;
  readonly pointerEnter: (cardId: string) => void;
  /** 坐标命中结果（触屏用），null 表示指针下没有手牌。 */
  readonly pointerMove: (cardId: string | null) => void;
  readonly pointerUp: () => void;
}

/**
 * 手牌交互（点选、框选、拖动排序）的指针状态机。
 * 命中完全基于牌自身的 DOM 事件，不做坐标测量；
 * 刻意不使用 setPointerCapture，否则其它手牌收不到 pointerenter，框选会失效。
 */
export function useHandInteraction(): HandInteraction {
  const [range, setRange] = useState<HandDragRange | null>(null);
  const [dragging, setDragging] = useState(false);
  const pressed = useRef(false);
  const startId = useRef<string | null>(null);

  const pointerUp = useCallback(() => {
    if (!pressed.current) return;
    pressed.current = false;
    setDragging(false);
  }, []);

  useEffect(() => {
    const release = (): void => pointerUp();
    window.addEventListener('pointerup', release);
    window.addEventListener('pointercancel', release);
    window.addEventListener('blur', release);
    return () => {
      window.removeEventListener('pointerup', release);
      window.removeEventListener('pointercancel', release);
      window.removeEventListener('blur', release);
    };
  }, [pointerUp]);

  const startPointerDown = useCallback((cardId: string) => {
    pressed.current = true;
    startId.current = cardId;
    setDragging(false);
    setRange(null);
  }, []);
  const pointerEnter = useCallback((cardId: string) => {
    if (!pressed.current) return;
    if (!startId.current || startId.current === cardId) return;
    setDragging(true);
    setRange((previous) => {
      if (previous && previous.startId === startId.current && previous.endId === cardId) {
        return previous;
      }
      return { startId: startId.current ?? cardId, endId: cardId };
    });
  }, []);

  // 触屏/笔没有 pointerenter（隐式指针捕获），改由调用方用坐标命中后喂进来。
  const pointerMove = useCallback((cardId: string | null) => {
    if (cardId === null) return;
    pointerEnter(cardId);
  }, [pointerEnter]);

  return { range, dragging, startPointerDown, pointerEnter, pointerMove, pointerUp };
}
