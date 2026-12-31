import {
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type PointerEvent as ReactPointerEvent,
} from 'react';
import { Card as MotionCard } from 'card-motion';
import {
  canFollow,
  classify,
  hasLegalPlay,
  isReturnForbidden,
  type Card as GameCard,
  type GameState,
  type Seat,
} from '../game';
import {
  SUIT_SYMBOL,
  sortHand,
  type IdentityTone,
  type SortMode,
} from './shared';

interface DragState {
  index: number;
  id: string;
  startX: number;
  startY: number;
  mode: 'select' | 'reorder' | null;
  initialSelected: string[];
}

interface DragPreview {
  id: string;
  dx: number;
  dy: number;
}



export function ActiveHand({
  game,
  seat,
  hand,
  selected,
  identity,
  onToggle,
  onSelect,
  sortMode,
  onSort,
  dealing,
  canAct,
  canReveal,
  onReveal,
  onPlay,
  onPass,
  onReturn,
  onClear,
  received,
  setupAction,
  inserted,
  secondsLeft,
  receivedArrived,
  revealed,
  tone,
  hintCards,
  showdown,
  dealLanded,
  hiddenCards,
  onSettled,
  stageReceived,
}: {
  game: GameState;
  seat: Seat;
  hand: readonly GameCard[];
  selected: ReadonlySet<string>;
  identity: string | null;
  onToggle: (id: string, max?: number) => void;
  onSelect: (ids: readonly string[]) => void;
  sortMode: SortMode;
  onSort: (mode: SortMode) => void;
  dealing: boolean;
  canAct: boolean;
  canReveal: boolean;
  onReveal: () => void;
  onPlay: (cards: readonly string[]) => void;
  onPass: () => void;
  onReturn: (cards: readonly string[]) => void;
  onClear: () => void;
  received?: GameCard[];
  setupAction?: { label: string; onClick: () => void } | null;
  inserted?: string[];
  secondsLeft?: number | null;
  receivedArrived?: boolean;
  revealed?: boolean;
  tone: IdentityTone;
  hintCards?: readonly string[] | null;
  showdown?: boolean;
  dealLanded?: number;
  hiddenCards?: ReadonlySet<string>;
  onSettled?: () => void;
  stageReceived?: boolean;
}) {
  const phase = game.phase;
  const lastPlay = game.round?.trick.lastPlay ?? null;
  const firstPlay = game.round?.firstPlayMade === false;
  const returnNeed = phase === 'returning' && game.inter
    ? (game.inter.pendingReturn[seat] ?? 0)
    : 0;
  const selectedCards = hand.filter((card) => selected.has(card.id));
  const selectedCombo = selectedCards.length > 0 ? classify(selectedCards) : null;
  const includesDiamondFour = selectedCards.some(
    (card) => card.rank === '4' && card.suit === 'D',
  );
  const firstPlayOk = !firstPlay || includesDiamondFour;
  const canSubmit = selectedCombo !== null
    && firstPlayOk
    && (!lastPlay || canFollow(lastPlay.combo, selectedCombo));

  const canBeat = canAct && phase === 'playing' && game.round
    ? hasLegalPlay(game.round, seat)
    : false;
  const noPlay = phase === 'playing'
    && lastPlay !== null
    && canAct
    && !canBeat;

  const [manual, setManual] = useState(false);
  const [dragMode, setDragMode] = useState<'select' | 'reorder'>('select');
  const [manualOrder, setManualOrder] = useState<string[]>([]);
  const [sortPhase, setSortPhase] = useState<'in' | 'out' | null>(null);
  const [dragPreview, setDragPreview] = useState<DragPreview | null>(null);
  const [flipTick, setFlipTick] = useState(0);
  const [dealReveal, setDealReveal] = useState<'sink' | 'hidden' | 'rise' | null>(null);

  const handRef = useRef<HTMLDivElement>(null);
  const wasDealing = useRef(dealing);
  const dragRef = useRef<DragState | null>(null);
  const suppressClickUntil = useRef(0);
  const lastX = useRef(0);
  const flipRects = useRef<Map<string, DOMRect> | null>(null);
  const prevHandRects = useRef<Map<string, DOMRect> | null>(null);
  const settleAfterSort = useRef<(() => void) | null>(null);
  const sortStarted = useRef(false);

  const handKey = hand.map((card) => card.id).join('|');

  useEffect(() => {
    if (wasDealing.current && !dealing) {
      wasDealing.current = dealing;
      setDealReveal('sink');

      const hideTimer = window.setTimeout(() => {
        setManual(false);
        setDealReveal('hidden');
      }, 280);
      const riseTimer = window.setTimeout(() => {
        setDealReveal('rise');
      }, 400);
      const endTimer = window.setTimeout(() => {
        setDealReveal(null);
        onSettled?.();
      }, 860);

      return () => {
        window.clearTimeout(hideTimer);
        window.clearTimeout(riseTimer);
        window.clearTimeout(endTimer);
      };
    }
    wasDealing.current = dealing;
    return undefined;
  }, [dealing, onSettled]);

  useEffect(() => {
    setManualOrder((previous) => {
      const ids = new Set(hand.map((card) => card.id));
      const kept = previous.filter((id) => ids.has(id));
      const keptSet = new Set(kept);
      const added = hand
        .map((card) => card.id)
        .filter((id) => !keptSet.has(id));
      return [...kept, ...added];
    });
  }, [handKey]);

  useLayoutEffect(() => {
    const root = handRef.current;
    if (!root) return;
    const nodes = [...root.querySelectorAll<HTMLElement>('.hand-card')];
    const previous = prevHandRects.current;
    const next = new Map<string, DOMRect>();

    for (const node of nodes) {
      const id = node.dataset.cardId;
      if (!id) continue;
      const rect = node.getBoundingClientRect();
      next.set(id, rect);
      const before = previous?.get(id);
      if (!before) continue;
      const dx = before.left - rect.left;
      const dy = before.top - rect.top;
      if (dx === 0 && dy === 0) continue;
      node.animate(
        [
          { transform: `translate(${dx}px, ${dy}px)` },
          { transform: 'translate(0, 0)' },
        ],
        { duration: 240, easing: 'cubic-bezier(0.2, 0.7, 0.3, 1)' },
      );
    }

    prevHandRects.current = next;
  }, [handKey, dealing]);

  useLayoutEffect(() => {
    if (sortPhase !== null) return;
    const root = handRef.current;
    if (!root) return;
    const rects = new Map<string, DOMRect>();
    for (const node of root.querySelectorAll<HTMLElement>('.hand-card')) {
      const id = node.dataset.cardId;
      if (id) rects.set(id, node.getBoundingClientRect());
    }
    prevHandRects.current = rects;
  }, [sortPhase]);

  useLayoutEffect(() => {
    const previous = flipRects.current;
    if (!previous || !handRef.current) return;
    flipRects.current = null;
    const nodes = handRef.current.querySelectorAll<HTMLElement>('.hand-card');
    const nextRects = new Map<string, DOMRect>();
    for (const node of nodes) {
      const id = node.dataset.cardId;
      if (!id) continue;
      const before = previous.get(id);
      const after = node.getBoundingClientRect();
      nextRects.set(id, after);
      if (!before) continue;
      const dx = before.left - after.left;
      const dy = before.top - after.top;
      if (dx === 0 && dy === 0) continue;
      node.style.transition = 'none';
      node.style.transform = `translate(${dx}px, ${dy}px)`;
      requestAnimationFrame(() => {
        node.style.transition = '';
        node.style.transform = '';
      });
    }
    prevHandRects.current = nextRects;
  }, [flipTick]);

  const sorted = sortHand(hand, sortMode);
  const ordered = showdown
    ? sortHand(hand, 'rank')
    : dealing
    ? [...hand]
    : manual
    ? (() => {
        const byId = new Map(hand.map((card) => [card.id, card]));
        const ids = [...manualOrder];
        const seen = new Set(ids);
        for (const card of hand) {
          if (!seen.has(card.id)) {
            ids.push(card.id);
            seen.add(card.id);
          }
        }
        return ids
          .map((id) => byId.get(id))
          .filter((card): card is GameCard => card !== undefined);
      })()
      : sorted;

  const animateSort = (update: () => void): void => {
    if (sortPhase !== null) return;
    setSortPhase('in');
    window.setTimeout(() => {
      update();
      setSortPhase('out');
      window.setTimeout(() => setSortPhase(null), 220);
    }, 170);
  };

  const chooseSort = (mode: SortMode): void => {
    animateSort(() => {
      setManual(false);
      onSort(mode);
    });
  };
  const insertedKey = (inserted ?? []).join('|');
  const handledInsert = useRef('');
  const [pendingSort, setPendingSort] = useState(false);

  useEffect(() => {
    if (!inserted || inserted.length === 0) {
      handledInsert.current = '';
      return;
    }
    const key = inserted.join('|');
    if (handledInsert.current === key) return;
    const handIds = new Set(hand.map((card) => card.id));
    if (!inserted.every((id) => handIds.has(id))) return;
    handledInsert.current = key;
    setManual(true);
    setManualOrder(() => {
      const incoming = new Set(inserted);
      return [
        ...hand.map((card) => card.id).filter((id) => !incoming.has(id)),
        ...inserted,
      ];
    });
    setPendingSort(true);
  }, [insertedKey, handKey]);

  useEffect(() => {
    if (!pendingSort) return;
    setPendingSort(false);
    settleAfterSort.current = () => onSettled?.();
    animateSort(() => {
      setManual(false);
      onSort(sortMode);
    });
  }, [pendingSort]);

  useEffect(() => {
    if (sortPhase !== null) {
      sortStarted.current = true;
      return;
    }
    if (!sortStarted.current) return;
    sortStarted.current = false;
    const settle = settleAfterSort.current;
    if (!settle) return;
    settleAfterSort.current = null;
    settle();
  }, [sortPhase]);

  const onHandPointerDown = (event: ReactPointerEvent<HTMLDivElement>): void => {
    if (event.pointerType === 'mouse' && event.button !== 0) return;
    const target = (event.target as HTMLElement).closest('.hand-card') as HTMLElement | null;
    if (!target) return;
    const index = Number(target.dataset.index);
    const id = target.dataset.cardId;
    if (!Number.isFinite(index) || !id) return;

    dragRef.current = {
      index,
      id,
      startX: event.clientX,
      startY: event.clientY,
      mode: null,
      initialSelected: [...selected],
    };
    lastX.current = event.clientX;
  };

  const onHandPointerMove = (event: ReactPointerEvent<HTMLDivElement>): void => {
    const drag = dragRef.current;
    if (!drag) return;
    const dx = event.clientX - drag.startX;
    const dy = event.clientY - drag.startY;
    lastX.current = event.clientX;

    if (dragMode === 'reorder') {
      if (Math.abs(dx) > 6 || Math.abs(dy) > 6) {
        if (drag.mode !== 'reorder') {
          drag.mode = 'reorder';
          handRef.current?.setPointerCapture(event.pointerId);
        }
        setDragPreview({ id: drag.id, dx, dy });
        suppressClickUntil.current = performance.now() + 300;
      }
      return;
    }

    if (Math.abs(dx) > 6 && canAct && phase !== 'picking') {
      if (drag.mode !== 'select') {
        drag.mode = 'select';
        handRef.current?.setPointerCapture(event.pointerId);
      }
      const element = document.elementFromPoint(event.clientX, event.clientY) as HTMLElement | null;
      const target = element?.closest('.hand-card') as HTMLElement | null;
      if (!target) return;
      const index = Number(target.dataset.index);
      if (!Number.isFinite(index)) return;
      const low = Math.min(drag.index, index);
      const high = Math.max(drag.index, index);
      const next = new Set(drag.initialSelected);
      for (const card of ordered.slice(low, high + 1)) {
        if (phase === 'returning' && isReturnForbidden(card)) continue;
        if (next.has(card.id)) next.delete(card.id);
        else if (maxSelect === undefined || next.size < maxSelect) next.add(card.id);
      }
      onSelect([...next]);
      suppressClickUntil.current = performance.now() + 300;
    }
  };

  const releasePointer = (event: ReactPointerEvent<HTMLDivElement>): void => {
    if (handRef.current?.hasPointerCapture(event.pointerId)) {
      handRef.current.releasePointerCapture(event.pointerId);
    }
  };

  const onHandPointerUp = (event: ReactPointerEvent<HTMLDivElement>): void => {
    const drag = dragRef.current;
    dragRef.current = null;
    releasePointer(event);

    if (!drag) {
      setDragPreview(null);
      return;
    }

    if (drag.mode === null) {
      setDragPreview(null);
      return;
    }

    suppressClickUntil.current = performance.now() + 300;

    if (drag.mode === 'reorder') {
      const rects = new Map<string, DOMRect>();
      const nodes = handRef.current?.querySelectorAll<HTMLElement>('.hand-card') ?? [];
      for (const node of nodes) {
        const id = node.dataset.cardId;
        if (id) rects.set(id, node.getBoundingClientRect());
      }

      const cards = [...nodes] as HTMLElement[];
      const others = cards.filter((node) => node.dataset.cardId !== drag.id);
      let insertAt = others.length;
      for (let i = 0; i < others.length; i += 1) {
        const rect = others[i].getBoundingClientRect();
        if (lastX.current < rect.left + rect.width / 2) {
          insertAt = i;
          break;
        }
      }

      const ids = ordered.map((card) => card.id);
      const next = ids.filter((id) => id !== drag.id);
      next.splice(Math.max(0, Math.min(insertAt, next.length)), 0, drag.id);
      if (next.some((id, index) => id !== ids[index])) {
        flipRects.current = rects;
        setManual(true);
        setManualOrder(next);
        setFlipTick((tick) => tick + 1);
      }
    }

    setDragPreview(null);
  };

  const onHandPointerCancel = (event: ReactPointerEvent<HTMLDivElement>): void => {
    dragRef.current = null;
    setDragPreview(null);
    suppressClickUntil.current = performance.now() + 300;
    releasePointer(event);
  };

  const showBacks = dealing
    || dealReveal === 'sink'
    || dealReveal === 'hidden'
    || (dealReveal === null && wasDealing.current);
  const visibleHandCount = dealLanded ?? hand.length;
  const dealClass = dealReveal === 'sink' || dealReveal === 'hidden'
    ? 'deal-sink'
    : dealReveal === 'rise'
    ? 'deal-rise'
    : '';
  const selectable = canAct && phase !== 'picking';
  const maxSelect = phase === 'returning' ? returnNeed : undefined;

  return (
    <section className="active-hand" data-seat={seat}>

      <div className="hand-header">
        <div className="hand-sort">
          {!dealing && (
            <>
              <button
                type="button"
                className={`sort-btn ${!manual && sortMode === 'rank' ? 'on' : ''}`}
                onClick={() => chooseSort('rank')}
              >
                数字
              </button>
              <button
                type="button"
                className={`sort-btn ${!manual && sortMode === 'suit' ? 'on' : ''}`}
                onClick={() => chooseSort('suit')}
              >
                花色
              </button>
            </>
          )}
          <button
            type="button"
            className={`sort-btn ${dragMode === 'reorder' ? 'on' : ''}`}
            onClick={() => setDragMode((mode) => (
              mode === 'reorder' ? 'select' : 'reorder'
            ))}
          >
            {dragMode === 'reorder' ? '拖动排序中' : '拖动排序'}
          </button>          {canReveal && (
            <button type="button" className="reveal" onClick={onReveal}>
              公布独食
            </button>
          )}
        </div>

        <div className="hand-actions-slot">
          {secondsLeft !== null && secondsLeft !== undefined && (
            <span className={`countdown ${secondsLeft <= 3 ? 'urgent' : ''}`}>
              {secondsLeft}s
            </span>
          )}

          {setupAction && (
            <div className="hand-actions">
              <button type="button" className="primary" onClick={setupAction.onClick}>
                {setupAction.label}
              </button>
            </div>
          )}

          {canAct && phase === 'playing' && (
            <div className="hand-actions">
              {hintCards && (
                <button
                  type="button"
                  className="secondary"
                  onClick={() => onSelect(hintCards)}
                >
                  提示
                </button>
              )}
              {noPlay ? (
                <button type="button" className="cant" disabled>
                  要不起
                </button>
              ) : (
                <button
                  type="button"
                  className="primary"
                  disabled={selectedCards.length === 0 || !canSubmit}
                  onClick={() => onPlay([...selected])}
                >
                  出牌
                </button>
              )}
              {lastPlay && (
                <button type="button" className="secondary" onClick={onPass}>
                  过
                </button>
              )}
              <button
                type="button"
                className="ghost"
                disabled={selected.size === 0}
                onClick={onClear}
              >
                清空
              </button>
            </div>
          )}

          {canAct && phase === 'returning' && (
            <div className="hand-actions">
              <button
                type="button"
                className="primary"
                disabled={selected.size !== returnNeed}
                onClick={() => onReturn([...selected])}
              >
                确认回牌 {returnNeed}
              </button>
              <button
                type="button"
                className="ghost"
                disabled={selected.size === 0}
                onClick={onClear}
              >
                清空
              </button>
            </div>
          )}
        </div>

        <div className="hand-self">
          <span className="self-name">你</span>
          {canAct && (
            <span className="turn-tag you">
              {phase === 'returning' ? '轮到你回牌' : '轮到你出牌'}
            </span>
          )}
          {identity && (
            <span className={`identity ${tone}`}>
              {identity}
            </span>
          )}
          {revealed && <span className="identity-reveal-tag">公布</span>}
          <span>{game.scores[seat]} 分</span>
          <span>余牌 {visibleHandCount}</span>
        </div>
      </div>

      {received && received.length > 0 && (
        <div className="received-row hand-received">
          {received.map((card, index) => (
            <div
              key={card.id}
              data-received-card={card.id}
              style={{ zIndex: index + 1 }}
              className={`received-card-wrap ${receivedArrived === false ? 'pending' : ''} ${stageReceived ? 'stage-hidden' : ''}`}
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
      <div
        ref={handRef}
        data-hand
        className={`hand ${dealing ? 'dealing' : ''} ${dealClass} ${sortPhase ? `sorting-${sortPhase}` : ''}`}
        onPointerDown={onHandPointerDown}
        onPointerMove={onHandPointerMove}
        onPointerUp={onHandPointerUp}
        onPointerCancel={onHandPointerCancel}
      >
        {ordered.map((card, index) => {
          const isSelected = selected.has(card.id);
          const forbidden = phase === 'returning' && isReturnForbidden(card);
          const preview = dragPreview?.id === card.id ? dragPreview : null;
          return (
            <div
              key={card.id}
              className={`hand-card ${isSelected ? 'is-selected' : ''} ${forbidden ? 'forbidden' : ''} ${preview ? 'dragging' : ''} ${dealLanded !== undefined && index >= dealLanded ? 'deal-pending' : ''} ${hiddenCards?.has(card.id) ? 'stage-hidden' : ''}`}
              data-index={index}
              data-deal-index={index}
              data-card-id={card.id}
              style={{
                zIndex: preview ? 1000 : index,
                animationDelay: dealing ? `${index * 18}ms` : undefined,
                transform: preview
                  ? `translate(${preview.dx}px, ${preview.dy}px) scale(1.04)`
                  : undefined,
                transition: preview ? 'none' : undefined,
              }}
            >
              {showBacks ? (
                <div className="hand-back" />
              ) : (
                <MotionCard
                  rank={card.rank}
                  suit={SUIT_SYMBOL[card.suit]}
                  width={80}
                  tilt={false}
                  selected={isSelected}
                  interactive={selectable && !forbidden}
                  onClick={selectable && !forbidden
                    ? () => {
                        if (performance.now() < suppressClickUntil.current) return;
                        onToggle(card.id, maxSelect);
                      }
                    : undefined}
                />
              )}
            </div>
          );
        })}
      </div>
    </section>
  );
}

























