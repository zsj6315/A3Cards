import { useLayoutEffect, useRef, useState } from 'react';
import { orderPlayCards } from './playOrder';
import { TributePile } from './TributePile';
import { Card as MotionCard } from 'card-motion';
import { type Card as GameCard, type GameState, type PlayRecord, type Seat } from '../game';
import {
  KIND_LABEL,
  SUIT_SYMBOL,
  playerName,
  seatPosition,
  type Position,
} from './shared';

export function TableCenter({
  game,
  dealing,
  deckRemaining,
  canPick,
  playSources,
  setup,
  stagePile,
  stageReturn,
  onPick,
  names,
  positions,
  playKeyOverride,
  activeSeat,
  pickHold,
}: {
  game: GameState;
  dealing: boolean;
  deckRemaining: number;
  canPick: boolean;
  playSources: Readonly<Record<string, { x: number; y: number }>>;
  setup: { phase: string; pile: GameCard[]; pileSources: Record<string, { x: number; y: number }> } | null;
  stagePile?: boolean;
  stageReturn?: boolean;
  onPick: (cardId: string) => void;
  names?: readonly string[];
  positions?: Record<Seat, Position>;
  playKeyOverride?: string;
  activeSeat?: Seat | null;
  pickHold?: boolean;
}) {
  const [pickingId, setPickingId] = useState<string | null>(null);
  const playRef = useRef<HTMLDivElement>(null);
  const round = game.round;
  const lastPlay: PlayRecord | null = round?.trick.lastPlay ?? null;
  const lastPos = lastPlay
    ? positions?.[lastPlay.player] ?? seatPosition(lastPlay.player)
    : 'bottom';
  const playKey = playKeyOverride ?? (lastPlay
    ? `${lastPlay.player}-${round?.history.length ?? 0}`
    : 'none');
  const pool = game.inter?.returnPool ?? [];
  const setupHint = setup?.phase === 'confirm'
    ? '请确认手牌；独食可在此阶段公布'
    : setup?.phase === 'give'
    ? '按顺序确认贡牌'
    : setup?.phase === 'distribute'
    ? '贡牌正在分配'
    : setup?.phase === 'receive'
    ? '确认后收入手牌'
    : '';

  useLayoutEffect(() => {
    const root = playRef.current;
    if (!root) return;
    const nodes = [
      ...root.querySelectorAll<HTMLElement>('[data-play-card]'),
    ];
    for (const node of nodes) {
      const id = node.dataset.playCard;
      const source = id ? playSources[id] : undefined;
      if (!source) continue;
      const rect = node.getBoundingClientRect();
      const dx = source.x - (rect.left + rect.width / 2);
      const dy = source.y - (rect.top + rect.height / 2);
      if (dx === 0 && dy === 0) continue;
      node.style.transition = 'none';
      node.style.transform = `translate(${dx}px, ${dy}px)`;
      requestAnimationFrame(() => {
        node.style.transition = 'transform 300ms cubic-bezier(0.2, 0.7, 0.3, 1)';
        node.style.transform = '';
      });
    }
  }, [playKey, playSources]);

  const isIdentityPlay = (card: GameCard): boolean => (
    (card.rank === 'A' || card.rank === '3') && card.suit === 'S'
  );

  const pick = (cardId: string): void => {
    if (!canPick || pickingId !== null) return;
    setPickingId(cardId);
    window.setTimeout(() => {
      setPickingId(null);
      onPick(cardId);
    }, 170);
  };

  return (
    <div className="table-center" data-center>
      {deckRemaining > 0 && (
        <div
          className={`deck-stack ${dealing ? 'pulse' : ''}`}
          data-deck
          aria-hidden="true"
        >
          <span className="deck-card" />
          <span className="deck-card" />
          <span className="deck-card" />
        </div>
      )}

      {setup ? (
        <div className="center-panel setup-center">
          <h2>
            {setup.phase === 'confirm'
              ? '确认手牌'
              : setup.phase === 'give'
              ? '贡牌'
              : setup.phase === 'distribute'
              ? '分配贡牌'
              : '确认收牌'}
          </h2>
          {stagePile ? (
            <div className="card-stage-anchor" data-card-stage-pile />
          ) : setup.pile.length > 0 ? (
            <TributePile cards={setup.pile} sources={setup.pileSources} />
          ) : null}
          <p className="setup-hint">{setupHint}</p>
        </div>
      ) : (
        <>
      {(game.phase === 'playing' || game.phase === 'roundOver' || game.phase === 'matchOver') && (
        <div className="center-play">
          {lastPlay ? (
            <>
              <div className="center-caption">
                {names?.[lastPlay.player] ?? playerName(lastPlay.player)} 出了 {KIND_LABEL[lastPlay.combo.kind]}
              </div>
              <div key={playKey} ref={playRef} className={`table-cards play from-${lastPos}`}>
                {orderPlayCards(lastPlay.combo).map((card) => (
                  <div
                    key={card.id}
                    className={`play-card ${isIdentityPlay(card) ? 'identity-play' : ''}`}
                    data-play-card={card.id}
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
            </>
          ) : (
            <div className="center-caption free-lead">自由领牌</div>
          )}
        </div>
      )}

      {game.phase === 'returning' && (
        <div className="center-panel">
          <h2>回牌</h2>
          {stageReturn && <div className="card-stage-anchor" data-card-stage-return />}
          <p className="center-caption">
            {activeSeat === null || activeSeat === undefined
              ? '等待回牌'
              : `${names?.[activeSeat] ?? playerName(activeSeat)} 正在回牌`}
          </p>
          {!stageReturn && pool.length > 0 && (
            <div className="table-cards pool">
              {pool.map((card) => (
                <MotionCard
                  key={card.id}
                  rank={card.rank}
                  suit={SUIT_SYMBOL[card.suit]}
                  width={72}
                  tilt={false}
                />
              ))}
            </div>
          )}
        </div>
      )}

      {game.phase === 'picking' && (
        <div className="center-panel">
          <h2>选回牌</h2>
          {stageReturn && <div className="card-stage-anchor" data-card-stage-return />}
          <p className="center-caption">
            {pickHold
              ? '回牌收齐，稍后开始选牌'
              : canPick
              ? '轮到你选牌'
              : activeSeat === null || activeSeat === undefined
              ? '等待选牌'
              : `${names?.[activeSeat] ?? playerName(activeSeat)} 正在选牌`}
          </p>
          <div className="table-cards pool">
            {pool.map((card) => (
              <div
                key={card.id}
                className={`pool-card-wrap ${pickingId === card.id ? 'pick-out' : ''} ${stageReturn ? 'stage-hidden' : ''}`}
                data-pool-card={card.id}
              >
                <MotionCard
                  rank={card.rank}
                  suit={SUIT_SYMBOL[card.suit]}
                  width={80}
                  tilt={false}
                  interactive={canPick && pickingId === null}
                  onClick={canPick && pickingId === null ? () => pick(card.id) : undefined}
                />
              </div>
            ))}
          </div>
        </div>
      )}
        </>
      )}
    </div>
  );
}













