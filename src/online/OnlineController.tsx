import { useCallback, useDeferredValue, useEffect, useMemo, useRef, useState, type JSX } from 'react';
import { AiPlayer } from '../ai/AiPlayer';
import { isReturnForbidden, planTribute, scoreRound, type Seat } from '../game';
import { Table } from '../table/Table';
import { ResultPanel } from '../table/ResultPanel';
import { RulesPanel } from '../table/panels/RulesPanel';
import { ScorePanel } from '../table/panels/ScorePanel';
import { TrackerPanel, type TrackerSection } from '../table/panels/TrackerPanel';
import { useHandInteraction } from '../table/useHandInteraction';
import { SUIT_SYMBOL } from '../table/view';
import { toGameState } from './gameAdapter';
import { LeaveModal } from './LeaveModal';
import { toTableView } from './tableView';
import type { ClientAction, GameView, RoomView } from './types';
import type { RoomSystem } from './useRoomSystem';
import './onlineController.css';

const RULE_SECTIONS = [
  ['人数与身份', '4 人、52 张，每人 13 张。拿到黑桃 A 和黑桃 3 的两人一队；同一个人拿齐则为独食 1 vs 3。身份牌不公开，直到被打出；独食可在本局开打前主动公布，公布后下一局贡牌数按括号值计算。'],
  ['出牌顺序', '持有方块 4 的人领牌，每局第一手必须包含方块 4。逆时针出牌/过牌；必须与前一手张数相同且不小于前一手（相等可接）。其余未出完的人全过，则最后出牌者领牌；领牌者不能过。'],
  ['单牌大小', '数字 4<5<6<7<8<9<10<J<Q<K<A<2<3，再看花色 方块<梅花<红桃<黑桃。10 及以下不看花色，一律视为相等。'],
  ['牌组', '单牌、对子、三张；五张仅有顺子、同花、一铺（三带二）、炸弹（四带一）、同花顺。五张跨型大小：顺子 < 同花 < 一铺 < 炸弹 < 同花顺。同花和同花顺先比花色。'],
  ['计分', '长局累计分，先到房主设定的目标分结束，同分同序。无独食按第一名所在队伍计分；有独食按独食视角计分。'],
  ['贡牌', '下一局开始时，上一局输家各给出自己最大的 X 张，但保留黑桃 A/黑桃 3。先收集全部贡牌并按单牌大小排序，收牌方按上局名次从高到低领取：X≥2 每次拿最大和最小各一张，X=1 拿最大一张；循环直到分完。'],
  ['回牌', '收到贡牌的人各选 Y 张（Y=收到的数量）回牌，不能选方块 4、黑桃 A、黑桃 3。收齐后上一局输家按自己贡牌中最大牌的牌力排序，依次选回，直到每人拿回自己给出的数量。'],
  ['牌局结束', '一队全部出完本局结束，按出完顺序和独食情况结算，并生成下一局贡牌；长局到达目标分后结束。'],
] as const;

const TRACKER_RANKS = ['4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K', 'A', '2', '3'] as const;

const ALL_SEATS: readonly Seat[] = [0, 1, 2, 3];
const RESULT_DELAY_MS = 420;
const PASS_FLASH_MS = 900;
const BANNER_MS = 4000;

function cardsText(cards: readonly { readonly rank: string; readonly suit: 'S' | 'H' | 'D' | 'C' }[]): string {
  if (cards.length === 0) return '无';
  return cards.map((card) => `${card.rank}${SUIT_SYMBOL[card.suit]}`).join(' ');
}

export function OnlineController({
  room,
  game,
  system,
  onLeave,
}: {
  readonly room: RoomView;
  readonly game: GameView;
  readonly system: RoomSystem;
  readonly onLeave: () => void;
}): JSX.Element {
  const deferredGame = useDeferredValue(game);
  const [selected, setSelected] = useState<ReadonlySet<string>>(new Set());
  const [confirmLeave, setConfirmLeave] = useState(false);
  const [rulesOpen, setRulesOpen] = useState(false);
  const [scoreOpen, setScoreOpen] = useState(false);
  const [trackerOpen, setTrackerOpen] = useState(false);
  const [passSeat, setPassSeat] = useState<Seat | null>(null);
  const [banner, setBanner] = useState<string | null>(null);
  const [now, setNow] = useState(() => Date.now());
  const [resultReady, setResultReady] = useState(false);
  const interaction = useHandInteraction();
  const suppressClick = useRef(false);

  const names = useMemo(
    () => ALL_SEATS.map((seat) => {
      const found = room.seats.find((current) => current.seat === seat);
      return found && found.name.length > 0 ? found.name : `座位 ${seat + 1}`;
    }),
    [room],
  );

  const setup = deferredGame.setup;
  const viewer = deferredGame.viewerSeat;
  const roundEnd = deferredGame.phase === 'roundOver'
    || deferredGame.phase === 'matchOver';
  const yourTurn = !setup
    && deferredGame.phase === 'playing'
    && deferredGame.actor === viewer;
  const yourNeed = deferredGame.inter?.yourNeed ?? 0;
  const yourReturn = !setup && deferredGame.phase === 'returning' && yourNeed > 0;

  const pickHold = deferredGame.pickHoldUntil !== null
    && deferredGame.pickHoldUntil > now;
  const canPick = deferredGame.phase === 'picking'
    && deferredGame.actor === viewer
    && !pickHold;

  const view = useMemo(() => {
    const base = toTableView(deferredGame, room, { selected, passSeat, banner });
    if (base.phase !== 'picking') return base;
    const caption = pickHold
      ? '回牌收齐，稍后开始选牌'
      : deferredGame.actor === null
        ? '等待选牌'
        : deferredGame.actor === viewer
          ? '轮到你选牌'
          : `${names[deferredGame.actor]} 正在选牌`;
    return { ...base, canPick, pickHold, caption };
  }, [deferredGame, room, names, selected, passSeat, banner, canPick, pickHold]);

  useEffect(() => {
    setSelected(new Set());
  }, [
    deferredGame.roundNumber,
    deferredGame.phase,
    deferredGame.round.turn,
    deferredGame.inter?.pickIndex,
  ]);

  useEffect(() => {
    const lastPass = deferredGame.lastPass;
    if (!lastPass) {
      setPassSeat(null);
      return undefined;
    }
    if (Date.now() - lastPass.at > 1500) return undefined;
    setPassSeat(lastPass.seat);
    const timer = window.setTimeout(() => setPassSeat(null), PASS_FLASH_MS);
    return () => window.clearTimeout(timer);
  }, [deferredGame.lastPass?.at, deferredGame.lastPass?.seat]);

  useEffect(() => {
    if (!deferredGame.round.revealedSolo) {
      setBanner(null);
      return undefined;
    }
    const seat = deferredGame.round.revealedSoloSeat;
    const name = seat === null ? null : names[seat];
    setBanner(name ? `${name} 公布独食：本局取消贡牌` : '独食公布：本局取消贡牌');
    const timer = window.setTimeout(() => setBanner(null), BANNER_MS);
    return () => window.clearTimeout(timer);
  }, [deferredGame.round.revealedSolo, deferredGame.round.revealedSoloSeat, names]);

  useEffect(() => {
    if (!roundEnd) {
      setResultReady(false);
      return undefined;
    }
    setResultReady(false);
    const timer = window.setTimeout(() => setResultReady(true), RESULT_DELAY_MS);
    return () => window.clearTimeout(timer);
  }, [roundEnd, deferredGame.roundNumber]);

  const needsClock = view.deadline !== null || deferredGame.nextRound !== null;
  useEffect(() => {
    if (!needsClock) return undefined;
    const timer = window.setInterval(() => setNow(Date.now()), 250);
    return () => window.clearInterval(timer);
  }, [needsClock, view.deadline, deferredGame.nextRound?.deadline]);

  const act = useCallback(async (action: ClientAction): Promise<void> => {
    const next = await system.gameAction(action);
    if (next) setSelected(new Set());
  }, [system]);

  const applySelection = useCallback((ids: readonly string[]): void => {
    setSelected(() => {
      if (!yourReturn) return new Set(ids);
      const allowed = ids.filter((id) => {
        const card = deferredGame.hand.find((current) => current.id === id);
        return card ? !isReturnForbidden(card) : false;
      });
      return new Set(allowed.slice(0, yourNeed));
    });
  }, [yourReturn, yourNeed, deferredGame.hand]);

  const toggleCard = useCallback((cardId: string): void => {
    setSelected((previous) => {
      const next = new Set(previous);
      if (next.has(cardId)) {
        next.delete(cardId);
        return next;
      }
      if (yourReturn) {
        const card = deferredGame.hand.find((current) => current.id === cardId);
        if (!card || isReturnForbidden(card)) return previous;
        if (next.size >= yourNeed) return previous;
      }
      next.add(cardId);
      return next;
    });
  }, [yourReturn, yourNeed, deferredGame.hand]);

  useEffect(() => {
    if (!interaction.dragging) return;
    const range = interaction.range;
    if (!range) return;
    const handIds = view.cards
      .filter((card) => card.zone === 'hand')
      .map((card) => card.id);
    const start = handIds.indexOf(range.startId);
    const end = handIds.indexOf(range.endId);
    if (start < 0 || end < 0) return;
    const from = Math.min(start, end);
    const to = Math.max(start, end);
    suppressClick.current = true;
    applySelection(handIds.slice(from, to + 1));
  }, [interaction.dragging, interaction.range, view.cards, applySelection]);

  const handleCardClick = useCallback((cardId: string): void => {
    if (suppressClick.current) {
      suppressClick.current = false;
      return;
    }
    const target = view.cards.find((card) => card.id === cardId);
    if (!target) return;
    if (target.zone === 'pool') {
      if (view.canPick) void act({ type: 'PICK', card: cardId });
      return;
    }
    if (target.zone === 'hand') toggleCard(cardId);
  }, [view.cards, view.canPick, toggleCard, act]);

  const handlePointerDown = useCallback(
    (cardId: string, event: React.PointerEvent): void => {
      interaction.startPointerDown(cardId, event);
    },
    [interaction],
  );

  const handlePointerEnter = useCallback((cardId: string): void => {
    interaction.pointerEnter(cardId);
  }, [interaction]);

  // 触屏/笔没有 pointerenter，改由 CardLayer 按坐标命中后回调。
  const handlePointerMove = useCallback((cardId: string | null): void => {
    interaction.pointerMove(cardId);
  }, [interaction]);

  const handlePointerUp = useCallback((): void => {
    interaction.pointerUp();
    window.setTimeout(() => {
      suppressClick.current = false;
    }, 300);
  }, [interaction]);

  const hintCards = useMemo((): readonly string[] | null => {
    if (!yourTurn) return null;
    const round = toGameState(deferredGame).round;
    if (!round) return null;
    const decision = new AiPlayer(viewer).choosePlay(round);
    if (!decision || !('play' in decision)) return null;
    return decision.play.cards;
  }, [yourTurn, deferredGame, viewer]);

  const setupAction = useMemo((): { label: string; run: () => void } | null => {
    if (!setup) return null;
    if (setup.phase === 'confirm' && !setup.youConfirmed) {
      return {
        label: '确认手牌',
        run: () => void act({ type: 'CONFIRM_HAND' }),
      };
    }
    if (
      setup.phase === 'give'
      && setup.giver === viewer
      && !setup.givenSeats.includes(viewer)
    ) {
      return {
        label: '确认贡牌',
        run: () => void act({ type: 'GIVE_CONFIRM' }),
      };
    }
    const received = setup.tribute?.received[String(viewer)] ?? [];
    if (setup.phase === 'receive' && received.length > 0 && !setup.youReceiveConfirmed) {
      return {
        label: '确认收牌',
        run: () => void act({ type: 'RECEIVE_CONFIRM' }),
      };
    }
    return null;
  }, [setup, viewer, act]);

  const secondsLeft = view.deadline === null
    ? null
    : Math.max(0, Math.ceil((view.deadline - now) / 1000));
  const nextSeconds = deferredGame.nextRound
    ? Math.max(0, Math.ceil((deferredGame.nextRound.deadline - now) / 1000))
    : null;
  const humanCount = deferredGame.players.filter((player) => !player.isAI).length;

  const playedByRank = useMemo(() => {
    const map = new Map<string, Set<string>>();
    for (const play of deferredGame.round.history) {
      for (const card of play.cards) {
        const suits = map.get(card.rank) ?? new Set<string>();
        suits.add(card.suit);
        map.set(card.rank, suits);
      }
    }
    return map;
  }, [deferredGame.round.history]);

  const trackerSections = useMemo((): TrackerSection[] => {
    const sections: TrackerSection[] = [];
    const tribute = deferredGame.tribute;
    if (tribute) {
      const lines: { label: string; text: string }[] = [];
      for (const seat of ALL_SEATS) {
        const given = tribute.given[String(seat)] ?? [];
        const received = tribute.received[String(seat)] ?? [];
        if (given.length === 0 && received.length === 0) continue;
        const parts: string[] = [];
        if (given.length > 0) {
          parts.push(`贡 ${cardsText(given)} · ${setup
            ? setup.givenSeats.includes(seat) ? '已交' : '待交'
            : '已完成'}`);
        }
        if (received.length > 0) {
          parts.push(`收 ${cardsText(received)} · ${setup
            ? setup.receiveConfirmed.includes(seat) ? '已领取' : '待领取'
            : '已领取'}`);
        }
        lines.push({ label: names[seat], text: parts.join(' · ') });
      }
      if (lines.length > 0) sections.push({ title: '贡牌', lines });
    }
    const inter = deferredGame.inter;
    if (inter) {
      const pending = ALL_SEATS
        .map((seat) => {
          const count = inter.pendingReturn[String(seat)] ?? 0;
          return count > 0 ? `${names[seat]} ${count}` : null;
        })
        .filter((entry): entry is string => entry !== null);
      sections.push({
        title: '回牌',
        lines: [
          { label: '待回', text: pending.length > 0 ? pending.join(' · ') : '无' },
          { label: '池', text: cardsText(inter.returnPool) },
        ],
      });
    }
    const info = deferredGame.returnInfo;
    if (info) {
      const lines: { label: string; text: string }[] = [];
      for (const seat of ALL_SEATS) {
        const returned = info.returned[String(seat)] ?? [];
        const picked = info.picked[String(seat)] ?? [];
        if (returned.length === 0 && picked.length === 0) continue;
        const parts: string[] = [];
        if (returned.length > 0) parts.push(`回 ${cardsText(returned)}`);
        if (picked.length > 0) parts.push(`领 ${cardsText(picked)}`);
        lines.push({ label: names[seat], text: parts.join(' · ') });
      }
      sections.push({ title: '回牌领取', lines });
    }
    const playedLines: { label: string; text: string }[] = [];
    for (const rank of TRACKER_RANKS) {
      const suits = playedByRank.get(rank);
      if (!suits || suits.size === 0) continue;
      playedLines.push({
        label: rank,
        text: [...suits].map((suit) => SUIT_SYMBOL[suit as 'S' | 'H' | 'D' | 'C']).join(' '),
      });
    }
    sections.push({
      title: '已出牌',
      lines: playedLines.length > 0
        ? playedLines
        : [{ label: '暂无', text: '还没有出牌' }],
    });
    return sections;
  }, [deferredGame, names, setup, playedByRank]);

  const result = deferredGame.round.result;
  const delta = useMemo((): number[] => {
    if (!result) return [];
    try {
      return scoreRound(result);
    } catch {
      return [];
    }
  }, [result]);
  const places = result
    ? result.places.map((seat, index) => ({
      label: `第 ${index + 1} 名`,
      name: names[seat],
      detail: `本局 +${delta[seat] ?? 0} · 累计 ${deferredGame.scores[seat] ?? 0} 分`,
    }))
    : [];
  const standings = deferredGame.standings
    ? deferredGame.standings.map((entry) => ({
      rank: `第 ${entry.rank} 名`,
      name: names[entry.seat],
      score: `${entry.score} 分`,
    }))
    : null;
  const resultNote = result
    ? result.solo && result.soloSeat !== undefined
      ? `独食：${names[result.soloSeat]}，第 ${result.soloPlace} 名（${result.revealed ? '已主动公布' : '未主动公布'}）`
      : null
    : null;
  const nextTributeText = useMemo((): string | null => {
    if (!result || deferredGame.phase === 'matchOver') return null;
    try {
      const plan = planTribute(result);
      if (!plan || plan.givers.length === 0) return '下一局无贡牌';
      return `下一局贡牌：每名输家 ${plan.x} 张（${plan.givers.map((seat) => names[seat]).join('、')} → ${plan.receivers.map((seat) => names[seat]).join('、')}）${plan.revealed ? '，按公布值' : ''}`;
    } catch {
      return null;
    }
  }, [result, deferredGame.phase, names]);

  const me = deferredGame.players.find((player) => player.isYou);

  const leave = useCallback(async (): Promise<void> => {
    const next = await system.leaveRoom();
    if (next) {
      setConfirmLeave(false);
      onLeave();
    }
  }, [system, onLeave]);

  return (
    <div className="online-controller">
      {system.error && (
        <div className="oc-alert">
          <span>{system.error}</span>
          <button type="button" className="btn btn-sm btn-ghost" onClick={system.clearError}>
            关闭
          </button>
        </div>
      )}

      <Table
        view={view}
        top={(
          <>
            <div className="oc-top">
              <strong>{room.name}</strong>
              <span className="mono">{room.code}</span>
              <span className="oc-top-meta">
                <span>第 {view.roundNumber} 局</span>
                <span>{view.phaseLabel}</span>
                <span>目标 {view.target} 分</span>
                <span>
                  {me?.identity.label ? `${me.identity.label} · ` : ''}
                  {view.scores[viewer] ?? 0} 分
                </span>
                {view.lastPlay && <span>最近一手：{view.lastPlay.label}</span>}
              </span>
            </div>
            <div className="oc-top-actions">
              <button type="button" className="btn btn-sm" onClick={() => setScoreOpen(true)}>
                计分表
              </button>
              <button type="button" className="btn btn-sm" onClick={() => setRulesOpen(true)}>
                规则
              </button>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => setTrackerOpen((open) => !open)}
              >
                {trackerOpen ? '收起记牌器' : '记牌器'}
              </button>
              <button
                type="button"
                className="btn btn-sm btn-danger"
                onClick={() => setConfirmLeave(true)}
              >
                退出房间
              </button>
            </div>
          </>
        )}
        side={trackerOpen ? (
          <TrackerPanel sections={trackerSections} onClose={() => setTrackerOpen(false)} />
        ) : null}
        actions={(
          <div className="oc-actions">
            {setupAction && (
              <button
                type="button"
                className="btn btn-primary"
                disabled={system.busy}
                onClick={setupAction.run}
              >
                {setupAction.label}
              </button>
            )}
            {yourTurn && (
              <>
                <button
                  type="button"
                  className="btn btn-primary"
                  disabled={system.busy || selected.size === 0}
                  onClick={() => void act({ type: 'PLAY', cards: [...selected] })}
                >
                  出牌
                </button>
                <button
                  type="button"
                  className="btn"
                  disabled={system.busy}
                  onClick={() => void act({ type: 'PASS' })}
                >
                  过
                </button>
                <button
                  type="button"
                  className="btn"
                  disabled={selected.size === 0}
                  onClick={() => setSelected(new Set())}
                >
                  清空
                </button>
                {hintCards && hintCards.length > 0 && (
                  <button
                    type="button"
                    className="btn"
                    onClick={() => applySelection(hintCards)}
                  >
                    提示
                  </button>
                )}
              </>
            )}
            {yourReturn && (
              <>
                <button
                  type="button"
                  className="btn btn-primary"
                  disabled={system.busy || selected.size !== yourNeed}
                  onClick={() => void act({ type: 'RETURN', cards: [...selected] })}
                >
                  回牌确认
                </button>
                <button
                  type="button"
                  className="btn"
                  disabled={selected.size === 0}
                  onClick={() => setSelected(new Set())}
                >
                  清空
                </button>
                <span className="hint">需回 {yourNeed} 张</span>
              </>
            )}
            {deferredGame.canReveal && (
              <button
                type="button"
                className="btn"
                disabled={system.busy}
                onClick={() => void act({ type: 'REVEAL' })}
              >
                公布独食
              </button>
            )}
            <div className="oc-actions-info">
              {view.canPick && <span className="hint">轮到你选回牌</span>}
              {view.pickHold && <span className="hint">回牌收齐，稍后开始选牌</span>}
              {selected.size > 0 && <span className="hint">已选 {selected.size} 张</span>}
              {secondsLeft !== null && (
                <span className={`oc-countdown ${secondsLeft <= 5 ? 'is-urgent' : ''}`}>
                  {secondsLeft}s
                </span>
              )}
            </div>
          </div>
        )}
        overlays={(
          <>
            {roundEnd && resultReady && (
              <div className="oc-result-overlay">
                <ResultPanel
                  title={deferredGame.phase === 'matchOver' ? '长局结束' : '本局结束'}
                  places={places}
                  note={resultNote}
                  standings={standings}
                >
                  <div className="oc-result-actions">
                    {nextTributeText && <span className="hint">{nextTributeText}</span>}
                    {deferredGame.phase === 'roundOver' ? (
                      <>
                        <span className="hint">
                          下一局 {nextSeconds ?? 0}s 后自动开始
                        </span>
                        {deferredGame.nextRound && !deferredGame.nextRound.youConfirmed && (
                          <button
                            type="button"
                            className="btn btn-primary"
                            disabled={system.busy}
                            onClick={() => void system.confirmNextRound()}
                          >
                            确认下一局
                          </button>
                        )}
                        {deferredGame.nextRound?.youConfirmed && (
                          <span className="hint">
                            已确认，等待其他人（{deferredGame.nextRound.confirmed}/{humanCount}）
                          </span>
                        )}
                      </>
                    ) : room.isHost ? (
                      <button
                        type="button"
                        className="btn btn-primary"
                        disabled={system.busy}
                        onClick={() => void system.resetRoom()}
                      >
                        回到等待，再开一场
                      </button>
                    ) : (
                      <span className="hint">等待房主开始新的一场</span>
                    )}
                  </div>
                </ResultPanel>
              </div>
            )}
            {rulesOpen && (
              <div className="oc-overlay" role="presentation">
                <div className="oc-dialog" role="dialog" aria-modal="true">
                  <RulesPanel
                    sections={RULE_SECTIONS.map(([title, text]) => ({ title, text }))}
                    onClose={() => setRulesOpen(false)}
                  />
                </div>
              </div>
            )}
            {scoreOpen && (
              <div className="oc-overlay" role="presentation">
                <div className="oc-dialog" role="dialog" aria-modal="true">
                  <ScorePanel onClose={() => setScoreOpen(false)} />
                </div>
              </div>
            )}
          </>
        )}
        onCardClick={handleCardClick}
        onHandPointerDown={handlePointerDown}
        onHandPointerEnter={handlePointerEnter}
        onHandPointerMove={handlePointerMove}
        onHandPointerUp={handlePointerUp}
      />

      <LeaveModal
        open={confirmLeave}
        busy={system.busy}
        onCancel={() => setConfirmLeave(false)}
        onConfirm={() => void leave()}
      />
    </div>
  );
}
