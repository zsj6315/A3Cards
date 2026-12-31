import { useState } from 'react';
import type { JSX } from 'react';
import { LeaveModal } from '../online/LeaveModal';
import type { RoomSystem } from '../online/useRoomSystem';
import type { SeatView } from '../online/types';

const TARGETS = [15, 20, 25, 30];

function seatTitle(seat: SeatView): string {
  if (seat.empty) return '空位';
  if (seat.ai) return seat.reserved ? `${seat.name}（AI 代打）` : seat.name;
  return seat.name;
}

export function RoomScreen({
  system,
  onLeave,
}: {
  readonly system: RoomSystem;
  readonly onLeave: () => void;
}): JSX.Element {
  const [confirmLeave, setConfirmLeave] = useState(false);
  const [copied, setCopied] = useState(false);
  const room = system.state?.room;

  if (!room) {
    return (
      <div className="panel room-missing">
        <h2>房间不存在</h2>
        <p className="subtle">房间可能已被关闭，或你已经退出。</p>
        <button type="button" className="btn btn-primary" onClick={onLeave}>返回大厅</button>
      </div>
    );
  }

  const me = room.seats.find((seat) => seat.you);
  const canReady = Boolean(room.youActive && me && !me.ai && room.status === 'waiting');

  const copyCode = async (): Promise<void> => {
    try {
      await navigator.clipboard.writeText(room.code);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1600);
    } catch {
      setCopied(false);
    }
  };

  const leave = async (): Promise<void> => {
    const next = await system.leaveRoom();
    if (next) {
      setConfirmLeave(false);
      onLeave();
    }
  };

  return (
    <div className="room-screen">
      <header className="room-header">
        <div className="room-head">
          <p className="room-eyebrow">房间 {room.code}</p>
          <h1>{room.name}</h1>
          <p className="subtle">
            {room.visibility === 'private' ? '隐私房间' : '公开房间'} · 目标 {room.target} 分
            {room.hostName ? ` · 房主 ${room.hostName}` : ' · 等待房主'}
          </p>
        </div>
        <div className="room-header-actions">
          {room.isHost && room.status === 'waiting' && (
            <label className="room-target">
              <span>目标分</span>
              <select
                value={room.target}
                disabled={system.busy}
                onChange={(event) => void system.setTarget(Number(event.target.value))}
              >
                {TARGETS.map((value) => (
                  <option key={value} value={value}>{value} 分</option>
                ))}
              </select>
            </label>
          )}
          <button type="button" className="btn" onClick={() => void copyCode()}>
            {copied ? '已复制' : `复制房间码 ${room.code}`}
          </button>
          <button type="button" className="btn btn-danger" onClick={() => setConfirmLeave(true)}>
            退出房间
          </button>
        </div>
      </header>

      {system.error && (
        <div className="scr-alert">
          <span>{system.error}</span>
          <button type="button" className="btn btn-ghost btn-sm" onClick={system.clearError}>关闭</button>
        </div>
      )}

      <div className={room.status === 'playing' ? 'room-status is-playing' : 'room-status'}>
        <div>
          <strong>{room.status === 'waiting' ? '等待开始' : '对局进行中'}</strong>
          <span>
            {room.status === 'waiting'
              ? room.startHint
              : '联机牌局同步已接入，可在牌桌查看实时对局。'}
          </span>
        </div>
        {import.meta.env.DEV && room.status === 'playing' && room.isHost && (
          <button
            type="button"
            className="btn btn-sm"
            disabled={system.busy}
            onClick={() => void system.resetRoom()}
          >
            结束对局（调试）
          </button>
        )}
      </div>

      <section className="room-seats">
        {room.seats.map((seat) => (
          <article
            key={seat.seat}
            className={`room-seat${seat.you ? ' is-you' : ''}${seat.ai ? ' is-ai' : ''}`}
          >
            <div className="room-seat-top">
              <span className="room-seat-index">座位 {seat.seat + 1}</span>
              {seat.isHost && <span className="chip chip-accent">房主</span>}
              {seat.you && <span className="chip">你</span>}
            </div>
            <strong className="room-seat-name">{seatTitle(seat)}</strong>
            <div className="room-seat-badges">
              {seat.empty && <span className="chip">空位</span>}
              {seat.ai && <span className="chip chip-accent">{seat.reserved ? 'AI 代打中' : 'AI'}</span>}
              {!seat.ai && !seat.empty && (
                <span className="chip">{seat.ready ? '已准备' : '未准备'}</span>
              )}
              {seat.reserved && <span className="chip">座位保留</span>}
            </div>
            {room.isHost && room.status === 'waiting' && seat.empty && (
              <button
                type="button"
                className="btn btn-sm"
                disabled={system.busy}
                onClick={() => void system.toggleAi(seat.seat, true)}
              >
                设为 AI
              </button>
            )}
            {room.isHost && room.status === 'waiting' && seat.ai && !seat.reserved && (
              <button
                type="button"
                className="btn btn-sm"
                disabled={system.busy}
                onClick={() => void system.toggleAi(seat.seat, false)}
              >
                取消 AI
              </button>
            )}
          </article>
        ))}
      </section>

      <footer className="room-footer">
        <div className="room-self">
          {room.youActive ? (
            <span>你已入座，当前{me?.ready ? '已准备' : '未准备'}。</span>
          ) : room.youReserved ? (
            <span>你已退出，座位由 AI 代打；返回后自动收回。</span>
          ) : (
            <span>你正在旁观这个房间。</span>
          )}
        </div>
        <div className="room-footer-actions">
          {canReady && me && (
            <button
              type="button"
              className={me.ready ? 'btn' : 'btn btn-primary'}
              disabled={system.busy}
              onClick={() => void system.setReady(!me.ready)}
            >
              {me.ready ? '取消准备' : '准备'}
            </button>
          )}
          {room.isHost && room.status === 'waiting' && (
            <button
              type="button"
              className="btn btn-primary"
              disabled={system.busy || !room.canStart}
              title={room.startHint}
              onClick={() => void system.startRoom()}
            >
              开始游戏
            </button>
          )}
        </div>
      </footer>

      {confirmLeave && (
        <LeaveModal
          open={confirmLeave}
          busy={system.busy}
          onCancel={() => setConfirmLeave(false)}
          onConfirm={() => void leave()}
        />
      )}
    </div>
  );
}
