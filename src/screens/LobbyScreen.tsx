import { useState } from 'react';
import type { JSX } from 'react';
import type { RoomSystem } from '../online/useRoomSystem';
import type { RoomVisibility, User } from '../online/types';

const DEFAULT_TARGET = 15;

export function LobbyScreen({
  user,
  system,
  onEnterRoom,
  onPractice,
  onLogout,
}: {
  readonly user: User;
  readonly system: RoomSystem;
  readonly onEnterRoom: () => void;
  readonly onPractice: () => void;
  readonly onLogout: () => void;
}): JSX.Element {
  const [roomName, setRoomName] = useState('');
  const [visibility, setVisibility] = useState<RoomVisibility>('public');
  const [code, setCode] = useState('');
  const state = system.state;
  const current = state?.room;

  const create = async (): Promise<void> => {
    const next = await system.createRoom({
      name: roomName,
      visibility,
      target: DEFAULT_TARGET,
    });
    if (next?.room?.youActive) onEnterRoom();
  };

  const join = async (value: string): Promise<void> => {
    const next = await system.joinRoom(value);
    if (next?.room?.youActive) onEnterRoom();
  };

  const rejoin = async (): Promise<void> => {
    const next = await system.rejoinRoom();
    if (next?.room?.youActive) onEnterRoom();
  };

  return (
    <div className="lobby-screen">
      <header className="lobby-header">
        <div className="lobby-head">
          <p className="lobby-eyebrow">A3 CARDS</p>
          <h1>游戏大厅</h1>
          <p className="subtle">联机牌局已接入：创建或加入房间后即可开始。</p>
        </div>

        <div className="panel lobby-user">
          <span className="lobby-avatar">{user.displayName.slice(0, 1)}</span>
          <div className="lobby-user-text">
            <strong>{user.displayName}</strong>
            <span className="subtle">@{user.username}</span>
          </div>
          <span className={system.connected ? 'lobby-conn is-on' : 'lobby-conn'}>
            {system.connected ? '房间服务已连接' : '正在连接房间服务'}
          </span>
          <button type="button" className="btn btn-ghost btn-sm" onClick={onLogout}>
            退出登录
          </button>
        </div>
      </header>

      {system.error && (
        <div className="scr-alert">
          <span>{system.error}</span>
          <button type="button" className="btn btn-ghost btn-sm" onClick={system.clearError}>关闭</button>
        </div>
      )}

      {current && (current.youActive || current.youReserved) && (
        <div className="lobby-return">
          <div>
            <strong>房间 {current.code}</strong>
            <span>
              {current.youReserved
                ? '你已退出，你的座位正在由 AI 代打；回来后会立即收回座位。'
                : '你仍在这个房间里。'}
            </span>
          </div>
          <button type="button" className="btn btn-primary" onClick={() => void rejoin()}>
            返回房间
          </button>
        </div>
      )}

      <div className="lobby-grid">
        <section className="panel">
          <div className="panel-head">
            <h2>创建房间</h2>
            <span className="chip">房主可调整 AI 座位</span>
          </div>
          <label className="field">
            <span>房间名</span>
            <input
              value={roomName}
              maxLength={16}
              placeholder="不填则使用默认房名"
              onChange={(event) => setRoomName(event.target.value)}
            />
          </label>
          <label className="field">
            <span>可见性</span>
            <select
              value={visibility}
              onChange={(event) => setVisibility(event.target.value as RoomVisibility)}
            >
              <option value="public">公开房间（大厅可见）</option>
              <option value="private">隐私房间（仅房间码）</option>
            </select>
          </label>
          <button
            type="button"
            className="btn btn-primary btn-wide"
            disabled={system.busy}
            onClick={() => void create()}
          >
            创建并进入房间
          </button>
          <p className="hint lobby-note">
            默认目标分 15，进入房间后由房主在 15 / 20 / 25 / 30 中调整。
            房间码会显示在房间内；隐私房间不会出现在下方列表。
          </p>
        </section>

        <section className="panel">
          <div className="panel-head">
            <h2>加入房间</h2>
            <span className="chip">公开/隐私都可以</span>
          </div>
          <label className="field">
            <span>房间码</span>
            <input
              value={code}
              maxLength={6}
              placeholder="例如 A3K9QZ"
              onChange={(event) => setCode(event.target.value.toUpperCase())}
              onKeyDown={(event) => {
                if (event.key === 'Enter') void join(code);
              }}
            />
          </label>
          <button
            type="button"
            className="btn btn-primary btn-wide"
            disabled={system.busy}
            onClick={() => void join(code)}
          >
            通过房间码加入
          </button>
          <p className="hint lobby-note">私密房间不会出现在大厅，但仍可通过房间码加入。</p>
          <button type="button" className="btn btn-wide" onClick={onPractice}>
            单机练习
          </button>
        </section>
      </div>

      <section className="panel lobby-list">
        <div className="panel-head">
          <h2>公开房间</h2>
          <span className="chip">{state?.lobby.rooms.length ?? 0} 个</span>
        </div>
        {!state && <p className="subtle">正在读取房间列表…</p>}
        {state && state.lobby.rooms.length === 0 && (
          <p className="subtle">暂时没有公开房间，创建一个或使用房间码加入。</p>
        )}
        <div className="lobby-rooms">
          {state?.lobby.rooms.map((room) => (
            <article key={room.code} className="lobby-room">
              <div className="lobby-room-top">
                <div>
                  <strong className="lobby-room-name">{room.name}</strong>
                  <span className="lobby-room-code">{room.code}</span>
                </div>
                <span className={room.status === 'playing' ? 'chip chip-accent' : 'chip'}>
                  {room.status === 'waiting' ? '等待中' : '对局中'}
                </span>
              </div>
              <div className="lobby-room-meta">
                <span>房主 {room.hostName ?? '暂无'}</span>
                <span>{room.humans} 真人 · {room.ai} AI</span>
                <span>目标 {room.target} 分</span>
              </div>
              <div className="lobby-room-bottom">
                <span className="lobby-pips" aria-label={`${room.filled} / 4 座位`}>
                  {[0, 1, 2, 3].map((index) => (
                    <i key={index} className={index < room.filled ? 'is-filled' : ''} />
                  ))}
                </span>
                <button
                  type="button"
                  className="btn btn-sm"
                  disabled={system.busy || room.status !== 'waiting'}
                  onClick={() => void join(room.code)}
                >
                  {room.status === 'waiting' ? '加入' : '已开局'}
                </button>
              </div>
            </article>
          ))}
        </div>
      </section>
    </div>
  );
}
