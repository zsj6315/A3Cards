import { useCallback, useEffect, useRef, useState } from 'react';
import { apiRequest } from './http';
import type {
  ClientAction,
  LobbyState,
  RoomVisibility,
} from './types';

export interface RoomSystem {
  readonly state: LobbyState | null;
  readonly error: string | null;
  readonly connected: boolean;
  readonly busy: boolean;
  clearError: () => void;
  createRoom: (input: {
    name: string;
    visibility: RoomVisibility;
    target: number;
  }) => Promise<LobbyState | null>;
  joinRoom: (code: string) => Promise<LobbyState | null>;
  leaveRoom: () => Promise<LobbyState | null>;
  setReady: (ready: boolean) => Promise<LobbyState | null>;
  setTarget: (target: number) => Promise<LobbyState | null>;
  toggleAi: (seat: number, enabled: boolean) => Promise<LobbyState | null>;
  startRoom: () => Promise<LobbyState | null>;
  resetRoom: () => Promise<LobbyState | null>;
  rejoinRoom: () => Promise<LobbyState | null>;
  gameAction: (action: ClientAction) => Promise<LobbyState | null>;
  confirmNextRound: () => Promise<LobbyState | null>;
}

export function useRoomSystem(): RoomSystem {
  const [state, setState] = useState<LobbyState | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [connected, setConnected] = useState(false);
  const [busy, setBusy] = useState(false);
  const stateRef = useRef<LobbyState | null>(null);

  useEffect(() => {
    stateRef.current = state;
  }, [state]);

  useEffect(() => {
    let cancelled = false;
    let source: EventSource | null = null;

    const refresh = async (): Promise<void> => {
      try {
        const next = await apiRequest<LobbyState>('/api/lobby');
        if (!cancelled) setState(next);
      } catch (cause) {
        if (!cancelled) setError(cause instanceof Error ? cause.message : '无法连接房间服务器');
      }
    };

    void refresh();

    source = new EventSource('/api/events');
    source.onopen = () => {
      if (!cancelled) setConnected(true);
    };
    source.onmessage = (event) => {
      if (cancelled) return;
      try {
        const next = JSON.parse(event.data) as LobbyState;
        if (next && next.type === 'state') {
          setState(next);
          setError(null);
        }
      } catch {
        return;
      }
    };
    source.onerror = () => {
      if (!cancelled) setConnected(false);
    };

    const poll = window.setInterval(() => {
      if (!source || source.readyState === EventSource.CLOSED) void refresh();
    }, 5000);

    return () => {
      cancelled = true;
      source?.close();
      window.clearInterval(poll);
    };
  }, []);

  const run = useCallback(async (
    action: () => Promise<LobbyState>,
  ): Promise<LobbyState | null> => {
    setBusy(true);
    setError(null);
    try {
      const next = await action();
      setState(next);
      return next;
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : '操作失败');
      return null;
    } finally {
      setBusy(false);
    }
  }, []);

  const createRoom = useCallback(async (input: {
    name: string;
    visibility: RoomVisibility;
    target: number;
  }): Promise<LobbyState | null> => run(() => apiRequest('/api/rooms', {
    roomName: input.name,
    visibility: input.visibility,
    target: input.target,
  })), [run]);

  const joinRoom = useCallback(async (code: string): Promise<LobbyState | null> => {
    const normalized = code.trim().toUpperCase();
    if (!normalized) {
      setError('请输入房间码');
      return null;
    }
    return run(() => apiRequest(`/api/rooms/${encodeURIComponent(normalized)}/join`, {}));
  }, [run]);

  const leaveRoom = useCallback(async (): Promise<LobbyState | null> => {
    const code = stateRef.current?.room?.code;
    if (!code) {
      setError('当前没有可退出的房间');
      return null;
    }
    return run(() => apiRequest(`/api/rooms/${encodeURIComponent(code)}/leave`, {}));
  }, [run]);

  const setReady = useCallback(async (ready: boolean): Promise<LobbyState | null> => {
    const code = stateRef.current?.room?.code;
    if (!code) return null;
    return run(() => apiRequest(`/api/rooms/${encodeURIComponent(code)}/ready`, { ready }));
  }, [run]);

  const setTarget = useCallback(async (target: number): Promise<LobbyState | null> => {
    const code = stateRef.current?.room?.code;
    if (!code) return null;
    return run(() => apiRequest(`/api/rooms/${encodeURIComponent(code)}/target`, { target }));
  }, [run]);

  const toggleAi = useCallback(async (seat: number, enabled: boolean): Promise<LobbyState | null> => {
    const code = stateRef.current?.room?.code;
    if (!code) return null;
    return run(() => apiRequest(`/api/rooms/${encodeURIComponent(code)}/ai`, { seat, enabled }));
  }, [run]);

  const startRoom = useCallback(async (): Promise<LobbyState | null> => {
    const code = stateRef.current?.room?.code;
    if (!code) return null;
    return run(() => apiRequest(`/api/rooms/${encodeURIComponent(code)}/start`, {}));
  }, [run]);

  const resetRoom = useCallback(async (): Promise<LobbyState | null> => {
    const code = stateRef.current?.room?.code;
    if (!code) return null;
    return run(() => apiRequest(`/api/rooms/${encodeURIComponent(code)}/reset`, {}));
  }, [run]);

  const rejoinRoom = useCallback(async (): Promise<LobbyState | null> => {
    const code = stateRef.current?.room?.code;
    if (!code) return null;
    return joinRoom(code);
  }, [joinRoom]);

  const gameAction = useCallback(async (action: ClientAction): Promise<LobbyState | null> => {
    const code = stateRef.current?.room?.code;
    if (!code) return null;
    return run(() => apiRequest(`/api/rooms/${encodeURIComponent(code)}/action`, { action }));
  }, [run]);

  const confirmNextRound = useCallback(async (): Promise<LobbyState | null> => {
    const code = stateRef.current?.room?.code;
    if (!code) return null;
    return run(() => apiRequest(`/api/rooms/${encodeURIComponent(code)}/next-round`, {}));
  }, [run]);

  const clearError = useCallback(() => setError(null), []);

  return {
    state,
    error,
    connected,
    busy,
    clearError,
    createRoom,
    joinRoom,
    leaveRoom,
    setReady,
    setTarget,
    toggleAi,
    startRoom,
    resetRoom,
    rejoinRoom,
    gameAction,
    confirmNextRound,
  };
}
