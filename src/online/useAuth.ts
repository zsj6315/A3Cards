import { useCallback, useEffect, useState } from 'react';
import { ApiError, apiRequest } from './http';
import type { User } from './types';

export interface AuthSystem {
  readonly user: User | null;
  readonly loading: boolean;
  readonly error: string | null;
  readonly busy: boolean;
  clearError: () => void;
  login: (username: string, password: string) => Promise<boolean>;
  register: (username: string, password: string, displayName: string) => Promise<boolean>;
  logout: () => Promise<void>;
}

export function useAuth(): AuthSystem {
  const [user, setUser] = useState<User | null>(null);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    apiRequest<{ user: User }>('/api/me')
      .then((data) => {
        if (!cancelled) setUser(data.user);
      })
      .catch((cause) => {
        if (!cancelled && !(cause instanceof ApiError && cause.status === 401)) {
          setError(cause instanceof Error ? cause.message : '无法连接服务器');
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const login = useCallback(async (username: string, password: string): Promise<boolean> => {
    setBusy(true);
    setError(null);
    try {
      const data = await apiRequest<{ user: User }>('/api/auth/login', { username, password });
      setUser(data.user);
      return true;
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : '登录失败');
      return false;
    } finally {
      setBusy(false);
    }
  }, []);

  const register = useCallback(async (
    username: string,
    password: string,
    displayName: string,
  ): Promise<boolean> => {
    setBusy(true);
    setError(null);
    try {
      const data = await apiRequest<{ user: User }>('/api/auth/register', {
        username,
        password,
        displayName,
      });
      setUser(data.user);
      return true;
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : '注册失败');
      return false;
    } finally {
      setBusy(false);
    }
  }, []);

  const logout = useCallback(async (): Promise<void> => {
    setBusy(true);
    try {
      await apiRequest('/api/auth/logout', {});
    } catch {
      return;
    } finally {
      setBusy(false);
      setUser(null);
    }
  }, []);

  const clearError = useCallback(() => setError(null), []);

  return { user, loading, error, busy, clearError, login, register, logout };
}
