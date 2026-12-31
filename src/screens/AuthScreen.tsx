import { useState } from 'react';
import type { JSX } from 'react';
import type { AuthSystem } from '../online/useAuth';
import './screens.css';

export function AuthScreen({ auth }: { auth: AuthSystem }): JSX.Element {
  const [mode, setMode] = useState<'login' | 'register'>('login');
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [displayName, setDisplayName] = useState('');

  const submit = async (): Promise<void> => {
    if (mode === 'login') {
      await auth.login(username, password);
    } else {
      await auth.register(username, password, displayName);
    }
  };

  return (
    <div className="auth-screen">
      <div className="auth-card">
        <div className="auth-brand">
          <p className="auth-eyebrow">A3 CARDS</p>
          <h1>登录后进入大厅</h1>
          <p className="subtle">4 人长局 · 真人联机 · AI 补位</p>
        </div>

        <div className="auth-tabs">
          <button
            type="button"
            className={mode === 'login' ? 'btn btn-on' : 'btn'}
            onClick={() => setMode('login')}
          >
            登录
          </button>
          <button
            type="button"
            className={mode === 'register' ? 'btn btn-on' : 'btn'}
            onClick={() => setMode('register')}
          >
            注册
          </button>
        </div>

        {auth.error && (
          <div className="scr-alert">
            <span>{auth.error}</span>
            <button type="button" className="btn btn-ghost btn-sm" onClick={auth.clearError}>关闭</button>
          </div>
        )}

        <label className="field">
          <span>用户名</span>
          <input
            value={username}
            autoComplete="username"
            maxLength={20}
            placeholder="3–20 位字母、数字、下划线或中文"
            onChange={(event) => setUsername(event.target.value)}
          />
        </label>

        {mode === 'register' && (
          <label className="field">
            <span>显示名</span>
            <input
              value={displayName}
              maxLength={16}
              placeholder="不填则使用用户名"
              onChange={(event) => setDisplayName(event.target.value)}
            />
          </label>
        )}

        <label className="field">
          <span>密码</span>
          <input
            type="password"
            value={password}
            autoComplete={mode === 'login' ? 'current-password' : 'new-password'}
            maxLength={128}
            placeholder="至少 8 位"
            onChange={(event) => setPassword(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === 'Enter') void submit();
            }}
          />
        </label>

        <button
          type="button"
          className="btn btn-primary btn-wide auth-submit"
          disabled={auth.busy}
          onClick={() => void submit()}
        >
          {auth.busy ? '请稍候…' : mode === 'login' ? '登录' : '注册并登录'}
        </button>

        <p className="hint auth-note">
          密码使用 scrypt 哈希保存；登录状态通过 HttpOnly Cookie 维持。
        </p>
      </div>
    </div>
  );
}
