import { useEffect, useRef, useState } from 'react';
import App from './App';
import { Auth } from './online/Auth';
import { Lobby } from './online/Lobby';
import { OnlineGame } from './online/OnlineGame';
import { Room } from './online/Room';
import { useAuth } from './online/useAuth';
import { useRoomSystem } from './online/useRoomSystem';
import type { User } from './online/types';
import './online/online.css';

type Screen = 'lobby' | 'room' | 'practice';

function Authenticated({ user, onLogout }: { user: User; onLogout: () => void }) {
  const system = useRoomSystem();
  const [screen, setScreen] = useState<Screen>('lobby');
  const initialized = useRef(false);

  useEffect(() => {
    if (!system.state || initialized.current) return;
    initialized.current = true;
    if (system.state.room?.youActive) setScreen('room');
  }, [system.state]);

  useEffect(() => {
    if (screen === 'room' && system.state && !system.state.room) {
      setScreen('lobby');
    }
  }, [screen, system.state]);

  if (screen === 'practice') {
    return (
      <div className="practice-shell">
        <button type="button" className="practice-back" onClick={() => setScreen('lobby')}>
          返回大厅
        </button>
        <App />
      </div>
    );
  }

  const inGame = screen === 'room' && Boolean(system.state?.game);

  return (
    <div className={`online-app ${inGame ? 'game-active' : ''}`}>
      {screen === 'room' && system.state?.room ? (
        system.state.game ? (
          <OnlineGame
            room={system.state.room}
            game={system.state.game}
            system={system}
            onLeave={() => setScreen('lobby')}
          />
        ) : (
          <Room system={system} onLeave={() => setScreen('lobby')} />
        )
      ) : (
        <Lobby
          user={user}
          system={system}
          onEnterRoom={() => setScreen('room')}
          onPractice={() => setScreen('practice')}
          onLogout={onLogout}
        />
      )}
    </div>
  );
}

export default function Root() {
  const auth = useAuth();

  if (auth.loading) {
    return (
      <div className="auth-screen">
        <div className="auth-card auth-loading">
          <p className="eyebrow">A3 CARDS</p>
          <h1>正在连接…</h1>
        </div>
      </div>
    );
  }

  if (!auth.user) {
    return <Auth auth={auth} />;
  }

  return <Authenticated user={auth.user} onLogout={() => void auth.logout()} />;
}
