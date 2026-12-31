import { useEffect, useRef, useState } from 'react';
import { OnlineController } from './online/OnlineController';
import { useAuth } from './online/useAuth';
import { useRoomSystem } from './online/useRoomSystem';
import type { User } from './online/types';
import { PracticeController } from './practice/PracticeController';
import { AuthScreen } from './screens/AuthScreen';
import { LobbyScreen } from './screens/LobbyScreen';
import { RoomScreen } from './screens/RoomScreen';
import { RotateGate } from './screens/RotateGate';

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

  const room = system.state?.room ?? null;
  const game = system.state?.game ?? null;

  return (
    <RotateGate>
      {screen === 'practice' ? (
        <PracticeController onExit={() => setScreen('lobby')} />
      ) : screen === 'room' && room ? (
        game ? (
          <OnlineController
            room={room}
            game={game}
            system={system}
            onLeave={() => setScreen('lobby')}
          />
        ) : (
          <RoomScreen system={system} onLeave={() => setScreen('lobby')} />
        )
      ) : (
        <LobbyScreen
          user={user}
          system={system}
          onEnterRoom={() => setScreen('room')}
          onPractice={() => setScreen('practice')}
          onLogout={onLogout}
        />
      )}
    </RotateGate>
  );
}

export default function Root() {
  const auth = useAuth();

  if (auth.loading) {
    return (
      <div className="boot">
        <p className="eyebrow">A3 CARDS</p>
        <h1>正在连接…</h1>
      </div>
    );
  }

  if (!auth.user) {
    return <AuthScreen auth={auth} />;
  }

  return <Authenticated user={auth.user} onLogout={() => void auth.logout()} />;
}
