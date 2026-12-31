import { useEffect, useState } from 'react';
import type { JSX, ReactNode } from 'react';

const PORTRAIT_QUERY = '(orientation: portrait) and (max-width: 767px)';

export function RotateGate({ children }: { children: ReactNode }): JSX.Element {
  const [blocked, setBlocked] = useState(false);

  useEffect(() => {
    const media = window.matchMedia(PORTRAIT_QUERY);
    const sync = (): void => setBlocked(media.matches);
    sync();
    media.addEventListener('change', sync);
    return () => media.removeEventListener('change', sync);
  }, []);

  return (
    <div className="rotate-gate">
      {children}
      {blocked && (
        <div className="rotate-gate-mask">
          <p className="rotate-gate-title">请旋转设备以获得更好体验</p>
          <p className="subtle">A3 CARDS 需要更宽的屏幕，请将设备旋转为横屏后继续。</p>
        </div>
      )}
    </div>
  );
}
