import type { ReactNode } from 'react';

export interface ResultPanelProps {
  readonly title: string;
  readonly places: readonly { readonly label: string; readonly name: string; readonly detail: string }[];
  readonly note?: string | null;
  readonly standings?: readonly { readonly rank: string; readonly name: string; readonly score: string }[] | null;
  readonly children?: ReactNode;
}

/** 结算面板：本局名次、累计分、下一局提示。 */
export function ResultPanel({ title, places, note, standings, children }: ResultPanelProps) {
  return (
    <div className="result-card">
      <h2>{title}</h2>
      <div className="result-places">
        {places.map((place) => (
          <div key={`${place.label}-${place.name}`} className="result-place">
            <span>{place.label}</span>
            <strong>{place.name}</strong>
            <span>{place.detail}</span>
          </div>
        ))}
      </div>
      {note && <p className="hint">{note}</p>}
      {standings && standings.length > 0 && (
        <>
          <h3 className="panel-title" style={{ marginTop: 'var(--space-3)' }}>最终排名</h3>
          <div className="result-places">
            {standings.map((entry) => (
              <div key={entry.rank} className="result-place">
                <span>{entry.rank}</span>
                <strong>{entry.name}</strong>
                <span>{entry.score}</span>
              </div>
            ))}
          </div>
        </>
      )}
      {children}
    </div>
  );
}
