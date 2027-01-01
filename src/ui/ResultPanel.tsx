import { planTribute, scoreRound, type GameState, type Seat } from '../game';
import { playerName } from './shared';

export function ResultPanel({
  game,
  names,
}: {
  game: GameState;
  names?: readonly string[];
}) {
  const result = game.previousResult;
  if (!result) return null;

  const nextPlan = planTribute(result);
  const delta = scoreRound(result);
  const nameOf = (seat: Seat): string => names?.[seat] ?? playerName(seat);

  return (
    <div className="result">
      <h2>{game.phase === 'matchOver' ? '长局结束' : '本局结束'}</h2>
      <h3 className="section-title">本局名次</h3>
      <div className="places">
        {result.places.map((seat, index) => (
          <div key={seat} className="place-row">
            <span>第 {index + 1} 名</span>
            <strong>{nameOf(seat)}</strong>
            <span>本局 +{delta[seat] ?? 0} · 累计 {game.scores[seat]} 分</span>
          </div>
        ))}
      </div>

      {result.solo && result.soloSeat !== undefined && (
        <p className="hint">
          独食：{nameOf(result.soloSeat)}，第 {result.soloPlace} 名
          {result.revealed ? '（已主动公布）' : '（未主动公布）'}
        </p>
      )}

      {game.phase !== 'matchOver' && (
        <p className="hint">
          {nextPlan
            ? `下一局贡牌：每名输家 ${nextPlan.x} 张（${nextPlan.givers.map(nameOf).join('、')} → ${nextPlan.receivers.map(nameOf).join('、')}）${nextPlan.revealed ? '，按公布值' : ''}`
            : '下一局无贡牌'}
        </p>
      )}

      {game.phase === 'matchOver' && game.standings && (
        <div className="standings">
          <h3>最终排名</h3>
          {game.standings.map((entry) => (
            <div key={entry.seat} className="standing-row">
              <span>第 {entry.rank} 名</span>
              <strong>{nameOf(entry.seat)}</strong>
              <span>{entry.score} 分</span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
