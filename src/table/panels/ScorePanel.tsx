export interface ScorePanelProps {
  onClose?: () => void;
}

/** 计分与贡牌说明。 */
export function ScorePanel({ onClose }: ScorePanelProps) {
  return (
    <section className="panel-block score">
      <div className="panel-title">
        <span>计分 / 贡牌</span>
        {onClose && (
          <button type="button" className="btn btn-ghost btn-sm" onClick={onClose}>
            关闭
          </button>
        )}
      </div>
      <h3>无独食（按第一名所在队视角）</h3>
      <table className="score-table">
        <thead>
          <tr><th>名次</th><th>计分</th><th>对方每人贡牌 X</th></tr>
        </thead>
        <tbody>
          <tr><td>1, 2</td><td>(2, 2), (0, 0)</td><td>2</td></tr>
          <tr><td>1, 3</td><td>(2, 1), (1, 0)</td><td>1</td></tr>
          <tr><td>1, 4</td><td>(1, 1), (1, 1)</td><td>0</td></tr>
        </tbody>
      </table>
      <h3>有独食（按独食视角）</h3>
      <table className="score-table">
        <thead>
          <tr><th>名次</th><th>计分</th><th>下一局每人贡牌 X（括号为公布值）</th></tr>
        </thead>
        <tbody>
          <tr><td>1</td><td>(4), (0, 0, 0)</td><td>对方 2 (3)</td></tr>
          <tr><td>2</td><td>(3), (2, 0, 0)</td><td>对方 1 (2)</td></tr>
          <tr><td>3</td><td>(1), (2, 2, 0)</td><td>自己 3 (6)</td></tr>
          <tr><td>4</td><td>(0), (2, 2, 2)</td><td>自己 6 (9)</td></tr>
        </tbody>
      </table>
      <p className="subtle">
        “对方 N”表示对方每人给 N 张；“自己 N”表示独食自己给 N 张。X 是下一局每名输家给出的张数，
        贡牌池为输家人数 × X。局中打出 ♠A/♠3 只公开身份，不算主动公布。
      </p>
    </section>
  );
}
