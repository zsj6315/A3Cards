export interface TrackerSection {
  readonly title: string;
  readonly lines: readonly { readonly label: string; readonly text: string }[];
}

export interface TrackerPanelProps {
  sections: readonly TrackerSection[];
  onClose?: () => void;
}

/** 记牌器：贡牌 / 回牌 / 已出牌一览。 */
export function TrackerPanel({ sections, onClose }: TrackerPanelProps) {
  return (
    <section className="panel-block tracker">
      <div className="panel-title">
        <span>记牌器</span>
        {onClose && (
          <button type="button" className="btn btn-ghost btn-sm" onClick={onClose}>
            收起
          </button>
        )}
      </div>
      {sections.length === 0 && <p className="subtle">还没有记录。</p>}
      {sections.map((section) => (
        <div key={section.title} className="panel-block">
          <h3>{section.title}</h3>
          {section.lines.length === 0 && <p className="subtle">无</p>}
          {section.lines.map((line) => (
            <div key={`${section.title}-${line.label}`} className="panel-line">
              <b>{line.label}</b>
              <span>{line.text}</span>
            </div>
          ))}
        </div>
      ))}
    </section>
  );
}
