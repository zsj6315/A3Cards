export interface RulesPanelProps {
  sections: readonly { readonly title: string; readonly text: string }[];
  onClose?: () => void;
}

/** 规则面板。 */
export function RulesPanel({ sections, onClose }: RulesPanelProps) {
  return (
    <section className="panel-block rules">
      <div className="panel-title">
        <span>A3 规则</span>
        {onClose && (
          <button type="button" className="btn btn-ghost btn-sm" onClick={onClose}>
            关闭
          </button>
        )}
      </div>
      <div className="rules-body">
        {sections.map((section) => (
          <section key={section.title}>
            <h3>{section.title}</h3>
            <p>{section.text}</p>
          </section>
        ))}
      </div>
    </section>
  );
}
