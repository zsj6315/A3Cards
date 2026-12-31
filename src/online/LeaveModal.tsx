export function LeaveModal({
  open,
  busy,
  onCancel,
  onConfirm,
}: {
  open: boolean;
  busy: boolean;
  onCancel: () => void;
  onConfirm: () => void;
}) {
  if (!open) return null;
  return (
    <div className="modal-backdrop" role="presentation">
      <div className="confirm-modal" role="dialog" aria-modal="true" aria-labelledby="leave-title">
        <h2 id="leave-title">退出房间？</h2>
        <p>
          退出后，你的座位会由 AI 代打并为你保留，直到你通过房间码回来。
          如果你加入其他房间，当前座位会被释放。
        </p>
        <div className="confirm-actions">
          <button type="button" className="ghost" onClick={onCancel}>取消</button>
          <button type="button" className="danger" disabled={busy} onClick={onConfirm}>
            确认退出
          </button>
        </div>
      </div>
    </div>
  );
}
