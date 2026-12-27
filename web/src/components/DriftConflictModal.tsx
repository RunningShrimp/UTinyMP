import { useEffect } from "react";
import type { ConfigDriftConflict, DriftEntry } from "../lib/api";
import { AlertTriangleIcon, XIcon } from "./Icons";

export type DriftConflictModalProps = {
  conflict: ConfigDriftConflict;
  busy: boolean;
  onConfirmOverwrite: () => void;
  onCancel: () => void;
};

function formatDriftValue(value: unknown): string {
  if (value === null || value === undefined) return "—";
  if (typeof value === "string") return value;
  try {
    return JSON.stringify(value);
  } catch {
    return String(value);
  }
}

function FileChipList(props: { label: string; files: string[]; tone: "warn" | "bad" }) {
  if (props.files.length === 0) return null;
  return (
    <div>
      <p className="small muted">
        <strong>{props.label}（{props.files.length}）</strong>
      </p>
      <div className="drift-file-chips">
        {props.files.map((filePath) => (
          <span key={filePath} className={`badge ${props.tone} mono`}>{filePath}</span>
        ))}
      </div>
    </div>
  );
}

function DriftTable({ drifts }: { drifts: DriftEntry[] }) {
  if (drifts.length === 0) return null;
  return (
    <div className="drift-table-wrap">
      <table>
        <thead>
          <tr><th>文件</th><th>字段</th><th>Spec 当前值</th><th>代码实际值</th></tr>
        </thead>
        <tbody>
          {drifts.map((entry, idx) => (
            <tr key={`${entry.file}:${entry.pointer}:${entry.key}:${idx}`}>
              <td className="mono">{entry.file}</td>
              <td className="mono">{entry.key || entry.pointer || "—"}</td>
              <td className="drift-val-spec">{formatDriftValue(entry.spec_value)}</td>
              <td className="drift-val-code">{formatDriftValue(entry.code_value)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function DriftModalHeader(props: { conflict: ConfigDriftConflict; busy: boolean; onCancel: () => void }) {
  return (
    <div className="modal-head">
      <div>
        <h2 id="drift-modal-title">检测到配方文件手改或漂移</h2>
        <p className="muted small">
          {props.conflict.detail}
          {props.conflict.hint ? `（${props.conflict.hint}）` : ""}
        </p>
      </div>
      <button type="button" className="icon-btn" aria-label="取消保留手改" disabled={props.busy} onClick={props.onCancel}>
        <XIcon size={16} />
      </button>
    </div>
  );
}

function DriftModalBody({ conflict }: { conflict: ConfigDriftConflict }) {
  return (
    <div className="modal-body">
      <div className="drift-summary-list">
        <FileChipList label="手改文件" files={conflict.hand_edited_files} tone="warn" />
        <FileChipList label="已采纳文件（keep_mine）" files={conflict.adopted_files} tone="warn" />
      </div>
      <DriftTable drifts={conflict.drifts} />
      <div className="drift-confirm-note" role="alert">
        <p className="confirm-inline-title">
          <AlertTriangleIcon size={15} /> 高风险覆写确认（R4）
        </p>
        <p className="small">
          选择「放弃手改并覆盖写入」将按本次可视化配置重新生成配方文件，清除上述手改内容与已采纳标记，并刷新基线哈希。
        </p>
      </div>
    </div>
  );
}

/** R4 漂移与手改覆盖确认弹窗：展示手改/已采纳文件与字段级差异，必须显式确认才执行覆写。 */
export function DriftConflictModal({ conflict, busy, onConfirmOverwrite, onCancel }: DriftConflictModalProps) {
  useEffect(() => {
    const handleKey = (event: KeyboardEvent) => {
      if (event.key === "Escape" && !busy) onCancel();
    };
    window.addEventListener("keydown", handleKey);
    return () => window.removeEventListener("keydown", handleKey);
  }, [busy, onCancel]);

  return (
    <div
      className="modal-backdrop"
      role="presentation"
      onClick={(event) => { if (event.target === event.currentTarget && !busy) onCancel(); }}
    >
      <div className="modal-dialog" role="dialog" aria-modal="true" aria-labelledby="drift-modal-title">
        <DriftModalHeader conflict={conflict} busy={busy} onCancel={onCancel} />
        <DriftModalBody conflict={conflict} />
        <div className="modal-foot">
          <button type="button" disabled={busy} onClick={onCancel}>取消保留手改</button>
          <button type="button" className="datalab-btn-danger" disabled={busy} onClick={onConfirmOverwrite}>
            {busy ? "正在覆盖写入…" : "放弃手改并覆盖写入"}
          </button>
        </div>
      </div>
    </div>
  );
}
