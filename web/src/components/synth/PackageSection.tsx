/** 打包进入训练确认与结果展示组件。 */

import type { PackageDistillResponse } from "../../lib/api";
import { AlertTriangleIcon } from "../Icons";
import { VERSION_PATTERN } from "./synthShared";

export type PackageSectionProps = {
  uid: string;
  confirmOpen: boolean;
  versionText: string;
  packaging: boolean;
  result: PackageDistillResponse | null;
  onOpenConfirm: () => void;
  onCloseConfirm: () => void;
  onVersionChange: (next: string) => void;
  onConfirmPackage: () => void;
};

export function PackageSection(props: PackageSectionProps) {
  const {
    uid,
    confirmOpen,
    versionText,
    packaging,
    result,
    onOpenConfirm,
    onCloseConfirm,
    onVersionChange,
    onConfirmPackage,
  } = props;
  const trimmedVersion = versionText.trim();
  const versionInvalid = Boolean(trimmedVersion) && !VERSION_PATTERN.test(trimmedVersion);

  return (
    <section className="synth-section" aria-label="打包进入训练">
      <div className="synth-section-head">
        <h4>打包进入训练</h4>
        {!confirmOpen ? (
          <button type="button" className="primary-btn" onClick={onOpenConfirm}>
            打包进入训练（覆盖前自动备份）
          </button>
        ) : null}
      </div>

      {confirmOpen ? (
        <div className="synth-confirm-card" role="region" aria-label="打包入训确认">
          <p className="synth-muted-note">
            打包会写入新的 processed 数据版本并同步到训练目录（覆盖现有训练分片前自动备份，命中 R4 确认）。
          </p>
          <div className="synth-inline-controls">
            <div className="synth-field">
              <label htmlFor={`synth-${uid}-pkg-version`}>版本号（可选，留空自动递增 vNNN）</label>
              <input
                id={`synth-${uid}-pkg-version`}
                type="text"
                disabled={packaging}
                value={versionText}
                onChange={(event) => onVersionChange(event.target.value)}
                placeholder="例如 v001（留空自动）"
              />
            </div>
            <button
              type="button"
              className="primary-btn"
              disabled={packaging || versionInvalid}
              onClick={onConfirmPackage}
            >
              {packaging ? "打包中…" : "确认打包入训"}
            </button>
            <button type="button" disabled={packaging} onClick={onCloseConfirm}>
              取消
            </button>
          </div>
          {versionInvalid ? (
            <div className="synth-error-banner" role="alert">
              版本号格式须为 v001 或纯数字（1..6 位）。
            </div>
          ) : null}
        </div>
      ) : null}

      {result ? (
        <div className="synth-package-card" role="region" aria-label="打包结果">
          <div className="chips">
            <span className="chip">版本：{result.version}</span>
            <span className="chip">样本数：{result.rows}</span>
            <span className="chip">审计：{result.auditRef || "—"}</span>
            {result.training?.backup ? (
              <span className="chip">备份：{result.training.backup}</span>
            ) : null}
          </div>
          {result.warnings.length > 0 ? (
            <div className="synth-warning-banner" role="alert">
              <AlertTriangleIcon size={14} />{" "}
              {result.warnings.map((warning, idx) => (
                <div key={idx}>{warning}</div>
              ))}
            </div>
          ) : null}
        </div>
      ) : null}
    </section>
  );
}
