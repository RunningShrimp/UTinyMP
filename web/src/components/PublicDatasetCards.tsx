import { useEffect } from "react";
import type {
  DatasetHubAdapterInfo,
  DatasetHubImportResult,
  DatasetHubPreviewResult,
  DatasetSearchCandidate,
  DatasetSearchResult,
  DatasetSearchSource,
} from "../lib/api";
import { hubSourceLabel } from "../lib/domain_ui";
import { formatBytes } from "../lib/format";
import { isLicenseDeniedClient } from "../lib/validation";
import { FriendlyErrorBanner } from "./FriendlyErrorBanner";
import {
  AlertTriangleIcon,
  CheckCircleIcon,
  CopyIcon,
  DownloadIcon,
  InfoIcon,
  RefreshIcon,
  XIcon,
} from "./Icons";
import {
  DEFAULT_HUB_SOURCE,
  LICENSE_ALLOW_OPTIONS,
  PREVIEW_ROW_LIMIT,
  formatCell,
  formatLeakageSummary,
  formatLicense,
  getCandidateCardKey,
  getCandidateDatasetId,
  isDeniedByPreview,
  isSearchSource,
  isSelectableAdapter,
  licenseBadgeTone,
  resolveCandidateSource,
  type CopyFeedback,
  type ImportModalTarget,
  type ImportOptionsDraft,
} from "./publicDatasetHelpers";

export type AdapterSelectorProps = {
  adapters: DatasetHubAdapterInfo[];
  loading: boolean;
  error: unknown;
  activeSource: DatasetSearchSource | null;
  onSelect: (source: DatasetSearchSource) => void;
  onRetry: () => void;
};

export type SearchFormProps = {
  query: string;
  selectedLicenses: string[];
  activeSource: DatasetSearchSource | null;
  searching: boolean;
  onQueryChange: (next: string) => void;
  onToggleLicense: (lic: string) => void;
  onClearLicenses: () => void;
  onSearch: () => void;
};

export type CandidateCardProps = {
  candidate: DatasetSearchCandidate;
  source: DatasetSearchSource;
  preview: DatasetHubPreviewResult | null;
  previewLoadingKey: string | null;
  importing: boolean;
  copyFeedback: CopyFeedback | null;
  onCopy: (key: string, text: string) => void;
  onPreview: (source: DatasetSearchSource, datasetId: string, cardKey: string) => void;
  onOpenImport: (target: ImportModalTarget) => void;
};

export type SearchResultsProps = {
  result: DatasetSearchResult | null;
  error: unknown;
  fallbackSource: DatasetSearchSource | null;
  preview: DatasetHubPreviewResult | null;
  previewLoadingKey: string | null;
  importing: boolean;
  copyFeedback: CopyFeedback | null;
  onCopy: (key: string, text: string) => void;
  onPreview: (source: DatasetSearchSource, datasetId: string, cardKey: string) => void;
  onOpenImport: (target: ImportModalTarget) => void;
};

export type ImportModalProps = {
  target: ImportModalTarget;
  options: ImportOptionsDraft;
  importing: boolean;
  error: unknown;
  blocked: boolean;
  onOptionsChange: (next: ImportOptionsDraft) => void;
  onClose: () => void;
  onSubmitImport: () => void;
};

export function AdapterTile(props: {
  adapter: DatasetHubAdapterInfo;
  activeSource: DatasetSearchSource | null;
  onSelect: (source: DatasetSearchSource) => void;
}) {
  const { adapter, activeSource, onSelect } = props;
  const selectable = isSelectableAdapter(adapter);
  const active = selectable && activeSource === adapter.id;
  const cls = `hub-adapter${active ? " is-active" : ""}${selectable ? "" : " is-disabled"}`;
  return (
    <button
      type="button"
      className={cls}
      disabled={!selectable}
      aria-pressed={active}
      onClick={() => { if (isSearchSource(adapter.id) && selectable) onSelect(adapter.id); }}
    >
      <div className="hub-adapter-top">
        <span className="hub-adapter-name">{hubSourceLabel(adapter.id)}</span>
        <span className={selectable ? "badge ok-soft" : "badge warn"}>
          {selectable ? "已接入" : "规划中 / 未接入"}
        </span>
      </div>
      <span className="small muted">{adapter.display_name}</span>
      {adapter.note ? <span className="hub-adapter-note">{adapter.note}</span> : null}
    </button>
  );
}

export function AdapterSelectorSection(props: AdapterSelectorProps) {
  const { adapters, loading, error, activeSource, onSelect, onRetry } = props;
  return (
    <div className="hub-section">
      <div className="hub-section-head">
        <span className="small muted">选择公开数据源</span>
        <button type="button" disabled={loading} onClick={onRetry}>
          <RefreshIcon size={14} /> {loading ? "加载中…" : "刷新数据源"}
        </button>
      </div>
      {error ? <FriendlyErrorBanner error={error} actionLabel="重试" onAction={onRetry} /> : null}
      {!loading && !error && adapters.length === 0 ? (
        <div className="hub-empty">暂未返回可用数据源适配器。</div>
      ) : (
        <div className="hub-adapter-grid">
          {adapters.map((adapter) => (
            <AdapterTile key={adapter.id} adapter={adapter} activeSource={activeSource} onSelect={onSelect} />
          ))}
        </div>
      )}
    </div>
  );
}

export function LicenseFilterBar(props: {
  selectedLicenses: string[];
  onToggleLicense: (lic: string) => void;
  onClearLicenses: () => void;
}) {
  const { selectedLicenses, onToggleLicense, onClearLicenses } = props;
  return (
    <div className="hub-license-bar" role="group" aria-label="许可证白名单筛选">
      <span className="small muted">许可证筛选（不选则不限，后端仍强制拦截禁止许可证）：</span>
      {LICENSE_ALLOW_OPTIONS.map((lic) => {
        const active = selectedLicenses.includes(lic);
        return (
          <button
            key={lic}
            type="button"
            className={`hub-license-chip${active ? " is-active" : ""}`}
            aria-pressed={active}
            onClick={() => onToggleLicense(lic)}
          >
            {lic}
          </button>
        );
      })}
      {selectedLicenses.length > 0 ? (
        <button type="button" className="hub-license-chip" onClick={onClearLicenses}>清空</button>
      ) : null}
    </div>
  );
}

export function SearchFormSection(props: SearchFormProps) {
  const disabled = props.searching || !props.activeSource || !props.query.trim();
  return (
    <div className="hub-section">
      <div className="hub-search-row">
        <input
          type="search"
          value={props.query}
          placeholder="输入关键词检索公开微调数据集（例如：中文客服、代码指令）"
          aria-label="公开数据集检索关键词"
          onChange={(ev) => props.onQueryChange(ev.target.value)}
          onKeyDown={(ev) => {
            if (ev.key === "Enter" && !ev.nativeEvent.isComposing && !disabled) {
              ev.preventDefault();
              props.onSearch();
            }
          }}
        />
        <button type="button" className="primary-btn" disabled={disabled} onClick={props.onSearch}>
          {props.searching ? "检索中…" : "搜索公开数据集"}
        </button>
      </div>
      <LicenseFilterBar
        selectedLicenses={props.selectedLicenses}
        onToggleLicense={props.onToggleLicense}
        onClearLicenses={props.onClearLicenses}
      />
    </div>
  );
}

export function CopyFeedbackText(props: { feedback: CopyFeedback | null; targetKey: string }) {
  if (!props.feedback || props.feedback.key !== props.targetKey) return null;
  const ok = props.feedback.status === "ok";
  return (
    <span className={`hub-copy-status${ok ? " is-ok" : " is-warn"}`} role="status">
      {ok ? "已复制" : "请手动复制"}
    </span>
  );
}

export function CandidateEvidenceRow(props: {
  evidence: string;
  copyKey: string;
  copyFeedback: CopyFeedback | null;
  onCopy: (key: string, text: string) => void;
}) {
  return (
    <div className="hub-candidate-evidence">
      <span className="small muted">来源链接：</span>
      <code className="hub-inline-code">{props.evidence}</code>
      <button type="button" onClick={() => props.onCopy(props.copyKey, props.evidence)}>
        <CopyIcon size={14} /> 复制来源链接
      </button>
      <CopyFeedbackText feedback={props.copyFeedback} targetKey={props.copyKey} />
    </div>
  );
}

export function CandidateHeader(props: {
  datasetId: string;
  idCopyKey: string;
  license: string;
  source: DatasetSearchSource;
  requiresConfirm: boolean;
  denied: boolean;
  copyFeedback: CopyFeedback | null;
  onCopy: (key: string, text: string) => void;
}) {
  const tone = licenseBadgeTone(props.license, props.denied);
  return (
    <div className="hub-candidate-head">
      <div className="hub-candidate-id-row">
        <code className="hub-inline-code">{props.datasetId}</code>
        <button type="button" onClick={() => props.onCopy(props.idCopyKey, props.datasetId)}>
          <CopyIcon size={14} /> 复制 ID
        </button>
        <CopyFeedbackText feedback={props.copyFeedback} targetKey={props.idCopyKey} />
      </div>
      <div className="hub-candidate-badges">
        <span className={tone ? `badge ${tone}` : "badge"}>{props.license}</span>
        {props.requiresConfirm ? <span className="badge warn">需确认</span> : null}
        <span className="chip">{hubSourceLabel(props.source)}</span>
      </div>
    </div>
  );
}

export function CandidateActions(props: {
  previewBusy: boolean;
  importDisabled: boolean;
  onPreview: () => void;
  onOpenImport: () => void;
}) {
  return (
    <div className="hub-candidate-actions">
      <button type="button" disabled={props.previewBusy} onClick={props.onPreview}>
        {props.previewBusy ? "预览中…" : "预览前 20 行"}
      </button>
      <button type="button" className="primary-btn" disabled={props.importDisabled} onClick={props.onOpenImport}>
        <DownloadIcon size={14} /> 一键导入
      </button>
    </div>
  );
}

export function CandidateCard(props: CandidateCardProps) {
  const { candidate, source, preview, previewLoadingKey, importing, copyFeedback } = props;
  const datasetId = getCandidateDatasetId(candidate);
  const license = formatLicense(candidate.license);
  const clientDenied = isLicenseDeniedClient(candidate.license);
  const previewMatch = preview !== null && preview.source === source && preview.dataset_id === datasetId;
  const previewDenied = isDeniedByPreview(preview, source, datasetId);
  const cardKey = getCandidateCardKey(source, candidate, datasetId);
  const modalLicense = previewMatch && preview ? formatLicense(preview.license) : license;

  return (
    <article className="hub-candidate-card">
      <CandidateHeader
        datasetId={datasetId} idCopyKey={`id:${cardKey}`} license={license} source={source}
        requiresConfirm={candidate.requires_confirm} denied={clientDenied || previewDenied}
        copyFeedback={copyFeedback} onCopy={props.onCopy}
      />
      <div className="hub-candidate-meta">
        <span>行数：{candidate.rows ?? "-"}</span>
        <span>大小：{formatBytes(candidate.est_bytes)}</span>
        <span>下载：{candidate.downloads ?? "-"}</span>
        {candidate.updated_at ? <span>更新：{candidate.updated_at}</span> : null}
      </div>
      {candidate.description ? <p className="hub-candidate-desc">{candidate.description}</p> : null}
      {candidate.evidence ? (
        <CandidateEvidenceRow
          evidence={candidate.evidence} copyKey={`ev:${cardKey}`}
          copyFeedback={copyFeedback} onCopy={props.onCopy}
        />
      ) : null}
      {clientDenied ? (
        <div className="hub-banner is-bad" role="status">
          <AlertTriangleIcon size={14} />
          <span>前端预检提示该许可证（{license}）疑似命中禁止策略，最终准入以后端为准。</span>
        </div>
      ) : null}
      <CandidateActions
        previewBusy={previewLoadingKey === cardKey}
        importDisabled={clientDenied || previewDenied || importing}
        onPreview={() => props.onPreview(source, datasetId, cardKey)}
        onOpenImport={() => props.onOpenImport({ source, datasetId, license: modalLicense })}
      />
    </article>
  );
}

export function PreviewTable(props: { preview: DatasetHubPreviewResult }) {
  const { preview } = props;
  if (preview.columns.length === 0 || preview.rows.length === 0) {
    return <div className="hub-empty">该数据集预览为空或未返回表格行。</div>;
  }
  return (
    <div className="hub-preview-table-wrap">
      <table className="hub-preview-table">
        <thead>
          <tr>{preview.columns.map((col) => <th key={col}>{col}</th>)}</tr>
        </thead>
        <tbody>
          {preview.rows.slice(0, PREVIEW_ROW_LIMIT).map((row, rowIdx) => (
            <tr key={rowIdx}>
              {preview.columns.map((col) => {
                const value = Object.prototype.hasOwnProperty.call(row, col) ? row[col] : undefined;
                const cell = formatCell(value);
                return <td key={col} title={cell.title}>{cell.display}</td>;
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function PreviewSection(props: {
  preview: DatasetHubPreviewResult | null;
  loading: boolean;
  error: unknown;
}) {
  const { preview, loading, error } = props;
  if (!loading && !error && !preview) return null;
  const reasons = preview?.denied_reasons.length
    ? preview.denied_reasons.join("；")
    : "命中禁止许可证策略";
  const licenseTone = preview ? licenseBadgeTone(preview.license, preview.license_denied) : "";
  return (
    <div className="hub-preview-card" aria-label="公开数据集预览">
      <div className="hub-section-head">
        <strong>前 20 行预览</strong>
        {preview ? (
          <div className="hub-candidate-badges">
            <code className="hub-inline-code">{preview.dataset_id}</code>
            <span className={licenseTone ? `badge ${licenseTone}` : "badge"}>
              {formatLicense(preview.license)}
            </span>
            <span className="chip">{preview.row_count} 行</span>
            {preview.truncated ? <span className="badge warn">已截断</span> : null}
          </div>
        ) : null}
      </div>
      {loading ? <div className="small muted">正在加载前 20 行数据预览…</div> : null}
      {error ? <FriendlyErrorBanner error={error} /> : null}
      {preview?.license_denied ? (
        <div className="hub-banner is-bad" role="alert">
          <AlertTriangleIcon size={14} />
          <span>许可证校验未通过，已禁用一键导入：{reasons}</span>
        </div>
      ) : null}
      {preview ? <PreviewTable preview={preview} /> : null}
    </div>
  );
}

export function ImportSummaryNotices(props: { result: DatasetHubImportResult }) {
  const { result } = props;
  return (
    <>
      {result.replayed ? (
        <div className="hub-banner is-info">
          <InfoIcon size={14} />
          <span>本次命中幂等重放记录，未重复覆盖数据集。</span>
        </div>
      ) : null}
      {result.leakage ? (
        <div className={`hub-banner ${result.leakage.ok ? "is-ok" : "is-warn"}`}>
          <span>泄漏审计：{formatLeakageSummary(result.leakage)}</span>
        </div>
      ) : null}
      {result.rebuild_error ? (
        <div className="hub-banner is-warn">
          <AlertTriangleIcon size={14} />
          <span>
            重建失败（码 {result.rebuild_error.code}）：{result.rebuild_error.message}
            {result.rebuild_error.hint ? `（提示：${result.rebuild_error.hint}）` : ""}
          </span>
        </div>
      ) : null}
      {result.warnings.length > 0 ? (
        <ul className="hub-summary-list">
          {result.warnings.map((warn, idx) => <li key={idx}>{warn}</li>)}
        </ul>
      ) : null}
    </>
  );
}

export function ImportSummaryCard(props: { result: DatasetHubImportResult }) {
  const { result } = props;
  const license = formatLicense(result.license);
  const licenseTone = licenseBadgeTone(license, isLicenseDeniedClient(result.license));
  return (
    <div className="hub-summary-card" role="status">
      <div className="hub-section-head">
        <div className="hub-title">
          <CheckCircleIcon size={14} />
          <strong>导入完成：{result.dataset_id}</strong>
          <span className={licenseTone ? `badge ${licenseTone}` : "badge"}>{license}</span>
          {result.replayed ? <span className="chip">幂等重放</span> : null}
        </div>
        <span className="chip">{hubSourceLabel(result.source)}</span>
      </div>
      <div className="hub-summary-grid">
        <span>导入行数：{result.rows}</span>
        <span>坏行：{result.bad_rows}</span>
        <span>已重建训练分片：{result.rebuilt ? "是" : "否"}</span>
        <span>快照：{result.snapshot ?? "-"}</span>
        <span>文件：{result.imported_file ?? "-"}</span>
        <span>审计号：{result.audit_ref || "-"}</span>
        {result.revision ? <span>版本：{result.revision}</span> : null}
        {result.readiness ? <span>就绪度：{result.readiness.status}</span> : null}
      </div>
      <ImportSummaryNotices result={result} />
    </div>
  );
}

export function ImportModalFields(props: {
  options: ImportOptionsDraft;
  importing: boolean;
  onOptionsChange: (next: ImportOptionsDraft) => void;
}) {
  const { options, importing, onOptionsChange } = props;
  return (
    <div className="hub-modal-grid">
      <label className="hub-modal-field">
        <span>Config（可选，留空默认）</span>
        <input
          type="text"
          value={options.config}
          disabled={importing}
          onChange={(ev) => onOptionsChange({ ...options, config: ev.target.value })}
        />
      </label>
      <label className="hub-modal-field">
        <span>Split（可选，留空默认）</span>
        <input
          type="text"
          value={options.split}
          disabled={importing}
          onChange={(ev) => onOptionsChange({ ...options, split: ev.target.value })}
        />
      </label>
      <label className="hub-modal-field">
        <span>Revision（可选，留空默认）</span>
        <input
          type="text"
          value={options.revision}
          disabled={importing}
          onChange={(ev) => onOptionsChange({ ...options, revision: ev.target.value })}
        />
      </label>
    </div>
  );
}

export function ImportConfirmModal(props: ImportModalProps) {
  const { target, options, importing, error, blocked, onClose } = props;

  useEffect(() => {
    const onKeyDown = (ev: KeyboardEvent) => {
      if (ev.key === "Escape" && !importing) onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [importing, onClose]);

  return (
    <div
      className="modal-backdrop"
      onClick={(ev) => { if (ev.target === ev.currentTarget && !importing) onClose(); }}
    >
      <div className="modal-dialog" role="dialog" aria-modal="true" aria-labelledby="hub-import-modal-title">
        <div className="modal-head">
          <h2 id="hub-import-modal-title">确认导入公开数据集</h2>
          <button type="button" disabled={importing} aria-label="关闭弹窗" onClick={onClose}>
            <XIcon size={14} />
          </button>
        </div>
        <div className="modal-body">
          <div className="hub-modal-warn">
            <AlertTriangleIcon size={14} />
            <span>导入前将自动快照备份现有 raw.jsonl，并用该公开数据集替换当前训练数据源（R4 人工确认）。</span>
          </div>
          <div className="hub-summary-grid">
            <span>来源：{hubSourceLabel(target.source)}</span>
            <span>数据集：<code className="hub-inline-code">{target.datasetId}</code></span>
            <span>许可证：{target.license}</span>
          </div>
          <ImportModalFields options={options} importing={importing} onOptionsChange={props.onOptionsChange} />
          {error ? <FriendlyErrorBanner error={error} /> : null}
        </div>
        <div className="modal-foot hub-modal-actions">
          <button type="button" disabled={importing} onClick={onClose}>取消</button>
          <button type="button" className="primary-btn" disabled={importing || blocked} onClick={props.onSubmitImport}>
            {importing ? "导入中…" : "确认导入"}
          </button>
        </div>
      </div>
    </div>
  );
}

export function SearchResultsSection(props: SearchResultsProps) {
  const { result, error, fallbackSource } = props;
  return (
    <>
      {error ? <FriendlyErrorBanner error={error} /> : null}
      {result && result.excluded_deny.length > 0 ? (
        <div className="hub-banner is-warn" role="status">
          <AlertTriangleIcon size={14} />
          <span>已自动排除 {result.excluded_deny.length} 个禁止许可证数据集</span>
        </div>
      ) : null}
      {result && result.candidates.length === 0 ? (
        <div className="hub-empty">未检索到符合条件的公开数据集，请更换关键词或放宽许可证筛选。</div>
      ) : null}
      {result && result.candidates.length > 0 ? (
        <div className="hub-candidate-list">
          {result.candidates.map((candidate) => {
            const source = resolveCandidateSource(candidate, fallbackSource ?? DEFAULT_HUB_SOURCE);
            const cardKey = getCandidateCardKey(source, candidate, getCandidateDatasetId(candidate));
            return (
              <CandidateCard
                key={cardKey}
                candidate={candidate}
                source={source}
                preview={props.preview}
                previewLoadingKey={props.previewLoadingKey}
                importing={props.importing}
                copyFeedback={props.copyFeedback}
                onCopy={props.onCopy}
                onPreview={props.onPreview}
                onOpenImport={props.onOpenImport}
              />
            );
          })}
        </div>
      ) : null}
    </>
  );
}
