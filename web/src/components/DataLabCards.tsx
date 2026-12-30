/** 交互式数据工作台纯展示卡片与表格子组件（从 DataLabPanel.tsx 拆分，保持 DOM/CSS 与交互不变）。 */

import { useMemo } from "react";
import type {
  DataOverlapItem,
  DataOverlapsReport,
  DataReadiness,
  DataRejectsReport,
  DataSampleItem,
  DataSampleMessage,
  DataSampleSplit,
  DataSamplesPage,
  DataTemplateFormat,
  Reports,
} from "../lib/api";
import { readinessBadge, templateFormats } from "../lib/domain_ui";
import {
  asNum,
  asStr,
  collectPageDuplicates,
  computeSampleIssues,
  fallbackImportRejects,
  fmtDist,
  fmtNum,
  MIN_SPLIT_ROWS,
  PAGE_LIMIT,
  PREVIEW_MAX_CHARS,
  REJECT_RAW_MAX_CHARS,
  ROLE_OPTIONS,
  SPLIT_OPTIONS,
  truncateText,
  type ConfirmTarget,
  type EditorMessageDraft,
  type MutationNoticeState,
  type ProfileSummary,
  type SampleIssueBadge,
  type SampleTabHandlers,
  type WorkbenchTab,
} from "./dataLabHelpers";
import { FriendlyErrorBanner } from "./FriendlyErrorBanner";
import {
  AlertTriangleIcon,
  CheckCircleIcon,
  DatabaseIcon,
  DownloadIcon,
  InfoIcon,
  LockIcon,
  PencilIcon,
  RefreshIcon,
  SparklesIcon,
  TrashIcon,
  XCircleIcon,
} from "./Icons";

export function isDeleteAllBlocked(rawTotalRows: number | null, count: number): boolean {
  return rawTotalRows !== null && count > 0 && count >= rawTotalRows;
}

function ReadinessIcon({ tone }: { tone: "ok" | "warn" | "bad" }) {
  if (tone === "ok") return <CheckCircleIcon size={16} />;
  if (tone === "warn") return <AlertTriangleIcon size={16} />;
  return <XCircleIcon size={16} />;
}

function NoticeIcon({ kind }: { kind: MutationNoticeState["kind"] }) {
  if (kind === "ok") return <CheckCircleIcon size={15} />;
  if (kind === "warn") return <AlertTriangleIcon size={15} />;
  return <InfoIcon size={15} />;
}

export function DataLabHeaderStrip(props: {
  readiness: DataReadiness | null;
  downloadingFmt: DataTemplateFormat | null;
  busy: boolean;
  onDownload: (fmt: DataTemplateFormat) => void;
  onLoadTutorial: () => void;
  onRefresh: () => void;
}) {
  const badge = readinessBadge(props.readiness);
  return (
    <>
      <div className="datalab-head">
        <h3>
          <DatabaseIcon size={16} /> 数据工作台{" "}
          <span className={`badge ${badge.cssClass}`}>{badge.label}</span>
        </h3>
        <button type="button" onClick={props.onRefresh} disabled={props.busy}>
          <RefreshIcon size={14} /> 刷新数据
        </button>
      </div>
      <div className="datalab-strip">
        <div className="datalab-actions">
          {templateFormats().map((item) => (
            <button key={item.fmt} type="button" disabled={props.downloadingFmt !== null} onClick={() => props.onDownload(item.fmt)}>
              <DownloadIcon size={14} />
              {props.downloadingFmt === item.fmt ? "下载中…" : item.label}
            </button>
          ))}
        </div>
        <button type="button" className="primary-btn" disabled={props.busy} onClick={props.onLoadTutorial}>
          <SparklesIcon size={14} /> 加载内置客服样例
        </button>
      </div>
      {props.readiness ? (
        <div className={`m1c-readiness-banner ${badge.tone}`} role="status">
          <ReadinessIcon tone={badge.tone} />
          <div className="m1c-readiness-text">
            <strong>{props.readiness.message || badge.label}</strong>
            <span className="muted">
              当前有效 {props.readiness.rows} 条（最低 {props.readiness.min_required} 条，推荐 {props.readiness.recommended_min} 条）
              {props.readiness.advice ? ` · ${props.readiness.advice}` : ""}
            </span>
          </div>
        </div>
      ) : null}
    </>
  );
}

export function MutationNoticeBanner(props: { notice: MutationNoticeState; onDismiss: () => void }) {
  const { notice } = props;
  return (
    <div className={`datalab-notice ${notice.kind}`} role="status">
      <div className="datalab-head">
        <strong><NoticeIcon kind={notice.kind} /> {notice.title}</strong>
        <button type="button" onClick={props.onDismiss}>收起</button>
      </div>
      <div className="muted">{notice.detail}</div>
      {notice.snapshot || notice.leakageSummary ? (
        <div className="muted">
          {notice.snapshot ? `已备份快照：${notice.snapshot}` : ""}
          {notice.snapshot && notice.leakageSummary ? " · " : ""}
          {notice.leakageSummary ?? ""}
        </div>
      ) : null}
      {notice.rebuildError ? <div className="datalab-notice-warn">阶段 2 重建未完成：{notice.rebuildError}</div> : null}
      {notice.warning ? <div className="datalab-notice-warn">画像提示：{notice.warning}</div> : null}
    </div>
  );
}

export function ProfileOverview({ summary }: { summary: ProfileSummary }) {
  if (!summary.hasProfile) {
    return (
      <div className="datalab-empty">
        尚未生成数据画像（<code>reports/profile.json</code>）。请先导入数据文件，或点击上方「加载内置客服样例」。
      </div>
    );
  }
  return (
    <div className="datalab-section">
      <div className="datalab-profile-grid">
        <div className="datalab-stat">
          <div className="datalab-stat-label">有效样本数</div>
          <div className="datalab-stat-value">{fmtNum(summary.rows)}</div>
        </div>
        <div className="datalab-stat">
          <div className="datalab-stat-label">Token p50 / p95 / max</div>
          <div className="datalab-stat-value">{fmtDist(summary.tokens)}</div>
          <div className="muted">{summary.tokenMethod}</div>
        </div>
        <div className="datalab-stat">
          <div className="datalab-stat-label">字符 p50 / p95 / max</div>
          <div className="datalab-stat-value">{fmtDist(summary.chars)}</div>
        </div>
        <div className="datalab-stat">
          <div className="datalab-stat-label">重复 / 过短 / 过长 / 坏行</div>
          <div className="datalab-stat-value">
            {summary.duplicateRows} / {summary.shortRows} / {summary.longRows} / {summary.rejectsCount}
          </div>
        </div>
      </div>
      {summary.qualityLine ? (
        <div className="muted">构建报告{summary.qualityVersion ? `（${summary.qualityVersion}）` : ""}：{summary.qualityLine}</div>
      ) : null}
      {summary.questions.length > 0 ? (
        <details className="datalab-details">
          <summary>字段质量待确认提示（{summary.questions.length} 条）</summary>
          <ul>
            {summary.questions.map((item) => (
              <li key={`${item.field}:${item.text}`}><span className="mono">{item.field}</span>：{item.text}</li>
            ))}
          </ul>
        </details>
      ) : null}
    </div>
  );
}

function SampleEditorRow(props: {
  idx: number;
  msg: EditorMessageDraft;
  busy: boolean;
  canRemove: boolean;
  onUpdate: (patch: Partial<DataSampleMessage>) => void;
  onRemove: () => void;
}) {
  return (
    <div className="datalab-editor-msg">
      <select
        aria-label={`第 ${props.idx + 1} 条消息角色`}
        value={props.msg.role}
        disabled={props.busy}
        onChange={(event) => props.onUpdate({ role: event.target.value })}
      >
        {ROLE_OPTIONS.map((role) => <option key={role} value={role}>{role}</option>)}
      </select>
      <textarea
        aria-label={`第 ${props.idx + 1} 条消息内容`}
        value={props.msg.content}
        disabled={props.busy}
        onChange={(event) => props.onUpdate({ content: event.target.value })}
      />
      <button type="button" disabled={props.busy || !props.canRemove} onClick={props.onRemove}>移除</button>
    </div>
  );
}

function SampleEditorForm(props: {
  rowIndex: number;
  messages: EditorMessageDraft[];
  error: string | null;
  busy: boolean;
  onChange: (next: EditorMessageDraft[]) => void;
  onAdd: () => void;
  onSave: () => void;
  onCancel: () => void;
}) {
  const updateByKey = (key: number, patch: Partial<DataSampleMessage>) => {
    props.onChange(props.messages.map((item) => (item.key === key ? { ...item, ...patch } : item)));
  };
  return (
    <div className="datalab-editor">
      <div className="datalab-head">
        <strong>编辑第 {props.rowIndex} 行样本</strong>
        <span className="muted">保存前自动创建 <code>vNNN</code> 快照并重建分片、复跑 R2 审计</span>
      </div>
      {props.messages.map((msg, idx) => (
        <SampleEditorRow
          key={msg.key}
          idx={idx}
          msg={msg}
          busy={props.busy}
          canRemove={props.messages.length > 1}
          onUpdate={(patch) => updateByKey(msg.key, patch)}
          onRemove={() => props.onChange(props.messages.filter((item) => item.key !== msg.key))}
        />
      ))}
      {props.error ? <div className="datalab-notice-warn" role="alert">{props.error}</div> : null}
      <div className="datalab-actions">
        <button type="button" disabled={props.busy} onClick={props.onAdd}>
          新增一轮
        </button>
        <button type="button" className="primary-btn" disabled={props.busy} onClick={props.onSave}>
          {props.busy ? "保存中…" : "保存并重建"}
        </button>
        <button type="button" disabled={props.busy} onClick={props.onCancel}>取消</button>
      </div>
    </div>
  );
}

function InlineConfirmBox(props: {
  target: Exclude<ConfirmTarget, null>;
  busy: boolean;
  onConfirm: () => void;
  onCancel: () => void;
}) {
  const { target } = props;
  if (target.kind === "delete") {
    const rowText = target.rows.map((r) => `第 ${r} 行`).join("、");
    return (
      <div className="datalab-confirm-box" role="alertdialog" aria-label="确认删除样本">
        <strong><AlertTriangleIcon size={15} /> R4 确认：将删除 {target.rows.length} 条样本</strong>
        <div className="muted">
          目标行：{rowText}。删除前会生成不可变 <code>vNNN</code> 快照，随后重建分片并复跑 R2 防泄漏审计；不允许删空全部样本。
        </div>
        <div className="datalab-actions">
          <button type="button" className="datalab-btn-danger" disabled={props.busy} onClick={props.onConfirm}>
            {props.busy ? "执行中…" : "确认删除"}
          </button>
          <button type="button" disabled={props.busy} onClick={props.onCancel}>取消</button>
        </div>
      </div>
    );
  }
  return (
    <div className="datalab-confirm-box" role="alertdialog" aria-label="确认全局自动去重">
      <strong><AlertTriangleIcon size={15} /> R4 确认：一键自动去重并修复泄漏</strong>
      <div className="muted">
        将对 <code>raw.jsonl</code> 进行全局聚类，自动合并完全重复与近似重复的样本。
        保留优先级：<code>test</code> 集 &gt; <code>valid</code> 集 &gt; 最早的 <code>raw</code> 行；绝不直接修改 <code>validated/test.jsonl</code>。
        覆盖前会生成不可变 <code>vNNN</code> 快照，随后重建分片并复跑 R2 审计；若去重后不足 {MIN_SPLIT_ROWS} 条将拒绝覆盖。
      </div>
      <div className="datalab-actions">
        <button type="button" className="primary-btn" disabled={props.busy} onClick={props.onConfirm}>
          {props.busy ? "执行中…" : "确认去重并重建"}
        </button>
        <button type="button" disabled={props.busy} onClick={props.onCancel}>取消</button>
      </div>
    </div>
  );
}

function SampleMessagesPreview({ messages }: { messages: DataSampleMessage[] }) {
  if (messages.length === 0) return <span className="muted">（无对话消息）</span>;
  const hasMore = messages.length > 2 || messages.some((m) => m.content.length > PREVIEW_MAX_CHARS);
  return (
    <div className="datalab-msg-list">
      {messages.slice(0, 2).map((msg, idx) => (
        <div key={idx} className="datalab-msg-row">
          <span className="badge">{msg.role || "unknown"}</span>
          <span>{truncateText(msg.content)}</span>
        </div>
      ))}
      {hasMore ? (
        <details className="datalab-details">
          <summary>展开完整对话（{messages.length} 轮）</summary>
          <div className="datalab-msg-list">
            {messages.map((msg, idx) => (
              <div key={idx} className="datalab-msg-row">
                <span className="badge">{msg.role || "unknown"}</span>
                <span>{msg.content}</span>
              </div>
            ))}
          </div>
        </details>
      ) : null}
    </div>
  );
}

function SampleIssueBadges({ issues }: { issues: SampleIssueBadge[] }) {
  if (issues.length === 0) return <span className="muted">—</span>;
  return (
    <div className="datalab-badge-group">
      {issues.map((issue) => (
        <span key={issue.label} className={`badge ${issue.tone}`} title={issue.title}>{issue.label}</span>
      ))}
    </div>
  );
}

function SampleRowItem(props: {
  item: DataSampleItem;
  readonly: boolean;
  selected: boolean;
  highlighted: boolean;
  issues: SampleIssueBadge[];
  busy: boolean;
  disableDeleteAll: boolean;
  onToggle: (rowIndex: number) => void;
  onEdit: (item: DataSampleItem) => void;
  onDelete: (rowIndex: number) => void;
}) {
  const { item } = props;
  const disabled = props.readonly || props.busy;
  const deleteReason = props.disableDeleteAll ? "至少需保留 1 条样本，不可删空" : undefined;
  return (
    <tr className={props.highlighted ? "datalab-row-highlight" : undefined}>
      <td>
        <input type="checkbox" className="datalab-checkbox" aria-label={`选择第 ${item.row_index} 行`} checked={props.selected} disabled={disabled} onChange={() => props.onToggle(item.row_index)} />
      </td>
      <td className="mono">第 {item.row_index} 行</td>
      <td><SampleMessagesPreview messages={item.messages} /></td>
      <td><SampleIssueBadges issues={props.issues} /></td>
      <td>
        <div className="datalab-actions">
          <button type="button" disabled={disabled} onClick={() => props.onEdit(item)}><PencilIcon size={13} /> 编辑</button>
          <button
            type="button"
            className="datalab-btn-danger"
            disabled={disabled || props.disableDeleteAll}
            title={deleteReason}
            aria-label={deleteReason ? `无法删除第 ${item.row_index} 行：${deleteReason}` : `删除第 ${item.row_index} 行`}
            onClick={() => props.onDelete(item.row_index)}
          >
            <TrashIcon size={13} /> 删除
          </button>
        </div>
      </td>
    </tr>
  );
}

function SplitPills(props: { split: DataSampleSplit; onSplitChange: (next: DataSampleSplit) => void }) {
  return (
    <div className="datalab-split-pills" role="group" aria-label="样本分片切换">
      {SPLIT_OPTIONS.map((opt) => (
        <button key={opt.value} type="button" className={`datalab-pill${props.split === opt.value ? " active" : ""}`} aria-pressed={props.split === opt.value} onClick={() => props.onSplitChange(opt.value)}>
          {opt.label}
        </button>
      ))}
      {props.split !== "raw" ? (
        <span className="badge warn"><LockIcon size={12} /> 只读（validated/{props.split}.jsonl）</span>
      ) : null}
    </div>
  );
}

function SamplesToolbar(props: {
  split: DataSampleSplit;
  queryInput: string;
  selectedCount: number;
  deleteAllBlocked: boolean;
  busy: boolean;
  onSplitChange: (next: DataSampleSplit) => void;
  onQueryInputChange: (next: string) => void;
  onSearchSubmit: () => void;
  onSearchClear: () => void;
  onBatchDelete: () => void;
}) {
  const readonly = props.split !== "raw";
  const batchReason = props.deleteAllBlocked ? "不能删除全部样本，至少保留 1 条" : undefined;
  return (
    <div className="datalab-toolbar">
      <SplitPills split={props.split} onSplitChange={props.onSplitChange} />
      <form className="datalab-search-group" onSubmit={(event) => { event.preventDefault(); props.onSearchSubmit(); }}>
        <input type="search" aria-label="搜索样本内容" placeholder="搜索提示词或回复关键字" value={props.queryInput} onChange={(event) => props.onQueryInputChange(event.target.value)} />
        <button type="submit">搜索</button>
        <button type="button" onClick={props.onSearchClear}>清除</button>
        <button
          type="button"
          className="datalab-btn-danger"
          disabled={readonly || props.busy || props.selectedCount === 0 || props.deleteAllBlocked}
          title={batchReason}
          aria-label={batchReason ? `无法批量删除：${batchReason}` : `批量删除已选 ${props.selectedCount} 条`}
          onClick={props.onBatchDelete}
        >
          <TrashIcon size={13} /> 批量删除（{props.selectedCount}）
        </button>
      </form>
    </div>
  );
}

function PaginationBar(props: { offset: number; total: number; shown: number; disabled: boolean; onPageChange: (nextOffset: number) => void }) {
  const start = props.total === 0 ? 0 : props.offset + 1;
  const end = Math.min(props.total, props.offset + props.shown);
  return (
    <div className="datalab-pagination">
      <span>第 {start}–{end} 条 / 共 {props.total} 条</span>
      <div className="datalab-actions">
        <button type="button" disabled={props.disabled || props.offset <= 0} onClick={() => props.onPageChange(Math.max(0, props.offset - PAGE_LIMIT))}>
          上一页
        </button>
        <button type="button" disabled={props.disabled || props.offset + PAGE_LIMIT >= props.total} onClick={() => props.onPageChange(props.offset + PAGE_LIMIT)}>
          下一页
        </button>
      </div>
    </div>
  );
}

function SamplesTableCard(props: {
  page: DataSamplesPage;
  split: DataSampleSplit;
  rawTotalRows: number | null;
  selectedRows: number[];
  highlightRow: number | null;
  issueCtx: { minChars: number; maxChars: number; overlapRows: Set<number> };
  busy: boolean;
  onToggleRow: (rowIndex: number) => void;
  onEdit: (item: DataSampleItem) => void;
  onDelete: (rowIndex: number) => void;
  onPageChange: (nextOffset: number) => void;
}) {
  const readonly = props.split !== "raw" || props.page.readonly;
  const dupPrompts = useMemo(() => collectPageDuplicates(props.page.items), [props.page.items]);
  const selectedSet = useMemo(() => new Set(props.selectedRows), [props.selectedRows]);
  const disableDeleteAll = props.rawTotalRows !== null && props.rawTotalRows <= 1;
  if (props.page.items.length === 0) {
    return <div className="datalab-empty">当前筛选条件下暂无样本。{props.split !== "raw" ? "请先完成数据构建以生成分片。" : ""}</div>;
  }
  return (
    <>
      <div className="datalab-table-wrap">
        <table>
          <thead><tr><th>选择</th><th>行号</th><th>对话内容</th><th>标记</th><th>操作</th></tr></thead>
          <tbody>
            {props.page.items.map((item) => (
              <SampleRowItem
                key={`${props.split}:${item.row_index}`}
                item={item}
                readonly={readonly}
                selected={selectedSet.has(item.row_index)}
                highlighted={props.highlightRow === item.row_index && props.split === "raw"}
                issues={computeSampleIssues(item, { split: props.split, ...props.issueCtx, dupPrompts })}
                busy={props.busy}
                disableDeleteAll={disableDeleteAll}
                onToggle={props.onToggleRow}
                onEdit={props.onEdit}
                onDelete={props.onDelete}
              />
            ))}
          </tbody>
        </table>
      </div>
      <PaginationBar offset={props.page.offset} total={props.page.total} shown={props.page.items.length} disabled={props.busy} onPageChange={props.onPageChange} />
    </>
  );
}

function RejectsTable(props: {
  title: string;
  totalCount: number;
  rows: { line: number; reason: string; raw: string }[];
}) {
  return (
    <div className="datalab-section">
      <div className="datalab-subhead">
        <strong>{props.title}</strong>
        <span className="muted">共 {props.totalCount} 条</span>
      </div>
      {props.rows.length === 0 ? (
        <div className="datalab-empty">无坏行记录。</div>
      ) : (
        <div className="datalab-table-wrap">
          <table>
            <thead><tr><th>行号</th><th>原因</th><th>原始内容预览</th></tr></thead>
            <tbody>
              {props.rows.map((row, idx) => (
                <tr key={`${row.line}:${idx}`}>
                  <td className="mono">第 {row.line} 行</td>
                  <td>{row.reason || "—"}</td>
                  <td><pre className="datalab-pre">{truncateText(row.raw || "—", REJECT_RAW_MAX_CHARS)}</pre></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {props.rows.length < props.totalCount ? (
        <div className="muted">仅展示前 {props.rows.length} 条，共 {props.totalCount} 条。</div>
      ) : null}
    </div>
  );
}

export function RejectsSection(props: { rejects: DataRejectsReport | null; reports: Reports | null; loading: boolean }) {
  if (props.loading && !props.rejects) return <div className="datalab-empty">正在读取坏行记录…</div>;
  const importSamples = props.rejects ? props.rejects.import_rejected_samples : fallbackImportRejects(props.reports);
  const importTotal = props.rejects?.import_rejected_count
    ?? asNum(props.reports?.import_report?.rejected)
    ?? importSamples.length;
  const importRows = importSamples.map((item) => ({ line: item.line, reason: item.reason, raw: item.raw ?? "" }));
  const buildRows = (props.rejects?.build_rejects ?? []).map((item) => ({
    line: asNum(item.line) ?? 0,
    reason: asStr(item.reason) ?? "",
    raw: asStr(item.raw) ?? (item.row !== undefined ? JSON.stringify(item.row) : JSON.stringify(item)),
  }));
  return (
    <div className="datalab-section">
      <RejectsTable title="导入阶段坏行（import.json）" totalCount={importTotal} rows={importRows} />
      <RejectsTable title="构建阶段坏行（rejects.jsonl）" totalCount={props.rejects?.build_rejects_count ?? buildRows.length} rows={buildRows} />
    </div>
  );
}

function OverlapRow(props: { item: DataOverlapItem; onJumpRawRow: (rowIndex: number) => void }) {
  const { item } = props;
  const isExact = item.kind === "exact";
  return (
    <tr>
      <td><span className={`badge ${isExact ? "bad" : "warn"}`}>{isExact ? "完全重复" : "近似重复"}</span></td>
      <td className="mono">{item.score.toFixed(3)}</td>
      <td className="mono">{item.split}[{item.row}] vs {item.other_split}[{item.test_row}]（0-based）</td>
      <td>
        <div className="datalab-badge-group">
          {item.raw_rows.length === 0 ? <span className="muted">未匹配到原始行</span> : item.raw_rows.map((rowNo) => (
            <button key={rowNo} type="button" className="datalab-pill" onClick={() => props.onJumpRawRow(rowNo)}>
              第 {rowNo} 行
            </button>
          ))}
        </div>
      </td>
      <td>{truncateText(item.prompt || "—")}</td>
    </tr>
  );
}

function OverlapsTable(props: { overlaps: DataOverlapsReport; onJumpRawRow: (rowIndex: number) => void }) {
  return (
    <>
      <div className="datalab-table-wrap">
        <table>
          <thead><tr><th>类型</th><th>相似度</th><th>分片位置（0-based）</th><th>原始行（1-based）</th><th>提示词预览</th></tr></thead>
          <tbody>
            {props.overlaps.overlaps.map((item, idx) => (
              <OverlapRow key={`${item.split}:${item.row}:${item.other_split}:${item.test_row}:${idx}`} item={item} onJumpRawRow={props.onJumpRawRow} />
            ))}
          </tbody>
        </table>
      </div>
      {props.overlaps.truncated ? (
        <div className="muted">共 {props.overlaps.total} 条冲突，当前展示前 {props.overlaps.overlaps.length} 条。</div>
      ) : null}
    </>
  );
}

export function OverlapsSection(props: {
  overlaps: DataOverlapsReport | null;
  liveRows: number | null;
  loading: boolean;
  busy: boolean;
  confirmTarget: ConfirmTarget;
  onOpenDedupeConfirm: () => void;
  onConfirmDedupe: () => void;
  onCancelConfirm: () => void;
  onJumpRawRow: (rowIndex: number) => void;
}) {
  const tooFewRows = props.liveRows !== null && props.liveRows < MIN_SPLIT_ROWS;
  const dedupeReason = tooFewRows ? `当前有效样本不足 ${MIN_SPLIT_ROWS} 条，暂无法执行去重重建` : undefined;
  return (
    <div className="datalab-section">
      <div className="datalab-toolbar">
        <span className="muted">
          点击「第 N 行」可跳转至 raw 分片对应样本（1-based）；分片下标标记为 0-based，仅作定位参考。
          {dedupeReason ? ` ${dedupeReason}。` : ""}
        </span>
        <button
          type="button"
          className="primary-btn"
          disabled={props.busy || tooFewRows}
          title={dedupeReason}
          aria-label={dedupeReason ? `无法自动去重：${dedupeReason}` : "一键自动去重并修复泄漏"}
          onClick={props.onOpenDedupeConfirm}
        >
          一键自动去重并修复泄漏
        </button>
      </div>
      {props.confirmTarget?.kind === "dedupe" ? (
        <InlineConfirmBox target={props.confirmTarget} busy={props.busy} onConfirm={props.onConfirmDedupe} onCancel={props.onCancelConfirm} />
      ) : null}
      {props.loading && !props.overlaps ? (
        <div className="datalab-empty">正在读取泄漏冲突…</div>
      ) : !props.overlaps || props.overlaps.overlaps.length === 0 ? (
        <div className="datalab-empty">当前未检测到跨分片泄漏冲突。</div>
      ) : (
        <OverlapsTable overlaps={props.overlaps} onJumpRawRow={props.onJumpRawRow} />
      )}
    </div>
  );
}

export function SamplesTabView(props: {
  samplesState: { page: DataSamplesPage | null; loading: boolean; error: unknown };
  view: { split: DataSampleSplit; queryInput: string; selectedRows: number[]; highlightRow: number | null; editingRow: number | null; editingMessages: EditorMessageDraft[]; editorError: string | null; confirmTarget: ConfirmTarget; busy: boolean };
  summary: ProfileSummary;
  rawTotalRows: number | null;
  overlapRows: Set<number>;
  handlers: SampleTabHandlers;
}) {
  const { handlers, samplesState, view } = props;
  const deleteAllBlocked = isDeleteAllBlocked(props.rawTotalRows, view.selectedRows.length);
  return (
    <div className="datalab-section">
      <SamplesToolbar
        split={view.split}
        queryInput={view.queryInput}
        selectedCount={view.selectedRows.length}
        deleteAllBlocked={deleteAllBlocked}
        busy={view.busy}
        onSplitChange={handlers.onSplitChange}
        onQueryInputChange={handlers.onQueryInputChange}
        onSearchSubmit={handlers.onSearchSubmit}
        onSearchClear={handlers.onSearchClear}
        onBatchDelete={handlers.onBatchDelete}
      />
      {deleteAllBlocked && view.split === "raw" ? <div className="datalab-notice-warn">已选中全部样本，不允许删空数据集，请至少取消勾选 1 条。</div> : null}
      {view.editingRow !== null && view.split === "raw" ? (
        <SampleEditorForm rowIndex={view.editingRow} messages={view.editingMessages} error={view.editorError} busy={view.busy} onChange={handlers.onEditorChange} onAdd={handlers.onEditorAdd} onSave={handlers.onEditorSave} onCancel={handlers.onEditorCancel} />
      ) : null}
      {view.confirmTarget?.kind === "delete" && view.split === "raw" ? (
        <InlineConfirmBox target={view.confirmTarget} busy={view.busy} onConfirm={handlers.onConfirmAction} onCancel={handlers.onCancelConfirm} />
      ) : null}
      {samplesState.error ? <FriendlyErrorBanner error={samplesState.error} /> : null}
      {samplesState.loading && !samplesState.page ? <div className="datalab-empty">正在读取样本列表…</div> : samplesState.page ? (
        <SamplesTableCard
          page={samplesState.page}
          split={view.split}
          rawTotalRows={props.rawTotalRows}
          selectedRows={view.selectedRows}
          highlightRow={view.highlightRow}
          issueCtx={{ minChars: props.summary.minChars, maxChars: props.summary.maxChars, overlapRows: props.overlapRows }}
          busy={view.busy}
          onToggleRow={handlers.onToggleRow}
          onEdit={handlers.onStartEdit}
          onDelete={handlers.onRequestDelete}
          onPageChange={handlers.onPageChange}
        />
      ) : null}
    </div>
  );
}

export function DataLabTabs(props: { activeTab: WorkbenchTab; rejectsCount: number; overlapsCount: number; onSelect: (tab: WorkbenchTab) => void }) {
  const tabs: readonly { id: WorkbenchTab; label: string }[] = [
    { id: "samples", label: "样本浏览与在线编辑" },
    { id: "rejects", label: `坏行排查（${props.rejectsCount}）` },
    { id: "overlaps", label: `重复与防泄漏处理（${props.overlapsCount}）` },
  ];
  return (
    <div className="datalab-tabs" role="tablist" aria-label="数据工作台分页">
      {tabs.map((tab) => (
        <button
          key={tab.id}
          id={`datalab-tab-${tab.id}`}
          type="button"
          role="tab"
          aria-selected={props.activeTab === tab.id}
          aria-controls={`datalab-panel-${tab.id}`}
          className={`datalab-tab${props.activeTab === tab.id ? " active" : ""}`}
          onClick={() => props.onSelect(tab.id)}
        >
          {tab.label}
        </button>
      ))}
    </div>
  );
}
