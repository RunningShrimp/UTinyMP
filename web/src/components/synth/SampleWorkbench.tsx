/** 样本精修工作台与样本卡片组件。 */

import type { DistillSample, DistillSamplesResponse } from "../../lib/api";
import { distillSampleStatusLabel } from "../../lib/domain_ui";
import { PencilIcon, RefreshIcon, TrashIcon } from "../Icons";
import {
  SAMPLES_PAGE_LIMIT,
  SOURCE_FILTER_OPTIONS,
  STATUS_FILTER_OPTIONS,
  VERDICT_FILTER_OPTIONS,
  badgeClassName,
  formatSampleCost,
  toVerdictDraft,
  truncatePreview,
  type SampleEditDraft,
  type SampleFilters,
} from "./synthShared";

export type SampleCardProps = {
  uid: string;
  sample: DistillSample;
  expanded: boolean;
  editing: boolean;
  editDraft: SampleEditDraft | null;
  confirmDelete: boolean;
  mutating: boolean;
  onToggleExpand: () => void;
  onStartEdit: () => void;
  onEditDraftChange: (patch: Partial<SampleEditDraft>) => void;
  onSaveEdit: () => void;
  onCancelEdit: () => void;
  onRequestDelete: () => void;
  onConfirmDelete: () => void;
  onCancelDelete: () => void;
};

export function SampleCardDetails({ sample }: { sample: DistillSample }) {
  const teacherUnpriced =
    sample.status === "ok" && (sample.currency === null || sample.cost === null);
  const judgeUnpriced =
    sample.judge !== null &&
    (sample.judge["price_unverified"] === true || sample.judgeCurrency === null);
  const sampleCost = formatSampleCost(sample.cost, sample.currency, teacherUnpriced);
  const judgeCost =
    sample.judge === null
      ? "—"
      : formatSampleCost(sample.judgeCost, sample.judgeCurrency, judgeUnpriced);
  return (
    <>
      <div className="synth-field">
        <span className="muted small">输入</span>
        <pre className="synth-sample-body">{sample.input || "—"}</pre>
      </div>
      <div className="synth-field">
        <span className="muted small">输出内容 (content)</span>
        <pre className="synth-sample-body">{sample.content || "—"}</pre>
      </div>
      <div className="synth-field">
        <span className="muted small">思考链 (reasoningContent)</span>
        <pre className="synth-sample-body">{sample.reasoningContent || "（无思考链）"}</pre>
      </div>
      {sample.error ? (
        <div className="synth-error-banner" role="alert">
          错误：{sample.error}
        </div>
      ) : null}
      {sample.judge ? (
        <div className="synth-field">
          <span className="muted small">评委记录 (judge)</span>
          <pre className="synth-sample-body">{JSON.stringify(sample.judge, null, 2)}</pre>
        </div>
      ) : null}
      <div className="synth-sample-meta">
        <span>判定：{sample.verdict || "—"}</span>
        <span>来源：{sample.traceSource || "none"}</span>
        <span>Token：入 {sample.tokensIn} / 出 {sample.tokensOut}</span>
        <span>教师费用：{sampleCost}</span>
        <span>评委费用：{judgeCost}</span>
        {sample.teacherModel ? <span>模型：{sample.teacherModel}</span> : null}
        {sample.provider ? <span>提供方：{sample.provider}</span> : null}
        {sample.editedFrom ? <span>编辑自：{sample.editedFrom}</span> : null}
        {sample.auditRef ? <span>审计：{sample.auditRef}</span> : null}
      </div>
    </>
  );
}

export function SampleCard(props: SampleCardProps) {
  const {
    uid,
    sample,
    expanded,
    editing,
    editDraft,
    confirmDelete,
    mutating,
    onToggleExpand,
    onStartEdit,
    onEditDraftChange,
    onSaveEdit,
    onCancelEdit,
    onRequestDelete,
    onConfirmDelete,
    onCancelDelete,
  } = props;
  const badge = distillSampleStatusLabel(sample.status, sample.verdict, sample.traceSource);
  const contentInputId = `synth-${uid}-edit-content-${sample.id}`;
  const reasoningInputId = `synth-${uid}-edit-reasoning-${sample.id}`;
  const verdictInputId = `synth-${uid}-edit-verdict-${sample.id}`;

  return (
    <article className="synth-sample-card">
      <div className="synth-sample-head">
        <div className="synth-actions">
          <strong className="mono">{sample.id}</strong>
          <span className={badgeClassName(badge.tone)}>{badge.label}</span>
          {sample.truncated ? <span className="synth-status-badge is-warn">截断</span> : null}
          {sample.cacheHit ? <span className="synth-status-badge is-muted">缓存</span> : null}
        </div>
        <div className="synth-actions">
          <button type="button" aria-expanded={expanded} onClick={onToggleExpand}>
            {expanded ? "收起详情" : "展开详情"}
          </button>
          <button type="button" disabled={mutating} onClick={onStartEdit}>
            <PencilIcon size={13} /> 编辑
          </button>
          <button type="button" disabled={mutating} onClick={onRequestDelete}>
            <TrashIcon size={13} /> 删除
          </button>
        </div>
      </div>

      <p className="synth-muted-note">{truncatePreview(sample.input) || "（空输入）"}</p>

      {expanded ? <SampleCardDetails sample={sample} /> : null}

      {editing && editDraft ? (
        <div className="synth-sample-editor" role="region" aria-label={`编辑样本 ${sample.id}`}>
          <p className="synth-muted-note">
            保存后将生成不可变的新版本 trace 文件（vNNN+1），不会覆盖历史版本。
          </p>
          <div className="synth-field">
            <label htmlFor={contentInputId}>输出内容 (content)</label>
            <textarea
              id={contentInputId}
              rows={4}
              disabled={mutating}
              value={editDraft.content}
              onChange={(event) => onEditDraftChange({ content: event.target.value })}
            />
          </div>
          <div className="synth-field">
            <label htmlFor={reasoningInputId}>思考链 (reasoningContent)</label>
            <textarea
              id={reasoningInputId}
              rows={3}
              disabled={mutating}
              value={editDraft.reasoningContent}
              onChange={(event) => onEditDraftChange({ reasoningContent: event.target.value })}
            />
          </div>
          <div className="synth-inline-controls">
            <div className="synth-field">
              <label htmlFor={verdictInputId}>判定 (verdict)</label>
              <select
                id={verdictInputId}
                disabled={mutating}
                value={editDraft.verdict}
                onChange={(event) => {
                  const val = event.target.value;
                  onEditDraftChange({ verdict: toVerdictDraft(val) });
                }}
              >
                <option value="">保持不变</option>
                <option value="pass">pass</option>
                <option value="fail">fail</option>
                <option value="skip">skip</option>
              </select>
            </div>
            <button type="button" className="primary-btn" disabled={mutating} onClick={onSaveEdit}>
              {mutating ? "保存中…" : "保存新版本"}
            </button>
            <button type="button" disabled={mutating} onClick={onCancelEdit}>
              取消编辑
            </button>
          </div>
        </div>
      ) : null}

      {confirmDelete ? (
        <div className="synth-confirm-card" role="region" aria-label={`确认删除样本 ${sample.id}`}>
          <p className="synth-muted-note">
            确认删除样本 <span className="mono">{sample.id}</span>？该操作将生成不可变的新版本 trace 文件（vNNN+1），旧版本仍保留。
          </p>
          <div className="synth-actions">
            <button
              type="button"
              className="primary-btn"
              disabled={mutating}
              onClick={onConfirmDelete}
            >
              {mutating ? "删除中…" : "确认删除"}
            </button>
            <button type="button" disabled={mutating} onClick={onCancelDelete}>
              取消
            </button>
          </div>
        </div>
      ) : null}
    </article>
  );
}

export type SampleWorkbenchProps = {
  uid: string;
  filters: SampleFilters;
  page: DistillSamplesResponse | null;
  loading: boolean;
  mutating: boolean;
  expandedId: string | null;
  editDraft: SampleEditDraft | null;
  deleteTargetId: string | null;
  onFilterChange: (patch: Partial<SampleFilters>) => void;
  onRefresh: () => void;
  onPageChange: (nextOffset: number) => void;
  onToggleExpand: (sampleId: string) => void;
  onStartEdit: (sample: DistillSample) => void;
  onEditDraftChange: (patch: Partial<SampleEditDraft>) => void;
  onSaveEdit: () => void;
  onCancelEdit: () => void;
  onRequestDelete: (sampleId: string) => void;
  onConfirmDelete: (sampleId: string) => void;
  onCancelDelete: () => void;
};

export function SampleWorkbenchSection(props: SampleWorkbenchProps) {
  const {
    uid,
    filters,
    page,
    loading,
    mutating,
    expandedId,
    editDraft,
    deleteTargetId,
    onFilterChange,
    onRefresh,
    onPageChange,
    onToggleExpand,
    onStartEdit,
    onEditDraftChange,
    onSaveEdit,
    onCancelEdit,
    onRequestDelete,
    onConfirmDelete,
    onCancelDelete,
  } = props;

  const samples = page?.samples ?? [];
  const total = page?.total ?? 0;
  const offset = page?.offset ?? 0;
  const limit = page?.limit ?? SAMPLES_PAGE_LIMIT;
  const canPrev = offset > 0;
  const canNext = offset + samples.length < total;

  return (
    <section className="synth-section" aria-label="样本精修工作台">
      <div className="synth-section-head">
        <h4>样本精修工作台</h4>
        <div className="synth-actions">
          {page?.traceFile ? <span className="synth-seed-id">{page.traceFile}</span> : null}
          <span className="synth-status-badge is-muted">共 {total} 条</span>
          <button type="button" disabled={loading || mutating} onClick={onRefresh}>
            <RefreshIcon size={13} /> 刷新样本
          </button>
        </div>
      </div>

      <div className="synth-filter-bar">
        <div className="synth-field">
          <label htmlFor={`synth-${uid}-filter-status`}>状态</label>
          <select
            id={`synth-${uid}-filter-status`}
            disabled={mutating}
            value={filters.status}
            onChange={(event) =>
              onFilterChange({ status: event.target.value as SampleFilters["status"] })
            }
          >
            {STATUS_FILTER_OPTIONS.map((opt) => (
              <option key={opt.value || "all"} value={opt.value}>
                {opt.label}
              </option>
            ))}
          </select>
        </div>
        <div className="synth-field">
          <label htmlFor={`synth-${uid}-filter-source`}>思考链来源</label>
          <select
            id={`synth-${uid}-filter-source`}
            disabled={mutating}
            value={filters.source}
            onChange={(event) =>
              onFilterChange({ source: event.target.value as SampleFilters["source"] })
            }
          >
            {SOURCE_FILTER_OPTIONS.map((opt) => (
              <option key={opt.value || "all"} value={opt.value}>
                {opt.label}
              </option>
            ))}
          </select>
        </div>
        <div className="synth-field">
          <label htmlFor={`synth-${uid}-filter-verdict`}>判定</label>
          <select
            id={`synth-${uid}-filter-verdict`}
            disabled={mutating}
            value={filters.verdict}
            onChange={(event) =>
              onFilterChange({ verdict: event.target.value as SampleFilters["verdict"] })
            }
          >
            {VERDICT_FILTER_OPTIONS.map((opt) => (
              <option key={opt.value || "all"} value={opt.value}>
                {opt.label}
              </option>
            ))}
          </select>
        </div>
      </div>

      {loading && !page ? (
        <p className="synth-muted-note">读取样本中…</p>
      ) : samples.length === 0 ? (
        <p className="synth-muted-note">当前筛选条件下没有样本。</p>
      ) : (
        <div className="synth-sample-list">
          {samples.map((sample) => (
            <SampleCard
              key={sample.id}
              uid={uid}
              sample={sample}
              expanded={expandedId === sample.id}
              editing={editDraft?.sampleId === sample.id}
              editDraft={editDraft?.sampleId === sample.id ? editDraft : null}
              confirmDelete={deleteTargetId === sample.id}
              mutating={mutating}
              onToggleExpand={() => onToggleExpand(sample.id)}
              onStartEdit={() => onStartEdit(sample)}
              onEditDraftChange={onEditDraftChange}
              onSaveEdit={onSaveEdit}
              onCancelEdit={onCancelEdit}
              onRequestDelete={() => onRequestDelete(sample.id)}
              onConfirmDelete={() => onConfirmDelete(sample.id)}
              onCancelDelete={onCancelDelete}
            />
          ))}
        </div>
      )}

      {total > 0 ? (
        <div className="synth-pagination">
          <span>
            显示 {offset + 1} - {offset + samples.length} / {total}
          </span>
          <div className="synth-actions">
            <button
              type="button"
              disabled={!canPrev || loading || mutating}
              onClick={() => onPageChange(Math.max(0, offset - limit))}
            >
              上一页
            </button>
            <button
              type="button"
              disabled={!canNext || loading || mutating}
              onClick={() => onPageChange(offset + limit)}
            >
              下一页
            </button>
          </div>
        </div>
      ) : null}
    </section>
  );
}
