/** 阶段 2：合成成本预估、执行进度与蒸馏报告组件。 */

import { useMemo } from "react";
import type { DistillPlan, DistillReportResponse, DistillStatus, Job } from "../../lib/api";
import { detectUnpricedWarning } from "../../lib/domain_ui";
import { formatDistillCost } from "../../lib/format";
import type { DistillProgress } from "../../lib/validation";
import { AlertTriangleIcon, PlayIcon } from "../Icons";
import {
  ACTIVE_JOB_STATUSES,
  MAX_CONCURRENCY,
  MIN_CONCURRENCY,
  PROGRESS_PERCENT_MAX,
  PROGRESS_PERCENT_MIN,
  clampPercent,
  formatBreakdownText,
  needsPlanApproval,
  parseReportSummary,
} from "./synthShared";

export function DistillPlanCard({ plan, simpleMode }: { plan: DistillPlan; simpleMode: boolean }) {
  const warningText = detectUnpricedWarning(plan);
  const teacherText = formatBreakdownText(plan.teacherCostsByCurrency, plan.unpriced === true);
  const judgeText = formatBreakdownText(
    plan.judgeCostsByCurrency,
    plan.judgePriceUnverified === true,
  );
  const totalText = formatDistillCost(plan.totalCost, plan.currency, plan.costsByCurrency);

  return (
    <div className="synth-plan-card" role="region" aria-label="蒸馏成本预估">
      <div className="synth-section-head">
        <strong>成本预估（{plan.samples} 条种子）</strong>
        <span className={plan.hasBudget === false ? "synth-status-badge is-warn" : "synth-status-badge is-muted"}>
          {plan.hasBudget === false ? "未配置预算上限" : "已按配置核算"}
        </span>
      </div>

      {warningText ? (
        <div className="synth-warning-banner" role="alert">
          <AlertTriangleIcon size={14} /> {warningText}
        </div>
      ) : null}

      <div className="synth-plan-costs">
        <div className="synth-cost-item">
          <span className="muted small">教师费用（分币种）</span>
          <strong className="mono">{teacherText}</strong>
          <span className="muted small">
            单条 token：入 {plan.tokensIn} / 出 {plan.tokensOut}
          </span>
        </div>
        <div className="synth-cost-item">
          <span className="muted small">评委费用（分币种）</span>
          <strong className="mono">{judgeText}</strong>
          <span className="muted small">
            单条 Judge token：入 {plan.judgeTokensInPerSample ?? 0} / 出{" "}
            {plan.judgeTokensOutPerSample ?? 0}
          </span>
        </div>
        <div className="synth-cost-item">
          <span className="muted small">合计口径（不混算多币种）</span>
          <strong className="mono">{totalText}</strong>
          <span className="muted small">
            单价来源：{plan.priceSource || "—"}
            {plan.priceVerifiedOn ? `（核对 ${plan.priceVerifiedOn}）` : ""}
          </span>
        </div>
      </div>

      {plan.assumptions.length > 0 ? (
        <div className="synth-muted-note">
          假设：{plan.assumptions.join("；")}
        </div>
      ) : null}

      {!simpleMode && plan.cli ? (
        <p className="synth-muted-note">
          等价 CLI：<code className="cli">{plan.cli}</code>
        </p>
      ) : null}
    </div>
  );
}

export function DistillProgressBox(props: {
  job: Job | null;
  progress: DistillProgress | null;
  streamError: string | null;
  onOpenLog?: (jobId: string) => void;
}) {
  const { job, progress, streamError, onOpenLog } = props;
  if (!job) return null;
  const percent = progress ? clampPercent(progress) : PROGRESS_PERCENT_MIN;
  const active = ACTIVE_JOB_STATUSES.has(job.status);

  return (
    <div className="synth-progress-box" role="region" aria-label="合成任务进度">
      <div className="synth-section-head">
        <div className="synth-actions">
          <strong>任务 {job.id}</strong>
          <span className={active ? "synth-status-badge is-warn" : "synth-status-badge is-muted"}>
            {job.status}
          </span>
        </div>
        {onOpenLog ? (
          <button type="button" onClick={() => onOpenLog(job.id)}>
            查看日志
          </button>
        ) : null}
      </div>

      {progress ? (
        <>
          <div
            className="synth-progress-bar"
            role="progressbar"
            aria-label="合成任务进度"
            aria-valuenow={percent}
            aria-valuemin={PROGRESS_PERCENT_MIN}
            aria-valuemax={PROGRESS_PERCENT_MAX}
          >
            <div className="synth-progress-fill" style={{ width: `${percent}%` }} />
          </div>
          <div className="synth-progress-meta">
            <span>
              进度：{progress.completed} / {progress.total}（{percent}%）
            </span>
            <span>
              完成 {progress.done} · 失败 {progress.failed} · 缓存 {progress.cached}
            </span>
          </div>
        </>
      ) : active ? (
        <p className="synth-muted-note">任务运行中，等待日志输出进度…</p>
      ) : null}

      {streamError ? (
        <div className="synth-warning-banner" role="alert">
          {streamError}
        </div>
      ) : null}
    </div>
  );
}

export function DistillReportCard({
  status,
  reportResp,
  simpleMode,
}: {
  status: DistillStatus | null;
  reportResp: DistillReportResponse | null;
  simpleMode: boolean;
}) {
  const summary = useMemo(() => parseReportSummary(reportResp), [reportResp]);
  const statusCostText = status
    ? formatDistillCost(status.spend, status.currency, status.costsByCurrency)
    : "—";
  const reportCostText = summary
    ? formatDistillCost(summary.cost, summary.currency, summary.costsByCurrency)
    : statusCostText;
  const judgeTokensIn = summary?.judgeTokensIn ?? status?.judgeTokensIn ?? 0;
  const judgeTokensOut = summary?.judgeTokensOut ?? status?.judgeTokensOut ?? 0;
  const hasUnpriced = status?.hasUnpriced ?? summary?.hasUnpriced;
  const judgePriceUnverified = status?.judgePriceUnverified ?? summary?.judgePriceUnverified;
  const warningText = detectUnpricedWarning({
    unpriced: hasUnpriced,
    judgePriceUnverified,
    unpricedCurrencies: summary?.unpricedCurrencies.length
      ? summary.unpricedCurrencies
      : status?.unpricedCurrencies,
    warnings: summary?.warnings.length ? summary.warnings : status?.warnings,
  });

  if (!status && !reportResp?.present) return null;

  return (
    <div className="synth-plan-card" role="region" aria-label="蒸馏报告摘要">
      <div className="synth-section-head">
        <strong>当前汇总与报告</strong>
        {status?.traceFile ? <span className="synth-seed-id">{status.traceFile}</span> : null}
      </div>

      {warningText ? (
        <div className="synth-warning-banner" role="status">
          <AlertTriangleIcon size={14} /> {warningText}
        </div>
      ) : null}

      <div className="chips">
        {status ? (
          <>
            <span className="chip">样本 {status.samples}</span>
            <span className="chip">完成 {status.done}</span>
            <span className="chip">失败 {status.failed}</span>
            <span className="chip">缓存 {status.cached}</span>
          </>
        ) : null}
        <span className="chip">花费：{reportCostText}</span>
        <span className="chip">Judge Token：入 {judgeTokensIn} / 出 {judgeTokensOut}</span>
        {summary?.passRate !== null && summary?.passRate !== undefined ? (
          <span className="chip">通过率：{summary.passRate}</span>
        ) : null}
      </div>

      {!simpleMode && summary ? (
        <div className="synth-muted-note">
          教师分项：{formatBreakdownText(summary.teacherCostsByCurrency, hasUnpriced === true)} ·
          评委分项：{formatBreakdownText(summary.judgeCostsByCurrency, judgePriceUnverified === true)}
          {summary.degraded !== null ? ` · 无思考链 ${summary.degraded}` : ""}
          {summary.truncated !== null ? ` · 截断 ${summary.truncated}` : ""}
        </div>
      ) : null}

      {reportResp?.present && reportResp.markdown ? (
        <details>
          <summary>查看报告全文（Markdown 原文）</summary>
          <pre className="synth-report-box">{reportResp.markdown}</pre>
        </details>
      ) : null}
    </div>
  );
}

export type Stage2RunSectionProps = {
  uid: string;
  simpleMode: boolean;
  limitText: string;
  concurrencyText: string;
  tokensText: string;
  approve: boolean;
  plan: DistillPlan | null;
  status: DistillStatus | null;
  reportResp: DistillReportResponse | null;
  planning: boolean;
  starting: boolean;
  displayJob: Job | null;
  progress: DistillProgress | null;
  logStreamError: string | null;
  onLimitChange: (next: string) => void;
  onConcurrencyChange: (next: string) => void;
  onTokensChange: (next: string) => void;
  onApproveChange: (next: boolean) => void;
  onEstimateCost: () => void;
  onStartDistill: () => void;
  onOpenLog?: (jobId: string) => void;
};

export function Stage2RunSection(props: Stage2RunSectionProps) {
  const {
    uid,
    simpleMode,
    limitText,
    concurrencyText,
    tokensText,
    approve,
    plan,
    status,
    reportResp,
    planning,
    starting,
    displayJob,
    progress,
    logStreamError,
    onLimitChange,
    onConcurrencyChange,
    onTokensChange,
    onApproveChange,
    onEstimateCost,
    onStartDistill,
    onOpenLog,
  } = props;

  const planNeedsApproval = needsPlanApproval(plan);
  const startBlockedByApproval = planNeedsApproval && !approve;
  const stage2Busy = planning || starting;

  return (
    <section className="synth-section" aria-label="阶段 2：合成执行与报告">
      <div className="synth-section-head">
        <h4>阶段 2：合成执行与报告</h4>
        <a href={`#step-2`}>前往模型与预算配置（第 2 步）</a>
      </div>

      <p className="synth-muted-note">
        教师模型、API 密钥与预算上限请在项目配置或上方第 2 步中维护；启动前建议先预估成本。
      </p>

      <div className="synth-inline-controls">
        <div className="synth-field">
          <label htmlFor={`synth-${uid}-limit`}>目标条数（留空跑全部）</label>
          <input
            id={`synth-${uid}-limit`}
            type="number"
            min={1}
            step={1}
            disabled={stage2Busy}
            value={limitText}
            onChange={(event) => onLimitChange(event.target.value)}
            placeholder="全部"
          />
        </div>
        <div className="synth-field">
          <label htmlFor={`synth-${uid}-concurrency`}>并发数（{MIN_CONCURRENCY}..{MAX_CONCURRENCY}）</label>
          <input
            id={`synth-${uid}-concurrency`}
            type="number"
            min={MIN_CONCURRENCY}
            max={MAX_CONCURRENCY}
            step={1}
            disabled={stage2Busy}
            value={concurrencyText}
            onChange={(event) => onConcurrencyChange(event.target.value)}
          />
        </div>
        {!simpleMode ? (
          <div className="synth-field">
            <label htmlFor={`synth-${uid}-tokens`}>预估单条 Token</label>
            <input
              id={`synth-${uid}-tokens`}
              type="number"
              min={1}
              step={1}
              disabled={stage2Busy}
              value={tokensText}
              onChange={(event) => onTokensChange(event.target.value)}
            />
          </div>
        ) : null}
        <button type="button" disabled={stage2Busy} onClick={onEstimateCost}>
          {planning ? "预估中…" : "预估成本"}
        </button>
        <button
          type="button"
          className="primary-btn"
          disabled={stage2Busy || startBlockedByApproval}
          onClick={onStartDistill}
        >
          <PlayIcon size={14} /> {starting ? "正在启动…" : "确认并开始合成"}
        </button>
      </div>

      {planNeedsApproval ? (
        <div className="synth-confirm-card" role="region" aria-label="R4 费用与预算显式确认">
          <label className="synth-checkbox-row">
            <input
              type="checkbox"
              disabled={stage2Busy}
              checked={approve}
              onChange={(event) => onApproveChange(event.target.checked)}
            />
            <span>
              <strong>R4 显式批准：</strong>
              当前存在未核价教师、未核价评委或未设置预算上限，我已了解费用风险并批准本次合成任务。
            </span>
          </label>
        </div>
      ) : (
        <label className="synth-checkbox-row">
          <input
            type="checkbox"
            disabled={stage2Busy}
            checked={approve}
            onChange={(event) => onApproveChange(event.target.checked)}
          />
          <span>显式批准本次合成调用（R4 审批选项）</span>
        </label>
      )}

      {plan ? <DistillPlanCard plan={plan} simpleMode={simpleMode} /> : null}

      <DistillProgressBox
        job={displayJob}
        progress={progress}
        streamError={logStreamError}
        onOpenLog={onOpenLog}
      />

      <DistillReportCard status={status} reportResp={reportResp} simpleMode={simpleMode} />
    </section>
  );
}
