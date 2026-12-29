import { FriendlyErrorBanner } from "../components/FriendlyErrorBanner";
import { CheckCircleIcon, PlusIcon, XCircleIcon } from "../components/Icons";
import type { ActiveView } from "../components/TopBar";
import type {
  DistillPlan,
  DistillStatus,
  DistillTrace,
  Job,
  ProjectDeployResult,
  ProjectDetail,
  ProjectSummary,
  Spec,
  Target,
} from "../lib/api";
import { detectUnpricedWarning } from "../lib/domain_ui";
import { formatDistillCost } from "../lib/format";
import {
  LOCAL_TARGET,
  findTargetJobId,
  formatDuration,
  formatEfficiency,
  formatRuntime,
  paramsText,
  resolveTopErrorActions,
  type TrainConflictState,
} from "./appHelpers";

export type TargetsNavCardProps = {
  targetCount: number;
  onOpenTargets: () => void;
};

export function TargetsNavCard({ targetCount, onOpenTargets }: TargetsNavCardProps) {
  const countText =
    targetCount > 0 ? `已登记 ${targetCount} 台远端算力。` : "尚未登记远端算力。";
  return (
    <section className="card">
      <h3>算力与云卡</h3>
      <p className="muted small">
        {countText}SSH 解析、免密引导、主机指纹确认与远端 agent 管理已独立为专门视图。
      </p>
      <div className="row-actions">
        <button type="button" onClick={onOpenTargets}>
          去算力与云卡配置
        </button>
      </div>
    </section>
  );
}

export type TargetPickerProps = {
  targets: Target[];
  deployPick: string;
  onSelectTarget: (target: string) => void;
};

export function TargetPicker({ targets, deployPick, onSelectTarget }: TargetPickerProps) {
  if (targets.length === 0) return null;
  return (
    <div className="chips" role="group" aria-label="选择运行目标">
      <button
        className={`chip ${deployPick === LOCAL_TARGET ? "active" : ""}`}
        onClick={() => onSelectTarget(LOCAL_TARGET)}
      >
        本机
      </button>
      {targets.map((target) => (
        <button
          key={target.alias}
          className={`chip ${deployPick === target.alias ? "active" : ""}`}
          onClick={() => onSelectTarget(target.alias)}
        >
          {target.alias}
        </button>
      ))}
    </div>
  );
}

export type DeployFeedbackProps = {
  deployResult: ProjectDeployResult | null;
  isSimple: boolean;
};

export function DeployFeedback({ deployResult, isSimple }: DeployFeedbackProps) {
  if (!deployResult) return null;
  if (!deployResult.accepted) {
    return (
      <div className="notice error">
        <p className="small">
          预检未过（{deployResult.status}）：{deployResult.detail}
        </p>
        <ul className="errors">
          {deployResult.checks.map((check) => (
            <li key={check.code}>
              <span className="mono">{check.code}</span>{" "}
              {check.ok === false ? (
                <XCircleIcon size={14} className="check-icon-bad" />
              ) : check.ok === true ? (
                <CheckCircleIcon size={14} className="check-icon-ok" />
              ) : (
                "—"
              )}{" "}
              {check.message}
            </li>
          ))}
        </ul>
      </div>
    );
  }
  return (
    <p className="banner">
      已派发任务 {deployResult.jobId}
      {deployResult.replayed ? "（同键重放）" : ""}；进度见任务列表。
      {!isSimple && deployResult.cli ? ` 等价 CLI：${deployResult.cli}` : ""}
    </p>
  );
}

export type BasicInfoCardProps = {
  summary: ProjectSummary;
  spec: Spec | null;
};

export function BasicInfoCard({ summary, spec }: BasicInfoCardProps) {
  const step = spec?.training.steps[0] ?? null;
  return (
    <section className="card">
      <h3>基本信息</h3>
      <dl className="kv">
        <dt>模型</dt>
        <dd className="mono">{spec?.model.id || "—"}</dd>
        <dt>训练</dt>
        <dd>
          {step ? `${step.task} / ${step.method}${step.precision ? ` / ${step.precision}` : ""}` : "—"}
        </dd>
        <dt>后端</dt>
        <dd className="mono">{step?.backend ?? "—"}</dd>
        <dt>LoRA</dt>
        <dd className="mono">
          {step?.lora
            ? `rank=${step.lora.rank} · alpha=${step.lora.alpha} · ${step.lora.target_modules}`
            : "—"}
        </dd>
        <dt>效率开关</dt>
        <dd className="mono">{formatEfficiency(spec?.training.efficiency)}</dd>
        <dt>目标硬件</dt>
        <dd className="mono">{spec?.training.target ?? "本机"}</dd>
        <dt>运行环境</dt>
        <dd className="mono">{formatRuntime(spec)}</dd>
        <dt>版本</dt>
        <dd className="mono">{summary.version ?? "—"}</dd>
        <dt>目标</dt>
        <dd>{summary.goal ?? "—"}</dd>
        <dt>apiVersion</dt>
        <dd className="mono">{spec?.apiVersion || "—"}</dd>
      </dl>
    </section>
  );
}

export type PipelineCardProps = {
  pipeline: Spec["data"]["pipeline"];
};

export function PipelineCard({ pipeline }: PipelineCardProps) {
  return (
    <section className="card">
      <h3>数据管线</h3>
      {pipeline.length === 0 ? (
        <p className="muted">未配置管线。</p>
      ) : (
        <div className="chips">
          {pipeline.map((item) => (
            <span className="chip" key={item.id}>
              {item.id}
              {paramsText(item.params) ? (
                <span className="muted"> · {paramsText(item.params)}</span>
              ) : null}
            </span>
          ))}
        </div>
      )}
    </section>
  );
}

export type DistillCardProps = {
  projectName: string;
  distill: DistillStatus | null;
  distillPlan: DistillPlan | null;
  distillTraces: DistillTrace[];
  traceSource: string;
  distillBusy: boolean;
  onEstimate: () => void;
  onRun: () => void;
  onTraceSourceChange: (source: string) => void;
};

export function DistillCard({
  projectName,
  distill,
  distillPlan,
  distillTraces,
  traceSource,
  distillBusy,
  onEstimate,
  onRun,
  onTraceSourceChange,
}: DistillCardProps) {
  const planWarning = distillPlan
    ? detectUnpricedWarning(distillPlan)
    : distill
      ? detectUnpricedWarning({
          unpriced: distill.hasUnpriced,
          judgePriceUnverified: distill.judgePriceUnverified,
          unpricedCurrencies: distill.unpricedCurrencies,
          warnings: distill.warnings,
        })
      : null;
  return (
    <section className="card">
      <h3>蒸馏</h3>
      {!distill ? (
        <p className="muted">读取中…</p>
      ) : (
        <>
          <p className="muted">
            样本 {distill.samples} · 完成 {distill.done} · 失败 {distill.failed} · 缓存{" "}
            {distill.cached} · 截断 {distill.truncated} · 花费{" "}
            {formatDistillCost(distill.spend, distill.currency, distill.costsByCurrency)}
            {distill.traceFile ? ` · ${distill.traceFile}` : ""}
          </p>
          <div className="actions">
            <div className="action">
              <button onClick={onEstimate} disabled={distillBusy}>
                预估成本
              </button>
              <code className="cli">ftflow distill plan {projectName}</code>
            </div>
            <div className="action">
              <button onClick={onRun} disabled={distillBusy}>
                开始合成
              </button>
              <code className="cli">ftflow distill run {projectName}</code>
            </div>
          </div>
          {distillPlan ? (
            <p className="banner">
              预计 {distillPlan.samples} 条：输入 {distillPlan.tokensIn} / 输出{" "}
              {distillPlan.tokensOut} token，合计{" "}
              {formatDistillCost(
                distillPlan.totalCost,
                distillPlan.currency,
                distillPlan.costsByCurrency,
              )}
              {distillPlan.assumptions.length > 0
                ? `（${distillPlan.assumptions.join("；")}）`
                : ""}
            </p>
          ) : null}
          {planWarning ? (
            <p className="banner" role="status">
              {planWarning}
            </p>
          ) : null}
          <div className="chips">
            {["", "raw", "summary", "none"].map((source) => (
              <button
                key={source || "all"}
                className={`chip ${traceSource === source ? "active" : ""}`}
                onClick={() => onTraceSourceChange(source)}
              >
                {source || "全部"}
              </button>
            ))}
          </div>
          {distillTraces.length === 0 ? (
            <p className="muted">还没有 trace；跑一次合成后会出现在这里。</p>
          ) : (
            <div className="table-scroll">
              <table>
                <thead>
                  <tr>
                    <th>状态</th>
                    <th>来源</th>
                    <th>输入</th>
                    <th>token 入/出</th>
                    <th>耗时</th>
                  </tr>
                </thead>
                <tbody>
                  {distillTraces.map((row) => (
                    <tr key={row.id}>
                      <td>{row.status}</td>
                      <td className="mono">{row.traceSource}</td>
                      <td className="trace-input">{row.input}</td>
                      <td className="mono">
                        {row.tokensIn}/{row.tokensOut}
                      </td>
                      <td className="mono">{formatDuration(row.elapsedMs / 1000)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </>
      )}
    </section>
  );
}

export type SpecValidationCardProps = {
  detail: ProjectDetail | null;
  selected: string | null;
};

export function SpecValidationCard({ detail, selected }: SpecValidationCardProps) {
  return (
    <section className="card">
      <h3>Spec 校验</h3>
      {!detail || detail.name !== selected ? (
        <p className="muted">读取中…</p>
      ) : detail.valid ? (
        <p style={{ color: "var(--ok)", margin: 0 }}>通过</p>
      ) : (
        <ul className="errors">
          {detail.errors.map((item) => (
            <li key={`${item.loc}:${item.message}`}>
              <span className="mono">{item.loc}</span> — {item.message}
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}

export type TrainConflictBannerProps = {
  trainConflict: TrainConflictState | null;
  stoppingPlayground: boolean;
  busy: string | null;
  pipelineActive: boolean;
  onStopAndRetry: () => void;
  onDismiss: () => void;
};

export function TrainConflictBanner({
  trainConflict,
  stoppingPlayground,
  busy,
  pipelineActive,
  onStopAndRetry,
  onDismiss,
}: TrainConflictBannerProps) {
  if (!trainConflict) return null;
  return (
    <div className="notice error">
      <p className="small">
        <strong>显存或工程正被占用（码 17）：</strong>
        {trainConflict.detail}
      </p>
      <p className="small muted">
        {trainConflict.hint ??
          "如果当前正在运行在线试聊（Playground），请点击下方按钮显式停止试聊释放显存后再启动训练。"}
      </p>
      <div className="row-actions">
        <button
          type="button"
          className="primary-btn"
          disabled={stoppingPlayground || busy !== null || pipelineActive}
          onClick={onStopAndRetry}
        >
          {stoppingPlayground ? "正在停止试聊…" : "停止在线试聊并重试训练"}
        </button>
        <button
          type="button"
          disabled={stoppingPlayground}
          onClick={onDismiss}
        >
          关闭提示
        </button>
      </div>
    </div>
  );
}

export type EmptyStateProps = {
  projectCount: number;
  targetCount: number;
  isSimple: boolean;
  devToolsOpen: boolean;
  onToggleDevTools: (open: boolean) => void;
  onNewProject: () => void;
  onNavigate: (next: ActiveView) => void;
};

export function EmptyState({
  projectCount,
  targetCount,
  isSimple,
  devToolsOpen,
  onToggleDevTools,
  onNewProject,
  onNavigate,
}: EmptyStateProps) {
  return (
    <>
      <div className="empty empty-cta">
        <h2 className="empty-title">
          {projectCount === 0 ? "开始你的第一个模型微调任务" : "请选择一个微调工程"}
        </h2>
        <p className="muted">
          {projectCount === 0
            ? "无需命令行：准备本地数据 → 选型推荐配置 → 启动训练与监控 → 评测验证与导出使用。"
            : "从左侧选择一个已有工程，或点击下方新建一个微调任务。"}
        </p>
        <div className="row-actions empty-actions">
          <button
            type="button"
            className="primary-btn cta-btn"
            onClick={onNewProject}
          >
            <PlusIcon size={14} />
            <span>新建微调任务</span>
          </button>
          <button type="button" onClick={() => onNavigate("chat")}>
            进入 AI 助手
          </button>
          <button type="button" onClick={() => onNavigate("home")}>
            返回首页试用示例
          </button>
        </div>
        {!isSimple ? (
          <p className="banner">
            开发者模式等价 CLI：<code className="cli">ftflow new &lt;name&gt;</code>
          </p>
        ) : null}
      </div>
      {isSimple ? (
        <details
          className="card dev-tools"
          open={devToolsOpen}
          onToggle={(event) => onToggleDevTools(event.currentTarget.open)}
        >
          <summary className="dev-tools-summary">开发者工具（远程服务器配置）</summary>
          {devToolsOpen ? (
            <div className="dev-tools-body">
              <p className="muted small">
                {targetCount > 0
                  ? `已登记 ${targetCount} 台远端算力。`
                  : "尚未登记远端算力。"}{" "}
                SSH 解析、免密引导、指纹确认与远端 agent 管理已迁移至独立视图。
              </p>
              <div className="row-actions">
                <button type="button" onClick={() => onNavigate("targets")}>
                  去算力与云卡配置
                </button>
              </div>
            </div>
          ) : null}
        </details>
      ) : null}
    </>
  );
}

export type TopFeedbackProps = {
  view: ActiveView;
  selected: string | null;
  jobs: Job[];
  error: unknown;
  notice: string | null;
  onNavigate: (next: ActiveView) => void;
  onJumpToLogs?: (jobId: string) => void;
  onJumpDataFix?: () => void;
  onDismissError: () => void;
};

export function TopFeedback({
  view,
  selected,
  jobs,
  error,
  notice,
  onNavigate,
  onJumpToLogs,
  onJumpDataFix,
  onDismissError,
}: TopFeedbackProps) {
  const latestJobId = view === "workspace" && selected ? findTargetJobId(jobs) : null;
  const errActions = resolveTopErrorActions(error, {
    latestJobId,
    onNavigate,
    onJumpToLogs: selected ? onJumpToLogs : undefined,
    onJumpDataFix: selected ? onJumpDataFix : undefined,
  });
  return (
    <>
      {error !== null ? (
        <FriendlyErrorBanner
          error={error}
          className="error-toast"
          actionLabel={errActions.actionLabel}
          onAction={errActions.onAction}
          secondaryActionLabel={errActions.secondaryActionLabel}
          onSecondaryAction={errActions.onSecondaryAction}
          onDismiss={onDismissError}
        />
      ) : null}
      {notice ? <p className="banner banner-ok">{notice}</p> : null}
    </>
  );
}
