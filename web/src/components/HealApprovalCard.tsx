import { useCallback, useEffect, useRef, useState } from "react";
import {
  ApiError,
  decideHeal,
  newIdempotencyKey,
  type HealDecisionPayload,
  type HealDecisionResult,
  type RecoveryFix,
  type RecoveryOption,
  type RecoveryPending,
  type RecoveryState,
  type RerunError,
} from "../lib/api";
import { formatDownloadSize } from "../lib/m1d_helpers";
import { FriendlyErrorBanner } from "./FriendlyErrorBanner";
import { AlertTriangleIcon, CheckCircleIcon, InfoIcon, XIcon } from "./Icons";

export type HealApprovalCardProps = {
  projectName: string;
  jobId: string;
  token: string;
  recovery: RecoveryState;
  onDecided: (result: HealDecisionResult) => void;
  onError: (error: unknown) => void;
  onOpenLogs?: () => void;
};

type IdemEntry = { sig: string; key: string };

type HealAction = "apply" | "rerun" | "reject";

const WHITELIST_FIELDS = new Set(["batch_size", "grad_accum", "cutoff_len"]);
const MIN_WHITELIST_CUTOFF_LEN = 256;
const NEW_RUN_WARNING = "按 R8/R9 不可续训旧 checkpoint，须新建 exp-NNN+1 运行";

function fixesRequireNewRun(fixes: RecoveryFix[]): boolean {
  return fixes.some(
    (fix) =>
      !WHITELIST_FIELDS.has(fix.field) ||
      (fix.field === "cutoff_len" &&
        typeof fix.after === "number" &&
        fix.after < MIN_WHITELIST_CUTOFF_LEN),
  );
}

function optionRequiresNewRun(option: RecoveryOption): boolean {
  if (option.requires_new_run) return true;
  return fixesRequireNewRun(option.fixes);
}

function shouldShowDownloadBadge(option: RecoveryOption): boolean {
  return (
    option.id === "switch_model" ||
    (option.download_gb !== undefined && option.download_gb !== null) ||
    (option.cached !== undefined && option.cached !== null)
  );
}

function buildDecisionSignature(
  projectName: string,
  jobId: string,
  payload: HealDecisionPayload,
): string {
  return JSON.stringify([
    projectName,
    jobId,
    payload.approved,
    payload.option_id ?? "",
    payload.rerun === true,
    payload.note ?? "",
  ]);
}

function EvidenceList({ evidence }: { evidence: string[] }) {
  if (evidence.length === 0) return null;
  return (
    <div className="heal-evidence" aria-label="故障证据列表">
      {evidence.map((line, index) => (
        <div key={`${index}:${line}`}>{line}</div>
      ))}
    </div>
  );
}

function FixSummaryList({ fixes }: { fixes: RecoveryFix[] }) {
  if (fixes.length === 0) return null;
  return (
    <ul className="heal-option-fixes">
      {fixes.map((fix, index) => (
        <li key={`${fix.field}:${index}`}>
          <span className="mono">{fix.field}</span>：{String(fix.before)} → {String(fix.after)}
          {fix.reason ? `（${fix.reason}）` : ""}
        </li>
      ))}
    </ul>
  );
}

type OptionCardProps = {
  option: RecoveryOption;
  selected: boolean;
  disabled: boolean;
  radioName: string;
  onSelect: (optionId: string) => void;
};

function OptionCard({ option, selected, disabled, radioName, onSelect }: OptionCardProps) {
  const needsNewRun = optionRequiresNewRun(option);
  const showDownload = shouldShowDownloadBadge(option);
  const isCached = option.cached === true || option.download_gb === 0;
  return (
    <label className={`heal-option${selected ? " selected" : ""}`}>
      <div className="heal-option-head">
        <input
          type="radio"
          name={radioName}
          value={option.id}
          checked={selected}
          disabled={disabled}
          onChange={() => onSelect(option.id)}
        />
        <span>{option.label}</span>
        <span className="heal-option-badges">
          {option.id === "switch_model" ? <span className="badge">切换模型</span> : null}
          {showDownload ? (
            <span className={isCached ? "badge ok-soft" : "badge warn"}>
              {formatDownloadSize(option.download_gb ?? null, option.cached)}
            </span>
          ) : null}
          {needsNewRun ? <span className="badge warn">新建运行</span> : null}
        </span>
      </div>
      {option.description ? <p className="heal-option-desc">{option.description}</p> : null}
      <FixSummaryList fixes={option.fixes} />
      {needsNewRun ? (
        <p className="heal-new-run-note">
          <AlertTriangleIcon size={14} /> {NEW_RUN_WARNING}
        </p>
      ) : null}
    </label>
  );
}

function DismissResultButton({ onDismiss }: { onDismiss?: () => void }) {
  if (!onDismiss) return null;
  return (
    <button
      type="button"
      className="friendly-error-dismiss"
      aria-label="关闭审批结果提示"
      onClick={onDismiss}
    >
      <XIcon size={14} />
    </button>
  );
}

function HealRerunErrorBanner({ error, onDismiss }: { error: RerunError; onDismiss?: () => void }) {
  return (
    <div className="notice error heal-result-banner" role="alert">
      <div className="friendly-error-head">
        <AlertTriangleIcon size={16} />
        <p className="friendly-error-title">配置已应用，但自动重跑失败（码 {error.code}）</p>
        <DismissResultButton onDismiss={onDismiss} />
      </div>
      <p className="small">自愈配置修改已落盘保留（未回滚）；重跑失败原因：{error.message}</p>
      {error.hint ? <p className="small muted">提示：{error.hint}</p> : null}
    </div>
  );
}

function HealOutcomeBanner({ result, onDismiss }: HealResultBannerProps) {
  const rejected = result.decision === false || result.action === "heal_rejected";
  const text = rejected
    ? "已驳回本次自愈方案，未修改配置。"
    : result.rerun_job
      ? `配置已应用并已启动新任务 ${result.rerun_job.id}。`
      : "自愈配置已应用（未自动启动新任务）。";
  return (
    <div className={`banner heal-result-banner${rejected ? "" : " banner-ok"}`} role="status">
      <div className="monitor-head-group">
        {rejected ? <InfoIcon size={15} /> : <CheckCircleIcon size={15} />}
        <span>{text}</span>
        {result.requires_new_run && !rejected ? (
          <span className="small muted">（{NEW_RUN_WARNING}）</span>
        ) : null}
        <span className="spacer" />
        <DismissResultButton onDismiss={onDismiss} />
      </div>
    </div>
  );
}

export type HealResultBannerProps = {
  result: HealDecisionResult;
  onDismiss?: () => void;
};

/** 审批结果提示：若 rerun_error 存在，明确提示配置已应用但重跑未启动。 */
export function HealResultBanner({ result, onDismiss }: HealResultBannerProps) {
  if (result.rerun_error) {
    return <HealRerunErrorBanner error={result.rerun_error} onDismiss={onDismiss} />;
  }
  return <HealOutcomeBanner result={result} onDismiss={onDismiss} />;
}

type DecisionHookConfig = {
  projectName: string;
  jobId: string;
  token: string;
  onDecided: (result: HealDecisionResult) => void;
  onError: (error: unknown) => void;
};

type DecisionRefs = {
  mountedRef: { current: boolean };
  busyRef: { current: boolean };
  epochRef: { current: number };
  idemRef: { current: IdemEntry | null };
  onDecidedRef: { current: (result: HealDecisionResult) => void };
  onErrorRef: { current: (error: unknown) => void };
};

type DecisionSetters = {
  setBusy: (value: boolean) => void;
  setBusyAction: (value: HealAction | null) => void;
  setLocalError: (error: unknown) => void;
  setLocalResult: (result: HealDecisionResult | null) => void;
};

function resolveHealAction(payload: HealDecisionPayload): HealAction {
  if (!payload.approved) return "reject";
  return payload.rerun ? "rerun" : "apply";
}

async function submitHealRequest(
  target: { projectName: string; jobId: string; token: string },
  payload: HealDecisionPayload,
  refs: DecisionRefs,
  setters: DecisionSetters,
): Promise<void> {
  if (refs.busyRef.current) return;
  const safePayload: HealDecisionPayload = {
    ...payload,
    rerun: payload.approved ? payload.rerun === true : false,
  };
  const sig = buildDecisionSignature(target.projectName, target.jobId, safePayload);
  const key =
    refs.idemRef.current?.sig === sig ? refs.idemRef.current.key : newIdempotencyKey();
  refs.idemRef.current = { sig, key };
  const reqEpoch = refs.epochRef.current;
  refs.busyRef.current = true;
  setters.setBusy(true);
  setters.setBusyAction(resolveHealAction(safePayload));
  setters.setLocalError(null);
  try {
    const result = await decideHeal(target.projectName, target.jobId, safePayload, target.token, key);
    if (refs.idemRef.current?.sig === sig) refs.idemRef.current = null;
    if (!refs.mountedRef.current || reqEpoch !== refs.epochRef.current) return;
    setters.setLocalResult(result);
    refs.onDecidedRef.current(result);
  } catch (caught) {
    if (caught instanceof ApiError && caught.status === 401) {
      refs.onErrorRef.current(caught);
      return;
    }
    if (!refs.mountedRef.current || reqEpoch !== refs.epochRef.current) return;
    setters.setLocalError(caught);
    refs.onErrorRef.current(caught);
  } finally {
    if (refs.mountedRef.current && reqEpoch === refs.epochRef.current) {
      refs.busyRef.current = false;
      setters.setBusy(false);
      setters.setBusyAction(null);
    }
  }
}

function useHealDecision(config: DecisionHookConfig) {
  const { projectName, jobId, token, onDecided, onError } = config;
  const [busy, setBusy] = useState(false);
  const [busyAction, setBusyAction] = useState<HealAction | null>(null);
  const [localError, setLocalError] = useState<unknown>(null);
  const [localResult, setLocalResult] = useState<HealDecisionResult | null>(null);
  const mountedRef = useRef(true);
  const busyRef = useRef(false);
  const epochRef = useRef(0);
  const idemRef = useRef<IdemEntry | null>(null);
  const onDecidedRef = useRef(onDecided);
  const onErrorRef = useRef(onError);
  onDecidedRef.current = onDecided;
  onErrorRef.current = onError;

  useEffect(() => {
    mountedRef.current = true;
    epochRef.current += 1;
    return () => {
      mountedRef.current = false;
      epochRef.current += 1;
      idemRef.current = null;
      busyRef.current = false;
      setBusy(false);
      setBusyAction(null);
    };
  }, [projectName, jobId, token]);

  const submit = useCallback(
    (payload: HealDecisionPayload) =>
      submitHealRequest(
        { projectName, jobId, token },
        payload,
        { mountedRef, busyRef, epochRef, idemRef, onDecidedRef, onErrorRef },
        { setBusy, setBusyAction, setLocalError, setLocalResult },
      ),
    [projectName, jobId, token],
  );
  const clearError = useCallback(() => setLocalError(null), []);
  const clearResult = useCallback(() => setLocalResult(null), []);
  return { busy, busyAction, localError, localResult, submit, clearError, clearResult };
}

type HealActionRowProps = {
  busy: boolean;
  busyAction: HealAction | null;
  canApply: boolean;
  onApplyOnly: () => void;
  onApplyAndRerun: () => void;
  onReject: () => void;
};

function HealActionRow({
  busy,
  busyAction,
  canApply,
  onApplyOnly,
  onApplyAndRerun,
  onReject,
}: HealActionRowProps) {
  return (
    <div className="heal-actions">
      <button type="button" disabled={busy || !canApply} onClick={onApplyOnly}>
        {busyAction === "apply" ? "提交中…" : "仅应用配置"}
      </button>
      <button type="button" className="primary-btn" disabled={busy || !canApply} onClick={onApplyAndRerun}>
        {busyAction === "rerun" ? "提交中…" : "应用并立即重跑"}
      </button>
      <button type="button" className="danger" disabled={busy} onClick={onReject}>
        {busyAction === "reject" ? "提交中…" : "驳回方案"}
      </button>
    </div>
  );
}

type HealOptionsBodyProps = {
  pending: RecoveryPending;
  activeOptionId: string;
  radioName: string;
  busy: boolean;
  onSelect: (id: string) => void;
};

function HealOptionsBody({ pending, activeOptionId, radioName, busy, onSelect }: HealOptionsBodyProps) {
  if (pending.options.length > 0) {
    return (
      <div className="heal-options" role="radiogroup" aria-label="候选恢复方案">
        {pending.options.map((opt) => (
          <OptionCard
            key={opt.id}
            option={opt}
            selected={activeOptionId === opt.id}
            disabled={busy}
            radioName={radioName}
            onSelect={onSelect}
          />
        ))}
      </div>
    );
  }
  if (pending.plan.length === 0) return null;
  const planNeedsNewRun = fixesRequireNewRun(pending.plan);
  return (
    <div className="heal-options">
      <p className="small muted">默认建议改动：</p>
      <FixSummaryList fixes={pending.plan} />
      {planNeedsNewRun ? (
        <p className="heal-new-run-note">
          <AlertTriangleIcon size={14} /> {NEW_RUN_WARNING}
        </p>
      ) : null}
    </div>
  );
}

function HealCardHeader({ recovery, onOpenLogs }: { recovery: RecoveryState; onOpenLogs?: () => void }) {
  return (
    <div className="panel-head">
      <h3><AlertTriangleIcon size={16} /> 需要人工审批自愈方案（R4）</h3>
      <span className="badge warn">
        自动自愈已用 {recovery.oom_heal_count} / {recovery.max_oom_heals} 次
      </span>
      <span className="spacer" />
      {onOpenLogs ? <button type="button" onClick={onOpenLogs}>查看日志</button> : null}
    </div>
  );
}

function buildPayload(
  approved: boolean,
  rerun: boolean,
  optionId: string | undefined,
  note: string,
): HealDecisionPayload {
  const trimmed = note.trim();
  return {
    approved,
    rerun: approved ? rerun : false,
    ...(approved && optionId ? { option_id: optionId } : {}),
    ...(trimmed ? { note: trimmed } : {}),
  };
}

function HealRerunWarning({ downloadText, needsNewRun }: { downloadText: string | null; needsNewRun: boolean }) {
  if (!downloadText && !needsNewRun) return null;
  return (
    <p className="heal-new-run-note">
      <InfoIcon size={14} /> 点击「应用并立即重跑」将立即提交改动并启动新运行
      {downloadText ? `（模型状态：${downloadText}）` : ""}
      {needsNewRun ? `；${NEW_RUN_WARNING}` : ""}
    </p>
  );
}

function HealApprovalCardInner(props: HealApprovalCardProps & { pending: RecoveryPending }) {
  const { projectName, jobId, token, recovery, pending, onDecided, onError, onOpenLogs } = props;
  const options = pending.options;
  const [selectedOptionId, setSelectedOptionId] = useState<string>(options[0]?.id ?? "");
  const [note, setNote] = useState("");
  const activeOption = options.find((opt) => opt.id === selectedOptionId) ?? options[0] ?? null;
  const decision = useHealDecision({ projectName, jobId, token, onDecided, onError });
  const selectedNeedsNewRun = activeOption
    ? optionRequiresNewRun(activeOption)
    : fixesRequireNewRun(pending.plan);
  const canApply = pending.options.length > 0 || pending.plan.length > 0;
  const selectedDownloadText =
    activeOption && shouldShowDownloadBadge(activeOption)
      ? formatDownloadSize(activeOption.download_gb ?? null, activeOption.cached)
      : null;
  const submitDecision = (approved: boolean, rerun: boolean) =>
    void decision.submit(buildPayload(approved, rerun, approved ? activeOption?.id : undefined, note));

  return (
    <section className="card heal-card" aria-label="自愈审批卡片">
      <HealCardHeader recovery={recovery} onOpenLogs={onOpenLogs} />
      <p className="small">{pending.reason || "自动白名单自愈已达上限或需要越界调整参数，请选择处理方案。"}</p>
      <EvidenceList evidence={pending.evidence} />
      <HealOptionsBody pending={pending} activeOptionId={activeOption?.id ?? ""} radioName={`heal-opt-${projectName}-${jobId}-${recovery.recovery_ref}`} busy={decision.busy} onSelect={setSelectedOptionId} />
      <label className="heal-note-field">
        <span>审批备注（可选）</span>
        <input type="text" className="heal-note-input" value={note} disabled={decision.busy} maxLength={240} placeholder="记录批准或驳回原因" onChange={(event) => setNote(event.target.value)} />
      </label>
      <HealRerunWarning downloadText={selectedDownloadText} needsNewRun={selectedNeedsNewRun} />
      <HealActionRow busy={decision.busy} busyAction={decision.busyAction} canApply={canApply} onApplyOnly={() => submitDecision(true, false)} onApplyAndRerun={() => submitDecision(true, true)} onReject={() => submitDecision(false, false)} />
      {decision.localError !== null ? <FriendlyErrorBanner error={decision.localError} onDismiss={decision.clearError} /> : null}
      {decision.localResult !== null ? <HealResultBanner result={decision.localResult} onDismiss={decision.clearResult} /> : null}
    </section>
  );
}

/** OOM 越界与重跑人工审批卡片（R4 / R8 / R9）：按任务与审批身份键控隔离状态。 */
export function HealApprovalCard(props: HealApprovalCardProps) {
  const pending = props.recovery.pending;
  if (!pending) return null;
  const identityKey = `${props.projectName}:${props.jobId}:${props.recovery.recovery_ref}:${pending.at ?? ""}`;
  return <HealApprovalCardInner key={identityKey} {...props} pending={pending} />;
}
