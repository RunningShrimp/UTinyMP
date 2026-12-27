import { useCallback, useEffect, useRef, useState } from "react";
import {
  ApiError,
  EXIT_CODE_CONCURRENT,
  EXIT_CODE_LEAK,
  cancelPipeline,
  fetchPipelines,
  newIdempotencyKey,
  startPipeline,
  type DeployCheck,
  type PipelineRecord,
} from "../lib/api";
import { pipelineStatusLabel, pipelineStepStatusLabel } from "../lib/m1d_helpers";
import { FriendlyErrorBanner } from "./FriendlyErrorBanner";
import { CheckCircleIcon, InfoIcon, XCircleIcon } from "./Icons";

export type AutoPipelineBarProps = {
  projectName: string;
  token: string;
  deployPick: string;
  disabled: boolean;
  onPipelineActiveChange: (active: boolean) => void;
  onJobCreated: (jobId?: string) => void;
  onDataOrConfigChanged: () => void;
  onStopPlaygroundAndRetry: (projectName: string, target: string) => Promise<void>;
  onOpenLogs: (jobId: string) => void;
  onJumpDataFix: () => void;
  onError: (error: unknown) => void;
};

type StepDef = { key: "recommend" | "build" | "audit" | "train"; index: number; label: string };
type IdemEntry = { sig: string; key: string };
type SeenSnapshot = {
  id: string;
  recommend: string;
  buildJobId: string | null;
  trainJobId: string | null;
  status: string;
};

const PIPELINE_STEPS: readonly StepDef[] = [
  { key: "recommend", index: 1, label: "推荐选型" },
  { key: "build", index: 2, label: "生成工程" },
  { key: "audit", index: 3, label: "泄漏审计" },
  { key: "train", index: 4, label: "启动训练" },
];

const ACTIVE_PIPELINE_STATUSES = new Set(["queued", "running"]);
const CANCELLABLE_PIPELINE_STATUSES = new Set(["queued", "running", "paused"]);
const PIPELINE_POLL_INTERVAL_MS = 2000;
const DATA_ERROR_RE = /数据|leak|audit|split|重叠/i;

function isPipelineActive(pipeline: PipelineRecord | null): boolean {
  return pipeline !== null && ACTIVE_PIPELINE_STATUSES.has(pipeline.status);
}

function makeSnapshot(pipeline: PipelineRecord): SeenSnapshot {
  return {
    id: pipeline.id,
    recommend: pipeline.steps.recommend ?? "idle",
    buildJobId: pipeline.build_job_id,
    trainJobId: pipeline.train_job_id,
    status: pipeline.status,
  };
}

function isDataRelatedError(pipeline: PipelineRecord): boolean {
  if (pipeline.error_code === EXIT_CODE_LEAK) return true;
  if (pipeline.current_step === "audit" && pipeline.status === "failed") return true;
  const text = `${pipeline.error_detail ?? ""} ${pipeline.error_hint ?? ""}`;
  return pipeline.status === "failed" && DATA_ERROR_RE.test(text);
}

function resolveStatusPillClass(status: string): string {
  if (status === "succeeded") return "pill succeeded";
  if (status === "failed") return "pill failed";
  if (status === "running" || status === "paused") return "pill running";
  return "pill queued";
}

function DeployChecksList({ checks }: { checks: DeployCheck[] }) {
  if (checks.length === 0) return null;
  return (
    <ul className="auto-deploy-checks">
      {checks.map((check) => (
        <li key={check.code}>
          <span className="mono">{check.code}</span>
          {check.ok === false ? (
            <XCircleIcon size={14} className="check-icon-bad" />
          ) : check.ok === true ? (
            <CheckCircleIcon size={14} className="check-icon-ok" />
          ) : (
            <InfoIcon size={14} />
          )}
          <span>{check.message}</span>
        </li>
      ))}
    </ul>
  );
}

function PipelineConfirmBar({ disabled, onStart, onClose }: { disabled: boolean; onStart: (mode: "build" | "recommend") => void; onClose: () => void }) {
  return (
    <div className="auto-pipeline-confirm" role="status">
      <p className="auto-pipeline-confirm-text">
        注意：「按推荐覆盖并执行」会覆盖当前已保存的选型与超参配置；「按当前配置执行」将跳过推荐步骤并保留已保存配置。
      </p>
      <button type="button" className="primary-btn" disabled={disabled} onClick={() => onStart("build")}>
        按当前配置执行（保留已保存配置）
      </button>
      <button type="button" disabled={disabled} onClick={() => onStart("recommend")}>
        按推荐覆盖并执行
      </button>
      <button type="button" onClick={onClose}>取消</button>
    </div>
  );
}

function PipelineJobLogButtons({ pipeline, onOpenLogs }: { pipeline: PipelineRecord; onOpenLogs: (jobId: string) => void }) {
  return (
    <>
      {pipeline.build_job_id ? (
        <button type="button" onClick={() => onOpenLogs(pipeline.build_job_id ?? "")}>查看构建日志</button>
      ) : null}
      {pipeline.train_job_id ? (
        <button type="button" onClick={() => onOpenLogs(pipeline.train_job_id ?? "")}>查看训练日志</button>
      ) : null}
    </>
  );
}

type ErrorCardProps = {
  pipeline: PipelineRecord;
  busy: boolean;
  onStopPlaygroundAndRetry: (target: string) => void;
  onJumpDataFix: () => void;
  onOpenLogs: (jobId: string) => void;
};

function PipelineErrorCard({ pipeline, busy, onStopPlaygroundAndRetry, onJumpDataFix, onOpenLogs }: ErrorCardProps) {
  const stepMeta = PIPELINE_STEPS.find((entry) => entry.key === pipeline.current_step);
  const canRetryPlayground = pipeline.error_code === EXIT_CODE_CONCURRENT;
  const showDataFix = isDataRelatedError(pipeline);
  return (
    <div className="notice error auto-error" role="alert">
      <p className="small">
        <strong>
          停在步骤 {stepMeta ? `${stepMeta.index}（${stepMeta.label}）` : "执行"}
          {pipeline.error_code !== null ? ` · 码 ${pipeline.error_code}` : ""}：
        </strong>
        {pipeline.error_detail ?? pipeline.status_message ?? "流水线已暂停或失败"}
      </p>
      {pipeline.error_hint ? <p className="small muted">提示：{pipeline.error_hint}</p> : null}
      {pipeline.deploy_checks ? <DeployChecksList checks={pipeline.deploy_checks} /> : null}
      <div className="auto-pipeline-actions">
        {canRetryPlayground ? (
          <button type="button" className="primary-btn" disabled={busy} onClick={() => onStopPlaygroundAndRetry(pipeline.target)}>
            {busy ? "正在处理..." : "停止在线试聊并重试训练"}
          </button>
        ) : null}
        {showDataFix ? (
          <button type="button" disabled={busy} onClick={onJumpDataFix}>前往数据修复</button>
        ) : null}
        <PipelineJobLogButtons pipeline={pipeline} onOpenLogs={onOpenLogs} />
      </div>
    </div>
  );
}

type PipelineRefs = {
  cbRef: { current: AutoPipelineBarProps };
  mountedRef: { current: boolean };
  epochRef: { current: number };
  pollEpochRef: { current: number | null };
  pollSeqRef: { current: number | null };
  listSeqRef: { current: number };
  busyRef: { current: boolean };
  lastActiveRef: { current: boolean | null };
  seenRef: { current: SeenSnapshot | null };
  startIdemRef: { current: IdemEntry | null };
  cancelIdemRef: { current: IdemEntry | null };
};

type PipelineSetters = {
  setPipeline: (next: PipelineRecord | null) => void;
  setConfirmOpen: (open: boolean) => void;
  setBusy: (value: boolean) => void;
  setLocalError: (error: unknown) => void;
};

function emitTransitions(prev: SeenSnapshot | null, next: PipelineRecord, cb: AutoPipelineBarProps): SeenSnapshot {
  const snap = makeSnapshot(next);
  if (!prev || prev.id !== snap.id) return snap;
  if (!prev.buildJobId && snap.buildJobId) cb.onJobCreated(snap.buildJobId);
  if (!prev.trainJobId && snap.trainJobId) cb.onJobCreated(snap.trainJobId);
  const recDone = prev.recommend !== "done" && snap.recommend === "done";
  const turnedTerminal = ACTIVE_PIPELINE_STATUSES.has(prev.status) && !ACTIVE_PIPELINE_STATUSES.has(snap.status);
  if (recDone || turnedTerminal) cb.onDataOrConfigChanged();
  return snap;
}

function nextIdemKey(ref: { current: IdemEntry | null }, sig: string): string {
  if (ref.current?.sig === sig) return ref.current.key;
  const key = newIdempotencyKey();
  ref.current = { sig, key };
  return key;
}

function clearIdemKey(ref: { current: IdemEntry | null }, sig: string): void {
  if (ref.current?.sig === sig) ref.current = null;
}

function applyPipelineRecord(next: PipelineRecord | null, emitDiff: boolean, refs: PipelineRefs, setPipeline: (v: PipelineRecord | null) => void): void {
  setPipeline(next);
  const active = isPipelineActive(next);
  if (refs.lastActiveRef.current !== active) {
    refs.lastActiveRef.current = active;
    refs.cbRef.current.onPipelineActiveChange(active);
  }
  if (!next) {
    refs.seenRef.current = null;
    return;
  }
  refs.seenRef.current = emitDiff ? emitTransitions(refs.seenRef.current, next, refs.cbRef.current) : makeSnapshot(next);
}

function handleCaughtError(caught: unknown, reqEpoch: number, refs: PipelineRefs, setLocalError: (err: unknown) => void): void {
  if (caught instanceof ApiError && caught.status === 401) {
    refs.cbRef.current.onError(caught);
    return;
  }
  if (!refs.mountedRef.current || reqEpoch !== refs.epochRef.current) return;
  setLocalError(caught);
  refs.cbRef.current.onError(caught);
}

async function runExclusiveAction(refs: PipelineRefs, setters: PipelineSetters, task: (reqEpoch: number) => Promise<void>): Promise<void> {
  if (refs.busyRef.current) return;
  const reqEpoch = refs.epochRef.current;
  refs.busyRef.current = true;
  setters.setBusy(true);
  setters.setLocalError(null);
  try {
    await task(reqEpoch);
  } catch (caught) {
    handleCaughtError(caught, reqEpoch, refs, setters.setLocalError);
  } finally {
    if (refs.mountedRef.current && reqEpoch === refs.epochRef.current) {
      refs.busyRef.current = false;
      setters.setBusy(false);
    }
  }
}

async function loadLatestPipeline(
  target: { projectName: string; token: string },
  opts: { emitDiff: boolean; force?: boolean },
  refs: PipelineRefs,
  setters: PipelineSetters,
): Promise<void> {
  const reqEpoch = refs.epochRef.current;
  if (!opts.force && refs.pollEpochRef.current === reqEpoch) return;
  refs.pollEpochRef.current = reqEpoch;
  const seq = refs.listSeqRef.current + 1;
  refs.listSeqRef.current = seq;
  refs.pollSeqRef.current = seq;
  try {
    const list = await fetchPipelines(target.projectName, target.token);
    if (!refs.mountedRef.current || reqEpoch !== refs.epochRef.current) return;
    if (seq !== refs.listSeqRef.current) return;
    const currentId = refs.seenRef.current?.id;
    const currentMatch = currentId ? list.find((item) => item.id === currentId) ?? null : null;
    const picked = currentMatch && isPipelineActive(currentMatch) ? currentMatch : (list[0] ?? currentMatch);
    applyPipelineRecord(picked, opts.emitDiff, refs, setters.setPipeline);
  } catch (caught) {
    if (caught instanceof ApiError && caught.status === 401) {
      handleCaughtError(caught, reqEpoch, refs, setters.setLocalError);
      return;
    }
    if (seq === refs.listSeqRef.current) handleCaughtError(caught, reqEpoch, refs, setters.setLocalError);
  } finally {
    if (refs.pollSeqRef.current === seq) {
      refs.pollSeqRef.current = null;
      if (refs.pollEpochRef.current === reqEpoch) refs.pollEpochRef.current = null;
    }
  }
}

function usePipelineRefs(props: AutoPipelineBarProps): PipelineRefs {
  const cbRef = useRef(props);
  cbRef.current = props;
  const mountedRef = useRef(true);
  const epochRef = useRef(0);
  const pollEpochRef = useRef<number | null>(null);
  const pollSeqRef = useRef<number | null>(null);
  const listSeqRef = useRef(0);
  const busyRef = useRef(false);
  const lastActiveRef = useRef<boolean | null>(null);
  const seenRef = useRef<SeenSnapshot | null>(null);
  const startIdemRef = useRef<IdemEntry | null>(null);
  const cancelIdemRef = useRef<IdemEntry | null>(null);
  const bundleRef = useRef<PipelineRefs | null>(null);
  if (!bundleRef.current) {
    bundleRef.current = { cbRef, mountedRef, epochRef, pollEpochRef, pollSeqRef, listSeqRef, busyRef, lastActiveRef, seenRef, startIdemRef, cancelIdemRef };
  }
  return bundleRef.current;
}

async function runStartPipeline(
  target: { projectName: string; token: string; deployPick: string },
  mode: "build" | "recommend",
  refs: PipelineRefs,
  setters: PipelineSetters,
): Promise<void> {
  await runExclusiveAction(refs, setters, async (reqEpoch) => {
    const sig = JSON.stringify([target.projectName, mode, target.deployPick]);
    const key = nextIdemKey(refs.startIdemRef, sig);
    const created = await startPipeline(target.projectName, { mode, target: target.deployPick }, target.token, key);
    clearIdemKey(refs.startIdemRef, sig);
    if (!refs.mountedRef.current || reqEpoch !== refs.epochRef.current) return;
    refs.listSeqRef.current += 1;
    setters.setConfirmOpen(false);
    applyPipelineRecord(created, false, refs, setters.setPipeline);
    if (created.build_job_id) refs.cbRef.current.onJobCreated(created.build_job_id);
    if (created.train_job_id) refs.cbRef.current.onJobCreated(created.train_job_id);
  });
}

function usePipelineActions(
  target: { projectName: string; token: string; deployPick: string },
  pipeline: PipelineRecord | null,
  refs: PipelineRefs,
  setters: PipelineSetters,
) {
  const { projectName, token, deployPick } = target;
  const start = useCallback(
    (mode: "build" | "recommend") => runStartPipeline({ projectName, token, deployPick }, mode, refs, setters),
    [projectName, token, deployPick, refs, setters],
  );
  const cancel = useCallback(
    () => {
      if (!pipeline) return Promise.resolve();
      return runExclusiveAction(refs, setters, async (reqEpoch) => {
        const sig = JSON.stringify([target.projectName, pipeline.id]);
        const key = nextIdemKey(refs.cancelIdemRef, sig);
        const updated = await cancelPipeline(target.projectName, pipeline.id, target.token, key);
        clearIdemKey(refs.cancelIdemRef, sig);
        if (!refs.mountedRef.current || reqEpoch !== refs.epochRef.current) return;
        refs.listSeqRef.current += 1;
        applyPipelineRecord(updated, true, refs, setters.setPipeline);
      });
    },
    [pipeline, target.projectName, target.token, refs, setters],
  );
  const stopPlaygroundRetry = useCallback(
    (retryTarget: string) =>
      runExclusiveAction(refs, setters, async (reqEpoch) => {
        await refs.cbRef.current.onStopPlaygroundAndRetry(target.projectName, retryTarget);
        if (refs.mountedRef.current && reqEpoch === refs.epochRef.current) {
          refs.listSeqRef.current += 1;
          refs.seenRef.current = null;
          void loadLatestPipeline({ projectName: target.projectName, token: target.token }, { emitDiff: false, force: true }, refs, setters);
        }
      }),
    [target.projectName, target.token, refs, setters],
  );
  return { start, cancel, stopPlaygroundRetry };
}

function usePipelineController(props: AutoPipelineBarProps) {
  const { projectName, token, deployPick } = props;
  const refs = usePipelineRefs(props);
  const [pipeline, setPipeline] = useState<PipelineRecord | null>(null);
  const [confirmOpen, setConfirmOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [localError, setLocalError] = useState<unknown>(null);
  const settersRef = useRef<PipelineSetters>({ setPipeline, setConfirmOpen, setBusy, setLocalError });
  const setters = settersRef.current;

  useEffect(() => {
    refs.mountedRef.current = true;
    refs.epochRef.current += 1;
    refs.pollEpochRef.current = null;
    refs.pollSeqRef.current = null;
    void loadLatestPipeline({ projectName, token }, { emitDiff: false }, refs, setters);
    return () => {
      refs.mountedRef.current = false;
      refs.epochRef.current += 1;
      refs.listSeqRef.current += 1;
      refs.pollEpochRef.current = null;
      refs.pollSeqRef.current = null;
      refs.busyRef.current = false;
      refs.startIdemRef.current = null;
      refs.cancelIdemRef.current = null;
      setters.setBusy(false);
      if (refs.lastActiveRef.current === true) {
        refs.lastActiveRef.current = false;
        refs.cbRef.current.onPipelineActiveChange(false);
      }
    };
  }, [projectName, token, refs, setters]);

  const active = isPipelineActive(pipeline);
  useEffect(() => {
    if (active) setConfirmOpen(false);
  }, [active]);
  useEffect(() => {
    if (!active) return;
    const id = setInterval(() => {
      void loadLatestPipeline({ projectName, token }, { emitDiff: true }, refs, setters);
    }, PIPELINE_POLL_INTERVAL_MS);
    return () => clearInterval(id);
  }, [active, projectName, token, refs, setters]);

  const actions = usePipelineActions({ projectName, token, deployPick }, pipeline, refs, setters);
  const clearError = useCallback(() => setLocalError(null), []);
  return { pipeline, confirmOpen, setConfirmOpen, busy, active, localError, clearError, ...actions };
}

type PipelineHeaderProps = {
  pipeline: PipelineRecord | null;
  deployPick: string;
  active: boolean;
  canCancel: boolean;
  busy: boolean;
  disabled: boolean;
  onCancel: () => void;
  onOpenConfirm: () => void;
};

function PipelineHeader({ pipeline, deployPick, active, canCancel, busy, disabled, onCancel, onOpenConfirm }: PipelineHeaderProps) {
  return (
    <div className="panel-head auto-pipeline-head">
      <div>
        <div className="monitor-head-group">
          <h3>一键自动流水线（持久化）</h3>
          {pipeline ? (
            <span className={resolveStatusPillClass(pipeline.status)}>{pipelineStatusLabel(pipeline.status)}</span>
          ) : null}
        </div>
        <p className="muted small auto-pipeline-desc">
          顺序串联推荐、构建、泄漏审计与训练；刷新页面自动恢复服务端进度。运行目标：
          <span className="mono">{deployPick === "local" ? "本机" : deployPick}</span>
          {pipeline && pipeline.target !== deployPick ? `（当前记录目标：${pipeline.target}）` : ""}
        </p>
      </div>
      <span className="spacer" />
      <div className="row-actions">
        {canCancel ? (
          <button type="button" className="danger" disabled={busy} onClick={onCancel}>
            {busy ? "取消中..." : "取消流水线"}
          </button>
        ) : null}
        {!active ? (
          <button type="button" className="primary-btn" disabled={disabled || busy} onClick={onOpenConfirm}>
            {pipeline ? "重新一键执行" : "一键开始"}
          </button>
        ) : null}
      </div>
    </div>
  );
}

function PipelineStepsList({ pipeline }: { pipeline: PipelineRecord | null }) {
  return (
    <ol className="auto-steps">
      {PIPELINE_STEPS.map((item) => {
        const status = pipeline?.steps[item.key] ?? "idle";
        return (
          <li key={item.key} className={`auto-step ${status}`}>
            <span className="auto-step-index">{item.index}</span>
            <span className="auto-step-label">{item.label}</span>
            <span className={`auto-step-badge ${status}`}>{pipelineStepStatusLabel(status)}</span>
          </li>
        );
      })}
    </ol>
  );
}

function AutoPipelineBarInner(props: AutoPipelineBarProps) {
  const { deployPick, disabled, onOpenLogs, onJumpDataFix } = props;
  const ctrl = usePipelineController(props);
  const pipeline = ctrl.pipeline;
  const canCancel = pipeline !== null && CANCELLABLE_PIPELINE_STATUSES.has(pipeline.status);
  const showErrorCard =
    pipeline !== null &&
    (Boolean(pipeline.error_detail) || pipeline.status === "failed" || pipeline.status === "paused");

  return (
    <section className="card auto-pipeline" aria-label="一键自动流水线">
      <PipelineHeader pipeline={pipeline} deployPick={deployPick} active={ctrl.active} canCancel={canCancel} busy={ctrl.busy} disabled={disabled} onCancel={() => void ctrl.cancel()} onOpenConfirm={() => ctrl.setConfirmOpen(true)} />
      {!ctrl.active && ctrl.confirmOpen ? (
        <PipelineConfirmBar disabled={disabled || ctrl.busy} onStart={(mode) => void ctrl.start(mode)} onClose={() => ctrl.setConfirmOpen(false)} />
      ) : null}
      <PipelineStepsList pipeline={pipeline} />
      {canCancel ? (
        <p className="auto-pipeline-note">R1 说明：取消仅停止继续推进后续步骤，不会强杀已在后台运行的构建或训练任务。</p>
      ) : null}
      {pipeline?.status_message ? (
        <p className={`banner${pipeline.status === "succeeded" ? " ok-banner" : ""}`}>{pipeline.status_message}</p>
      ) : null}
      {!showErrorCard && pipeline && (pipeline.build_job_id || pipeline.train_job_id) ? (
        <div className="auto-pipeline-actions auto-pipeline-log-actions">
          <PipelineJobLogButtons pipeline={pipeline} onOpenLogs={onOpenLogs} />
        </div>
      ) : null}
      {showErrorCard && pipeline ? (
        <PipelineErrorCard pipeline={pipeline} busy={ctrl.busy} onStopPlaygroundAndRetry={(retryTarget) => void ctrl.stopPlaygroundRetry(retryTarget)} onJumpDataFix={onJumpDataFix} onOpenLogs={onOpenLogs} />
      ) : null}
      {ctrl.localError !== null ? <FriendlyErrorBanner error={ctrl.localError} onDismiss={ctrl.clearError} /> : null}
    </section>
  );
}

/** SQLite 持久化一键自动流水线条：按工程键控隔离状态、轮询进度并支持 R1/R2/R4/R6 引导。 */
export function AutoPipelineBar(props: AutoPipelineBarProps) {
  return <AutoPipelineBarInner key={props.projectName} {...props} />;
}
