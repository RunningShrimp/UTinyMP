import { useCallback, useEffect, useRef, useState } from "react";
import {
  ApiError,
  fetchJobDetail,
  fetchJobRecovery,
  streamJobEvents,
  type HealDecisionResult,
  type Job,
  type JobDetail,
  type JobHealthAlert,
  type JobSignalEvent,
  type JsonObject,
  type Metrics,
  type RecoveryState,
} from "../lib/api";
import { computeEpochProgress, healthMeta, jobStatusLabel } from "../lib/m1d_helpers";
import { FriendlyErrorBanner } from "./FriendlyErrorBanner";
import { HealApprovalCard, HealResultBanner } from "./HealApprovalCard";
import { AlertTriangleIcon, RefreshIcon, XCircleIcon } from "./Icons";
import { LogsPanel } from "./LogsPanel";
import { MetricChart } from "./MetricChart";

export type JobMonitorSectionProps = {
  projectName: string;
  token: string;
  jobs: Job[];
  selectedJobId: string | null;
  logTargetJobId: string | null;
  logEpoch: number;
  onSelectJob: (jobId: string | null) => void;
  onOpenLog: (jobId: string) => void;
  onCloseLog: () => void;
  onLogDone: (jobId: string, status: string) => void;
  onLogError: (message: string) => void;
  onLogNote: (message: string) => void;
  onRerunStarted: (job: Job) => void;
  onError: (error: unknown) => void;
  simpleMode: boolean;
};

const ACTIVE_JOB_STATUSES = new Set(["queued", "running", "lost"]);
const MONITOR_POLL_INTERVAL_MS = 5000;
const EVENT_REFRESH_DEBOUNCE_MS = 180;
const MAX_SIGNAL_EVENTS = 50;

const SIGNAL_LABELS: Record<string, string> = {
  "train.milestone.epoch_done": "轮次里程碑",
  "train.milestone.progress": "进度里程碑",
  "train.alert.metric": "指标告警",
  "train.heal.applied": "已应用自愈",
  "train.heal.approval_required": "等待自愈审批",
  "train.retry.scheduled": "已安排重试",
  "job.finished": "任务完成",
  "job.failed": "任务失败",
  "job.lost": "远端失联",
};

function formatNum(value: number | null | undefined, digits: number): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  return value.toFixed(digits);
}

function formatLr(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  return Math.abs(value) < 0.001 && value !== 0 ? value.toExponential(2) : value.toFixed(6);
}

function formatDuration(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds)) return "—";
  if (seconds < 60) return `${Math.round(seconds)}s`;
  return `${Math.floor(seconds / 60)}m${Math.round(seconds % 60)}s`;
}

function formatEventTime(iso: string): string {
  if (!iso) return "";
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? iso : date.toLocaleTimeString("zh-CN", { hour12: false });
}

function summarizeSignalData(event: JobSignalEvent): string {
  const data = event.data;
  if (typeof data.message === "string" && data.message) return data.message;
  const reason = typeof data.reason === "string" && data.reason ? data.reason : null;
  const delay = typeof data.delay_s === "number" ? `退避 ${data.delay_s}s 后重试` : null;
  if (reason && delay) return `${reason}（${delay}）`;
  if (reason) return reason;
  if (typeof data.pct === "number") return `已完成 ${data.pct}%`;
  if (typeof data.epoch_float === "number") return `第 ${data.epoch_float.toFixed(1)} 轮完成`;
  if (delay) return delay;
  if (typeof data.exit_code === "number") return `退出码 ${data.exit_code}`;
  return "";
}

function mergeSignalEvent(list: JobSignalEvent[], incoming: JobSignalEvent): JobSignalEvent[] {
  const key = incoming.seq > 0 ? `seq:${incoming.seq}` : `${incoming.event}:${incoming.at}`;
  if (list.some((item) => (item.seq > 0 ? `seq:${item.seq}` : `${item.event}:${item.at}`) === key)) {
    return list;
  }
  return [incoming, ...list].slice(0, MAX_SIGNAL_EVENTS);
}

function readReportString(report: JsonObject, key: string): string | null {
  const value = report[key];
  return typeof value === "string" && value ? value : null;
}

function readReportStrings(report: JsonObject, key: string): string[] {
  const value = report[key];
  return Array.isArray(value) ? value.filter((item): item is string => typeof item === "string") : [];
}

function readReportNumber(report: JsonObject, key: string): number | null {
  const value = report[key];
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function ErrorReportCard({ report }: { report: JsonObject }) {
  const code = readReportString(report, "code") ?? "ERROR";
  const message = readReportString(report, "message") ?? "任务执行失败";
  const peak = readReportNumber(report, "peak_vram_mib");
  const checkpoint = readReportString(report, "latest_checkpoint");
  const suggestions = readReportStrings(report, "suggestions");
  const rawDetails = readReportString(report, "log_tail") ?? JSON.stringify(report, null, 2);
  return (
    <div className="notice error monitor-error-report" role="alert">
      <div className="friendly-error-head">
        <XCircleIcon size={16} />
        <p className="friendly-error-title">结构化失败诊断 · {code}</p>
      </div>
      <p className="friendly-error-suggestion">{message}</p>
      <p className="small muted">
        {peak !== null ? `峰值显存 ${peak} MiB` : "峰值显存 —"}
        {checkpoint ? ` · 最近 checkpoint：${checkpoint}` : ""}
      </p>
      {suggestions.length > 0 ? (
        <ul className="errors">
          {suggestions.map((item, idx) => <li key={`${idx}:${item}`}>{item}</li>)}
        </ul>
      ) : null}
      <details className="friendly-error-details">
        <summary>查看原始技术详情</summary>
        <pre className="friendly-error-raw">{rawDetails}</pre>
      </details>
    </div>
  );
}

function HealthStrip({ detail }: { detail: JobDetail | null }) {
  const health = detail?.health ?? { status: "unknown", summary: "暂无指标采样", alerts: [] };
  const meta = healthMeta(health.status);
  const alerts: JobHealthAlert[] = health.alerts;
  return (
    <div className="monitor-health">
      <div className="monitor-head-group">
        <span className={`health-badge ${meta.tone}`}>{meta.label}</span>
        <span className="health-summary">{health.summary}</span>
      </div>
      {alerts.length > 0 ? (
        <ul className="health-alerts">
          {alerts.map((alert, idx) => (
            <li key={`${alert.rule_id}:${idx}`} className={`health-alert-item${alert.severity === "error" ? " error" : ""}`}>
              <div className="monitor-head-group">
                {alert.severity === "error" ? <XCircleIcon size={14} /> : <AlertTriangleIcon size={14} />}
                <strong>{alert.message || alert.signal}</strong>
              </div>
              {alert.suggestion ? <p className="small muted">{alert.suggestion}</p> : null}
            </li>
          ))}
        </ul>
      ) : null}
    </div>
  );
}

function SignalTimeline({ events, notice }: { events: JobSignalEvent[]; notice: string | null }) {
  return (
    <div className="monitor-signals">
      <div className="monitor-head-group">
        <h4>信号时间线</h4>
        {notice ? <span className="small muted">{notice}</span> : null}
      </div>
      {events.length === 0 ? (
        <p className="muted small">暂无实时信号事件。</p>
      ) : (
        <ul className="signal-timeline" aria-label="实时信号时间线">
          {events.map((item, idx) => {
            const detailText = summarizeSignalData(item);
            return (
              <li key={`${item.seq}:${item.event}:${idx}`} className="signal-item">
                <span className="signal-event">{SIGNAL_LABELS[item.event] ?? item.event}</span>
                <span className="mono small muted">{item.event}</span>
                {item.at ? <span className="signal-time">{formatEventTime(item.at)}</span> : null}
                {detailText ? <span className="signal-detail">{detailText}</span> : null}
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}

function EpochProgressStat({ metrics }: { metrics: Metrics | null }) {
  const progress = computeEpochProgress(
    metrics?.epoch ?? null,
    metrics?.total_epochs ?? null,
    metrics?.epoch_index ?? null,
  );
  return (
    <div className="monitor-stat">
      <div className="monitor-stat-label">训练轮次进度</div>
      <div className="job-progress">
        <div className="job-progress-track" role="progressbar" aria-valuenow={progress.pct} aria-valuemin={0} aria-valuemax={100} aria-label={progress.label}>
          <div className="job-progress-fill" style={{ width: `${progress.pct}%` }} />
        </div>
        <span className="job-progress-label">{progress.label}</span>
      </div>
    </div>
  );
}

function DevExtraStats({ metrics, attempts, exitCode }: { metrics: Metrics | null; attempts: number | null; exitCode: number | null }) {
  return (
    <>
      <div className="monitor-stat">
        <div className="monitor-stat-label">Loss / 验证 Loss</div>
        <div className="monitor-stat-value">{formatNum(metrics?.loss, 4)} / {formatNum(metrics?.eval_loss, 4)}</div>
      </div>
      <div className="monitor-stat">
        <div className="monitor-stat-label">学习率 / 梯度范数</div>
        <div className="monitor-stat-value">{formatLr(metrics?.learning_rate)} / {formatNum(metrics?.grad_norm, 4)}</div>
      </div>
      <div className="monitor-stat">
        <div className="monitor-stat-label">尝试次数 / 退出码</div>
        <div className="monitor-stat-value">{attempts ?? "—"} / {exitCode ?? "—"}</div>
      </div>
    </>
  );
}

function MonitorMetaGrid({ detail, fallbackJob, simpleMode }: { detail: JobDetail | null; fallbackJob: Job | null; simpleMode: boolean }) {
  const metrics = detail?.metrics ?? fallbackJob?.metrics ?? null;
  const vramText =
    metrics?.vram_mib !== null && metrics?.vram_mib !== undefined
      ? metrics.vram_total_mib
        ? `${metrics.vram_mib.toFixed(0)} / ${metrics.vram_total_mib.toFixed(0)} MiB`
        : `${metrics.vram_mib.toFixed(0)} MiB`
      : "—";
  return (
    <div className="monitor-meta-grid">
      <EpochProgressStat metrics={metrics} />
      <div className="monitor-stat">
        <div className="monitor-stat-label">步数</div>
        <div className="monitor-stat-value">{metrics?.steps ?? "—"}</div>
      </div>
      <div className="monitor-stat">
        <div className="monitor-stat-label">预计剩余</div>
        <div className="monitor-stat-value">{formatDuration(metrics?.eta_s)}</div>
      </div>
      <div className="monitor-stat">
        <div className="monitor-stat-label">峰值显存</div>
        <div className="monitor-stat-value">{vramText}</div>
      </div>
      {!simpleMode ? (
        <DevExtraStats metrics={metrics} attempts={detail?.attempts ?? null} exitCode={detail?.exit_code ?? fallbackJob?.exit_code ?? null} />
      ) : null}
    </div>
  );
}

const FATAL_STREAM_STATUSES = new Set([401, 403, 404]);

type MonitorHookConfig = { projectName: string; jobId: string; token: string; onError: (error: unknown) => void };
type MonitorRefs = {
  mountedRef: { current: boolean };
  epochRef: { current: number };
  inFlightEpochRef: { current: number | null };
  queuedRef: { current: boolean };
  onErrorRef: { current: (error: unknown) => void };
};
type MonitorSetters = {
  setDetail: (detail: JobDetail | null) => void;
  setRecovery: (recovery: RecoveryState | null) => void;
  setLocalError: (error: unknown) => void;
  setRefreshing: (value: boolean) => void;
};

function applyRefreshResults(
  detailRes: PromiseSettledResult<JobDetail>,
  recoveryRes: PromiseSettledResult<RecoveryState>,
  refs: MonitorRefs,
  setters: MonitorSetters,
): void {
  if (detailRes.status === "fulfilled") {
    setters.setDetail(detailRes.value);
    setters.setLocalError(null);
  } else {
    setters.setLocalError(detailRes.reason);
    refs.onErrorRef.current(detailRes.reason);
  }
  if (recoveryRes.status === "fulfilled") {
    setters.setRecovery(recoveryRes.value);
  } else if (recoveryRes.reason instanceof ApiError && recoveryRes.reason.status === 404) {
    setters.setRecovery(null);
  } else {
    if (detailRes.status === "fulfilled") setters.setLocalError(recoveryRes.reason);
    refs.onErrorRef.current(recoveryRes.reason);
  }
}

async function runMonitorRefresh(
  target: { projectName: string; jobId: string; token: string },
  refs: MonitorRefs,
  setters: MonitorSetters,
): Promise<void> {
  const reqEpoch = refs.epochRef.current;
  if (refs.inFlightEpochRef.current === reqEpoch) {
    refs.queuedRef.current = true;
    return;
  }
  refs.inFlightEpochRef.current = reqEpoch;
  setters.setRefreshing(true);
  try {
    const [detailRes, recoveryRes] = await Promise.allSettled([
      fetchJobDetail(target.projectName, target.jobId, target.token),
      fetchJobRecovery(target.projectName, target.jobId, target.token),
    ]);
    const authFail = [detailRes, recoveryRes].find(
      (res) => res.status === "rejected" && res.reason instanceof ApiError && res.reason.status === 401,
    );
    if (authFail && authFail.status === "rejected") {
      refs.queuedRef.current = false;
      refs.onErrorRef.current(authFail.reason);
      return;
    }
    if (!refs.mountedRef.current || reqEpoch !== refs.epochRef.current) return;
    applyRefreshResults(detailRes, recoveryRes, refs, setters);
  } finally {
    if (refs.inFlightEpochRef.current === reqEpoch) refs.inFlightEpochRef.current = null;
    if (refs.mountedRef.current && reqEpoch === refs.epochRef.current) {
      setters.setRefreshing(false);
      if (refs.queuedRef.current) {
        refs.queuedRef.current = false;
        void runMonitorRefresh(target, refs, setters);
      }
    }
  }
}

function subscribeMonitorStream(
  target: { projectName: string; jobId: string; token: string },
  refs: MonitorRefs,
  myEpoch: number,
  callbacks: { onEvent: (ev: JobSignalEvent) => void; onNotice: (msg: string | null) => void; refresh: () => void },
): () => void {
  let timer: ReturnType<typeof setTimeout> | null = null;
  let sawFatalError = false;
  const schedule = (): void => {
    if (timer !== null) return;
    timer = setTimeout(() => {
      timer = null;
      if (refs.mountedRef.current && myEpoch === refs.epochRef.current) callbacks.refresh();
    }, EVENT_REFRESH_DEBOUNCE_MS);
  };
  const handle = streamJobEvents(target.projectName, target.jobId, target.token, {
    onEvent: (event) => {
      if (!refs.mountedRef.current || myEpoch !== refs.epochRef.current) return;
      sawFatalError = false;
      callbacks.onNotice(null);
      callbacks.onEvent(event);
      schedule();
    },
    onError: (message, error) => {
      if (error instanceof ApiError && FATAL_STREAM_STATUSES.has(error.status)) {
        sawFatalError = true;
      }
      if (error instanceof ApiError && error.status === 401) {
        refs.onErrorRef.current(error);
        return;
      }
      if (!refs.mountedRef.current || myEpoch !== refs.epochRef.current) return;
      callbacks.onNotice(message);
      if (error instanceof ApiError) refs.onErrorRef.current(error);
    },
    onGiveup: () => {
      if (sawFatalError) return;
      if (refs.mountedRef.current && myEpoch === refs.epochRef.current) {
        callbacks.onNotice("事件流重连已达上限，将继续定时刷新详情。");
      }
    },
  });
  return () => {
    if (timer !== null) clearTimeout(timer);
    handle.close();
  };
}

function useMonitorRefs(onError: (error: unknown) => void): MonitorRefs {
  const mountedRef = useRef(true);
  const epochRef = useRef(0);
  const inFlightEpochRef = useRef<number | null>(null);
  const queuedRef = useRef(false);
  const onErrorRef = useRef(onError);
  onErrorRef.current = onError;
  const bundleRef = useRef<MonitorRefs | null>(null);
  if (!bundleRef.current) {
    bundleRef.current = { mountedRef, epochRef, inFlightEpochRef, queuedRef, onErrorRef };
  }
  return bundleRef.current;
}

function useMonitorData({ projectName, jobId, token, onError }: MonitorHookConfig) {
  const [detail, setDetail] = useState<JobDetail | null>(null);
  const [recovery, setRecovery] = useState<RecoveryState | null>(null);
  const [events, setEvents] = useState<JobSignalEvent[]>([]);
  const [localError, setLocalError] = useState<unknown>(null);
  const [streamNotice, setStreamNotice] = useState<string | null>(null);
  const [refreshing, setRefreshing] = useState(false);
  const refs = useMonitorRefs(onError);
  const settersRef = useRef<MonitorSetters>({ setDetail, setRecovery, setLocalError, setRefreshing });
  const setters = settersRef.current;

  const refreshNow = useCallback(
    () => runMonitorRefresh({ projectName, jobId, token }, refs, setters),
    [projectName, jobId, token, refs, setters],
  );

  useEffect(() => {
    refs.mountedRef.current = true;
    const myEpoch = refs.epochRef.current + 1;
    refs.epochRef.current = myEpoch;
    refs.inFlightEpochRef.current = null;
    refs.queuedRef.current = false;
    void refreshNow();
    const stopStream = subscribeMonitorStream({ projectName, jobId, token }, refs, myEpoch, {
      onEvent: (event) => setEvents((prev) => mergeSignalEvent(prev, event)),
      onNotice: setStreamNotice,
      refresh: () => void refreshNow(),
    });
    return () => {
      refs.mountedRef.current = false;
      refs.epochRef.current += 1;
      refs.inFlightEpochRef.current = null;
      refs.queuedRef.current = false;
      stopStream();
    };
  }, [projectName, jobId, token, refs, refreshNow]);

  const clearError = useCallback(() => setLocalError(null), []);
  return { detail, recovery, events, localError, streamNotice, refreshing, refreshNow, clearError };
}

type JobSelectOptionsProps = { jobs: Job[]; includeFallbackId?: string };

function JobSelectOptions({ jobs, includeFallbackId }: JobSelectOptionsProps) {
  return (
    <>
      {includeFallbackId && jobs.every((item) => item.id !== includeFallbackId) ? (
        <option value={includeFallbackId}>{includeFallbackId}</option>
      ) : null}
      {jobs.map((item) => (
        <option key={item.id} value={item.id}>
          {item.id} · {jobStatusLabel(item.status)}
        </option>
      ))}
    </>
  );
}

type MonitorHeaderProps = {
  jobId: string;
  jobs: Job[];
  status: string;
  refreshing: boolean;
  onSelectJob: (jobId: string | null) => void;
  onRefresh: () => void;
  onOpenLog: (jobId: string) => void;
};

function MonitorHeader({ jobId, jobs, status, refreshing, onSelectJob, onRefresh, onOpenLog }: MonitorHeaderProps) {
  return (
    <div className="panel-head">
      <div className="monitor-head-group">
        <h3>运行监控</h3>
        <select className="monitor-select" aria-label="选择监控任务" value={jobId} onChange={(event) => onSelectJob(event.target.value || null)}>
          <JobSelectOptions jobs={jobs} includeFallbackId={jobId} />
        </select>
        {status ? <span className={`pill ${status}`}>{jobStatusLabel(status)}</span> : null}
      </div>
      <span className="spacer" />
      <div className="row-actions">
        <button type="button" disabled={refreshing} onClick={onRefresh}>
          <RefreshIcon size={14} /> {refreshing ? "刷新中..." : "刷新"}
        </button>
        <button type="button" onClick={() => onOpenLog(jobId)}>查看日志</button>
      </div>
    </div>
  );
}

function MonitorCharts({ detail, fallbackJob }: { detail: JobDetail | null; fallbackJob: Job | null }) {
  const series = detail?.series ?? { loss: [], vram: [], eval_loss: [], lr: [], grad_norm: [], epoch: [] };
  const vramTotalMib = detail?.metrics?.vram_total_mib ?? fallbackJob?.metrics?.vram_total_mib ?? null;
  return (
    <div className="charts">
      <MetricChart title="Loss 曲线" unit="" xLabel="步" points={series.loss} secondaryPoints={series.eval_loss} secondaryLabel="验证集 eval_loss" hoverable={true} />
      <MetricChart title="显存占用" unit=" MiB" xLabel="秒" points={series.vram} yLimit={vramTotalMib} hoverable={true} />
    </div>
  );
}

type MonitorInnerProps = {
  projectName: string;
  jobId: string;
  token: string;
  jobs: Job[];
  simpleMode: boolean;
  onSelectJob: (jobId: string | null) => void;
  onOpenLog: (jobId: string) => void;
  onRerunStarted: (job: Job) => void;
  onError: (error: unknown) => void;
};

function JobMonitorInner(props: MonitorInnerProps) {
  const { projectName, jobId, token, jobs, simpleMode, onSelectJob, onOpenLog, onRerunStarted, onError } = props;
  const monitor = useMonitorData({ projectName, jobId, token, onError });
  const [lastHealResult, setLastHealResult] = useState<HealDecisionResult | null>(null);
  const onRerunRef = useRef(onRerunStarted);
  onRerunRef.current = onRerunStarted;
  const mountedRef = useRef(true);
  useEffect(() => {
    mountedRef.current = true;
    return () => { mountedRef.current = false; };
  }, []);
  const fallbackJob = jobs.find((item) => item.id === jobId) ?? null;
  const status = monitor.detail?.status ?? fallbackJob?.status ?? "";
  const isActive = ACTIVE_JOB_STATUSES.has(status);
  const { refreshNow } = monitor;
  useEffect(() => {
    if (!isActive) return;
    const id = setInterval(() => { void refreshNow(); }, MONITOR_POLL_INTERVAL_MS);
    return () => clearInterval(id);
  }, [isActive, refreshNow]);
  const handleDecided = useCallback((result: HealDecisionResult): void => {
    if (!mountedRef.current) return;
    setLastHealResult(result);
    void refreshNow();
    if (result.rerun_job) onRerunRef.current(result.rerun_job);
  }, [refreshNow]);
  return (
    <div className="monitor-section">
      <MonitorHeader jobId={jobId} jobs={jobs} status={status} refreshing={monitor.refreshing} onSelectJob={onSelectJob} onRefresh={() => void refreshNow()} onOpenLog={onOpenLog} />
      {monitor.localError !== null ? <FriendlyErrorBanner error={monitor.localError} onDismiss={monitor.clearError} /> : null}
      <MonitorMetaGrid detail={monitor.detail} fallbackJob={fallbackJob} simpleMode={simpleMode} />
      <HealthStrip detail={monitor.detail} />
      <MonitorCharts detail={monitor.detail} fallbackJob={fallbackJob} />
      {monitor.detail?.error_report ? <ErrorReportCard report={monitor.detail.error_report} /> : null}
      {lastHealResult !== null && !monitor.recovery?.pending ? <HealResultBanner result={lastHealResult} onDismiss={() => setLastHealResult(null)} /> : null}
      {monitor.recovery?.pending ? <HealApprovalCard projectName={projectName} jobId={jobId} token={token} recovery={monitor.recovery} onDecided={handleDecided} onError={onError} onOpenLogs={() => onOpenLog(jobId)} /> : null}
      <SignalTimeline events={monitor.events} notice={monitor.streamNotice} />
    </div>
  );
}

function MonitorEmptyState({ jobs, onSelectJob }: { jobs: Job[]; onSelectJob: (jobId: string | null) => void }) {
  return (
    <div className="monitor-section">
      <div className="panel-head">
        <h3>运行监控</h3>
        {jobs.length > 0 ? (
          <select className="monitor-select" aria-label="选择监控任务" value="" onChange={(event) => onSelectJob(event.target.value || null)}>
            <option value="">请选择要监控的任务...</option>
            <JobSelectOptions jobs={jobs} />
          </select>
        ) : null}
      </div>
      <p className="empty">
        {jobs.length === 0 ? "暂无任务记录。启动构建或训练后，这里将实时显示轮次进度、健康解读、曲线与信号时间线。" : "请选择上方任务或在任务列表中点击「看曲线 / 看日志」查看实时监控详情。"}
      </p>
    </div>
  );
}

/** 独立任务监控区：隔离 5s 详情刷新、SSE 事件流、双曲线、健康解读、自愈审批与日志面板。 */
export function JobMonitorSection(props: JobMonitorSectionProps) {
  const { projectName, token, jobs, selectedJobId, logTargetJobId, logEpoch } = props;
  const { onSelectJob, onOpenLog, onCloseLog, onLogDone, onLogError, onLogNote, onRerunStarted, onError, simpleMode } = props;
  const mountedRef = useRef(true);
  const onLogErrorRef = useRef(onLogError);
  const onErrorRef = useRef(onError);
  onLogErrorRef.current = onLogError;
  onErrorRef.current = onError;
  useEffect(() => {
    mountedRef.current = true;
    return () => { mountedRef.current = false; };
  }, []);
  const handleLogError = useCallback((message: string) => {
    if (mountedRef.current) onLogErrorRef.current(message);
  }, []);
  const handleLogErrorObject = useCallback((error: unknown) => {
    if (error instanceof ApiError && error.status === 401) {
      onErrorRef.current?.(error);
      return;
    }
    if (mountedRef.current) onErrorRef.current?.(error);
  }, []);
  return (
    <section className="card" aria-label="任务实时监控">
      {selectedJobId ? (
        <JobMonitorInner key={`${projectName}:${selectedJobId}`} projectName={projectName} jobId={selectedJobId} token={token} jobs={jobs} simpleMode={simpleMode} onSelectJob={onSelectJob} onOpenLog={onOpenLog} onRerunStarted={onRerunStarted} onError={onError} />
      ) : (
        <MonitorEmptyState jobs={jobs} onSelectJob={onSelectJob} />
      )}
      {logTargetJobId ? (
        <LogsPanel key={`${projectName}:${logTargetJobId}`} projectName={projectName} jobId={logTargetJobId} token={token} streamEpoch={logEpoch} onDone={onLogDone} onError={handleLogError} onErrorObject={handleLogErrorObject} onNote={onLogNote} onClose={onCloseLog} />
      ) : null}
    </section>
  );
}
