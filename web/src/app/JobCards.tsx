import { Fragment, Suspense, lazy } from "react";
import { AutoPipelineBar } from "../components/AutoPipelineBar";
import { LAZY_FALLBACK } from "../components/LabErrorBoundary";
import type { Job, Target } from "../lib/api";
import { jobStatusLabel } from "../lib/domain_ui";
import {
  ACTION_LABELS,
  JOB_FILTER_OPTIONS,
  filterJobs,
  formatDuration,
  formatNumber,
  formatTime,
  type JobFilter,
  type ScopedJobTarget,
} from "./appHelpers";

const ExportDeployPanel = lazy(() =>
  import("../components/ExportDeployPanel").then((m) => ({ default: m.ExportDeployPanel })),
);
const JobMonitorSection = lazy(() =>
  import("../components/JobMonitorSection").then((m) => ({ default: m.JobMonitorSection })),
);

export type JobConfirmRowProps = {
  job: Job;
  compact: boolean;
  busy: string | null;
  onConfirmStop: (job: Job) => void;
  onCancel: () => void;
};

export function JobConfirmRow({
  job,
  compact,
  busy,
  onConfirmStop,
  onCancel,
}: JobConfirmRowProps) {
  return (
    <tr className="inline-confirm-row">
      <td colSpan={compact ? 7 : 10}>
        <div className="inline-confirm" role="alertdialog" aria-label={`确认停止任务 ${job.id}`}>
          <span className="inline-confirm-text">
            确认停止任务 <span className="mono">{job.id}</span>？会向进程组发 SIGTERM，宽限期后强杀。
          </span>
          <div className="inline-confirm-actions">
            <button
              type="button"
              className="danger"
              disabled={busy !== null}
              onClick={() => onConfirmStop(job)}
            >
              确认停止
            </button>
            <button type="button" disabled={busy !== null} onClick={onCancel}>
              取消
            </button>
          </div>
        </div>
      </td>
    </tr>
  );
}

export type JobRowProps = {
  projectName: string;
  job: Job;
  compact: boolean;
  confirmStopJobId: string | null;
  busy: string | null;
  onRequestStop: (jobId: string) => void;
  onConfirmStop: (job: Job) => void;
  onCancelStop: () => void;
  onOpenLog: (job: Job) => void;
  onShowSeries: (projectName: string, job: Job) => void;
};

export function JobRow({
  projectName,
  job,
  compact,
  confirmStopJobId,
  busy,
  onRequestStop,
  onConfirmStop,
  onCancelStop,
  onOpenLog,
  onShowSeries,
}: JobRowProps) {
  const canStop = job.status === "running" || job.status === "queued";
  const isConfirming = canStop && confirmStopJobId === job.id;
  return (
    <Fragment>
      <tr>
        <td className="mono">{formatTime(job.created_at)}</td>
        <td className="mono">{ACTION_LABELS[job.kind] ?? job.kind}</td>
        <td>
          <span className={`pill ${job.status}`}>{jobStatusLabel(job.status)}</span>
        </td>
        <td className="mono">{job.metrics?.steps ?? "—"}</td>
        <td className="mono">{formatNumber(job.metrics?.loss, 4)}</td>
        {!compact ? <td className="mono">{job.metrics?.vram_mib ?? "—"}</td> : null}
        <td className="mono">{formatDuration(job.metrics?.eta_s)}</td>
        {!compact ? <td className="mono">{job.exit_code ?? "—"}</td> : null}
        {!compact ? (
          <td className="mono" title={job.command}>
            {job.command.length > 72 ? `${job.command.slice(0, 72)}…` : job.command}
          </td>
        ) : null}
        <td>
          <div className="row-actions">
            {canStop ? (
              <button
                type="button"
                aria-expanded={isConfirming}
                disabled={busy !== null || isConfirming}
                onClick={() => onRequestStop(job.id)}
              >
                停止
              </button>
            ) : null}
            <button type="button" onClick={() => onOpenLog(job)}>看日志</button>
            <button type="button" onClick={() => onShowSeries(projectName, job)}>
              看曲线
            </button>
          </div>
        </td>
      </tr>
      {isConfirming ? (
        <JobConfirmRow
          job={job}
          compact={compact}
          busy={busy}
          onConfirmStop={onConfirmStop}
          onCancel={onCancelStop}
        />
      ) : null}
    </Fragment>
  );
}

export type JobsCardProps = {
  projectName: string;
  compact: boolean;
  jobs: Job[];
  jobFilter: JobFilter;
  confirmStopJobId: string | null;
  busy: string | null;
  onFilterChange: (filter: JobFilter) => void;
  onRequestStop: (jobId: string) => void;
  onConfirmStop: (job: Job) => void;
  onCancelStop: () => void;
  onOpenLog: (job: Job) => void;
  onShowSeries: (projectName: string, job: Job) => void;
};

export function JobsCard({
  projectName,
  compact,
  jobs,
  jobFilter,
  confirmStopJobId,
  busy,
  onFilterChange,
  onRequestStop,
  onConfirmStop,
  onCancelStop,
  onOpenLog,
  onShowSeries,
}: JobsCardProps) {
  const shownJobs = filterJobs(jobs, jobFilter);
  return (
    <section className="card">
      <h3>{compact ? `运行监控（${jobs.length} 条记录）` : `任务（${jobs.length} 条）`}</h3>
      {jobs.length > 0 ? (
        <div className="chips" role="group" aria-label="按状态过滤任务">
          {JOB_FILTER_OPTIONS.map(([key, label]) => (
            <button
              key={key}
              className={`chip ${jobFilter === key ? "active" : ""}`}
              onClick={() => onFilterChange(key)}
            >
              {label}
            </button>
          ))}
        </div>
      ) : null}
      {jobs.length === 0 ? (
        <p className="muted">
          {compact
            ? "还没有运行记录。点击上方「构建数据」或「开始训练」即可看到实时进度。"
            : `还没有任务。\`ftflow run ${projectName}\` 后会出现在这里。`}
        </p>
      ) : (
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>时间</th>
                <th>类型</th>
                <th>状态</th>
                <th>步数</th>
                <th>loss</th>
                {!compact ? <th>显存(MiB)</th> : null}
                <th>剩余时间</th>
                {!compact ? <th>退出码</th> : null}
                {!compact ? <th>命令</th> : null}
                <th>操作</th>
              </tr>
            </thead>
            <tbody>
              {shownJobs.map((job) => (
                <JobRow
                  key={job.id}
                  projectName={projectName}
                  job={job}
                  compact={compact}
                  confirmStopJobId={confirmStopJobId}
                  busy={busy}
                  onRequestStop={onRequestStop}
                  onConfirmStop={onConfirmStop}
                  onCancelStop={onCancelStop}
                  onOpenLog={onOpenLog}
                  onShowSeries={onShowSeries}
                />
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

export type AutoPipelineSectionProps = {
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
  onError: (caught: unknown) => void;
};

export function AutoPipelineSection(props: AutoPipelineSectionProps) {
  return (
    <AutoPipelineBar
      projectName={props.projectName}
      token={props.token}
      deployPick={props.deployPick}
      disabled={props.disabled}
      onPipelineActiveChange={props.onPipelineActiveChange}
      onJobCreated={props.onJobCreated}
      onDataOrConfigChanged={props.onDataOrConfigChanged}
      onStopPlaygroundAndRetry={props.onStopPlaygroundAndRetry}
      onOpenLogs={props.onOpenLogs}
      onJumpDataFix={props.onJumpDataFix}
      onError={props.onError}
    />
  );
}

export type JobMonitorSectionCardProps = {
  projectName: string;
  token: string;
  jobs: Job[];
  seriesTarget: ScopedJobTarget | null;
  logTarget: ScopedJobTarget | null;
  logEpoch: number;
  simpleMode: boolean;
  onSelectJob: (jobId: string | null) => void;
  onOpenLog: (jobId: string) => void;
  onCloseLog: () => void;
  onLogDone: (jobId: string, status: string) => void;
  onLogError: (message: string) => void;
  onLogNote: (message: string) => void;
  onRerunStarted: (job: Job) => void;
  onError: (caught: unknown) => void;
};

export function JobMonitorSectionCard(props: JobMonitorSectionCardProps) {
  const activeSeriesJobId =
    props.seriesTarget && props.seriesTarget.project === props.projectName
      ? props.seriesTarget.jobId
      : null;
  const activeLogJobId =
    props.logTarget && props.logTarget.project === props.projectName
      ? props.logTarget.jobId
      : null;
  return (
    <div id="job-monitor-section">
      <Suspense fallback={LAZY_FALLBACK}>
        <JobMonitorSection
          projectName={props.projectName}
          token={props.token}
          jobs={props.jobs}
          selectedJobId={activeSeriesJobId}
          logTargetJobId={activeLogJobId}
          logEpoch={props.logEpoch}
          onSelectJob={props.onSelectJob}
          onOpenLog={props.onOpenLog}
          onCloseLog={props.onCloseLog}
          onLogDone={props.onLogDone}
          onLogError={props.onLogError}
          onLogNote={props.onLogNote}
          onRerunStarted={props.onRerunStarted}
          onError={props.onError}
          simpleMode={props.simpleMode}
        />
      </Suspense>
    </div>
  );
}

export type ExportStepCardProps = {
  projectName: string;
  token: string;
  simpleMode: boolean;
  targets?: Target[];
  onExportJobStarted: (job: Job) => void;
  onOpenLog: (jobId: string) => void;
  onAuthError: (caught: unknown) => void;
};

export function ExportStepCard({
  projectName,
  token,
  simpleMode,
  targets = [],
  onExportJobStarted,
  onOpenLog,
  onAuthError,
}: ExportStepCardProps) {
  return (
    <Suspense fallback={LAZY_FALLBACK}>
      <ExportDeployPanel
        name={projectName}
        token={token}
        simpleMode={simpleMode}
        targets={targets}
        onExportJobStarted={onExportJobStarted}
        onOpenLog={onOpenLog}
        onAuthError={onAuthError}
      />
    </Suspense>
  );
}
