import type { ProjectManageTab } from "../components/ProjectManageModal";
import type { ActiveView, UiMode } from "../components/TopBar";
import {
  ApiError,
  EXIT_CODE_LEAK,
  errorText,
  fetchProjects,
  type Job,
  type JsonObject,
  type ProjectAction,
  type ProjectSummary,
  type Spec,
} from "../lib/api";
import {
  THEME_STORAGE_KEY,
  resolveDeepLinkAnchorId,
  type ThemeMode,
} from "../lib/domain_ui";
import type { DeepLinkSpec } from "../lib/validation";

export type JobFilter = "all" | "running" | "succeeded" | "failed" | "other";

export type ProjectModalState =
  | { open: false }
  | { open: true; mode: "create" }
  | { open: true; mode: "upload"; projectName: string };

export type ManageModalState =
  | { open: false }
  | { open: true; project: ProjectSummary | null; initialTab: ProjectManageTab };

export type TrainConflictState = {
  detail: string;
  hint: string | null;
  action: ProjectAction;
};

export type ScopedJobTarget = { project: string; jobId: string };

export type TopErrorActionOptions = {
  latestJobId: string | null;
  onNavigate: (next: ActiveView) => void;
  onJumpToLogs?: (jobId: string) => void;
  onJumpDataFix?: () => void;
};

export type TopErrorActions = {
  actionLabel?: string;
  onAction?: () => void;
  secondaryActionLabel?: string;
  onSecondaryAction?: () => void;
};

export type DeepLinkActionDeps = {
  isSimple: boolean;
  targetProject: string | null;
  setSynthWizardOpen: (open: boolean) => void;
  setPublicHubOpen: (open: boolean) => void;
  setRecommendDetailsOpen: (open: boolean) => void;
  setLogTarget: (target: ScopedJobTarget | null) => void;
  setLogEpoch: (updater: (epoch: number) => number) => void;
  setSeriesTarget: (target: ScopedJobTarget | null) => void;
};

export type DeepLinkRefreshState = {
  link: DeepLinkSpec | null;
  attempted: boolean;
  settled: boolean;
};

export const TOKEN_KEY = "ftflow.token";
export const UI_MODE_KEY = "ftflow.ui_mode";
export const LOCAL_TARGET = "local";
export const JOB_POLL_INTERVAL_MS = 5000;
const DATA_AUDIT_ERROR_RE = /数据|leak|audit|split|重叠/i;

/** 动作 id → 按钮文案：文案是展示层的事，动作集合由后端给。 */
export const ACTION_LABELS: Record<string, string> = {
  "data.build": "构建数据",
  train: "开始训练",
  eval: "运行评测",
  playground: "在线试聊",
};

export const JOB_FILTER_OPTIONS: ReadonlyArray<readonly [JobFilter, string]> = [
  ["all", "全部"],
  ["running", "进行中"],
  ["succeeded", "成功"],
  ["failed", "失败"],
  ["other", "其它"],
];

export function assertNever(value: never): never {
  throw new Error(`未处理的分支状态：${String(value)}`);
}

export function scrollToElement(id: string): void {
  if (typeof window === "undefined" || typeof document === "undefined") return;
  window.requestAnimationFrame(() => {
    document.getElementById(id)?.scrollIntoView({ behavior: "smooth", block: "start" });
  });
}

export function scrollToElementAfterPaint(id: string): () => void {
  if (typeof window === "undefined" || typeof document === "undefined") return () => {};
  let innerId: number | null = null;
  let cancelled = false;
  const outerId = window.requestAnimationFrame(() => {
    if (cancelled) return;
    innerId = window.requestAnimationFrame(() => {
      if (cancelled) return;
      document.getElementById(id)?.scrollIntoView({ behavior: "smooth", block: "start" });
    });
  });
  return () => {
    cancelled = true;
    window.cancelAnimationFrame(outerId);
    if (innerId !== null) window.cancelAnimationFrame(innerId);
  };
}

export function applyDeepLinkSideEffects(
  link: DeepLinkSpec,
  deps: DeepLinkActionDeps,
): (() => void) | undefined {
  const { subview, job_id: jobId } = link;
  if (subview === "synth" && deps.targetProject) deps.setSynthWizardOpen(true);
  else if (subview === "public_hub" && deps.targetProject) deps.setPublicHubOpen(true);
  else if (subview === "recommend" && deps.targetProject) deps.setRecommendDetailsOpen(true);
  else if (subview === "logs" && jobId && deps.targetProject) {
    deps.setLogTarget({ project: deps.targetProject, jobId });
    deps.setLogEpoch((epoch) => epoch + 1);
  } else if (subview === "series" && jobId && deps.targetProject) {
    deps.setSeriesTarget({ project: deps.targetProject, jobId });
  }
  const anchor = resolveDeepLinkAnchorId(link, deps.isSimple);
  return anchor ? scrollToElementAfterPaint(anchor) : undefined;
}

export function refreshMissingProjectForDeepLink(opts: {
  link: DeepLinkSpec;
  targetProject: string;
  token: string;
  ref: { current: DeepLinkRefreshState };
  onProjects: (nextProjects: ProjectSummary[]) => void;
  onError: (caught: unknown) => void;
  onClear: () => void;
}): void {
  if (opts.ref.current.link === opts.link) return;
  const attempt: DeepLinkRefreshState = { link: opts.link, attempted: true, settled: false };
  opts.ref.current = attempt;
  void fetchProjects(opts.token)
    .then((nextProjects) => {
      if (opts.ref.current !== attempt || opts.ref.current.link !== opts.link) return;
      attempt.settled = true;
      opts.onProjects(nextProjects);
      if (!nextProjects.some((entry) => entry.name === opts.targetProject)) {
        opts.onError(`找不到目标工程：${opts.targetProject}`);
        opts.onClear();
      }
    })
    .catch((caught: unknown) => {
      if (opts.ref.current !== attempt || opts.ref.current.link !== opts.link) return;
      attempt.settled = true;
      opts.onError(caught);
      opts.onClear();
    });
}

export function findTargetJobId(rows: Job[]): string | null {
  return rows.find((job) => job.status === "failed")?.id ?? rows.find(isActiveJob)?.id ?? null;
}

export function isDataAuditError(err: unknown): boolean {
  if (err instanceof ApiError) {
    return err.code === EXIT_CODE_LEAK || DATA_AUDIT_ERROR_RE.test(`${err.detail} ${err.hint ?? ""}`);
  }
  return DATA_AUDIT_ERROR_RE.test(errorText(err));
}

export function safeStorageGet(key: string): string | null {
  try {
    return window.localStorage.getItem(key);
  } catch {
    return null;
  }
}

export function safeStorageSet(key: string, value: string): void {
  try {
    window.localStorage.setItem(key, value);
  } catch {
    // 忽略存储受限环境
  }
}

export function readInitialMode(): UiMode {
  return safeStorageGet(UI_MODE_KEY) === "developer" ? "developer" : "simple";
}

export function readStoredTheme(): string | null {
  return safeStorageGet(THEME_STORAGE_KEY);
}

export function applyDocumentTheme(theme: ThemeMode): void {
  document.documentElement.dataset.theme = theme;
  safeStorageSet(THEME_STORAGE_KEY, theme);
  const meta = document.querySelector('meta[name="theme-color"]');
  if (meta) {
    const bg = window.getComputedStyle(document.documentElement).getPropertyValue("--bg").trim();
    if (bg) meta.setAttribute("content", bg);
  }
}

export function projectDisplayName(summary: ProjectSummary): string {
  return summary.display_name || summary.name;
}

export function quickActionForError(
  err: unknown,
  onNavigate: (next: ActiveView) => void,
): { actionLabel?: string; onAction?: () => void } {
  if (!(err instanceof ApiError)) return {};
  if (err.status === 401 || err.status === 403 || err.code === 15) {
    return { actionLabel: "前往设置中心", onAction: () => onNavigate("settings") };
  }
  if (err.code === 10) {
    return { actionLabel: "前往环境体检", onAction: () => onNavigate("doctor") };
  }
  return {};
}

export function resolveTopErrorActions(err: unknown, opts: TopErrorActionOptions): TopErrorActions {
  const base = quickActionForError(err, opts.onNavigate);
  const dataFix =
    isDataAuditError(err) && opts.onJumpDataFix
      ? { label: "前往数据修复", run: opts.onJumpDataFix }
      : null;
  const logJump =
    opts.latestJobId && opts.onJumpToLogs
      ? { label: "直达日志", run: () => opts.onJumpToLogs?.(opts.latestJobId ?? "") }
      : null;
  const fallback = dataFix ?? logJump;
  if (base.actionLabel) {
    return fallback
      ? { ...base, secondaryActionLabel: fallback.label, onSecondaryAction: fallback.run }
      : base;
  }
  if (dataFix) {
    return logJump
      ? {
          actionLabel: dataFix.label,
          onAction: dataFix.run,
          secondaryActionLabel: logJump.label,
          onSecondaryAction: logJump.run,
        }
      : { actionLabel: dataFix.label, onAction: dataFix.run };
  }
  return logJump ? { actionLabel: logJump.label, onAction: logJump.run } : {};
}

export function formatTime(iso: string | null): string {
  if (!iso) return "—";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString("zh-CN", { hour12: false });
}

/** 指标里的数字：没有就显示破折号，不显示 0（0 会被误读成「没占显存」）。 */
export function formatNumber(value: number | null | undefined, digits: number): string {
  if (value === null || value === undefined) return "—";
  return value.toFixed(digits);
}

/** 秒 → 人看的时长。 */
export function formatDuration(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined) return "—";
  if (seconds < 60) return `${Math.round(seconds)}s`;
  const minutes = Math.floor(seconds / 60);
  return `${minutes}m${Math.round(seconds % 60)}s`;
}

/** 管线步骤的参数原样展示：参数是 dict，键值对拼成一行即可。 */
export function paramsText(params: JsonObject | null): string {
  if (!params) return "";
  return Object.entries(params)
    .map(([key, value]) => `${key}=${String(value)}`)
    .join(" ");
}

export function formatEfficiency(efficiency: Record<string, boolean | null> | null | undefined): string {
  if (!efficiency) return "—";
  const parts = Object.entries(efficiency)
    .filter(([, value]) => value !== null)
    .map(([key, value]) => `${key}=${value ? "开" : "关"}`);
  return parts.length > 0 ? parts.join(" · ") : "默认";
}

export function formatRuntime(spec: Spec | null): string {
  const runtime = spec?.runtime;
  if (!runtime) return "—";
  const parts = [runtime.mode, runtime.engine, runtime.gpu ? `gpu:${runtime.gpu}` : null].filter(
    (item): item is string => Boolean(item),
  );
  if (runtime.image) parts.push(runtime.image);
  return parts.length > 0 ? parts.join(" · ") : "—";
}

export function isActiveJob(job: Job): boolean {
  return job.status === "running" || job.status === "queued" || job.status === "lost";
}

export function filterJobs(jobs: Job[], jobFilter: JobFilter): Job[] {
  return jobs.filter((job) => {
    if (jobFilter === "all") return true;
    if (jobFilter === "running") return isActiveJob(job);
    if (jobFilter === "other") return job.status === "cancelled";
    return job.status === jobFilter;
  });
}
