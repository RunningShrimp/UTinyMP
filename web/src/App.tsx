import { useCallback, useEffect, useRef, useState } from "react";
import { DataLabPanel } from "./components/DataLabPanel";
import { DataReports } from "./components/DataReports";
import { DoctorPanel } from "./components/DoctorPanel";
import { FriendlyErrorBanner } from "./components/FriendlyErrorBanner";
import { HomeView } from "./components/HomeView";
import {
  CheckCircleIcon,
  DownloadIcon,
  PlusIcon,
  XCircleIcon,
} from "./components/Icons";
import { LogsPanel } from "./components/LogsPanel";
import { MetricChart } from "./components/MetricChart";
import { ModelConfigPanel } from "./components/ModelConfigPanel";
import { NewProjectModal } from "./components/NewProjectModal";
import { PlaygroundPanel } from "./components/PlaygroundPanel";
import { ProjectCodePage } from "./components/ProjectCodePage";
import {
  ProjectManageModal,
  type ProjectManageTab,
} from "./components/ProjectManageModal";
import { RecommendCard } from "./components/RecommendCard";
import { Sidebar } from "./components/Sidebar";
import { SettingsPanel } from "./components/SettingsPanel";
import { TopBar, type ActiveView, type UiMode } from "./components/TopBar";
import ChatView from "./components/ChatView";
import {
  ApiError,
  EXIT_CODE_APPROVAL,
  EXIT_CODE_CONCURRENT,
  EXIT_CODE_LEAK,
  addTarget,
  applyRecommend,
  deployProject,
  deployTarget,
  errorText,
  fetchDistill,
  fetchDistillTraces,
  fetchHealth,
  fetchJobSeries,
  fetchJobs,
  fetchProject,
  fetchProjects,
  fetchTargetStatus,
  fetchTargets,
  planDistill,
  removeTarget,
  runLeakageAudit,
  startDistill,
  startRun,
  stopJob,
  stopPlayground,
  testTarget,
  type DeployCheck,
  type DistillPlan,
  type DistillStatus,
  type DistillTrace,
  type Health,
  type Job,
  type JsonObject,
  type ProjectAction,
  type ProjectDeployResult,
  type ProjectDetail,
  type ProjectSummary,
  type Series,
  type Spec,
  type Target,
  type TargetProbe,
} from "./lib/api";
import {
  NATURAL_STEPS,
  THEME_STORAGE_KEY,
  nextTheme,
  resolveTheme,
  type ThemeMode,
} from "./lib/m1b_helpers";

type JobFilter = "all" | "running" | "succeeded" | "failed" | "other";
type AutoStepKey = "recommend" | "build" | "audit" | "train";
type AutoStepStatus = "idle" | "running" | "done" | "error" | "paused" | "cancelled";

type AutoRunState = {
  project: string;
  running: boolean;
  activeStep: AutoStepKey | null;
  steps: Record<AutoStepKey, AutoStepStatus>;
  statusMessage: string | null;
  errorDetail: string | null;
  errorHint: string | null;
  errorCode: number | null;
  failedStep: AutoStepKey | null;
  deployChecks: DeployCheck[];
};

type ProjectModalState =
  | { open: false }
  | { open: true; mode: "create" }
  | { open: true; mode: "upload"; projectName: string };

type ManageModalState =
  | { open: false }
  | { open: true; project: ProjectSummary | null; initialTab: ProjectManageTab };

type TrainConflictState = {
  detail: string;
  hint: string | null;
  action: ProjectAction;
};

const TOKEN_KEY = "ftflow.token";
const UI_MODE_KEY = "ftflow.ui_mode";
const LOCAL_TARGET = "local";
const JOB_POLL_INTERVAL_MS = 5000;
const AUTO_POLL_INTERVAL_MS = 2000;

const AUTO_STEPS: ReadonlyArray<{ key: AutoStepKey; index: number; label: string }> = [
  { key: "recommend", index: 1, label: "应用推荐" },
  { key: "build", index: 2, label: "构建数据" },
  { key: "audit", index: 3, label: "泄漏审计" },
  { key: "train", index: 4, label: "启动训练" },
];

/** 动作 id → 按钮文案：文案是展示层的事，动作集合由后端给。 */
const ACTION_LABELS: Record<string, string> = {
  "data.build": "构建数据",
  train: "开始训练",
  eval: "运行评测",
  playground: "在线试聊",
};

function assertNever(value: never): never {
  throw new Error(`未处理的分支状态：${String(value)}`);
}

function autoStepStatusLabel(status: AutoStepStatus): string {
  switch (status) {
    case "idle":
      return "待执行";
    case "running":
      return "执行中…";
    case "done":
      return "已完成";
    case "error":
      return "已中断";
    case "paused":
      return "需审批";
    case "cancelled":
      return "已取消";
    default:
      return assertNever(status);
  }
}

function createInitialAutoSteps(startAt: AutoStepKey): Record<AutoStepKey, AutoStepStatus> {
  const order: AutoStepKey[] = ["recommend", "build", "audit", "train"];
  const startIndex = order.indexOf(startAt);
  return {
    recommend: startIndex > 0 ? "done" : startIndex === 0 ? "running" : "idle",
    build: startIndex > 1 ? "done" : startIndex === 1 ? "running" : "idle",
    audit: startIndex > 2 ? "done" : startIndex === 2 ? "running" : "idle",
    train: startIndex === 3 ? "running" : "idle",
  };
}

function defaultHintForAutoError(code: number | null, step: AutoStepKey): string | null {
  if (code === EXIT_CODE_LEAK) {
    return "检测到数据分片缺失或训练集/评测集重叠（码 11）：请检查原始数据并重新构建数据后再试。";
  }
  if (code === EXIT_CODE_CONCURRENT) {
    return "当前 GPU 或该工程正被其它任务（训练/评测/在线试聊）占用（码 17）：请等待完成或先停止试聊后再重试。";
  }
  if (code === EXIT_CODE_APPROVAL) {
    return "此操作触发了审批门（码 6），请先确认风险或通过审批后再继续执行。";
  }
  if (step === "build") {
    return "可点击下方任务列表中的「看日志」定位失败原因，或重新上传数据后再试。";
  }
  return null;
}

function sleepAbortable(ms: number, signal: AbortSignal): Promise<void> {
  if (signal.aborted) return Promise.reject(new DOMException("Aborted", "AbortError"));
  return new Promise((resolve, reject) => {
    const onAbort = (): void => {
      window.clearTimeout(timer);
      reject(new DOMException("Aborted", "AbortError"));
    };
    const timer = window.setTimeout(() => {
      signal.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    signal.addEventListener("abort", onAbort, { once: true });
  });
}

async function pollJobUntilTerminal(
  projectName: string,
  jobId: string,
  initialStatus: string,
  token: string,
  signal: AbortSignal,
  onJobs: (rows: Job[]) => void,
): Promise<Job | null> {
  if (initialStatus === "succeeded") return null;
  if (initialStatus === "failed" || initialStatus === "cancelled" || initialStatus === "lost") {
    throw new Error(`数据构建任务 ${jobId} 结束状态为 ${initialStatus}`);
  }
  for (;;) {
    await sleepAbortable(AUTO_POLL_INTERVAL_MS, signal);
    const latest = await fetchJobs(projectName, token);
    if (signal.aborted) throw new DOMException("Aborted", "AbortError");
    onJobs(latest);
    const current = latest.find((item) => item.id === jobId);
    if (!current) continue;
    if (current.status === "succeeded") return current;
    if (
      current.status === "failed" ||
      current.status === "cancelled" ||
      current.status === "lost"
    ) {
      const exitPart = current.exit_code !== null ? `（退出码 ${current.exit_code}）` : "";
      throw new Error(`数据构建任务 ${jobId} 未成功：${current.status}${exitPart}`);
    }
  }
}

function safeStorageGet(key: string): string | null {
  try {
    return window.localStorage.getItem(key);
  } catch {
    return null;
  }
}

function safeStorageSet(key: string, value: string): void {
  try {
    window.localStorage.setItem(key, value);
  } catch {
    // 忽略存储受限环境
  }
}

function readInitialMode(): UiMode {
  return safeStorageGet(UI_MODE_KEY) === "developer" ? "developer" : "simple";
}

function readStoredTheme(): string | null {
  return safeStorageGet(THEME_STORAGE_KEY);
}

function applyDocumentTheme(theme: ThemeMode): void {
  document.documentElement.dataset.theme = theme;
  safeStorageSet(THEME_STORAGE_KEY, theme);
  const meta = document.querySelector('meta[name="theme-color"]');
  if (meta) {
    const bg = window.getComputedStyle(document.documentElement).getPropertyValue("--bg").trim();
    if (bg) meta.setAttribute("content", bg);
  }
}

function projectDisplayName(summary: ProjectSummary): string {
  return summary.display_name || summary.name;
}

function quickActionForError(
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

function formatTime(iso: string | null): string {
  if (!iso) return "—";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString("zh-CN", { hour12: false });
}

/** 指标里的数字：没有就显示破折号，不显示 0（0 会被误读成「没占显存」）。 */
function formatNumber(value: number | null | undefined, digits: number): string {
  if (value === null || value === undefined) return "—";
  return value.toFixed(digits);
}

/** 秒 → 人看的时长。 */
function formatDuration(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined) return "—";
  if (seconds < 60) return `${Math.round(seconds)}s`;
  const minutes = Math.floor(seconds / 60);
  return `${minutes}m${Math.round(seconds % 60)}s`;
}

/** 管线步骤的参数原样展示：参数是 dict，键值对拼成一行即可。 */
function paramsText(params: JsonObject | null): string {
  if (!params) return "";
  return Object.entries(params)
    .map(([key, value]) => `${key}=${String(value)}`)
    .join(" ");
}

function formatEfficiency(efficiency: Record<string, boolean | null> | null | undefined): string {
  if (!efficiency) return "—";
  const parts = Object.entries(efficiency)
    .filter(([, value]) => value !== null)
    .map(([key, value]) => `${key}=${value ? "开" : "关"}`);
  return parts.length > 0 ? parts.join(" · ") : "默认";
}

function formatRuntime(spec: Spec | null): string {
  const runtime = spec?.runtime;
  if (!runtime) return "—";
  const parts = [runtime.mode, runtime.engine, runtime.gpu ? `gpu:${runtime.gpu}` : null].filter(
    (item): item is string => Boolean(item),
  );
  if (runtime.image) parts.push(runtime.image);
  return parts.length > 0 ? parts.join(" · ") : "—";
}

function isActiveJob(job: Job): boolean {
  return job.status === "running" || job.status === "queued" || job.status === "lost";
}

export default function App() {
  const [token, setToken] = useState(() => safeStorageGet(TOKEN_KEY) ?? "");
  const [lastAuthStatus, setLastAuthStatus] = useState<number | null>(null);
  const [theme, setTheme] = useState<ThemeMode>(() =>
    resolveTheme(
      typeof document !== "undefined"
        ? (document.documentElement.dataset.theme ?? readStoredTheme())
        : null,
    ),
  );
  const [uiMode, setUiMode] = useState<UiMode>(readInitialMode);
  const [devToolsOpen, setDevToolsOpen] = useState(false);
  const [recommendDetailsOpen, setRecommendDetailsOpen] = useState(false);
  // 视图切换不引路由库：主视图互斥渲染，默认首页提供双起点与一键示例体验。
  const [view, setView] = useState<ActiveView>("home");
  const [health, setHealth] = useState<Health | null>(null);
  const [projects, setProjects] = useState<ProjectSummary[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [detail, setDetail] = useState<ProjectDetail | null>(null);
  const [jobs, setJobs] = useState<Job[]>([]);
  const [error, setError] = useState<unknown>(null);
  const [loading, setLoading] = useState(false);
  const [busy, setBusy] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [logTarget, setLogTarget] = useState<{ project: string; jobId: string } | null>(null);
  const [logEpoch, setLogEpoch] = useState(0);
  const [seriesTarget, setSeriesTarget] = useState<{
    project: string;
    jobId: string;
    data: Series;
  } | null>(null);
  const [distill, setDistill] = useState<DistillStatus | null>(null);
  const [distillPlan, setDistillPlan] = useState<DistillPlan | null>(null);
  const [distillTraces, setDistillTraces] = useState<DistillTrace[]>([]);
  const [traceSource, setTraceSource] = useState("");
  const [distillBusy, setDistillBusy] = useState(false);
  const [targets, setTargets] = useState<Target[]>([]);
  const [targetForm, setTargetForm] = useState({ alias: "", host: "", user: "", port: "22" });
  const [targetBusy, setTargetBusy] = useState<string | null>(null);
  const [targetNote, setTargetNote] = useState<string | null>(null);
  const [targetProbe, setTargetProbe] = useState<TargetProbe | null>(null);
  const [targetNeedsKey, setTargetNeedsKey] = useState<string | null>(null);
  const [targetHint, setTargetHint] = useState<string | null>(null);
  // PERF-09：detailTick 仅在 Spec/数据变化时递增；jobsTick 仅供任务轮询使用。
  const [detailTick, setDetailTick] = useState(0);
  const [jobsTick, setJobsTick] = useState(0);
  const [jobFilter, setJobFilter] = useState<JobFilter>("all");
  // UX-05：默认 "local"，切换远端目标时同步传给 RecommendCard 与部署按钮。
  const [deployPick, setDeployPick] = useState(LOCAL_TARGET);
  const [deployResult, setDeployResult] = useState<ProjectDeployResult | null>(null);
  const [deployBusy, setDeployBusy] = useState(false);
  // ADR-0022：新建/上传向导弹窗、一键串联状态机、推荐刷新键与显存占用冲突引导。
  const [projectModal, setProjectModal] = useState<ProjectModalState>({ open: false });
  const [manageModal, setManageModal] = useState<ManageModalState>({ open: false });
  const [recommendRefreshKey, setRecommendRefreshKey] = useState(0);
  const [autoRun, setAutoRun] = useState<AutoRunState | null>(null);
  const [autoConfirmOpen, setAutoConfirmOpen] = useState(false);
  const [trainConflict, setTrainConflict] = useState<TrainConflictState | null>(null);
  const [stoppingPlayground, setStoppingPlayground] = useState(false);

  const autoAbortRef = useRef<AbortController | null>(null);
  const prevActiveRef = useRef<{ project: string | null; active: boolean }>({
    project: null,
    active: false,
  });

  const isSimple = uiMode === "simple";
  const showDevPanels = !isSimple || devToolsOpen;
  const recommendTarget = deployPick === LOCAL_TARGET ? undefined : deployPick;
  const runningJobsCount = jobs.filter(
    (job) => job.status === "running" || job.status === "lost",
  ).length;

  useEffect(() => {
    applyDocumentTheme(theme);
  }, [theme]);

  const recordError = useCallback((caught: unknown) => {
    if (caught instanceof ApiError && caught.status === 401) {
      setLastAuthStatus(401);
    }
    setError(caught);
  }, []);

  const handleChildAuthError = useCallback((caught: unknown) => {
    if (caught instanceof ApiError && caught.status === 401) {
      setLastAuthStatus(401);
    }
  }, []);

  const handleDataOrConfigChanged = useCallback(() => {
    setDetailTick((tick) => tick + 1);
    setRecommendRefreshKey((key) => key + 1);
  }, []);

  function updateUiMode(next: UiMode): void {
    setUiMode(next);
    safeStorageSet(UI_MODE_KEY, next);
  }

  function updateToken(value: string): void {
    setToken(value);
    setLastAuthStatus(null);
    safeStorageSet(TOKEN_KEY, value);
  }

  const refresh = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [healthRes, projectsRes, targetsRes] = await Promise.allSettled([
        fetchHealth(token),
        fetchProjects(token),
        fetchTargets(token),
      ]);
      if (healthRes.status === "fulfilled") {
        setHealth(healthRes.value);
      } else {
        setHealth(null);
      }
      if (projectsRes.status === "fulfilled") {
        const nextProjects = projectsRes.value;
        setProjects(nextProjects);
        setSelected((previous) =>
          previous && nextProjects.some((entry) => entry.name === previous)
            ? previous
            : (nextProjects[0]?.name ?? null),
        );
      }
      if (targetsRes.status === "fulfilled") {
        setTargets(targetsRes.value);
      }
      const failures = [healthRes, projectsRes, targetsRes].flatMap((result) =>
        result.status === "rejected" ? [result.reason] : [],
      );
      if (failures.length === 0) {
        setLastAuthStatus(null);
        setDetailTick((tick) => tick + 1);
        setJobsTick((tick) => tick + 1);
      } else {
        const authFailure = failures.find(
          (cause) => cause instanceof ApiError && cause.status === 401,
        );
        if (authFailure !== undefined) {
          recordError(authFailure);
        } else {
          recordError(failures[0]);
        }
        if (projectsRes.status === "fulfilled") {
          setDetailTick((tick) => tick + 1);
          setJobsTick((tick) => tick + 1);
        }
      }
    } finally {
      setLoading(false);
    }
  }, [token, recordError]);

  function handleApplyToken(next: string): void {
    if (next === token) {
      setLastAuthStatus(null);
      void refresh();
      return;
    }
    updateToken(next);
  }

  useEffect(() => {
    void refresh();
  }, [refresh]);

  // 切换工程时清掉旧工程的日志流、曲线、部署结果与一键串联状态。
  useEffect(() => {
    autoAbortRef.current?.abort();
    autoAbortRef.current = null;
    setAutoRun(null);
    setAutoConfirmOpen(false);
    setTrainConflict(null);
    setLogTarget(null);
    setSeriesTarget(null);
    setDeployResult(null);
    setDistillPlan(null);
    setRecommendDetailsOpen(false);
    prevActiveRef.current = { project: selected, active: false };
  }, [selected]);

  // 组件卸载时中止任何正在等待的一键串联轮询。
  useEffect(() => {
    return () => {
      autoAbortRef.current?.abort();
      autoAbortRef.current = null;
    };
  }, []);

  // 离开工程工作台时关闭当前日志流，切回时不静默重连。
  useEffect(() => {
    if (view !== "workspace") setLogTarget(null);
  }, [view]);

  // 工程详情（Spec/actions）：只在工程变化或 detailTick 递增时拉取，不随任务轮询重拉。
  useEffect(() => {
    if (!selected) {
      setDetail(null);
      return;
    }
    let alive = true;
    fetchProject(selected, token)
      .then((nextDetail) => {
        if (alive) setDetail(nextDetail);
      })
      .catch((caught: unknown) => {
        if (alive) recordError(caught);
      });
    return () => {
      alive = false;
    };
  }, [selected, token, detailTick, recordError]);

  // 任务列表：独立于 Spec 详情轮询（PERF-09）。
  useEffect(() => {
    if (!selected) {
      setJobs([]);
      return;
    }
    let alive = true;
    fetchJobs(selected, token)
      .then((nextJobs) => {
        if (alive) setJobs(nextJobs);
      })
      .catch((caught: unknown) => {
        if (alive) recordError(caught);
      });
    return () => {
      alive = false;
    };
  }, [selected, token, jobsTick, recordError]);

  // 运行中任务每 5s 仅刷新 GET /jobs；终态自动停表，且终态瞬间刷新一次数据/报告。
  const hasActiveJob = jobs.some(isActiveJob);
  useEffect(() => {
    if (!selected || !hasActiveJob) return;
    const timer = window.setTimeout(() => setJobsTick((tick) => tick + 1), JOB_POLL_INTERVAL_MS);
    return () => window.clearTimeout(timer);
  }, [selected, hasActiveJob, jobsTick]);

  useEffect(() => {
    const prev = prevActiveRef.current;
    if (prev.project === selected && prev.active && !hasActiveJob) {
      setDetailTick((tick) => tick + 1);
    }
    prevActiveRef.current = { project: selected, active: hasActiveJob };
  }, [selected, hasActiveJob]);

  // 蒸馏数据仅在开发者模式或展开开发者工具时加载，减少简洁模式请求数。
  useEffect(() => {
    if (!selected || !showDevPanels) {
      setDistill(null);
      setDistillTraces([]);
      return;
    }
    let alive = true;
    Promise.all([fetchDistill(selected, token), fetchDistillTraces(selected, token, traceSource)])
      .then(([nextStatus, nextTraces]) => {
        if (!alive) return;
        setDistill(nextStatus);
        setDistillTraces(nextTraces);
      })
      .catch((caught: unknown) => {
        if (alive) recordError(caught);
      });
    return () => {
      alive = false;
    };
  }, [selected, token, traceSource, showDevPanels, recordError]);

  const shownJobs = jobs.filter((job) => {
    if (jobFilter === "all") return true;
    if (jobFilter === "running") return isActiveJob(job);
    if (jobFilter === "other") return job.status === "cancelled";
    return job.status === jobFilter;
  });

  const summary = projects.find((entry) => entry.name === selected) ?? null;
  const spec = detail?.name === selected ? (detail.spec ?? null) : null;
  const step = spec?.training.steps[0] ?? null;
  const pipeline = spec?.data.pipeline ?? [];
  const actions: ProjectAction[] = detail?.name === selected ? (detail.actions ?? []) : [];
  const dataAction = actions.find((action) => action.id === "data.build") ?? null;
  const trainAction = actions.find((action) => action.id === "train") ?? null;

  const reloadJobs = useCallback(
    async (name: string): Promise<void> => {
      setJobs(await fetchJobs(name, token));
    },
    [token],
  );

  const handleLogDone = useCallback(
    (jobId: string, status: string) => {
      setNotice(`任务 ${jobId} 结束：${status}`);
      if (selected) void reloadJobs(selected);
    },
    [selected, reloadJobs],
  );

  const handleLogError = useCallback((message: string) => setError(message), []);
  const handleLogNote = useCallback((message: string) => setNotice(message), []);
  const handleLogClose = useCallback(() => setLogTarget(null), []);

  function openLog(job: Job): void {
    if (!summary) return;
    setLogTarget({ project: summary.name, jobId: job.id });
    setLogEpoch((epoch) => epoch + 1);
  }

  async function estimateDistill(): Promise<void> {
    if (!selected) return;
    setDistillBusy(true);
    setError(null);
    try {
      setDistillPlan(await planDistill(selected, token, 1200));
    } catch (caught) {
      recordError(caught);
    } finally {
      setDistillBusy(false);
    }
  }

  async function runDistill(): Promise<void> {
    if (!selected) return;
    setDistillBusy(true);
    setError(null);
    try {
      const started = await startDistill(selected, token, null);
      setNotice(`蒸馏任务已启动：${started.job.id}`);
      setJobs(await fetchJobs(selected, token));
      setDistill(await fetchDistill(selected, token));
    } catch (caught) {
      recordError(caught);
    } finally {
      setDistillBusy(false);
    }
  }

  async function showSeries(job: Job): Promise<void> {
    if (!summary) return;
    const projectName = summary.name;
    setBusy(job.id);
    setError(null);
    try {
      const data = await fetchJobSeries(projectName, job.id, token);
      setSeriesTarget({ project: projectName, jobId: job.id, data });
    } catch (caught) {
      recordError(caught);
    } finally {
      setBusy(null);
    }
  }

  const handleEvalStarted = useCallback(
    (job: Job) => {
      setNotice(`评测任务 ${job.id} 已启动（${job.status}），完成后将自动刷新评测结果。`);
      setJobsTick((tick) => tick + 1);
      if (!isActiveJob(job)) {
        setDetailTick((tick) => tick + 1);
      }
      if (selected) {
        void fetchJobs(selected, token)
          .then((rows) => {
            setJobs(rows);
            const matched = rows.find((item) => item.id === job.id);
            if (matched && !isActiveJob(matched)) {
              setDetailTick((tick) => tick + 1);
            }
          })
          .catch(() => {
            // 常规轮询会接管后续刷新
          });
      }
    },
    [selected, token],
  );

  const handlePlaygroundStatusChange = useCallback(
    (_running: boolean) => {
      setJobsTick((tick) => tick + 1);
    },
    [],
  );

  function openNewProjectModal(): void {
    setProjectModal({ open: true, mode: "create" });
  }

  function openUploadDataModal(projectName: string): void {
    setProjectModal({ open: true, mode: "upload", projectName });
  }

  function openManageModal(project: ProjectSummary, initialTab: ProjectManageTab = "rename"): void {
    setManageModal({ open: true, project, initialTab });
  }

  function openTrashModal(): void {
    setManageModal({ open: true, project: summary, initialTab: "trash" });
  }

  const handleSelectProject = useCallback((projectName: string) => {
    setSelected(projectName);
    setView("workspace");
  }, []);

  const handleProjectCreated = useCallback(
    (projectName: string) => {
      setNotice(`已创建微调工程 ${projectName}`);
      setSelected(projectName);
      setView("workspace");
      void fetchProjects(token)
        .then((rows) => {
          setProjects(rows);
          setSelected(projectName);
          setDetailTick((tick) => tick + 1);
          setJobsTick((tick) => tick + 1);
          setRecommendRefreshKey((key) => key + 1);
        })
        .catch(() => {
          setDetailTick((tick) => tick + 1);
          setRecommendRefreshKey((key) => key + 1);
        });
    },
    [token],
  );

  const handleTutorialCreated = useCallback(
    (projectName: string, displayName: string | null) => {
      setNotice(`已创建示例工程「${displayName || projectName}」，可从第 1 步开始体验。`);
      setSelected(projectName);
      setView("workspace");
      void fetchProjects(token)
        .then((rows) => {
          setProjects(rows);
          setSelected(projectName);
          setDetailTick((tick) => tick + 1);
          setJobsTick((tick) => tick + 1);
          setRecommendRefreshKey((key) => key + 1);
        })
        .catch(() => {
          setDetailTick((tick) => tick + 1);
        });
    },
    [token],
  );

  const handleProjectManaged = useCallback(
    (nextSelected?: string | null) => {
      void fetchProjects(token)
        .then((rows) => {
          setProjects(rows);
          setSelected((previous) => {
            if (typeof nextSelected === "string") return nextSelected;
            return previous && rows.some((entry) => entry.name === previous)
              ? previous
              : (rows[0]?.name ?? null);
          });
          setManageModal((current) => {
            if (!current.open || !current.project) return current;
            const refreshedProject =
              rows.find((entry) => entry.name === current.project?.name) ?? null;
            return { ...current, project: refreshedProject };
          });
          setDetailTick((tick) => tick + 1);
          setJobsTick((tick) => tick + 1);
        })
        .catch((caught: unknown) => {
          recordError(caught);
        });
    },
    [token, recordError],
  );

  const handleDataImported = useCallback((projectName: string) => {
    setNotice(`数据已导入工程 ${projectName}，可以点击「构建数据」或「一键按推荐执行」。`);
    setDetailTick((tick) => tick + 1);
    setRecommendRefreshKey((key) => key + 1);
  }, []);

  const handleModalClose = useCallback((selectedProject?: string) => {
    setProjectModal({ open: false });
    if (selectedProject) {
      setSelected(selectedProject);
      setView("workspace");
    }
  }, []);

  function cancelAutoPipeline(): void {
    autoAbortRef.current?.abort();
  }

  async function runAutoPipeline(
    projectName: string,
    startAt: AutoStepKey = "recommend",
  ): Promise<void> {
    autoAbortRef.current?.abort();
    const controller = new AbortController();
    autoAbortRef.current = controller;
    const { signal } = controller;

    setError(null);
    setNotice(null);
    setAutoConfirmOpen(false);
    setTrainConflict(null);
    setDeployResult(null);

    const order: AutoStepKey[] = ["recommend", "build", "audit", "train"];
    const startIdx = order.indexOf(startAt);
    let currentStep: AutoStepKey = startAt;

    const patchAuto = (updater: (prev: AutoRunState) => AutoRunState): void => {
      setAutoRun((prev) => (prev && prev.project === projectName ? updater(prev) : prev));
    };

    setAutoRun({
      project: projectName,
      running: true,
      activeStep: startAt,
      steps: createInitialAutoSteps(startAt),
      statusMessage: "正在按序执行推荐配置、数据构建、防泄漏审计与训练启动…",
      errorDetail: null,
      errorHint: null,
      errorCode: null,
      failedStep: null,
      deployChecks: [],
    });

    try {
      if (startIdx <= 0) {
        currentStep = "recommend";
        patchAuto((prev) => ({
          ...prev,
          activeStep: "recommend",
          statusMessage: "第 1/4 步：正在按目标硬件写入推荐配置…",
          steps: { ...prev.steps, recommend: "running" },
        }));
        await applyRecommend(token, projectName, recommendTarget);
        if (signal.aborted) throw new DOMException("Aborted", "AbortError");
        setDetailTick((tick) => tick + 1);
        setRecommendRefreshKey((key) => key + 1);
        patchAuto((prev) => ({
          ...prev,
          steps: { ...prev.steps, recommend: "done" },
        }));
      }

      if (startIdx <= 1) {
        currentStep = "build";
        patchAuto((prev) => ({
          ...prev,
          activeStep: "build",
          statusMessage: "第 2/4 步：正在启动数据构建任务…",
          steps: { ...prev.steps, build: "running" },
        }));
        const buildRun = await startRun(projectName, "data.build", token);
        if (signal.aborted) throw new DOMException("Aborted", "AbortError");
        setJobsTick((tick) => tick + 1);
        patchAuto((prev) => ({
          ...prev,
          statusMessage: `第 2/4 步：数据构建任务 ${buildRun.job.id} 进行中，正在等待终态…`,
        }));
        await pollJobUntilTerminal(
          projectName,
          buildRun.job.id,
          buildRun.job.status,
          token,
          signal,
          (rows) => setJobs(rows),
        );
        setDetailTick((tick) => tick + 1);
        patchAuto((prev) => ({
          ...prev,
          steps: { ...prev.steps, build: "done" },
        }));
      }

      if (startIdx <= 2) {
        currentStep = "audit";
        patchAuto((prev) => ({
          ...prev,
          activeStep: "audit",
          statusMessage: "第 3/4 步：正在执行防泄漏审计（R2）…",
          steps: { ...prev.steps, audit: "running" },
        }));
        await runLeakageAudit(projectName, token);
        if (signal.aborted) throw new DOMException("Aborted", "AbortError");
        setDetailTick((tick) => tick + 1);
        patchAuto((prev) => ({
          ...prev,
          steps: { ...prev.steps, audit: "done" },
        }));
      }

      currentStep = "train";
      patchAuto((prev) => ({
        ...prev,
        activeStep: "train",
        statusMessage:
          deployPick === LOCAL_TARGET
            ? "第 4/4 步：正在启动本机微调训练…"
            : `第 4/4 步：正在向 ${deployPick} 派发微调训练…`,
        steps: { ...prev.steps, train: "running" },
      }));

      if (deployPick === LOCAL_TARGET) {
        const trainRun = await startRun(projectName, "train", token);
        if (signal.aborted) throw new DOMException("Aborted", "AbortError");
        setJobsTick((tick) => tick + 1);
        await reloadJobs(projectName);
        patchAuto((prev) => ({
          ...prev,
          running: false,
          activeStep: null,
          steps: { ...prev.steps, train: "done" },
          statusMessage: `自动串联 4 步已完成！训练任务 ${trainRun.job.id} 已启动，可在下方第 3 步「训练监控」实时观察日志与 loss 曲线。`,
        }));
      } else {
        const deployed = await deployProject(projectName, deployPick, token);
        setDeployResult(deployed);
        if (signal.aborted) throw new DOMException("Aborted", "AbortError");
        if (!deployed.accepted) {
          const isApproval = deployed.code === EXIT_CODE_APPROVAL;
          patchAuto((prev) => ({
            ...prev,
            running: false,
            activeStep: null,
            failedStep: "train",
            steps: { ...prev.steps, train: isApproval ? "paused" : "error" },
            statusMessage: null,
            errorDetail: deployed.detail,
            errorHint:
              deployed.hint ??
              defaultHintForAutoError(deployed.code ?? null, "train") ??
              "请按下方预检清单修复后再重试。",
            errorCode: deployed.code ?? null,
            deployChecks: deployed.checks,
          }));
          return;
        }
        setJobsTick((tick) => tick + 1);
        patchAuto((prev) => ({
          ...prev,
          running: false,
          activeStep: null,
          steps: { ...prev.steps, train: "done" },
          statusMessage: `自动串联 4 步已完成！远端训练任务 ${deployed.jobId} 已派发到 ${deployPick}，可在第 3 步「训练监控」查看状态。`,
        }));
      }
    } catch (caught) {
      if (signal.aborted) {
        patchAuto((prev) => ({
          ...prev,
          running: false,
          activeStep: null,
          steps: { ...prev.steps, [currentStep]: "cancelled" },
          statusMessage:
            "已停止自动串联等待。已经启动的后台任务不会被强杀，可在第 3 步「训练监控」任务列表中继续观察或手动停止。",
        }));
        return;
      }
      if (currentStep === "audit") {
        setDetailTick((tick) => tick + 1);
      }
      const apiErr = caught instanceof ApiError ? caught : null;
      const isApproval =
        apiErr !== null &&
        (apiErr.code === EXIT_CODE_APPROVAL ||
          apiErr.type === "urn:ftflow:error:approval-required");
      const detailText = apiErr ? apiErr.detail : errorText(caught);
      const hintText =
        apiErr?.hint ?? defaultHintForAutoError(apiErr?.code ?? null, currentStep);
      patchAuto((prev) => ({
        ...prev,
        running: false,
        activeStep: null,
        failedStep: currentStep,
        steps: { ...prev.steps, [currentStep]: isApproval ? "paused" : "error" },
        statusMessage: null,
        errorDetail: detailText,
        errorHint: hintText,
        errorCode: apiErr?.code ?? null,
      }));
    } finally {
      if (autoAbortRef.current === controller) {
        autoAbortRef.current = null;
      }
    }
  }

  async function handleStopPlaygroundAndRetryAuto(projectName: string): Promise<void> {
    setStoppingPlayground(true);
    setError(null);
    try {
      await stopPlayground(projectName, token);
      setNotice("已停止在线试聊释放显存，正在重新启动训练…");
      await runAutoPipeline(projectName, "train");
    } catch (caught) {
      recordError(caught);
    } finally {
      setStoppingPlayground(false);
    }
  }

  async function runAction(action: ProjectAction): Promise<void> {
    if (!summary) return;
    setBusy(action.id);
    setError(null);
    setNotice(null);
    setTrainConflict(null);
    try {
      const result = await startRun(summary.name, action.id, token);
      const cliSuffix = isSimple ? "" : ` · ${result.cli ?? action.cli}`;
      setNotice(
        `${result.replayed ? "复用已有任务" : "已启动"} ${result.job.id}（${result.job.status}）${cliSuffix}`,
      );
      await reloadJobs(summary.name);
    } catch (caught) {
      if (
        action.id === "train" &&
        caught instanceof ApiError &&
        (caught.code === EXIT_CODE_CONCURRENT || caught.status === 409)
      ) {
        setTrainConflict({
          detail: caught.detail,
          hint: caught.hint,
          action,
        });
      }
      recordError(caught);
    } finally {
      setBusy(null);
    }
  }

  async function handleStopPlaygroundAndRetryTrain(): Promise<void> {
    if (!summary || !trainConflict) return;
    const retryAction = trainConflict.action;
    setStoppingPlayground(true);
    setError(null);
    try {
      await stopPlayground(summary.name, token);
      setTrainConflict(null);
      setNotice("已停止在线试聊释放显存，正在重新启动训练…");
      await runAction(retryAction);
    } catch (caught) {
      recordError(caught);
    } finally {
      setStoppingPlayground(false);
    }
  }

  async function stopRunning(job: Job): Promise<void> {
    if (!summary) return;
    if (!window.confirm(`停止 ${job.id}？会向进程组发 SIGTERM，宽限期后强杀。`)) return;
    setBusy(job.id);
    setError(null);
    setNotice(null);
    try {
      const result = await stopJob(summary.name, job.id, token);
      setNotice(`已停止 ${job.id}${!isSimple && result.cli ? `（${result.cli}）` : ""}`);
      await reloadJobs(summary.name);
    } catch (caught) {
      recordError(caught);
    } finally {
      setBusy(null);
    }
  }

  /** 远端派发（pages/jobs.md）：POST /deploy，202 刷新任务表，422 渲染 checks。 */
  async function handleDeploy(): Promise<void> {
    if (!summary || deployPick === LOCAL_TARGET) return;
    setDeployBusy(true);
    setError(null);
    try {
      const result = await deployProject(summary.name, deployPick, token);
      setDeployResult(result);
      if (result.accepted) setJobsTick((tick) => tick + 1);
    } catch (caught) {
      recordError(caught);
    } finally {
      setDeployBusy(false);
    }
  }

  async function handleAddTarget(): Promise<void> {
    setTargetBusy("add");
    setTargetNote(null);
    setTargetNeedsKey(null);
    setTargetHint(null);
    try {
      const alias = targetForm.alias.trim();
      const host = targetForm.host.trim();
      const user = targetForm.user.trim();
      const port = Number(targetForm.port);
      if (!alias || !host || !user) {
        throw new Error("别名、主机与用户名都要填");
      }
      if (!Number.isInteger(port) || port < 1 || port > 65535) {
        throw new Error("端口要在 1–65535");
      }
      const created = await addTarget(token, { alias, host, user, port });
      setTargets((rows) => [...rows, created].sort((a, b) => a.alias.localeCompare(b.alias)));
      setTargetForm({ alias: "", host: "", user: "", port: "22" });
      setTargetNote(`已登记 ${created.alias}；下一步点「测试」确认能连上`);
    } catch (caught) {
      setTargetNote(errorText(caught));
    } finally {
      setTargetBusy(null);
    }
  }

  async function handleTestTarget(alias: string, acceptNewHostKey = false): Promise<void> {
    setTargetBusy(`test:${alias}`);
    setTargetNote(null);
    try {
      const probe = await testTarget(token, alias, acceptNewHostKey);
      setTargetProbe(probe);
      setTargetNeedsKey(null);
      setTargetHint(null);
      setTargetNote(null);
    } catch (caught) {
      setTargetProbe(null);
      const message = caught instanceof ApiError ? caught.detail : errorText(caught);
      // 指纹错误按 type 分族：unconfirmed（首次连接）可确认重试；mismatch（指纹变了）无条件拒绝。
      setTargetNeedsKey(
        caught instanceof ApiError && caught.type === "urn:ftflow:error:host-key-unconfirmed"
          ? alias
          : null,
      );
      setTargetHint(caught instanceof ApiError ? caught.hint : null);
      setTargetNote(message);
    } finally {
      setTargetBusy(null);
    }
  }

  async function handleTargetStatus(alias: string): Promise<void> {
    setTargetBusy(`status:${alias}`);
    setTargetNote(null);
    setTargetNeedsKey(null);
    setTargetHint(null);
    try {
      const status = await fetchTargetStatus(token, alias);
      const state = status.running
        ? `running pid=${status.pid} port=${status.port} v${status.version ?? "?"}`
        : status.installed
          ? "已安装但没在跑"
          : "未安装";
      setTargetNote(`${alias}：${state}`);
    } catch (caught) {
      setTargetNote(errorText(caught));
    } finally {
      setTargetBusy(null);
    }
  }

  async function handleDeployTarget(alias: string): Promise<void> {
    setTargetBusy(`deploy:${alias}`);
    setTargetNote(null);
    setTargetNeedsKey(null);
    setTargetHint(null);
    try {
      const result = await deployTarget(token, alias, { python: null, unit: "auto", force: false });
      setTargetNote(
        `${alias}：${result.status}（${result.action}）` +
          (result.pid ? ` pid=${result.pid}` : "") +
          (result.port ? ` port=${result.port}` : "") +
          (result.unit ? ` unit=${result.unit}` : ""),
      );
      await refresh();
    } catch (caught) {
      setTargetNote(errorText(caught));
    } finally {
      setTargetBusy(null);
    }
  }

  async function handleRemoveTarget(alias: string): Promise<void> {
    setTargetBusy(`remove:${alias}`);
    setTargetNote(null);
    setTargetNeedsKey(null);
    setTargetHint(null);
    try {
      await removeTarget(token, alias);
      setTargets((rows) => rows.filter((row) => row.alias !== alias));
      if (deployPick === alias) setDeployPick(LOCAL_TARGET);
      setTargetNote(`已删除 ${alias}（远端 agent 不会自动停，需要时手动 systemctl --user stop）`);
    } catch (caught) {
      setTargetNote(errorText(caught));
    } finally {
      setTargetBusy(null);
    }
  }

  function renderRemoteTargetsCard() {
    return (
      <section className="card">
        <h3>远程目标</h3>
        <p className="muted">
          登记 SSH 主机 → 测试连通与环境 → 安装/升级远端 agent。安装会在目标机
          <code> ~/.ftflow/agent </code>
          下放代码，并按目标机是否有 systemd 决定常驻方式。
        </p>
        <div className="target-form">
          <input
            placeholder="别名，如 linux101"
            value={targetForm.alias}
            onChange={(event) => setTargetForm({ ...targetForm, alias: event.target.value })}
          />
          <input
            placeholder="主机或 IP"
            value={targetForm.host}
            onChange={(event) => setTargetForm({ ...targetForm, host: event.target.value })}
          />
          <input
            placeholder="例如 ubuntu 或 root"
            value={targetForm.user}
            onChange={(event) => setTargetForm({ ...targetForm, user: event.target.value })}
          />
          <input
            className="short"
            placeholder="22"
            value={targetForm.port}
            onChange={(event) => setTargetForm({ ...targetForm, port: event.target.value })}
          />
          <button onClick={() => void handleAddTarget()} disabled={targetBusy !== null}>
            {targetBusy === "add" ? "登记中…" : "登记"}
          </button>
        </div>
        {targetNote && !targetNeedsKey ? <p className="banner">{targetNote}</p> : null}
        {targetNeedsKey ? (
          <div className="notice error">
            <p className="mono fingerprint">{targetNote}</p>
            <p className="muted small">
              {targetHint ??
                "核对 SHA256 无误后再确认；确认后指纹钉住，之后变了直接拒绝（退出码 18）。"}
            </p>
            <button
              onClick={() => void handleTestTarget(targetNeedsKey, true)}
              disabled={targetBusy !== null}
            >
              确认指纹并重试
            </button>
          </div>
        ) : null}
        {targetProbe ? (
          <p className="muted mono">
            {targetProbe.alias} · {targetProbe.system} · python {targetProbe.python} · GPU{" "}
            {targetProbe.gpu ?? "无"} · agent 目录{targetProbe.agentDirExists ? "存在" : "不存在"}
          </p>
        ) : null}
        {targets.length === 0 ? (
          <p className="muted">还没有登记远程目标。</p>
        ) : (
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>别名</th>
                  <th>地址</th>
                  <th>agent</th>
                  <th>操作</th>
                </tr>
              </thead>
              <tbody>
                {targets.map((entry) => {
                  const rowBusy = targetBusy?.endsWith(`:${entry.alias}`) ?? false;
                  return (
                    <tr key={entry.alias}>
                      <td className="mono">{entry.alias}</td>
                      <td className="mono">
                        {entry.user}@{entry.host}:{entry.port}
                      </td>
                      <td className="muted">
                        {entry.version ? `${entry.version} · ${entry.unit ?? "nohup"}` : "未安装"}
                      </td>
                      <td>
                        <div className="row-actions">
                          <button
                            onClick={() => void handleTestTarget(entry.alias)}
                            disabled={rowBusy || targetBusy !== null}
                          >
                            测试
                          </button>
                          <button
                            onClick={() => void handleTargetStatus(entry.alias)}
                            disabled={rowBusy || targetBusy !== null}
                          >
                            状态
                          </button>
                          <button
                            onClick={() => void handleDeployTarget(entry.alias)}
                            disabled={rowBusy || targetBusy !== null}
                          >
                            {rowBusy ? "部署中…" : "安装/升级"}
                          </button>
                          <button
                            className="danger"
                            onClick={() => void handleRemoveTarget(entry.alias)}
                            disabled={rowBusy || targetBusy !== null}
                          >
                            删除
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
    );
  }

  function renderTargetPicker() {
    if (targets.length === 0) return null;
    return (
      <div className="chips" role="group" aria-label="选择运行目标">
        <button
          className={`chip ${deployPick === LOCAL_TARGET ? "active" : ""}`}
          onClick={() => setDeployPick(LOCAL_TARGET)}
        >
          本机
        </button>
        {targets.map((target) => (
          <button
            key={target.alias}
            className={`chip ${deployPick === target.alias ? "active" : ""}`}
            onClick={() => setDeployPick(target.alias)}
          >
            {target.alias}
          </button>
        ))}
      </div>
    );
  }

  function renderDeployFeedback() {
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

  function renderBasicInfoCard(activeSummary: ProjectSummary) {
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
          <dd className="mono">{activeSummary.version ?? "—"}</dd>
          <dt>目标</dt>
          <dd>{activeSummary.goal ?? "—"}</dd>
          <dt>apiVersion</dt>
          <dd className="mono">{spec?.apiVersion || "—"}</dd>
        </dl>
      </section>
    );
  }

  function renderPipelineCard() {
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

  function renderDistillCard(projectName: string) {
    return (
      <section className="card">
        <h3>蒸馏</h3>
        {!distill ? (
          <p className="muted">读取中…</p>
        ) : (
          <>
            <p className="muted">
              样本 {distill.samples} · 完成 {distill.done} · 失败 {distill.failed} · 缓存{" "}
              {distill.cached} · 截断 {distill.truncated} · 花费 {distill.spend} {distill.currency}
              {distill.traceFile ? ` · ${distill.traceFile}` : ""}
            </p>
            <div className="actions">
              <div className="action">
                <button onClick={() => void estimateDistill()} disabled={distillBusy}>
                  预估成本
                </button>
                <code className="cli">ftflow distill plan {projectName}</code>
              </div>
              <div className="action">
                <button onClick={() => void runDistill()} disabled={distillBusy}>
                  开始合成
                </button>
                <code className="cli">ftflow distill run {projectName}</code>
              </div>
            </div>
            {distillPlan ? (
              <p className="banner">
                预计 {distillPlan.samples} 条：输入 {distillPlan.tokensIn} / 输出{" "}
                {distillPlan.tokensOut} token，合计 {distillPlan.totalCost} {distillPlan.currency}
                {distillPlan.assumptions.length > 0
                  ? `（${distillPlan.assumptions.join("；")}）`
                  : ""}
              </p>
            ) : null}
            <div className="chips">
              {["", "raw", "summary", "none"].map((source) => (
                <button
                  key={source || "all"}
                  className={`chip ${traceSource === source ? "active" : ""}`}
                  onClick={() => setTraceSource(source)}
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

  function renderSpecValidationCard() {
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

  function renderJobsCard(projectName: string, compact: boolean) {
    return (
      <section className="card">
        <h3>{compact ? `运行监控（${jobs.length} 条记录）` : `任务（${jobs.length} 条）`}</h3>
        {jobs.length > 0 ? (
          <div className="chips" role="group" aria-label="按状态过滤任务">
            {(
              [
                ["all", "全部"],
                ["running", "进行中"],
                ["succeeded", "成功"],
                ["failed", "失败"],
                ["other", "其它"],
              ] as const
            ).map(([key, label]) => (
              <button
                key={key}
                className={`chip ${jobFilter === key ? "active" : ""}`}
                onClick={() => setJobFilter(key)}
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
                  <tr key={job.id}>
                    <td className="mono">{formatTime(job.created_at)}</td>
                    <td className="mono">{ACTION_LABELS[job.kind] ?? job.kind}</td>
                    <td>
                      <span className={`pill ${job.status}`}>{job.status}</span>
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
                        {job.status === "running" || job.status === "queued" ? (
                          <button onClick={() => void stopRunning(job)} disabled={busy !== null}>
                            停止
                          </button>
                        ) : null}
                        <button onClick={() => openLog(job)}>看日志</button>
                        <button onClick={() => void showSeries(job)} disabled={busy !== null}>
                          看曲线
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    );
  }

  function renderMonitoringDetails(projectName: string) {
    const activeSeries =
      seriesTarget && seriesTarget.project === projectName ? seriesTarget : null;
    const activeLog = logTarget && logTarget.project === projectName ? logTarget : null;
    return (
      <>
        {activeSeries ? (
          <section className="card">
            <div className="panel-head">
              <h3>曲线 · {activeSeries.jobId}</h3>
              <span className="spacer" />
              <button type="button" onClick={() => setSeriesTarget(null)}>
                关闭
              </button>
            </div>
            <div className="charts">
              <MetricChart title="loss" unit="" xLabel="步" points={activeSeries.data.loss} />
              <MetricChart
                title="显存"
                unit=" MiB"
                xLabel="秒"
                points={activeSeries.data.vram}
              />
            </div>
          </section>
        ) : null}

        {activeLog ? (
          <LogsPanel
            projectName={activeLog.project}
            jobId={activeLog.jobId}
            token={token}
            streamEpoch={logEpoch}
            onDone={handleLogDone}
            onError={handleLogError}
            onNote={handleLogNote}
            onClose={handleLogClose}
          />
        ) : null}
      </>
    );
  }

  function renderAutoConfirmBar(projectName: string) {
    const actionDisabled = busy !== null || deployBusy || stoppingPlayground;
    return (
      <div className="banner" role="status" style={{ marginTop: 10 }}>
        <p className="small" style={{ margin: "0 0 8px" }}>
          注意：「按推荐执行」会覆盖当前已保存的选型与超参配置（且不自动按漂移保护重生成配方）。请选择执行方式：
        </p>
        <div className="row-actions">
          <button
            type="button"
            className="primary-btn"
            disabled={actionDisabled}
            onClick={() => void runAutoPipeline(projectName, "build")}
          >
            按当前配置执行（保留已保存配置）
          </button>
          <button
            type="button"
            disabled={actionDisabled}
            onClick={() => void runAutoPipeline(projectName, "recommend")}
          >
            按推荐覆盖并执行
          </button>
          <button
            type="button"
            onClick={() => setAutoConfirmOpen(false)}
          >
            取消
          </button>
        </div>
      </div>
    );
  }

  function renderAutoPipelineBar(projectName: string) {
    const activeAuto = autoRun && autoRun.project === projectName ? autoRun : null;
    const isRunning = activeAuto?.running === true;
    const canRetryAfterPlayground =
      activeAuto !== null &&
      !activeAuto.running &&
      activeAuto.failedStep === "train" &&
      activeAuto.errorCode === EXIT_CODE_CONCURRENT;

    return (
      <section className="card auto-pipeline" aria-label="一键按推荐执行">
        <div className="panel-head auto-pipeline-head">
          <div>
            <h3>一键按推荐执行（透明串联）</h3>
            <p className="muted small auto-pipeline-desc">
              按顺序自动调用既有确定性接口，任一步失败或需审批都会立即停在该步骤并展示原因；运行目标：
              <span className="mono">{deployPick === LOCAL_TARGET ? "本机" : deployPick}</span>
            </p>
          </div>
          <span className="spacer" />
          <div className="row-actions">
            {isRunning ? (
              <button
                type="button"
                className="danger"
                onClick={() => cancelAutoPipeline()}
              >
                停止等待/取消
              </button>
            ) : (
              <button
                type="button"
                className="primary-btn"
                onClick={() => setAutoConfirmOpen(true)}
                disabled={busy !== null || deployBusy || stoppingPlayground}
              >
                {activeAuto ? "重新一键执行" : "一键按推荐执行"}
              </button>
            )}
          </div>
        </div>

        {!isRunning && autoConfirmOpen ? renderAutoConfirmBar(projectName) : null}

        <ol className="auto-steps">
          {AUTO_STEPS.map((item) => {
            const status: AutoStepStatus = activeAuto?.steps[item.key] ?? "idle";
            return (
              <li key={item.key} className={`auto-step ${status}`}>
                <span className="auto-step-index">{item.index}</span>
                <span className="auto-step-label">{item.label}</span>
                <span className={`auto-step-badge ${status}`}>{autoStepStatusLabel(status)}</span>
              </li>
            );
          })}
        </ol>

        {activeAuto?.statusMessage ? (
          <p className={`banner ${activeAuto.steps.train === "done" ? "ok-banner" : ""}`}>
            {activeAuto.statusMessage}
          </p>
        ) : null}

        {activeAuto?.errorDetail ? (
          <div className="notice error auto-error">
            <p className="small">
              <strong>
                停在第{" "}
                {AUTO_STEPS.find((entry) => entry.key === activeAuto.failedStep)?.index ?? "?"}{" "}
                步（
                {AUTO_STEPS.find((entry) => entry.key === activeAuto.failedStep)?.label ?? "执行"}
                ）{activeAuto.errorCode !== null ? ` · 码 ${activeAuto.errorCode}` : ""}：
              </strong>
              {activeAuto.errorDetail}
            </p>
            {activeAuto.errorHint ? (
              <p className="small muted">提示：{activeAuto.errorHint}</p>
            ) : null}
            {activeAuto.deployChecks.length > 0 ? (
              <ul className="errors">
                {activeAuto.deployChecks.map((check) => (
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
            ) : null}
            <div className="row-actions" style={{ marginTop: 8 }}>
              {canRetryAfterPlayground ? (
                <button
                  type="button"
                  className="primary-btn"
                  disabled={stoppingPlayground}
                  onClick={() => void handleStopPlaygroundAndRetryAuto(projectName)}
                >
                  {stoppingPlayground ? "正在停止试聊…" : "停止在线试聊并重试训练"}
                </button>
              ) : null}
              {activeAuto.failedStep ? (
                <button
                  type="button"
                  disabled={stoppingPlayground}
                  onClick={() => void runAutoPipeline(projectName, activeAuto.failedStep ?? "recommend")}
                >
                  从当前步重试
                </button>
              ) : null}
              <button
                type="button"
                disabled={stoppingPlayground}
                onClick={() => setAutoRun(null)}
              >
                清除状态
              </button>
            </div>
          </div>
        ) : null}
      </section>
    );
  }

  function renderTrainConflictBanner() {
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
            disabled={stoppingPlayground || busy !== null}
            onClick={() => void handleStopPlaygroundAndRetryTrain()}
          >
            {stoppingPlayground ? "正在停止试聊…" : "停止在线试聊并重试训练"}
          </button>
          <button
            type="button"
            disabled={stoppingPlayground}
            onClick={() => setTrainConflict(null)}
          >
            关闭提示
          </button>
        </div>
      </div>
    );
  }

  function renderExportStepCard(projectName: string, simpleMode: boolean) {
    return (
      <section className="card">
        <div className="export-card-head">
          <DownloadIcon size={16} />
          <h3>导出独立工程与可用模型</h3>
        </div>
        <p className="muted">
          当前版本（M1-B）已支持通过命令行校验独立训练工程与导出模型权重；Web 一键 GGUF / Ollama 导出将在后续版本（M1-E）开放。
        </p>
        <div className="export-cli-list">
          <div className="export-cli-item">
            <span className="small muted">1. 验收工程可脱离平台独立运行（G1–G5）</span>
            <code className="cli">ftflow verify {projectName} --standalone</code>
          </div>
          <div className="export-cli-item">
            <span className="small muted">2. 导出精简训练工程代码包（不含大体积数据与权重）</span>
            <code className="cli">ftflow export {projectName} --to &lt;dir&gt;</code>
          </div>
          <div className="export-cli-item">
            <span className="small muted">3. 导出合并权重 / GGUF / Ollama 模型</span>
            <code className="cli">ftflow model export {projectName} --format merged</code>
          </div>
        </div>
        <p className="banner export-note small">
          {simpleMode
            ? "提示：导出前可先在侧栏工程管理（滑块图标）中查看磁盘分布或清理多余历史 checkpoint；如需在浏览器中立即试聊对比，请回到第 4 步「评测验证」。"
            : "提示：导出前可先在侧栏工程管理（滑块图标）中查看磁盘分布或清理多余历史 checkpoint；如需在浏览器中立即试聊对比，请使用上方「在线试聊」面板。"}
        </p>
      </section>
    );
  }

  function renderEmptyState() {
    return (
      <>
        <div className="empty empty-cta">
          <h2 className="empty-title">
            {projects.length === 0 ? "开始你的第一个模型微调任务" : "请选择一个微调工程"}
          </h2>
          <p className="muted">
            {projects.length === 0
              ? "无需命令行：准备本地数据 → 选型推荐配置 → 启动训练与监控 → 评测验证与导出使用。"
              : "从左侧选择一个已有工程，或点击下方新建一个微调任务。"}
          </p>
          <div className="row-actions empty-actions">
            <button
              type="button"
              className="primary-btn cta-btn"
              onClick={() => openNewProjectModal()}
            >
              <PlusIcon size={14} />
              <span>新建微调任务</span>
            </button>
            <button type="button" onClick={() => setView("chat")}>
              进入 AI 助手
            </button>
            <button type="button" onClick={() => setView("home")}>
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
            onToggle={(event) => setDevToolsOpen(event.currentTarget.open)}
          >
            <summary className="dev-tools-summary">开发者工具（远程服务器配置）</summary>
            {devToolsOpen ? renderRemoteTargetsCard() : null}
          </details>
        ) : null}
      </>
    );
  }

  function renderTopFeedback() {
    const errAction = quickActionForError(error, setView);
    return (
      <>
        {error !== null ? (
          <FriendlyErrorBanner
            error={error}
            actionLabel={errAction.actionLabel}
            onAction={errAction.onAction}
          />
        ) : null}
        {notice ? <p className="banner banner-ok">{notice}</p> : null}
      </>
    );
  }

  function renderWorkspaceView() {
    const activeTitle = summary ? projectDisplayName(summary) : "";
    const showInlineSlug = Boolean(
      summary && !isSimple && summary.display_name && summary.display_name !== summary.name,
    );

    return (
      <>
        {renderTopFeedback()}

        {!isSimple ? renderRemoteTargetsCard() : null}

        {!summary ? (
          renderEmptyState()
        ) : isSimple ? (
          <>
            <div className="simple-header">
              <div>
                <h1>{activeTitle}</h1>
                <p className="muted">
                  模型 <span className="mono">{spec?.model.id || "—"}</span> · 方式{" "}
                  <span>{step ? `${step.method}` : "—"}</span>
                  {summary.goal ? ` · ${summary.goal}` : ""}
                </p>
              </div>
              {targets.length > 0 ? (
                <div className="simple-target-pick">
                  <span className="muted small">运行设备</span>
                  {renderTargetPicker()}
                </div>
              ) : null}
            </div>

            {renderAutoPipelineBar(summary.name)}

            <nav className="stepper step-rail" aria-label="5 步微调主线">
              {NATURAL_STEPS.map((item) => (
                <a key={item.id} className="step-pill" href={`#step-${item.number}`}>
                  <span className="step-num">{item.number}</span> {item.label}
                </a>
              ))}
            </nav>

            <div id="step-1" className="step-block">
              <h2 className="step-title">第 1 步 · 准备数据</h2>
              <section className="card">
                <h3>准备与构建训练数据</h3>
                <p className="muted">
                  可直接拖入本地 Excel（.xlsx）/ CSV / JSON / JSONL 并指定提问列与回答列，再执行清洗、切分与防泄漏体检。
                </p>
                <div className="row-actions">
                  <button
                    type="button"
                    onClick={() => openUploadDataModal(summary.name)}
                    disabled={busy !== null}
                  >
                    拖拽上传新数据
                  </button>
                  {dataAction ? (
                    <button
                      type="button"
                      className="primary-btn"
                      onClick={() => void runAction(dataAction)}
                      disabled={busy !== null}
                    >
                      {busy === dataAction.id ? "启动中…" : "构建数据"}
                    </button>
                  ) : (
                    <span className="muted">当前工程没有可用的构建动作。</span>
                  )}
                </div>
              </section>
              <DataReports
                name={summary.name}
                token={token}
                tick={detailTick}
                simpleMode={true}
                view="data"
              />
              <DataLabPanel
                name={summary.name}
                token={token}
                tick={detailTick}
                simpleMode={true}
                onDataChanged={handleDataOrConfigChanged}
                onError={handleChildAuthError}
              />
            </div>

            <div id="step-2" className="step-block">
              <h2 className="step-title">第 2 步 · 选型配置</h2>
              <ModelConfigPanel
                name={summary.name}
                token={token}
                refreshKey={recommendRefreshKey}
                projectSpec={spec}
                target={recommendTarget}
                simpleMode={true}
                onConfigSaved={handleDataOrConfigChanged}
                onError={handleChildAuthError}
              />
              <details
                className="card"
                open={recommendDetailsOpen}
                onToggle={(event) => setRecommendDetailsOpen(event.currentTarget.open)}
              >
                <summary>高级：硬件原始推荐明细</summary>
                {recommendDetailsOpen ? (
                  <RecommendCard
                    key={`${summary.name}:${recommendTarget ?? LOCAL_TARGET}:${recommendRefreshKey}`}
                    token={token}
                    name={summary.name}
                    target={recommendTarget}
                    onApplied={handleDataOrConfigChanged}
                  />
                ) : null}
              </details>
            </div>

            <div id="step-3" className="step-block">
              <h2 className="step-title">第 3 步 · 训练监控</h2>
              <section className="card">
                <h3>启动微调</h3>
                {targets.length > 0 ? (
                  <div className="simple-inline-target">
                    <span className="muted small">选择训练设备：</span>
                    {renderTargetPicker()}
                  </div>
                ) : null}
                <div className="row-actions">
                  {deployPick === LOCAL_TARGET ? (
                    trainAction ? (
                      <button
                        type="button"
                        className="primary-btn"
                        onClick={() => void runAction(trainAction)}
                        disabled={busy !== null}
                      >
                        {busy === trainAction.id ? "启动中…" : "一键开始训练"}
                      </button>
                    ) : (
                      <span className="muted">当前工程没有可用的训练动作。</span>
                    )
                  ) : (
                    <button
                      type="button"
                      className="primary-btn"
                      onClick={() => void handleDeploy()}
                      disabled={deployBusy}
                    >
                      {deployBusy ? "派发中…" : `在 ${deployPick} 上开始训练`}
                    </button>
                  )}
                </div>
                {renderTrainConflictBanner()}
                {renderDeployFeedback()}
              </section>
              {renderJobsCard(summary.name, true)}
              {renderMonitoringDetails(summary.name)}
            </div>

            <div id="step-4" className="step-block">
              <h2 className="step-title">第 4 步 · 评测验证</h2>
              <DataReports
                name={summary.name}
                token={token}
                tick={detailTick}
                simpleMode={true}
                view="eval"
                onEvalStarted={handleEvalStarted}
              />
              <PlaygroundPanel
                name={summary.name}
                token={token}
                simpleMode={true}
                onStatusChange={handlePlaygroundStatusChange}
              />
            </div>

            <div id="step-5" className="step-block">
              <h2 className="step-title">第 5 步 · 导出使用</h2>
              {renderExportStepCard(summary.name, true)}
            </div>

            <details
              className="card dev-tools"
              open={devToolsOpen}
              onToggle={(event) => setDevToolsOpen(event.currentTarget.open)}
            >
              <summary className="dev-tools-summary">
                开发者工具（工程代码 / 远程目标 / Spec 详情 / 蒸馏 / 等价 CLI 命令）
              </summary>
              {devToolsOpen ? (
                <div className="dev-tools-body">
                  <div className="row-actions">
                    <button type="button" onClick={() => updateUiMode("developer")}>
                      切换到完整开发者模式
                    </button>
                  </div>
                  {actions.length > 0 ? (
                    <section className="card">
                      <h3>等价 CLI 命令</h3>
                      <div className="actions">
                        {actions.map((action) => (
                          <div className="action" key={action.id}>
                            <span className="muted">
                              {ACTION_LABELS[action.id] ?? action.id}
                            </span>
                            <code className="cli">{action.cli}</code>
                          </div>
                        ))}
                      </div>
                    </section>
                  ) : null}
                  {renderBasicInfoCard(summary)}
                  {renderSpecValidationCard()}
                  {renderRemoteTargetsCard()}
                  {renderPipelineCard()}
                  {renderDistillCard(summary.name)}
                  <ProjectCodePage
                    token={token}
                    name={summary.name}
                    onSpecChanged={() => setDetailTick((tick) => tick + 1)}
                  />
                </div>
              ) : null}
            </details>
          </>
        ) : (
          <>
            <h1>
              {activeTitle}
              {showInlineSlug ? (
                <span className="project-slug-inline mono">{summary.name}</span>
              ) : null}
            </h1>
            <p className="banner">
              {health?.root ? `控制面根目录 ${health.root} · ` : ""}
              启动/停止会创建真实任务；危险操作请先在 CLI 里确认参数
            </p>

            {renderBasicInfoCard(summary)}

            {/* 选型推荐（11a + UX-05）：随目标切换同步按目标硬件计算。 */}
            <ModelConfigPanel
              name={summary.name}
              token={token}
              refreshKey={recommendRefreshKey}
              projectSpec={spec}
              target={recommendTarget}
              simpleMode={false}
              onConfigSaved={handleDataOrConfigChanged}
              onError={handleChildAuthError}
            />
            <RecommendCard
              key={`${summary.name}:${recommendTarget ?? LOCAL_TARGET}:${recommendRefreshKey}`}
              token={token}
              name={summary.name}
              target={recommendTarget}
              onApplied={handleDataOrConfigChanged}
            />

            {/* 工程代码（11c）：文件树/受控编辑/漂移/再生成裁决；Spec 变了刷新详情。 */}
            <ProjectCodePage
              token={token}
              name={summary.name}
              onSpecChanged={() => setDetailTick((tick) => tick + 1)}
            />

            <section className="card">
              <h3>操作</h3>
              {actions.length === 0 ? (
                <p className="muted">没有可用动作。</p>
              ) : (
                <div className="actions">
                  <div className="action">
                    <button
                      type="button"
                      onClick={() => openUploadDataModal(summary.name)}
                      disabled={busy !== null}
                    >
                      拖拽上传新数据
                    </button>
                    <code className="cli">
                      ftflow import {summary.name} --source &lt;file&gt;
                    </code>
                  </div>
                  {actions.map((action) => (
                    <div className="action" key={action.id}>
                      <button
                        onClick={() => void runAction(action)}
                        disabled={busy !== null}
                      >
                        {ACTION_LABELS[action.id] ?? action.id}
                      </button>
                      <code className="cli">{action.cli}</code>
                    </div>
                  ))}
                </div>
              )}
              {renderTrainConflictBanner()}
              <p className="banner">
                命令预览即等价 CLI；写操作带 Idempotency-Key，重试不会多起一次。
              </p>
              {targets.length > 0 ? (
                <>
                  <h4>远端派发</h4>
                  {renderTargetPicker()}
                  {deployPick !== LOCAL_TARGET ? (
                    <div className="action" style={{ marginTop: 8 }}>
                      <button onClick={() => void handleDeploy()} disabled={deployBusy}>
                        {deployBusy ? "派发中…" : "派发训练"}
                      </button>
                      <code className="cli">
                        ftflow train {summary.name} --target {deployPick}
                      </code>
                    </div>
                  ) : null}
                  {renderDeployFeedback()}
                </>
              ) : null}
            </section>

            {renderPipelineCard()}
            <DataReports
              name={summary.name}
              token={token}
              tick={detailTick}
              onEvalStarted={handleEvalStarted}
            />
            <PlaygroundPanel
              name={summary.name}
              token={token}
              simpleMode={false}
              onStatusChange={handlePlaygroundStatusChange}
            />
            {renderExportStepCard(summary.name, false)}
            {renderDistillCard(summary.name)}
            {renderSpecValidationCard()}
            {renderJobsCard(summary.name, false)}
            {renderMonitoringDetails(summary.name)}
          </>
        )}
      </>
    );
  }

  function renderPlaygroundView() {
    if (!summary) return renderEmptyState();
    return (
      <>
        <div className="simple-header">
          <div>
            <h1>在线对比试聊 · {projectDisplayName(summary)}</h1>
            <p className="muted">
              模型 <span className="mono">{spec?.model.id || "—"}</span>
              {summary.goal ? ` · ${summary.goal}` : ""}
            </p>
          </div>
          <button type="button" onClick={() => setView("workspace")}>
            返回工程工作台
          </button>
        </div>
        <PlaygroundPanel
          name={summary.name}
          token={token}
          simpleMode={isSimple}
          onStatusChange={handlePlaygroundStatusChange}
        />
      </>
    );
  }

  function renderActiveView() {
    switch (view) {
      case "home":
        return (
          <>
            {renderTopFeedback()}
            <HomeView
              projects={projects}
              token={token}
              isSimple={isSimple}
              onStartWithData={openNewProjectModal}
              onStartWithIdea={() => setView("chat")}
              onTutorialCreated={handleTutorialCreated}
              onOpenProject={handleSelectProject}
              onError={(caught) => {
                if (caught instanceof ApiError && caught.status === 401) {
                  setLastAuthStatus(401);
                }
              }}
              getErrorAction={(caught) => quickActionForError(caught, setView)}
            />
          </>
        );
      case "workspace":
        return renderWorkspaceView();
      case "playground":
        return renderPlaygroundView();
      case "chat":
        return <ChatView token={token} simpleMode={isSimple} />;
      case "doctor":
        return (
          <DoctorPanel
            token={token}
            runningJobsCount={runningJobsCount}
            targetOptions={targets.map((entry) => entry.alias)}
            onError={(caught) => {
              if (caught instanceof ApiError && caught.status === 401) {
                setLastAuthStatus(401);
              }
            }}
            onClose={() => setView("home")}
          />
        );
      case "settings":
        return (
          <SettingsPanel
            token={token}
            authRequired={health?.auth_required === true}
            onTokenChange={updateToken}
            onClose={() => setView("home")}
          />
        );
      default:
        return assertNever(view);
    }
  }

  return (
    <>
      <TopBar
        view={view}
        onNavigate={setView}
        health={health}
        lastAuthStatus={lastAuthStatus}
        theme={theme}
        onToggleTheme={() => setTheme((prev) => nextTheme(prev))}
        uiMode={uiMode}
        onChangeUiMode={updateUiMode}
        token={token}
        onTokenChange={updateToken}
        onApplyToken={handleApplyToken}
        loading={loading}
        onRefresh={() => void refresh()}
      />

      <div className="layout">
        <Sidebar
          projects={projects}
          selected={selected}
          isSimple={isSimple}
          onSelectProject={handleSelectProject}
          onNewProject={openNewProjectModal}
          onManageProject={(project) => openManageModal(project, "rename")}
          onOpenTrash={openTrashModal}
        />

        <main className={`content ${isSimple ? "mode-simple" : "mode-developer"}`}>
          {renderActiveView()}
        </main>
      </div>

      {projectModal.open ? (
        <NewProjectModal
          mode={projectModal.mode}
          token={token}
          projectName={projectModal.mode === "upload" ? projectModal.projectName : undefined}
          simpleMode={isSimple}
          onProjectCreated={handleProjectCreated}
          onDataImported={handleDataImported}
          onClose={handleModalClose}
        />
      ) : null}

      {manageModal.open ? (
        <ProjectManageModal
          token={token}
          project={manageModal.project}
          initialTab={manageModal.initialTab}
          onChanged={handleProjectManaged}
          onClose={() => setManageModal({ open: false })}
        />
      ) : null}
    </>
  );
}
