import { useCallback, useEffect, useRef, useState } from "react";
import {
  JOB_POLL_INTERVAL_MS,
  LOCAL_TARGET,
  TOKEN_KEY,
  UI_MODE_KEY,
  applyDeepLinkSideEffects,
  applyDocumentTheme,
  assertNever,
  isActiveJob,
  quickActionForError,
  readInitialMode,
  readStoredTheme,
  refreshMissingProjectForDeepLink,
  safeStorageGet,
  safeStorageSet,
  scrollToElement,
  type DeepLinkRefreshState,
  type JobFilter,
  type ManageModalState,
  type ProjectModalState,
  type ScopedJobTarget,
  type TrainConflictState,
} from "./app/appHelpers";
import { EmptyState, TargetsNavCard, TopFeedback } from "./app/WorkspaceCards";
import {
  DeveloperWorkspaceView,
  PlaygroundView,
  SimpleWorkspaceView,
  type WorkspaceSharedProps,
} from "./app/WorkspaceView";
import ChatView from "./components/ChatView";
import { DoctorPanel } from "./components/DoctorPanel";
import { HomeView } from "./components/HomeView";
import { NewProjectModal } from "./components/NewProjectModal";
import {
  ProjectManageModal,
  type ProjectManageTab,
} from "./components/ProjectManageModal";
import { SettingsPanel } from "./components/SettingsPanel";
import { Sidebar } from "./components/Sidebar";
import { TargetsPanel } from "./components/TargetsPanel";
import { TopBar, type ActiveView, type UiMode } from "./components/TopBar";
import {
  ApiError,
  EXIT_CODE_CONCURRENT,
  deployProject,
  fetchDistill,
  fetchDistillTraces,
  fetchHealth,
  fetchJobs,
  fetchProject,
  fetchProjects,
  fetchTargets,
  newIdempotencyKey,
  planDistill,
  startDistill,
  startPipeline,
  startRun,
  stopJob,
  stopPlayground,
  type DistillPlan,
  type DistillStatus,
  type DistillTrace,
  type Health,
  type Job,
  type ProjectAction,
  type ProjectDeployResult,
  type ProjectDetail,
  type ProjectSummary,
  type Target,
} from "./lib/api";
import { setApiOrigin } from "./lib/api/client";
import {
  consumeDesktopBootstrap,
  invokeDesktopOpenWorkspace,
  invokeDesktopSafeQuit,
  isDesktopShell,
  type DesktopBootstrap,
} from "./lib/desktopBridge";
import { jobStatusLabel, nextTheme, resolveTheme, type ThemeMode } from "./lib/domain_ui";
import { validateDeepLink, type DeepLinkSpec } from "./lib/validation";

export function App() {
  const [token, setToken] = useState(() =>
    isDesktopShell() ? "" : (safeStorageGet(TOKEN_KEY) ?? ""),
  );
  const [desktopInfo, setDesktopInfo] = useState<DesktopBootstrap | null>(null);
  const [desktopReady, setDesktopReady] = useState(() => !isDesktopShell());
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
  const [synthWizardOpen, setSynthWizardOpen] = useState(false);
  const [publicHubOpen, setPublicHubOpen] = useState(false);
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
  const [logTarget, setLogTarget] = useState<ScopedJobTarget | null>(null);
  const [logEpoch, setLogEpoch] = useState(0);
  const [seriesTarget, setSeriesTarget] = useState<ScopedJobTarget | null>(null);
  const [confirmStopJobId, setConfirmStopJobId] = useState<string | null>(null);
  const [pipelineActive, setPipelineActive] = useState(false);
  const [distill, setDistill] = useState<DistillStatus | null>(null);
  const [distillPlan, setDistillPlan] = useState<DistillPlan | null>(null);
  const [distillTraces, setDistillTraces] = useState<DistillTrace[]>([]);
  const [traceSource, setTraceSource] = useState("");
  const [distillBusy, setDistillBusy] = useState(false);
  const [targets, setTargets] = useState<Target[]>([]);
  // PERF-09：detailTick 仅在 Spec/数据变化时递增；jobsTick 仅供任务轮询使用。
  const [detailTick, setDetailTick] = useState(0);
  const [jobsTick, setJobsTick] = useState(0);
  const [jobFilter, setJobFilter] = useState<JobFilter>("all");
  // UX-05：默认 "local"，切换远端目标时同步传给 RecommendCard 与部署按钮。
  const [deployPick, setDeployPick] = useState(LOCAL_TARGET);
  const [deployResult, setDeployResult] = useState<ProjectDeployResult | null>(null);
  const [deployBusy, setDeployBusy] = useState(false);
  // ADR-0022：新建/上传向导弹窗、推荐刷新键与显存占用冲突引导。
  const [projectModal, setProjectModal] = useState<ProjectModalState>({ open: false });
  const [manageModal, setManageModal] = useState<ManageModalState>({ open: false });
  const [recommendRefreshKey, setRecommendRefreshKey] = useState(0);
  const [trainConflict, setTrainConflict] = useState<TrainConflictState | null>(null);
  const [stoppingPlayground, setStoppingPlayground] = useState(false);
  const [pendingDeepLink, setPendingDeepLink] = useState<DeepLinkSpec | null>(null);

  const prevActiveRef = useRef<{ project: string | null; active: boolean }>({
    project: null,
    active: false,
  });
  const selectedRef = useRef<string | null>(selected);
  const mountedRef = useRef(true);
  const tokenRef = useRef(token);
  tokenRef.current = token;
  const refreshSeqRef = useRef(0);
  const desktopBootstrapPromiseRef = useRef<Promise<DesktopBootstrap | null> | null>(null);
  const pendingScrollCancelRef = useRef<(() => void) | null>(null);
  const deepLinkRefreshRef = useRef<DeepLinkRefreshState>({
    link: null,
    attempted: false,
    settled: false,
  });

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      pendingScrollCancelRef.current?.();
      pendingScrollCancelRef.current = null;
      deepLinkRefreshRef.current = { link: null, attempted: false, settled: false };
    };
  }, []);

  const isSimple = uiMode === "simple";
  const showDevPanels = !isSimple || devToolsOpen;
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
      setError(caught);
    }
  }, []);

  const handleDataOrConfigChanged = useCallback(() => {
    setDetailTick((tick) => tick + 1);
    setRecommendRefreshKey((key) => key + 1);
  }, []);

  const handleNavigateDeepLink = useCallback((rawLink: DeepLinkSpec) => {
    const valid = validateDeepLink(rawLink);
    if (valid) setPendingDeepLink(valid);
  }, []);

  const handleChatProjectsChanged = useCallback(
    (projectName?: string | null) => {
      const requestToken = token;
      void fetchProjects(requestToken)
        .then((nextProjects) => {
          if (!mountedRef.current || tokenRef.current !== requestToken) return;
          setProjects(nextProjects);
        })
        .catch((caught: unknown) => {
          if (!mountedRef.current || tokenRef.current !== requestToken) return;
          handleChildAuthError(caught);
        });
      if (projectName && projectName === selectedRef.current) {
        setDetailTick((tick) => tick + 1);
      }
    },
    [token, handleChildAuthError],
  );

  function updateUiMode(next: UiMode): void {
    setUiMode(next);
    safeStorageSet(UI_MODE_KEY, next);
  }

  function updateToken(value: string): void {
    setToken(value);
    setLastAuthStatus(null);
    if (!isDesktopShell()) {
      safeStorageSet(TOKEN_KEY, value);
    }
  }

  const refresh = useCallback(async () => {
    const seq = refreshSeqRef.current + 1;
    refreshSeqRef.current = seq;
    setLoading(true);
    setError(null);
    try {
      const [healthRes, projectsRes, targetsRes] = await Promise.allSettled([
        fetchHealth(token),
        fetchProjects(token),
        fetchTargets(token),
      ]);
      if (!mountedRef.current || refreshSeqRef.current !== seq) return;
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
        const nextTargets = targetsRes.value;
        setTargets(nextTargets);
        setDeployPick((previous) =>
          previous === LOCAL_TARGET || nextTargets.some((entry) => entry.alias === previous)
            ? previous
            : LOCAL_TARGET,
        );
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
      if (mountedRef.current && refreshSeqRef.current === seq) {
        setLoading(false);
      }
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
    if (!isDesktopShell()) return;
    let cancelled = false;
    // 缓存首次引导 Promise，避免 React StrictMode 双挂载清理丢弃一次性令牌。
    if (!desktopBootstrapPromiseRef.current) {
      desktopBootstrapPromiseRef.current = consumeDesktopBootstrap();
    }
    void desktopBootstrapPromiseRef.current.then((info) => {
      if (cancelled) return;
      if (info) {
        if (info.apiBase) {
          setApiOrigin(info.apiBase);
        }
        setDesktopInfo(info);
        // 桌面一次性会话令牌仅存内存 React state，禁止写入 localStorage。
        setToken(info.token);
        setLastAuthStatus(null);
      }
      setDesktopReady(true);
    });
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    if (!desktopReady) return;
    void refresh();
  }, [desktopReady, refresh]);

  // 切换工程时清掉旧工程的任务列表、日志流、曲线、部署结果与确认状态。
  useEffect(() => {
    selectedRef.current = selected;
    setJobs([]);
    setConfirmStopJobId(null);
    setPipelineActive(false);
    setTrainConflict(null);
    setLogTarget(null);
    setSeriesTarget(null);
    setDeployResult(null);
    setDistillPlan(null);
    setDistillBusy(false);
    setRecommendDetailsOpen(false);
    setSynthWizardOpen(false);
    setPublicHubOpen(false);
    prevActiveRef.current = { project: selected, active: false };
  }, [selected]);

  // 若待确认停止的任务已离开 running/queued，清掉确认态，避免失败任务重试后误弹确认行。
  useEffect(() => {
    if (!confirmStopJobId) return;
    const target = jobs.find((job) => job.id === confirmStopJobId);
    if (!target || (target.status !== "running" && target.status !== "queued")) {
      setConfirmStopJobId(null);
    }
  }, [confirmStopJobId, jobs]);

  // 离开工程工作台时关闭当前日志流，切回时不静默重连。
  useEffect(() => {
    if (view !== "workspace") setLogTarget(null);
  }, [view]);

  // 切换 token 或清空待处理深链时重置刷新状态，避免旧请求串扰后续跳转。
  useEffect(() => {
    deepLinkRefreshRef.current = { link: null, attempted: false, settled: false };
  }, [token]);

  useEffect(() => {
    if (!pendingDeepLink) {
      deepLinkRefreshRef.current = { link: null, attempted: false, settled: false };
    }
  }, [pendingDeepLink]);

  // 延迟深链路由：必须排在 useEffect([selected]) 与 useEffect([view]) 之后执行，
  // 确保工程/视图切换引起的清理 effect 完成后再设置目标日志/曲线/折叠态并滚动。
  useEffect(() => {
    if (!pendingDeepLink) return;
    const targetProject = pendingDeepLink.project ?? null;
    if (targetProject && !projects.some((entry) => entry.name === targetProject)) {
      refreshMissingProjectForDeepLink({
        link: pendingDeepLink,
        targetProject,
        token,
        ref: deepLinkRefreshRef,
        onProjects: setProjects,
        onError: recordError,
        onClear: () => setPendingDeepLink(null),
      });
      return;
    }
    deepLinkRefreshRef.current = { link: null, attempted: false, settled: false };
    if ((pendingDeepLink.subview === "synth" || pendingDeepLink.subview === "public_hub") && !isSimple) {
      setUiMode("simple");
      safeStorageSet(UI_MODE_KEY, "simple");
      return;
    }
    if (pendingDeepLink.subview === "code" && isSimple) {
      setUiMode("developer");
      safeStorageSet(UI_MODE_KEY, "developer");
      return;
    }
    if (targetProject && selected !== targetProject) {
      setSelected(targetProject);
      return;
    }
    if (view !== pendingDeepLink.view) {
      setView(pendingDeepLink.view);
      return;
    }
    pendingScrollCancelRef.current?.();
    pendingScrollCancelRef.current =
      applyDeepLinkSideEffects(pendingDeepLink, {
        isSimple,
        targetProject: targetProject ?? selected,
        setSynthWizardOpen,
        setPublicHubOpen,
        setRecommendDetailsOpen,
        setLogTarget,
        setLogEpoch,
        setSeriesTarget,
      }) ?? null;
    setPendingDeepLink(null);
  }, [pendingDeepLink, projects, selected, view, isSimple, token, recordError]);

  // 视图/工程/模式切换或卸载时取消尚未触发的深链滚动帧（不随 setPendingDeepLink(null) 误取消）。
  useEffect(
    () => () => {
      pendingScrollCancelRef.current?.();
      pendingScrollCancelRef.current = null;
    },
    [view, selected, isSimple],
  );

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

  const summary = projects.find((entry) => entry.name === selected) ?? null;
  const spec = detail?.name === selected ? (detail.spec ?? null) : null;
  const actions: ProjectAction[] = detail?.name === selected ? (detail.actions ?? []) : [];

  const reloadJobs = useCallback(
    async (name: string): Promise<void> => {
      const nextJobs = await fetchJobs(name, token);
      if (selectedRef.current === name) {
        setJobs(nextJobs);
      }
    },
    [token],
  );

  const handleLogDone = useCallback(
    (jobId: string, status: string) => {
      setNotice(`任务 ${jobId} 结束：${jobStatusLabel(status)}`);
      if (selected) {
        void reloadJobs(selected).catch((caught: unknown) => {
          if (caught instanceof ApiError && caught.status === 401) {
            recordError(caught);
            return;
          }
          if (selectedRef.current === selected) recordError(caught);
        });
      }
    },
    [selected, reloadJobs, recordError],
  );

  const handleLogError = useCallback((message: string) => setError(message), []);
  const handleLogNote = useCallback((message: string) => setNotice(message), []);
  const handleLogClose = useCallback(() => setLogTarget(null), []);

  const handleOpenLog = useCallback(
    (jobId: string) => {
      if (!selected || !jobId) return;
      setLogTarget({ project: selected, jobId });
      setLogEpoch((epoch) => epoch + 1);
      scrollToElement("job-monitor-section");
    },
    [selected],
  );

  const handleSelectSeriesJob = useCallback(
    (jobId: string | null) => {
      if (!selected || !jobId) {
        setSeriesTarget(null);
        return;
      }
      setSeriesTarget({ project: selected, jobId });
    },
    [selected],
  );

  const handleJumpToJobLogs = useCallback(
    (jobId: string) => {
      if (!selected || !jobId) return;
      setView("workspace");
      setSeriesTarget({ project: selected, jobId });
      setLogTarget({ project: selected, jobId });
      setLogEpoch((epoch) => epoch + 1);
      scrollToElement("job-monitor-section");
    },
    [selected],
  );

  const handleJumpToDataFix = useCallback(() => {
    setView("workspace");
    scrollToElement(isSimple ? "step-1" : "dev-data-reports");
  }, [isSimple]);

  const handlePipelineJobCreated = useCallback(
    (jobId?: string) => {
      setJobsTick((tick) => tick + 1);
      if (selected && jobId) {
        setSeriesTarget({ project: selected, jobId });
      }
    },
    [selected],
  );

  const handleRerunStarted = useCallback(
    (job: Job) => {
      setNotice(`已应用自愈方案并启动新任务 ${job.id}。`);
      setJobsTick((tick) => tick + 1);
      setDetailTick((tick) => tick + 1);
      if (selected) {
        setSeriesTarget({ project: selected, jobId: job.id });
        setLogTarget({ project: selected, jobId: job.id });
        setLogEpoch((epoch) => epoch + 1);
      }
    },
    [selected],
  );

  function openLog(job: Job): void {
    handleOpenLog(job.id);
  }

  async function estimateDistill(): Promise<void> {
    const name = selected;
    if (!name) return;
    setDistillBusy(true);
    setError(null);
    try {
      const nextPlan = await planDistill(name, token, 1200);
      if (selectedRef.current === name) setDistillPlan(nextPlan);
    } catch (caught) {
      if (caught instanceof ApiError && caught.status === 401) {
        recordError(caught);
      } else if (selectedRef.current === name) {
        recordError(caught);
      }
    } finally {
      if (selectedRef.current === name) setDistillBusy(false);
    }
  }

  async function runDistill(): Promise<void> {
    const name = selected;
    if (!name) return;
    setDistillBusy(true);
    setError(null);
    try {
      const started = await startDistill(name, token, null);
      if (selectedRef.current === name) {
        setNotice(`蒸馏任务已启动：${started.job.id}`);
      }
      const nextJobs = await fetchJobs(name, token);
      if (selectedRef.current === name) setJobs(nextJobs);
      const nextDistill = await fetchDistill(name, token);
      if (selectedRef.current === name) setDistill(nextDistill);
    } catch (caught) {
      if (caught instanceof ApiError && caught.status === 401) {
        recordError(caught);
      } else if (selectedRef.current === name) {
        recordError(caught);
      }
    } finally {
      if (selectedRef.current === name) setDistillBusy(false);
    }
  }

  function showSeries(projectName: string, job: Job): void {
    setError(null);
    setSeriesTarget({ project: projectName, jobId: job.id });
    scrollToElement("job-monitor-section");
  }

  const handleEvalStarted = useCallback(
    (job: Job) => {
      const name = selected;
      setNotice(`评测任务 ${job.id} 已启动（${job.status}），完成后将自动刷新评测结果。`);
      setJobsTick((tick) => tick + 1);
      if (!isActiveJob(job)) {
        setDetailTick((tick) => tick + 1);
      }
      if (name) {
        void fetchJobs(name, token)
          .then((rows) => {
            if (selectedRef.current !== name) return;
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

  const handleExportJobStarted = useCallback(
    (job: Job) => {
      const name = selectedRef.current;
      if (!name || (job.project && job.project !== name)) return;
      setNotice(`模型导出任务已提交后台执行（${job.id}，${jobStatusLabel(job.status)}）。`);
      setJobsTick((tick) => tick + 1);
      if (!isActiveJob(job)) {
        setDetailTick((tick) => tick + 1);
      }
      void reloadJobs(name).catch((caught: unknown) => {
        if (caught instanceof ApiError && caught.status === 401) {
          recordError(caught);
        }
        // 常规轮询会接管后续刷新
      });
    },
    [reloadJobs, recordError],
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

  async function handleStopPlaygroundAndRetryPipeline(
    projectName: string,
    target: string,
  ): Promise<void> {
    setStoppingPlayground(true);
    setError(null);
    setTrainConflict(null);
    try {
      await stopPlayground(projectName, token);
      if (selectedRef.current === projectName) {
        setNotice("已停止在线试聊释放显存，正在重新启动流水线…");
      }
      const created = await startPipeline(
        projectName,
        { mode: "build", target },
        token,
        newIdempotencyKey(),
      );
      if (selectedRef.current === projectName) {
        setJobsTick((tick) => tick + 1);
        setDetailTick((tick) => tick + 1);
        if (created.build_job_id) {
          setSeriesTarget({ project: projectName, jobId: created.build_job_id });
        }
        if (created.train_job_id) {
          setSeriesTarget({ project: projectName, jobId: created.train_job_id });
        }
      }
    } catch (caught) {
      if (selectedRef.current === projectName) {
        setNotice(null);
      }
      handleChildAuthError(caught);
      throw caught;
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
    setConfirmStopJobId(null);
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

  function renderTopFeedback() {
    return (
      <TopFeedback
        view={view}
        selected={selected}
        jobs={jobs}
        error={error}
        notice={notice}
        onNavigate={setView}
        onJumpToLogs={selected ? handleJumpToJobLogs : undefined}
        onJumpDataFix={selected ? handleJumpToDataFix : undefined}
        onDismissError={() => setError(null)}
      />
    );
  }

  function renderEmptyState() {
    return (
      <EmptyState
        projectCount={projects.length}
        targetCount={targets.length}
        isSimple={isSimple}
        devToolsOpen={devToolsOpen}
        onToggleDevTools={setDevToolsOpen}
        onNewProject={openNewProjectModal}
        onNavigate={setView}
      />
    );
  }

  function renderWorkspaceView() {
    if (!summary) {
      return (
        <>
          {renderTopFeedback()}
          {!isSimple ? (
            <TargetsNavCard
              targetCount={targets.length}
              onOpenTargets={() => setView("targets")}
            />
          ) : null}
          {renderEmptyState()}
        </>
      );
    }
    const workspaceProps: WorkspaceSharedProps = {
      summary,
      selected,
      detail,
      spec,
      actions,
      token,
      detailTick,
      recommendRefreshKey,
      busy,
      pipelineActive,
      healthRoot: health?.root ?? null,
      distill: {
        status: distill,
        plan: distillPlan,
        traces: distillTraces,
        traceSource,
        busy: distillBusy,
        onEstimate: () => void estimateDistill(),
        onRun: () => void runDistill(),
        onTraceSourceChange: setTraceSource,
      },
      jobsState: {
        jobs,
        jobFilter,
        confirmStopJobId,
        seriesTarget,
        logTarget,
        logEpoch,
        onFilterChange: setJobFilter,
        onRequestStop: setConfirmStopJobId,
        onConfirmStop: (job) => void stopRunning(job),
        onCancelStop: () => setConfirmStopJobId(null),
        onOpenJobLog: openLog,
        onShowSeries: showSeries,
        onSelectSeriesJob: handleSelectSeriesJob,
        onOpenLogById: handleOpenLog,
        onCloseLog: handleLogClose,
        onLogDone: handleLogDone,
        onLogError: handleLogError,
        onLogNote: handleLogNote,
        onRerunStarted: handleRerunStarted,
      },
      deployState: {
        targets,
        deployPick,
        deployResult,
        deployBusy,
        trainConflict,
        stoppingPlayground,
        onSelectTarget: setDeployPick,
        onDeploy: () => void handleDeploy(),
        onStopPlaygroundAndRetryTrain: () => void handleStopPlaygroundAndRetryTrain(),
        onDismissTrainConflict: () => setTrainConflict(null),
        onStopPlaygroundAndRetryPipeline: handleStopPlaygroundAndRetryPipeline,
      },
      handlers: {
        onOpenTargets: () => setView("targets"),
        onOpenUploadData: openUploadDataModal,
        onRunAction: (action) => void runAction(action),
        onPipelineActiveChange: setPipelineActive,
        onPipelineJobCreated: handlePipelineJobCreated,
        onDataOrConfigChanged: handleDataOrConfigChanged,
        onSpecChanged: () => setDetailTick((tick) => tick + 1),
        onJumpToJobLogs: handleJumpToJobLogs,
        onJumpDataFix: handleJumpToDataFix,
        onEvalStarted: handleEvalStarted,
        onExportJobStarted: handleExportJobStarted,
        onPlaygroundStatusChange: handlePlaygroundStatusChange,
        onChildAuthError: handleChildAuthError,
        onChangeUiMode: updateUiMode,
      },
    };
    return (
      <>
        {renderTopFeedback()}
        {!isSimple ? (
          <TargetsNavCard
            targetCount={targets.length}
            onOpenTargets={() => setView("targets")}
          />
        ) : null}
        {isSimple ? (
          <SimpleWorkspaceView
            {...workspaceProps}
            toggles={{
              synthWizardOpen,
              publicHubOpen,
              recommendDetailsOpen,
              devToolsOpen,
              onToggleSynthWizard: () => setSynthWizardOpen((open) => !open),
              onTogglePublicHub: () => setPublicHubOpen((open) => !open),
              onToggleRecommendDetails: setRecommendDetailsOpen,
              onToggleDevTools: setDevToolsOpen,
            }}
          />
        ) : (
          <DeveloperWorkspaceView {...workspaceProps} />
        )}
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
        return summary ? (
          <PlaygroundView
            summary={summary}
            spec={spec}
            token={token}
            isSimple={isSimple}
            targets={targets}
            onBackToWorkspace={() => setView("workspace")}
            onStatusChange={handlePlaygroundStatusChange}
            onOpenLog={handleOpenLog}
            onAuthError={handleChildAuthError}
          />
        ) : (
          renderEmptyState()
        );
      case "targets":
        return (
          <>
            {renderTopFeedback()}
            <TargetsPanel
              token={token}
              onTargetsChanged={refresh}
              onAuthError={handleChildAuthError}
            />
          </>
        );
      case "chat":
        return (
          <>
            {renderTopFeedback()}
            <ChatView
              token={token}
              simpleMode={isSimple}
              onNavigateDeepLink={handleNavigateDeepLink}
              onProjectsChanged={handleChatProjectsChanged}
              onAuthError={handleChildAuthError}
            />
          </>
        );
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

      {desktopInfo ? (
        <div className="banner" role="region" aria-label="桌面控制面状态">
          <div className="row-actions">
            <span className="badge ok">桌面版</span>
            <span className="small muted">
              退出桌面窗口仅关闭本地控制面，后台正在运行的训练/评测任务不受影响（R1）。
            </span>
            <button type="button" onClick={() => void invokeDesktopOpenWorkspace()}>
              打开工作区
            </button>
            <button type="button" onClick={() => void invokeDesktopSafeQuit()}>
              安全退出
            </button>
          </div>
        </div>
      ) : null}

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

export default App;
