import { Suspense, lazy, useCallback, useEffect, useRef, useState } from "react";
import { AppActiveView, parseInitialUrlRoute } from "./app/AppActiveView";
import {
  JOB_POLL_INTERVAL_MS,
  LOCAL_TARGET,
  TOKEN_KEY,
  UI_MODE_KEY,
  applyDeepLinkSideEffects,
  applyDocumentTheme,
  isActiveJob,
  readInitialMode,
  readStoredTheme,
  refreshMissingProjectForDeepLink,
  safeStorageGet,
  safeStorageSet,
  type DeepLinkRefreshState,
  type JobFilter,
  type ManageModalState,
  type ProjectModalState,
  type ScopedJobTarget,
  type TrainConflictState,
} from "./app/appHelpers";
import { buildWorkspaceProps, useAppWorkspaceActions } from "./app/useAppWorkspaceActions";
import { DesktopShellControls } from "./components/DesktopShellControls";
import { LAZY_FALLBACK, LabErrorBoundary } from "./components/LabErrorBoundary";
import type { ProjectManageTab } from "./components/ProjectManageModal";
import { Sidebar } from "./components/Sidebar";
import { TopBar, type ActiveView, type UiMode } from "./components/TopBar";
import {
  ApiError,
  fetchDistill,
  fetchDistillTraces,
  fetchHealth,
  fetchJobs,
  fetchProject,
  fetchProjects,
  fetchTargets,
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
  isDesktopShell,
  type DesktopBootstrap,
} from "./lib/desktopBridge";
import { nextTheme, resolveTheme, type ThemeMode } from "./lib/domain_ui";
import { validateDeepLink, type DeepLinkSpec } from "./lib/validation";

const NewProjectModal = lazy(() =>
  import("./components/NewProjectModal").then((m) => ({ default: m.NewProjectModal })),
);
const ProjectManageModal = lazy(() =>
  import("./components/ProjectManageModal").then((m) => ({ default: m.ProjectManageModal })),
);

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
  // 视图切换不引路由库：主视图互斥渲染，支持从 URL 查询参数直达视图与会话（如 /mcp 审批链接）。
  const [initialRoute] = useState(() => parseInitialUrlRoute());
  const [view, setView] = useState<ActiveView>(initialRoute.view);
  const [initialConversationId, setInitialConversationId] = useState<string | null>(
    initialRoute.conversationId,
  );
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

  // 离开工程工作台时关闭当前日志流，切回时不静默重连；离开对话视图时清掉 URL 会话种子。
  useEffect(() => {
    if (view !== "workspace") setLogTarget(null);
    if (view !== "chat") setInitialConversationId(null);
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

  const wsActions = useAppWorkspaceActions({
    token,
    selected,
    selectedRef,
    summary,
    isSimple,
    deployPick,
    trainConflict,
    recordError,
    handleChildAuthError,
    setView,
    setJobs,
    setJobsTick,
    setDetailTick,
    setError,
    setNotice,
    setBusy,
    setConfirmStopJobId,
    setLogTarget,
    setLogEpoch,
    setSeriesTarget,
    setDistill,
    setDistillPlan,
    setDistillBusy,
    setDeployResult,
    setDeployBusy,
    setTrainConflict,
    setStoppingPlayground,
  });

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

  const workspaceProps = summary
    ? buildWorkspaceProps({
        summary, selected, detail, spec, actions, token, detailTick, recommendRefreshKey,
        busy, pipelineActive, healthRoot: health?.root ?? null,
        distill, distillPlan, distillTraces, traceSource, distillBusy,
        jobs, jobFilter, confirmStopJobId, seriesTarget, logTarget, logEpoch,
        targets, deployPick, deployResult, deployBusy, trainConflict, stoppingPlayground,
        wsActions, setTraceSource, setJobFilter, setConfirmStopJobId, setDeployPick,
        setTrainConflict, setPipelineActive, setDetailTick,
        onOpenTargets: () => setView("targets"), onOpenUploadData: openUploadDataModal,
        onDataOrConfigChanged: handleDataOrConfigChanged, onChildAuthError: handleChildAuthError,
        onChangeUiMode: updateUiMode,
      })
    : null;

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

      <DesktopShellControls desktopInfo={desktopInfo} token={token} />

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
          <AppActiveView
            view={view}
            token={token}
            isSimple={isSimple}
            authRequired={health?.auth_required === true}
            projects={projects}
            selected={selected}
            summary={summary}
            targets={targets}
            jobs={jobs}
            runningJobsCount={runningJobsCount}
            error={error}
            notice={notice}
            devToolsOpen={devToolsOpen}
            synthWizardOpen={synthWizardOpen}
            publicHubOpen={publicHubOpen}
            recommendDetailsOpen={recommendDetailsOpen}
            workspaceProps={workspaceProps}
            initialConversationId={initialConversationId}
            onNavigate={setView}
            onToggleDevTools={setDevToolsOpen}
            onToggleSynthWizard={() => setSynthWizardOpen((open) => !open)}
            onTogglePublicHub={() => setPublicHubOpen((open) => !open)}
            onToggleRecommendDetails={setRecommendDetailsOpen}
            onNewProject={openNewProjectModal}
            onTutorialCreated={handleTutorialCreated}
            onSelectProject={handleSelectProject}
            onRefresh={() => void refresh()}
            onNavigateDeepLink={handleNavigateDeepLink}
            onChatProjectsChanged={handleChatProjectsChanged}
            onAuthStatus401={() => setLastAuthStatus(401)}
            onChildAuthError={handleChildAuthError}
            onUpdateToken={updateToken}
            onOpenLog={wsActions.handleOpenLog}
            onPlaygroundStatusChange={wsActions.handlePlaygroundStatusChange}
            onJumpToJobLogs={selected ? wsActions.handleJumpToJobLogs : undefined}
            onJumpDataFix={selected ? wsActions.handleJumpToDataFix : undefined}
            onDismissError={() => setError(null)}
          />
        </main>
      </div>

      {projectModal.open ? (
        <LabErrorBoundary
          resetKey={`project-modal:${projectModal.mode}:${projectModal.mode === "upload" ? projectModal.projectName : ""}`}
          message="弹窗模块加载失败，请重试"
        >
          <Suspense fallback={LAZY_FALLBACK}>
            <NewProjectModal
              mode={projectModal.mode}
              token={token}
              projectName={projectModal.mode === "upload" ? projectModal.projectName : undefined}
              simpleMode={isSimple}
              onProjectCreated={handleProjectCreated}
              onDataImported={handleDataImported}
              onClose={handleModalClose}
            />
          </Suspense>
        </LabErrorBoundary>
      ) : null}

      {manageModal.open ? (
        <LabErrorBoundary
          resetKey={`manage-modal:${manageModal.project?.name ?? "trash"}:${manageModal.initialTab ?? ""}`}
          message="弹窗模块加载失败，请重试"
        >
          <Suspense fallback={LAZY_FALLBACK}>
            <ProjectManageModal
              token={token}
              project={manageModal.project}
              initialTab={manageModal.initialTab}
              onChanged={handleProjectManaged}
              onClose={() => setManageModal({ open: false })}
            />
          </Suspense>
        </LabErrorBoundary>
      ) : null}
    </>
  );
}

export default App;
