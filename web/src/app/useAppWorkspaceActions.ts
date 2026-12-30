import { useCallback, type Dispatch, type RefObject, type SetStateAction } from "react";
import {
  ApiError,
  EXIT_CODE_CONCURRENT,
  deployProject,
  fetchDistill,
  fetchJobs,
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
  type Job,
  type ProjectAction,
  type ProjectDeployResult,
  type ProjectDetail,
  type ProjectSummary,
  type Target,
} from "../lib/api";
import type { ActiveView, UiMode } from "../components/TopBar";
import { jobStatusLabel } from "../lib/domain_ui";
import {
  LOCAL_TARGET,
  isActiveJob,
  scrollToElement,
  type JobFilter,
  type ScopedJobTarget,
  type TrainConflictState,
} from "./appHelpers";
import type { WorkspaceSharedProps } from "./WorkspaceView";

export type UseAppWorkspaceActionsParams = {
  token: string;
  selected: string | null;
  selectedRef: RefObject<string | null>;
  summary: ProjectSummary | null;
  isSimple: boolean;
  deployPick: string;
  trainConflict: TrainConflictState | null;
  recordError: (caught: unknown) => void;
  handleChildAuthError: (caught: unknown) => void;
  setView: Dispatch<SetStateAction<ActiveView>>;
  setJobs: Dispatch<SetStateAction<Job[]>>;
  setJobsTick: Dispatch<SetStateAction<number>>;
  setDetailTick: Dispatch<SetStateAction<number>>;
  setError: Dispatch<SetStateAction<unknown>>;
  setNotice: Dispatch<SetStateAction<string | null>>;
  setBusy: Dispatch<SetStateAction<string | null>>;
  setConfirmStopJobId: Dispatch<SetStateAction<string | null>>;
  setLogTarget: Dispatch<SetStateAction<ScopedJobTarget | null>>;
  setLogEpoch: Dispatch<SetStateAction<number>>;
  setSeriesTarget: Dispatch<SetStateAction<ScopedJobTarget | null>>;
  setDistill: Dispatch<SetStateAction<DistillStatus | null>>;
  setDistillPlan: Dispatch<SetStateAction<DistillPlan | null>>;
  setDistillBusy: Dispatch<SetStateAction<boolean>>;
  setDeployResult: Dispatch<SetStateAction<ProjectDeployResult | null>>;
  setDeployBusy: Dispatch<SetStateAction<boolean>>;
  setTrainConflict: Dispatch<SetStateAction<TrainConflictState | null>>;
  setStoppingPlayground: Dispatch<SetStateAction<boolean>>;
};

/** 集中封装工作台任务、日志、曲线、蒸馏、部署与显存冲突重试动作（不含任何 useEffect）。 */
export function useAppWorkspaceActions(params: UseAppWorkspaceActionsParams) {
  const {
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
  } = params;

  const reloadJobs = useCallback(
    async (name: string): Promise<void> => {
      const nextJobs = await fetchJobs(name, token);
      if (selectedRef.current === name) {
        setJobs(nextJobs);
      }
    },
    [token, selectedRef, setJobs],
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
    [selected, selectedRef, reloadJobs, recordError, setNotice],
  );

  const handleLogError = useCallback((message: string) => setError(message), [setError]);
  const handleLogNote = useCallback((message: string) => setNotice(message), [setNotice]);
  const handleLogClose = useCallback(() => setLogTarget(null), [setLogTarget]);

  const handleOpenLog = useCallback(
    (jobId: string) => {
      if (!selected || !jobId) return;
      setLogTarget({ project: selected, jobId });
      setLogEpoch((epoch) => epoch + 1);
      scrollToElement("job-monitor-section");
    },
    [selected, setLogTarget, setLogEpoch],
  );

  const handleSelectSeriesJob = useCallback(
    (jobId: string | null) => {
      if (!selected || !jobId) {
        setSeriesTarget(null);
        return;
      }
      setSeriesTarget({ project: selected, jobId });
    },
    [selected, setSeriesTarget],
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
    [selected, setView, setSeriesTarget, setLogTarget, setLogEpoch],
  );

  const handleJumpToDataFix = useCallback(() => {
    setView("workspace");
    scrollToElement(isSimple ? "step-1" : "dev-data-reports");
  }, [isSimple, setView]);

  const handlePipelineJobCreated = useCallback(
    (jobId?: string) => {
      setJobsTick((tick) => tick + 1);
      if (selected && jobId) {
        setSeriesTarget({ project: selected, jobId });
      }
    },
    [selected, setJobsTick, setSeriesTarget],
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
    [selected, setNotice, setJobsTick, setDetailTick, setSeriesTarget, setLogTarget, setLogEpoch],
  );

  function openLog(job: Job): void {
    handleOpenLog(job.id);
  }

  const recordScopedError = useCallback(
    (projectName: string, caught: unknown): void => {
      if (caught instanceof ApiError && caught.status === 401) {
        recordError(caught);
      } else if (selectedRef.current === projectName) {
        recordError(caught);
      }
    },
    [recordError, selectedRef],
  );

  async function estimateDistill(): Promise<void> {
    const name = selected;
    if (!name) return;
    setDistillBusy(true);
    setError(null);
    try {
      const nextPlan = await planDistill(name, token, 1200);
      if (selectedRef.current === name) setDistillPlan(nextPlan);
    } catch (caught) {
      recordScopedError(name, caught);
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
      recordScopedError(name, caught);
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
    [selected, selectedRef, token, setNotice, setJobsTick, setDetailTick, setJobs],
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
    [selectedRef, reloadJobs, recordError, setNotice, setJobsTick, setDetailTick],
  );

  const handlePlaygroundStatusChange = useCallback(
    (_running: boolean) => {
      setJobsTick((tick) => tick + 1);
    },
    [setJobsTick],
  );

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
    const name = summary.name;
    setBusy(action.id);
    setError(null);
    setNotice(null);
    setTrainConflict(null);
    try {
      const result = await startRun(name, action.id, token);
      if (selectedRef.current === name) {
        const cliSuffix = isSimple ? "" : ` · ${result.cli ?? action.cli}`;
        setNotice(
          `${result.replayed ? "复用已有任务" : "已启动"} ${result.job.id}（${result.job.status}）${cliSuffix}`,
        );
      }
      await reloadJobs(name);
    } catch (caught) {
      if (
        selectedRef.current === name &&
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
      recordScopedError(name, caught);
    } finally {
      setBusy(null);
    }
  }

  async function handleStopPlaygroundAndRetryTrain(): Promise<void> {
    if (!summary || !trainConflict) return;
    const name = summary.name;
    const retryAction = trainConflict.action;
    setStoppingPlayground(true);
    setError(null);
    try {
      await stopPlayground(name, token);
      if (selectedRef.current !== name) return;
      setTrainConflict(null);
      setNotice("已停止在线试聊释放显存，正在重新启动训练…");
      await runAction(retryAction);
    } catch (caught) {
      recordScopedError(name, caught);
    } finally {
      setStoppingPlayground(false);
    }
  }

  async function stopRunning(job: Job): Promise<void> {
    if (!summary) return;
    const name = summary.name;
    setConfirmStopJobId(null);
    setBusy(job.id);
    setError(null);
    setNotice(null);
    try {
      const result = await stopJob(name, job.id, token);
      if (selectedRef.current === name) {
        setNotice(`已停止 ${job.id}${!isSimple && result.cli ? `（${result.cli}）` : ""}`);
      }
      await reloadJobs(name);
    } catch (caught) {
      recordScopedError(name, caught);
    } finally {
      setBusy(null);
    }
  }

  /** 远端派发（pages/jobs.md）：POST /deploy，202 刷新任务表，422 渲染 checks。 */
  async function handleDeploy(): Promise<void> {
    if (!summary || deployPick === LOCAL_TARGET) return;
    const name = summary.name;
    setDeployBusy(true);
    setError(null);
    try {
      const result = await deployProject(name, deployPick, token);
      if (selectedRef.current === name) {
        setDeployResult(result);
        if (result.accepted) setJobsTick((tick) => tick + 1);
      }
    } catch (caught) {
      recordScopedError(name, caught);
    } finally {
      setDeployBusy(false);
    }
  }

  return {
    reloadJobs,
    handleLogDone,
    handleLogError,
    handleLogNote,
    handleLogClose,
    handleOpenLog,
    handleSelectSeriesJob,
    handleJumpToJobLogs,
    handleJumpToDataFix,
    handlePipelineJobCreated,
    handleRerunStarted,
    openLog,
    estimateDistill,
    runDistill,
    showSeries,
    handleEvalStarted,
    handleExportJobStarted,
    handlePlaygroundStatusChange,
    handleStopPlaygroundAndRetryPipeline,
    runAction,
    handleStopPlaygroundAndRetryTrain,
    stopRunning,
    handleDeploy,
  };
}

export type WorkspacePropsAssemblyInput = {
  summary: ProjectSummary;
  selected: string | null;
  detail: ProjectDetail | null;
  spec: WorkspaceSharedProps["spec"];
  actions: ProjectAction[];
  token: string;
  detailTick: number;
  recommendRefreshKey: number;
  busy: string | null;
  pipelineActive: boolean;
  healthRoot: string | null;
  distill: DistillStatus | null;
  distillPlan: DistillPlan | null;
  distillTraces: DistillTrace[];
  traceSource: string;
  distillBusy: boolean;
  jobs: Job[];
  jobFilter: JobFilter;
  confirmStopJobId: string | null;
  seriesTarget: ScopedJobTarget | null;
  logTarget: ScopedJobTarget | null;
  logEpoch: number;
  targets: Target[];
  deployPick: string;
  deployResult: ProjectDeployResult | null;
  deployBusy: boolean;
  trainConflict: TrainConflictState | null;
  stoppingPlayground: boolean;
  wsActions: ReturnType<typeof useAppWorkspaceActions>;
  setTraceSource: Dispatch<SetStateAction<string>>;
  setJobFilter: Dispatch<SetStateAction<JobFilter>>;
  setConfirmStopJobId: Dispatch<SetStateAction<string | null>>;
  setDeployPick: Dispatch<SetStateAction<string>>;
  setTrainConflict: Dispatch<SetStateAction<TrainConflictState | null>>;
  setPipelineActive: Dispatch<SetStateAction<boolean>>;
  setDetailTick: Dispatch<SetStateAction<number>>;
  onOpenTargets: () => void;
  onOpenUploadData: (projectName: string) => void;
  onDataOrConfigChanged: () => void;
  onChildAuthError: (caught: unknown) => void;
  onChangeUiMode: (next: UiMode) => void;
};

/** 组装 WorkspaceSharedProps 纯对象，避免 App.tsx 膨胀。 */
export function buildWorkspaceProps(input: WorkspacePropsAssemblyInput): WorkspaceSharedProps {
  const { wsActions } = input;
  return {
    summary: input.summary,
    selected: input.selected,
    detail: input.detail,
    spec: input.spec,
    actions: input.actions,
    token: input.token,
    detailTick: input.detailTick,
    recommendRefreshKey: input.recommendRefreshKey,
    busy: input.busy,
    pipelineActive: input.pipelineActive,
    healthRoot: input.healthRoot,
    distill: {
      status: input.distill,
      plan: input.distillPlan,
      traces: input.distillTraces,
      traceSource: input.traceSource,
      busy: input.distillBusy,
      onEstimate: () => void wsActions.estimateDistill(),
      onRun: () => void wsActions.runDistill(),
      onTraceSourceChange: input.setTraceSource,
    },
    jobsState: {
      jobs: input.jobs,
      jobFilter: input.jobFilter,
      confirmStopJobId: input.confirmStopJobId,
      seriesTarget: input.seriesTarget,
      logTarget: input.logTarget,
      logEpoch: input.logEpoch,
      onFilterChange: input.setJobFilter,
      onRequestStop: input.setConfirmStopJobId,
      onConfirmStop: (job) => void wsActions.stopRunning(job),
      onCancelStop: () => input.setConfirmStopJobId(null),
      onOpenJobLog: wsActions.openLog,
      onShowSeries: wsActions.showSeries,
      onSelectSeriesJob: wsActions.handleSelectSeriesJob,
      onOpenLogById: wsActions.handleOpenLog,
      onCloseLog: wsActions.handleLogClose,
      onLogDone: wsActions.handleLogDone,
      onLogError: wsActions.handleLogError,
      onLogNote: wsActions.handleLogNote,
      onRerunStarted: wsActions.handleRerunStarted,
    },
    deployState: {
      targets: input.targets,
      deployPick: input.deployPick,
      deployResult: input.deployResult,
      deployBusy: input.deployBusy,
      trainConflict: input.trainConflict,
      stoppingPlayground: input.stoppingPlayground,
      onSelectTarget: input.setDeployPick,
      onDeploy: () => void wsActions.handleDeploy(),
      onStopPlaygroundAndRetryTrain: () => void wsActions.handleStopPlaygroundAndRetryTrain(),
      onDismissTrainConflict: () => input.setTrainConflict(null),
      onStopPlaygroundAndRetryPipeline: wsActions.handleStopPlaygroundAndRetryPipeline,
    },
    handlers: {
      onOpenTargets: input.onOpenTargets,
      onOpenUploadData: input.onOpenUploadData,
      onRunAction: (action) => void wsActions.runAction(action),
      onPipelineActiveChange: input.setPipelineActive,
      onPipelineJobCreated: wsActions.handlePipelineJobCreated,
      onDataOrConfigChanged: input.onDataOrConfigChanged,
      onSpecChanged: () => input.setDetailTick((tick) => tick + 1),
      onJumpToJobLogs: wsActions.handleJumpToJobLogs,
      onJumpDataFix: wsActions.handleJumpToDataFix,
      onEvalStarted: wsActions.handleEvalStarted,
      onExportJobStarted: wsActions.handleExportJobStarted,
      onPlaygroundStatusChange: wsActions.handlePlaygroundStatusChange,
      onChildAuthError: input.onChildAuthError,
      onChangeUiMode: input.onChangeUiMode,
    },
  };
}
