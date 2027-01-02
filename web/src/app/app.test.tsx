import { fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import App from "../App";
import { LabErrorBoundary } from "../components/LabErrorBoundary";
import { ApiError, EXIT_CODE_LEAK, type Job, type ProjectDetail, type Spec } from "../lib/api";
import {
  AppActiveView,
  parseInitialUrlRoute,
  type AppActiveViewProps,
} from "./AppActiveView";
import type { WorkspaceSharedProps } from "./WorkspaceView";
import {
  applyDeepLinkSideEffects,
  filterJobs,
  formatDuration,
  formatRuntime,
  resolveTopErrorActions,
  type DeepLinkActionDeps,
} from "./appHelpers";
import { JobConfirmRow, JobRow, JobsCard } from "./JobCards";
import {
  EmptyState,
  SpecValidationCard,
  TopFeedback,
  TrainConflictBanner,
} from "./WorkspaceCards";

let shouldThrowWorkspace = false;
vi.mock("./WorkspaceView", () => ({
  SimpleWorkspaceView: (props: WorkspaceSharedProps) => {
    if (shouldThrowWorkspace) {
      throw new Error("workspace boom");
    }
    return <div>工作台：{props.summary.name}</div>;
  },
  DeveloperWorkspaceView: (props: WorkspaceSharedProps) => (
    <div>开发者工作台：{props.summary.name}</div>
  ),
  PlaygroundView: (props: WorkspaceSharedProps) => <div>试聊：{props.summary.name}</div>,
}));

function makeJob(overrides?: Partial<Job>): Job {
  return {
    id: "job-1",
    project: "demo-app",
    kind: "train",
    status: "running",
    command: "ftflow train demo-app",
    log_path: "logs/job-1.log",
    created_at: "2026-12-28T10:00:00Z",
    started_at: "2026-12-28T10:00:01Z",
    finished_at: null,
    exit_code: null,
    metrics: {
      phase: "train",
      steps: 10,
      loss: 0.4321,
      learning_rate: 1e-4,
      epoch: 1,
      vram_mib: 4096,
      elapsed_s: 30,
      eta_s: 125,
    },
    ...overrides,
  };
}

function makeSpec(runtime?: Spec["runtime"]): Spec {
  return {
    apiVersion: "ftflow/v1",
    metadata: { name: "demo-app", version: "0.1.0", goal: "test" },
    model: { id: "qwen-0.5b", source: "modelscope" },
    training: {
      steps: [{ task: "sft", method: "lora", backend: "llamafactory", precision: "bf16" }],
      hyperparameters: null,
      backend_options: null,
    },
    data: { pipeline: [] },
    evaluation: null,
    task: { brief: null },
    runtime,
  };
}

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("appHelpers", () => {
  it("filterJobs categorizes active, terminal, and cancelled jobs accurately", () => {
    const jobs: Job[] = [
      makeJob({ id: "j-run", status: "running" }),
      makeJob({ id: "j-q", status: "queued" }),
      makeJob({ id: "j-lost", status: "lost" }),
      makeJob({ id: "j-ok", status: "succeeded" }),
      makeJob({ id: "j-fail", status: "failed" }),
      makeJob({ id: "j-cancel", status: "cancelled" }),
      makeJob({ id: "j-unknown", status: "mystery" }),
    ];

    expect(filterJobs(jobs, "all").map((j) => j.id)).toEqual([
      "j-run",
      "j-q",
      "j-lost",
      "j-ok",
      "j-fail",
      "j-cancel",
      "j-unknown",
    ]);
    expect(filterJobs(jobs, "running").map((j) => j.id)).toEqual(["j-run", "j-q", "j-lost"]);
    expect(filterJobs(jobs, "succeeded").map((j) => j.id)).toEqual(["j-ok"]);
    expect(filterJobs(jobs, "failed").map((j) => j.id)).toEqual(["j-fail"]);
    expect(filterJobs(jobs, "other").map((j) => j.id)).toEqual(["j-cancel"]);
  });

  it("resolveTopErrorActions prioritizes auth/preflight, data fix, and log jump actions", () => {
    const onNavigate = vi.fn();
    const onJumpToLogs = vi.fn();
    const onJumpDataFix = vi.fn();

    const authActions = resolveTopErrorActions(new ApiError(401, "unauth"), {
      latestJobId: "job-9",
      onNavigate,
      onJumpToLogs,
      onJumpDataFix,
    });
    expect(authActions.actionLabel).toBe("前往设置中心");
    expect(authActions.secondaryActionLabel).toBe("直达日志");
    authActions.onAction?.();
    authActions.onSecondaryAction?.();
    expect(onNavigate).toHaveBeenCalledWith("settings");
    expect(onJumpToLogs).toHaveBeenCalledWith("job-9");

    const doctorActions = resolveTopErrorActions(new ApiError(422, "preflight", null, null, 10), {
      latestJobId: null,
      onNavigate,
      onJumpDataFix,
    });
    expect(doctorActions.actionLabel).toBe("前往环境体检");
    doctorActions.onAction?.();
    expect(onNavigate).toHaveBeenCalledWith("doctor");

    const leakActions = resolveTopErrorActions(
      new ApiError(422, "overlap detected", null, null, EXIT_CODE_LEAK),
      {
        latestJobId: "job-2",
        onNavigate,
        onJumpToLogs,
        onJumpDataFix,
      },
    );
    expect(leakActions.actionLabel).toBe("前往数据修复");
    expect(leakActions.secondaryActionLabel).toBe("直达日志");
    leakActions.onAction?.();
    expect(onJumpDataFix).toHaveBeenCalledTimes(1);

    const genericWithLog = resolveTopErrorActions(new Error("boom"), {
      latestJobId: "job-3",
      onNavigate,
      onJumpToLogs,
    });
    expect(genericWithLog.actionLabel).toBe("直达日志");
    expect(genericWithLog.secondaryActionLabel).toBeUndefined();
    genericWithLog.onAction?.();
    expect(onJumpToLogs).toHaveBeenCalledWith("job-3");

    const genericOnly = resolveTopErrorActions(new Error("boom"), {
      latestJobId: null,
      onNavigate,
    });
    expect(genericOnly).toEqual({});
  });

  it("applyDeepLinkSideEffects toggles subviews, updates log epoch, and cancels scheduled scroll", () => {
    const cancelAnimationFrame = vi.fn();
    let frameId = 0;
    vi.stubGlobal("requestAnimationFrame", vi.fn(() => ++frameId));
    vi.stubGlobal("cancelAnimationFrame", cancelAnimationFrame);

    const makeDeps = (targetProject: string | null): DeepLinkActionDeps => ({
      isSimple: true,
      targetProject,
      setSynthWizardOpen: vi.fn(),
      setPublicHubOpen: vi.fn(),
      setRecommendDetailsOpen: vi.fn(),
      setLogTarget: vi.fn(),
      setLogEpoch: vi.fn(),
      setSeriesTarget: vi.fn(),
    });

    const synthDeps = makeDeps("demo-app");
    const cleanup = applyDeepLinkSideEffects({ view: "workspace", subview: "synth" }, synthDeps);
    expect(synthDeps.setSynthWizardOpen).toHaveBeenCalledWith(true);
    expect(typeof cleanup).toBe("function");
    cleanup?.();
    expect(cancelAnimationFrame).toHaveBeenCalledWith(1);

    const hubDeps = makeDeps("demo-app");
    applyDeepLinkSideEffects({ view: "workspace", subview: "public_hub" }, hubDeps);
    expect(hubDeps.setPublicHubOpen).toHaveBeenCalledWith(true);

    const recommendDeps = makeDeps("demo-app");
    applyDeepLinkSideEffects({ view: "workspace", subview: "recommend" }, recommendDeps);
    expect(recommendDeps.setRecommendDetailsOpen).toHaveBeenCalledWith(true);

    const logDeps = makeDeps("demo-app");
    applyDeepLinkSideEffects({ view: "workspace", subview: "logs", job_id: "job-7" }, logDeps);
    expect(logDeps.setLogTarget).toHaveBeenCalledWith({ project: "demo-app", jobId: "job-7" });
    const epochUpdater = (logDeps.setLogEpoch as ReturnType<typeof vi.fn>).mock.calls[0]?.[0] as
      | ((epoch: number) => number)
      | undefined;
    expect(epochUpdater?.(4)).toBe(5);

    const seriesDeps = makeDeps("demo-app");
    applyDeepLinkSideEffects({ view: "workspace", subview: "series", job_id: "job-8" }, seriesDeps);
    expect(seriesDeps.setSeriesTarget).toHaveBeenCalledWith({ project: "demo-app", jobId: "job-8" });

    const missingProjectDeps = makeDeps(null);
    applyDeepLinkSideEffects({ view: "workspace", subview: "synth" }, missingProjectDeps);
    expect(missingProjectDeps.setSynthWizardOpen).not.toHaveBeenCalled();
  });

  it("formatDuration and formatRuntime handle missing and populated values", () => {
    expect(formatDuration(null)).toBe("—");
    expect(formatDuration(undefined)).toBe("—");
    expect(formatDuration(44.6)).toBe("45s");
    expect(formatDuration(125)).toBe("2m5s");

    expect(formatRuntime(null)).toBe("—");
    expect(formatRuntime(makeSpec(undefined))).toBe("—");
    expect(formatRuntime(makeSpec({}))).toBe("—");
    expect(
      formatRuntime(
        makeSpec({
          mode: "container",
          engine: "podman",
          gpu: "auto",
          image: "ftflow-train:0.1",
        }),
      ),
    ).toBe("container · podman · gpu:auto · ftflow-train:0.1");
    expect(formatRuntime(makeSpec({ mode: "managed_venv" }))).toBe("managed_venv");
  });
});

describe("WorkspaceCards", () => {
  it("TrainConflictBanner renders fallback/custom hint, actions, and disabled guards", () => {
    const onStopAndRetry = vi.fn();
    const onDismiss = vi.fn();
    const { rerender } = render(
      <TrainConflictBanner
        trainConflict={null}
        stoppingPlayground={false}
        busy={null}
        pipelineActive={false}
        onStopAndRetry={onStopAndRetry}
        onDismiss={onDismiss}
      />,
    );
    expect(screen.queryByText(/显存或工程正被占用/)).not.toBeInTheDocument();

    rerender(
      <TrainConflictBanner
        trainConflict={{
          detail: "GPU 0 被试聊进程占用",
          hint: null,
          action: { id: "train", cli: "ftflow train demo-app" },
        }}
        stoppingPlayground={false}
        busy={null}
        pipelineActive={false}
        onStopAndRetry={onStopAndRetry}
        onDismiss={onDismiss}
      />,
    );
    expect(screen.getByText(/GPU 0 被试聊进程占用/)).toBeInTheDocument();
    expect(screen.getByText(/如果当前正在运行在线试聊/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "停止在线试聊并重试训练" }));
    fireEvent.click(screen.getByRole("button", { name: "关闭提示" }));
    expect(onStopAndRetry).toHaveBeenCalledTimes(1);
    expect(onDismiss).toHaveBeenCalledTimes(1);

    rerender(
      <TrainConflictBanner
        trainConflict={{
          detail: "GPU 0 被占用",
          hint: "先停试聊",
          action: { id: "train", cli: "ftflow train demo-app" },
        }}
        stoppingPlayground={true}
        busy={null}
        pipelineActive={true}
        onStopAndRetry={onStopAndRetry}
        onDismiss={onDismiss}
      />,
    );
    expect(screen.getByText("先停试聊")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "正在停止试聊…" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "关闭提示" })).toBeDisabled();
  });

  it("SpecValidationCard handles loading, mismatched project, valid, and error states", () => {
    const validDetail: ProjectDetail = {
      name: "demo-app",
      valid: true,
      errors: [],
      spec: makeSpec(),
      actions: [],
    };
    const invalidDetail: ProjectDetail = {
      name: "demo-app",
      valid: false,
      errors: [{ loc: "/training/epochs", message: "必须 >= 1" }],
      spec: null,
      actions: [],
    };

    const { rerender } = render(<SpecValidationCard detail={validDetail} selected="other-app" />);
    expect(screen.getByText("读取中…")).toBeInTheDocument();

    rerender(<SpecValidationCard detail={validDetail} selected="demo-app" />);
    expect(screen.getByText("通过")).toBeInTheDocument();

    rerender(<SpecValidationCard detail={invalidDetail} selected="demo-app" />);
    expect(screen.getByText("/training/epochs")).toBeInTheDocument();
    expect(screen.getByText(/必须 >= 1/)).toBeInTheDocument();
  });

  it("EmptyState adapts copy for project count, mode, and developer tools disclosure", () => {
    const onToggleDevTools = vi.fn();
    const onNewProject = vi.fn();
    const onNavigate = vi.fn();

    const { rerender } = render(
      <EmptyState
        projectCount={0}
        targetCount={2}
        isSimple={true}
        devToolsOpen={true}
        onToggleDevTools={onToggleDevTools}
        onNewProject={onNewProject}
        onNavigate={onNavigate}
      />,
    );
    expect(screen.getByText("开始你的第一个模型微调任务")).toBeInTheDocument();
    expect(screen.getByText(/已登记 2 台远端算力/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "新建微调任务" }));
    fireEvent.click(screen.getByRole("button", { name: "进入 AI 助手" }));
    fireEvent.click(screen.getByRole("button", { name: "返回首页试用示例" }));
    fireEvent.click(screen.getByRole("button", { name: "去算力与云卡配置" }));
    expect(onNewProject).toHaveBeenCalledTimes(1);
    expect(onNavigate).toHaveBeenCalledWith("chat");
    expect(onNavigate).toHaveBeenCalledWith("home");
    expect(onNavigate).toHaveBeenCalledWith("targets");

    rerender(
      <EmptyState
        projectCount={3}
        targetCount={0}
        isSimple={false}
        devToolsOpen={false}
        onToggleDevTools={onToggleDevTools}
        onNewProject={onNewProject}
        onNavigate={onNavigate}
      />,
    );
    expect(screen.getByText("请选择一个微调工程")).toBeInTheDocument();
    expect(screen.getByText(/ftflow new <name>/)).toBeInTheDocument();
    expect(screen.queryByText("开发者工具（远程服务器配置）")).not.toBeInTheDocument();
  });

  it("TopFeedback wires error banner actions only in workspace with selected project and renders notice", () => {
    const onNavigate = vi.fn();
    const onJumpToLogs = vi.fn();
    const onJumpDataFix = vi.fn();
    const onDismissError = vi.fn();
    const jobs: Job[] = [makeJob({ id: "job-fail-1", status: "failed" })];

    const { rerender } = render(
      <TopFeedback
        view="workspace"
        selected="demo-app"
        jobs={jobs}
        error={new ApiError(422, "data leak found", null, null, EXIT_CODE_LEAK)}
        notice="保存成功"
        onNavigate={onNavigate}
        onJumpToLogs={onJumpToLogs}
        onJumpDataFix={onJumpDataFix}
        onDismissError={onDismissError}
      />,
    );

    const alert = screen.getByRole("alert");
    fireEvent.click(within(alert).getByRole("button", { name: "前往数据修复" }));
    fireEvent.click(within(alert).getByRole("button", { name: "直达日志" }));
    fireEvent.click(within(alert).getByRole("button", { name: "关闭错误提示" }));
    expect(onJumpDataFix).toHaveBeenCalledTimes(1);
    expect(onJumpToLogs).toHaveBeenCalledWith("job-fail-1");
    expect(onDismissError).toHaveBeenCalledTimes(1);
    expect(screen.getByText("保存成功")).toBeInTheDocument();

    rerender(
      <TopFeedback
        view="home"
        selected="demo-app"
        jobs={jobs}
        error={new Error("generic error")}
        notice={null}
        onNavigate={onNavigate}
        onJumpToLogs={onJumpToLogs}
        onJumpDataFix={onJumpDataFix}
        onDismissError={onDismissError}
      />,
    );
    expect(screen.queryByRole("button", { name: "直达日志" })).not.toBeInTheDocument();
  });
});

describe("JobCards", () => {
  it("JobsCard renders empty state, filter tabs, and switches between compact and full columns", () => {
    const onFilterChange = vi.fn();
    const jobs: Job[] = [
      makeJob({ id: "j-run", status: "running" }),
      makeJob({ id: "j-lost", status: "lost", command: "x".repeat(80) }),
      makeJob({ id: "j-ok", status: "succeeded", exit_code: 0 }),
      makeJob({ id: "j-cancel", status: "cancelled" }),
    ];

    const { rerender } = render(
      <JobsCard
        projectName="demo-app"
        compact={true}
        jobs={[]}
        jobFilter="all"
        confirmStopJobId={null}
        busy={null}
        onFilterChange={onFilterChange}
        onRequestStop={vi.fn()}
        onConfirmStop={vi.fn()}
        onCancelStop={vi.fn()}
        onOpenLog={vi.fn()}
        onShowSeries={vi.fn()}
      />,
    );
    expect(screen.getByText(/还没有运行记录/)).toBeInTheDocument();

    rerender(
      <JobsCard
        projectName="demo-app"
        compact={false}
        jobs={jobs}
        jobFilter="running"
        confirmStopJobId={null}
        busy={null}
        onFilterChange={onFilterChange}
        onRequestStop={vi.fn()}
        onConfirmStop={vi.fn()}
        onCancelStop={vi.fn()}
        onOpenLog={vi.fn()}
        onShowSeries={vi.fn()}
      />,
    );
    expect(screen.getByText("任务（4 条）")).toBeInTheDocument();
    expect(screen.getByText("显存(MiB)")).toBeInTheDocument();
    expect(screen.getByText("退出码")).toBeInTheDocument();
    // running filter includes running + queued + lost (2 rows here) + header row = 3
    expect(screen.getAllByRole("row")).toHaveLength(3);
    expect(screen.getByText(`${"x".repeat(72)}…`)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "其它" }));
    expect(onFilterChange).toHaveBeenCalledWith("other");
  });

  it("JobRow and inline JobConfirmRow handle stop confirmation cancel vs confirm", () => {
    const runningJob = makeJob({ id: "job-active", status: "running" });
    const succeededJob = makeJob({ id: "job-done", status: "succeeded" });
    const onRequestStop = vi.fn();
    const onConfirmStop = vi.fn();
    const onCancelStop = vi.fn();
    const onOpenLog = vi.fn();
    const onShowSeries = vi.fn();

    const { rerender } = render(
      <table>
        <tbody>
          <JobRow
            projectName="demo-app"
            job={runningJob}
            compact={false}
            confirmStopJobId={null}
            busy={null}
            onRequestStop={onRequestStop}
            onConfirmStop={onConfirmStop}
            onCancelStop={onCancelStop}
            onOpenLog={onOpenLog}
            onShowSeries={onShowSeries}
          />
          <JobRow
            projectName="demo-app"
            job={succeededJob}
            compact={false}
            confirmStopJobId={null}
            busy={null}
            onRequestStop={onRequestStop}
            onConfirmStop={onConfirmStop}
            onCancelStop={onCancelStop}
            onOpenLog={onOpenLog}
            onShowSeries={onShowSeries}
          />
        </tbody>
      </table>,
    );

    expect(screen.getAllByRole("button", { name: "停止" })).toHaveLength(1);
    fireEvent.click(screen.getByRole("button", { name: "停止" }));
    expect(onRequestStop).toHaveBeenCalledWith("job-active");

    fireEvent.click(screen.getAllByRole("button", { name: "看日志" })[0]);
    fireEvent.click(screen.getAllByRole("button", { name: "看曲线" })[0]);
    expect(onOpenLog).toHaveBeenCalledWith(runningJob);
    expect(onShowSeries).toHaveBeenCalledWith("demo-app", runningJob);

    rerender(
      <table>
        <tbody>
          <JobRow
            projectName="demo-app"
            job={runningJob}
            compact={false}
            confirmStopJobId="job-active"
            busy={null}
            onRequestStop={onRequestStop}
            onConfirmStop={onConfirmStop}
            onCancelStop={onCancelStop}
            onOpenLog={onOpenLog}
            onShowSeries={onShowSeries}
          />
        </tbody>
      </table>,
    );

    const stopBtn = screen.getByRole("button", { name: "停止" });
    expect(stopBtn).toHaveAttribute("aria-expanded", "true");
    expect(stopBtn).toBeDisabled();

    const dialog = screen.getByRole("alertdialog", { name: "确认停止任务 job-active" });
    fireEvent.click(within(dialog).getByRole("button", { name: "取消" }));
    fireEvent.click(within(dialog).getByRole("button", { name: "确认停止" }));
    expect(onCancelStop).toHaveBeenCalledTimes(1);
    expect(onConfirmStop).toHaveBeenCalledWith(runningJob);

    rerender(
      <table>
        <tbody>
          <JobConfirmRow
            job={runningJob}
            compact={true}
            busy="stop"
            onConfirmStop={onConfirmStop}
            onCancel={onCancelStop}
          />
        </tbody>
      </table>,
    );
    expect(screen.getByRole("button", { name: "确认停止" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "取消" })).toBeDisabled();
    expect(screen.getByRole("cell")).toHaveAttribute("colspan", "7");
  });
});

describe("AppActiveView lazy routes", () => {
  function makeActiveViewProps(overrides: Partial<AppActiveViewProps>): AppActiveViewProps {
    return {
      view: "settings",
      token: "tok-test",
      isSimple: true,
      authRequired: false,
      projects: [],
      selected: null,
      summary: null,
      targets: [],
      jobs: [],
      runningJobsCount: 0,
      error: null,
      notice: null,
      devToolsOpen: false,
      synthWizardOpen: false,
      publicHubOpen: false,
      recommendDetailsOpen: false,
      workspaceProps: null,
      onNavigate: vi.fn(),
      onToggleDevTools: vi.fn(),
      onToggleSynthWizard: vi.fn(),
      onTogglePublicHub: vi.fn(),
      onToggleRecommendDetails: vi.fn(),
      onNewProject: vi.fn(),
      onTutorialCreated: vi.fn(),
      onSelectProject: vi.fn(),
      onRefresh: vi.fn(),
      onNavigateDeepLink: vi.fn(),
      onChatProjectsChanged: vi.fn(),
      onAuthStatus401: vi.fn(),
      onChildAuthError: vi.fn(),
      onUpdateToken: vi.fn(),
      onOpenLog: vi.fn(),
      onPlaygroundStatusChange: vi.fn(),
      onDismissError: vi.fn(),
      ...overrides,
    };
  }

  it("resolves lazy settings and doctor views via Suspense while preserving close and 401 callbacks", async () => {
    const fetchMock = vi.fn((input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes("/doctor")) {
        return Promise.resolve(
          new Response(JSON.stringify({ title: "Unauthorized", detail: "bad token" }), {
            status: 401,
            headers: { "Content-Type": "application/problem+json" },
          }),
        );
      }
      return Promise.resolve(
        new Response(
          JSON.stringify({
            chat_llm: { provider: "", base_url: "", model: "", has_api_key: false, source: "none" },
            distill_teacher: {
              provider: "",
              base_url: "",
              model: "",
              has_api_key: false,
              source: "none",
            },
            eval_judge: {
              provider: "",
              base_url: "",
              model: "",
              has_api_key: false,
              source: "none",
            },
            hub: {
              hf_mirror: "",
              modelscope_domain: "",
              has_hf_token: false,
              has_modelscope_token: false,
            },
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      );
    });
    vi.stubGlobal("fetch", fetchMock);

    const onNavigate = vi.fn();
    const onAuthStatus401 = vi.fn();
    const { rerender } = render(
      <AppActiveView {...makeActiveViewProps({ view: "settings", onNavigate, onAuthStatus401 })} />,
    );

    expect(await screen.findByText("设置中心")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "返回" }));
    expect(onNavigate).toHaveBeenCalledWith("home");

    rerender(
      <AppActiveView {...makeActiveViewProps({ view: "doctor", onNavigate, onAuthStatus401 })} />,
    );
    expect(await screen.findByText("环境体检")).toBeInTheDocument();
    await vi.waitFor(() => {
      expect(onAuthStatus401).toHaveBeenCalledTimes(1);
    });
    fireEvent.click(screen.getByRole("button", { name: "返回" }));
    expect(onNavigate).toHaveBeenCalledTimes(2);
  });

  it("LabErrorBoundary renders custom message, recovers on retry, and auto-resets on resetKey change", () => {
    function Thrower({ shouldThrow }: { shouldThrow: boolean }) {
      if (shouldThrow) {
        throw new Error("chunk load failed");
      }
      return <div>模块已恢复</div>;
    }

    let fail = true;
    function ControlledThrower() {
      return <Thrower shouldThrow={fail} />;
    }

    const errorSpy = vi.spyOn(console, "error").mockImplementation(() => {});
    try {
      const { rerender } = render(
        <LabErrorBoundary resetKey="view-a" message="模块加载失败，请重试">
          <ControlledThrower />
        </LabErrorBoundary>,
      );

      const alert = screen.getByRole("alert");
      expect(within(alert).getByText("模块加载失败，请重试")).toBeInTheDocument();

      fail = false;
      fireEvent.click(within(alert).getByRole("button", { name: "重试加载" }));
      expect(screen.getByText("模块已恢复")).toBeInTheDocument();

      fail = true;
      rerender(
        <LabErrorBoundary resetKey="view-a" message="自定义错误提示">
          <Thrower shouldThrow={true} />
        </LabErrorBoundary>,
      );
      expect(within(screen.getByRole("alert")).getByText("自定义错误提示")).toBeInTheDocument();

      rerender(
        <LabErrorBoundary resetKey="view-b" message="自定义错误提示">
          <Thrower shouldThrow={false} />
        </LabErrorBoundary>,
      );
      expect(screen.getByText("模块已恢复")).toBeInTheDocument();
    } finally {
      errorSpy.mockRestore();
    }
  });

  it("resets workspace LabErrorBoundary when selected project changes", async () => {
    function makeWorkspaceProps(name: string): WorkspaceSharedProps {
      return {
        summary: { name, display_name: name, valid: true, version: "0.1.0", goal: "test", error_count: 0 },
        selected: name,
        detail: null,
        spec: makeSpec(),
        actions: [],
        token: "tok-test",
        detailTick: 0,
        recommendRefreshKey: 0,
        busy: null,
        pipelineActive: false,
        healthRoot: null,
        distill: {
          status: null,
          plan: null,
          traces: [],
          traceSource: "",
          busy: false,
          onEstimate: vi.fn(),
          onRun: vi.fn(),
          onTraceSourceChange: vi.fn(),
        },
        jobsState: {
          jobs: [],
          jobFilter: "all",
          confirmStopJobId: null,
          seriesTarget: null,
          logTarget: null,
          logEpoch: 0,
          onFilterChange: vi.fn(),
          onRequestStop: vi.fn(),
          onConfirmStop: vi.fn(),
          onCancelStop: vi.fn(),
          onOpenJobLog: vi.fn(),
          onShowSeries: vi.fn(),
          onSelectSeriesJob: vi.fn(),
          onOpenLogById: vi.fn(),
          onCloseLog: vi.fn(),
          onLogDone: vi.fn(),
          onLogError: vi.fn(),
          onLogNote: vi.fn(),
          onRerunStarted: vi.fn(),
        },
        deployState: {
          targets: [],
          deployPick: "local",
          deployResult: null,
          deployBusy: false,
          trainConflict: null,
          stoppingPlayground: false,
          onSelectTarget: vi.fn(),
          onDeploy: vi.fn(),
          onStopPlaygroundAndRetryTrain: vi.fn(),
          onDismissTrainConflict: vi.fn(),
          onStopPlaygroundAndRetryPipeline: vi.fn(() => Promise.resolve()),
        },
        handlers: {
          onOpenTargets: vi.fn(),
          onOpenUploadData: vi.fn(),
          onRunAction: vi.fn(),
          onPipelineActiveChange: vi.fn(),
          onPipelineJobCreated: vi.fn(),
          onDataOrConfigChanged: vi.fn(),
          onSpecChanged: vi.fn(),
          onJumpToJobLogs: vi.fn(),
          onJumpDataFix: vi.fn(),
          onEvalStarted: vi.fn(),
          onExportJobStarted: vi.fn(),
          onPlaygroundStatusChange: vi.fn(),
          onChildAuthError: vi.fn(),
          onChangeUiMode: vi.fn(),
        },
      };
    }

    const errorSpy = vi.spyOn(console, "error").mockImplementation(() => {});
    try {
      shouldThrowWorkspace = true;
      const projA = makeWorkspaceProps("proj-a");
      const { rerender } = render(
        <AppActiveView
          {...makeActiveViewProps({
            view: "workspace",
            selected: "proj-a",
            summary: projA.summary,
            workspaceProps: projA,
          })}
        />,
      );

      expect(await screen.findByRole("alert")).toHaveTextContent("模块加载失败，请重试");

      shouldThrowWorkspace = false;
      const projB = makeWorkspaceProps("proj-b");
      rerender(
        <AppActiveView
          {...makeActiveViewProps({
            view: "workspace",
            selected: "proj-b",
            summary: projB.summary,
            workspaceProps: projB,
          })}
        />,
      );

      expect(await screen.findByText("工作台：proj-b")).toBeInTheDocument();
      expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    } finally {
      shouldThrowWorkspace = false;
      errorSpy.mockRestore();
    }
  });
});

describe("URL initial route parsing", () => {
  it("parses safe view/conversation params and falls back on evil or malformed inputs", () => {
    expect(parseInitialUrlRoute("")).toEqual({ view: "home", conversationId: null });
    expect(parseInitialUrlRoute("?view=chat&conversation=conv-123")).toEqual({
      view: "chat",
      conversationId: "conv-123",
    });
    expect(parseInitialUrlRoute("?view=settings&conversation=conv-123")).toEqual({
      view: "settings",
      conversationId: null,
    });
    expect(parseInitialUrlRoute("?view=evil&conversation=conv-123")).toEqual({
      view: "home",
      conversationId: null,
    });
    expect(parseInitialUrlRoute("?view=__proto__")).toEqual({
      view: "home",
      conversationId: null,
    });
    expect(parseInitialUrlRoute("?view=chat&conversation=../../x")).toEqual({
      view: "chat",
      conversationId: null,
    });
    expect(parseInitialUrlRoute("?view=chat&conversation=conv..bad")).toEqual({
      view: "chat",
      conversationId: null,
    });
  });

  it("opens ChatView and requests the URL conversation on App mount; invalid view falls back to HomeView", async () => {
    const requestedUrls: string[] = [];
    const fetchMock = vi.fn((input: RequestInfo | URL) => {
      const url = String(input);
      requestedUrls.push(url);
      if (url.includes("/conversations/conv-123")) {
        return Promise.resolve(
          new Response(
            JSON.stringify({
              conversation: {
                id: "conv-123",
                project: null,
                state: "drafting",
                backend: "rule",
                slots: {},
                title: "审批确认会话",
                created_at: "2027-01-01T00:00:00Z",
                updated_at: "2027-01-01T00:00:00Z",
              },
              messages: [],
              approvals: {},
              approval_details: {},
              targets: [],
              last_event_seq: 0,
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          ),
        );
      }
      if (url.includes("/conversations")) {
        return Promise.resolve(
          new Response(JSON.stringify({ conversations: [] }), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          }),
        );
      }
      if (url.includes("/projects")) {
        return Promise.resolve(
          new Response(
            JSON.stringify({
              projects: [
                {
                  name: "demo-app",
                  display_name: "演示工程",
                  valid: true,
                  version: "0.1.0",
                  goal: "demo",
                  error_count: 0,
                },
              ],
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          ),
        );
      }
      return Promise.resolve(
        new Response(
          JSON.stringify({
            ok: true,
            version: "0.1.0",
            root: "/tmp/ws",
            auth_required: false,
            projects: [],
            targets: [],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      );
    });
    vi.stubGlobal("fetch", fetchMock);
    const prevPath = `${window.location.pathname}${window.location.search}`;
    try {
      window.history.replaceState({}, "", "/?view=chat&conversation=conv-123");
      const first = render(<App />);
      await vi.waitFor(() => {
        expect(requestedUrls.some((url) => url.includes("/conversations/conv-123"))).toBe(true);
      });
      // 模拟通过侧边栏直接调用 setView("workspace") 离开对话，再切回 AI 助手不应重载 URL 会话。
      fireEvent.click(await screen.findByText("演示工程"));
      expect(await screen.findByText("工作台：demo-app")).toBeInTheDocument();
      window.localStorage.clear();
      requestedUrls.length = 0;
      fireEvent.click(screen.getByRole("button", { name: "AI 助手" }));
      await vi.waitFor(() => {
        expect(requestedUrls.some((url) => url.includes("/conversations"))).toBe(true);
      });
      expect(requestedUrls.some((url) => url.includes("/conversations/conv-123"))).toBe(false);
      first.unmount();

      requestedUrls.length = 0;
      window.history.replaceState({}, "", "/?view=evil&conversation=../../x");
      render(<App />);
      expect(await screen.findByText(/我有数据|开始你的第一个/)).toBeInTheDocument();
      expect(requestedUrls.some((url) => url.includes("/conversations/"))).toBe(false);
    } finally {
      window.localStorage.clear();
      window.history.replaceState({}, "", prevPath || "/");
    }
  });
});
