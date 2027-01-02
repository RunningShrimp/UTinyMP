import { Suspense, lazy } from "react";
import { HomeView } from "../components/HomeView";
import { LAZY_FALLBACK, LabErrorBoundary } from "../components/LabErrorBoundary";
import type { ActiveView } from "../components/TopBar";
import { ApiError, type Job, type ProjectSummary, type Target } from "../lib/api";
import type { DeepLinkSpec } from "../lib/validation";
import { assertNever, quickActionForError } from "./appHelpers";
import { EmptyState, TargetsNavCard, TopFeedback } from "./WorkspaceCards";
import type { WorkspaceSharedProps } from "./WorkspaceView";

const ChatView = lazy(() => import("../components/ChatView"));
const DoctorPanel = lazy(() =>
  import("../components/DoctorPanel").then((m) => ({ default: m.DoctorPanel })),
);
const SettingsPanel = lazy(() =>
  import("../components/SettingsPanel").then((m) => ({ default: m.SettingsPanel })),
);
const TargetsPanel = lazy(() =>
  import("../components/TargetsPanel").then((m) => ({ default: m.TargetsPanel })),
);
const SimpleWorkspaceView = lazy(() =>
  import("./WorkspaceView").then((m) => ({ default: m.SimpleWorkspaceView })),
);
const DeveloperWorkspaceView = lazy(() =>
  import("./WorkspaceView").then((m) => ({ default: m.DeveloperWorkspaceView })),
);
const PlaygroundView = lazy(() =>
  import("./WorkspaceView").then((m) => ({ default: m.PlaygroundView })),
);

const VIEW_BY_PARAM: ReadonlyMap<string, ActiveView> = new Map<string, ActiveView>([
  ["home", "home"],
  ["workspace", "workspace"],
  ["playground", "playground"],
  ["targets", "targets"],
  ["chat", "chat"],
  ["doctor", "doctor"],
  ["settings", "settings"],
]);
const SAFE_CONVERSATION_ID_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;

export type InitialUrlRoute = {
  view: ActiveView;
  conversationId: string | null;
};

/** 解析初始 URL 查询参数：仅允许白名单视图与安全会话 ID，异常值安全回退首页。 */
export function parseInitialUrlRoute(search?: string): InitialUrlRoute {
  const raw =
    search ?? (typeof window !== "undefined" && window.location ? window.location.search : "");
  if (!raw) return { view: "home", conversationId: null };
  let params: URLSearchParams;
  try {
    params = new URLSearchParams(raw);
  } catch {
    return { view: "home", conversationId: null };
  }
  const view = VIEW_BY_PARAM.get((params.get("view") ?? "").trim()) ?? "home";
  if (view !== "chat") return { view, conversationId: null };
  const rawConv = (params.get("conversation") ?? "").trim();
  const conversationId =
    rawConv && !rawConv.includes("..") && SAFE_CONVERSATION_ID_RE.test(rawConv) ? rawConv : null;
  return { view, conversationId };
}

export type AppActiveViewProps = {
  view: ActiveView;
  token: string;
  isSimple: boolean;
  authRequired: boolean;
  projects: ProjectSummary[];
  selected: string | null;
  summary: ProjectSummary | null;
  targets: Target[];
  jobs: Job[];
  runningJobsCount: number;
  error: unknown;
  notice: string | null;
  devToolsOpen: boolean;
  synthWizardOpen: boolean;
  publicHubOpen: boolean;
  recommendDetailsOpen: boolean;
  workspaceProps: WorkspaceSharedProps | null;
  onNavigate: (next: ActiveView) => void;
  onToggleDevTools: (open: boolean) => void;
  onToggleSynthWizard: () => void;
  onTogglePublicHub: () => void;
  onToggleRecommendDetails: (open: boolean) => void;
  onNewProject: () => void;
  onTutorialCreated: (projectName: string, displayName: string | null) => void;
  onSelectProject: (projectName: string) => void;
  onRefresh: () => void;
  onNavigateDeepLink: (link: DeepLinkSpec) => void;
  onChatProjectsChanged: (projectName?: string | null) => void;
  onAuthStatus401: () => void;
  onChildAuthError: (caught: unknown) => void;
  onUpdateToken: (next: string) => void;
  onOpenLog: (jobId: string) => void;
  onPlaygroundStatusChange: (running: boolean) => void;
  onJumpToJobLogs?: (jobId: string) => void;
  onJumpDataFix?: () => void;
  onDismissError: () => void;
  initialConversationId?: string | null;
};

/** 主视图互斥路由与反馈横幅展示组件（无副作用、无内部状态）。 */
export function AppActiveView(props: AppActiveViewProps) {
  const {
    view,
    token,
    isSimple,
    authRequired,
    projects,
    selected,
    summary,
    targets,
    jobs,
    runningJobsCount,
    error,
    notice,
    devToolsOpen,
    synthWizardOpen,
    publicHubOpen,
    recommendDetailsOpen,
    workspaceProps,
    onNavigate,
    onToggleDevTools,
    onToggleSynthWizard,
    onTogglePublicHub,
    onToggleRecommendDetails,
    onNewProject,
    onTutorialCreated,
    onSelectProject,
    onRefresh,
    onNavigateDeepLink,
    onChatProjectsChanged,
    onAuthStatus401,
    onChildAuthError,
    onUpdateToken,
    onOpenLog,
    onPlaygroundStatusChange,
    onJumpToJobLogs,
    onJumpDataFix,
    onDismissError,
    initialConversationId,
  } = props;

  function renderTopFeedback() {
    return (
      <TopFeedback
        view={view}
        selected={selected}
        jobs={jobs}
        error={error}
        notice={notice}
        onNavigate={onNavigate}
        onJumpToLogs={onJumpToJobLogs}
        onJumpDataFix={onJumpDataFix}
        onDismissError={onDismissError}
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
        onToggleDevTools={onToggleDevTools}
        onNewProject={onNewProject}
        onNavigate={onNavigate}
      />
    );
  }

  function renderWorkspaceView() {
    if (!summary || !workspaceProps) {
      return (
        <>
          {renderTopFeedback()}
          {!isSimple ? (
            <TargetsNavCard
              targetCount={targets.length}
              onOpenTargets={() => onNavigate("targets")}
            />
          ) : null}
          {renderEmptyState()}
        </>
      );
    }
    return (
      <>
        {renderTopFeedback()}
        {!isSimple ? (
          <TargetsNavCard
            targetCount={targets.length}
            onOpenTargets={() => onNavigate("targets")}
          />
        ) : null}
        <LabErrorBoundary
          resetKey={`${view}:${selected ?? ""}:${isSimple ? "s" : "d"}`}
          message="模块加载失败，请重试"
        >
          <Suspense fallback={LAZY_FALLBACK}>
            {isSimple ? (
              <SimpleWorkspaceView
                {...workspaceProps}
                toggles={{
                  synthWizardOpen,
                  publicHubOpen,
                  recommendDetailsOpen,
                  devToolsOpen,
                  onToggleSynthWizard,
                  onTogglePublicHub,
                  onToggleRecommendDetails,
                  onToggleDevTools,
                }}
              />
            ) : (
              <DeveloperWorkspaceView {...workspaceProps} />
            )}
          </Suspense>
        </LabErrorBoundary>
      </>
    );
  }

  switch (view) {
    case "home":
      return (
        <>
          {renderTopFeedback()}
          <HomeView
            projects={projects}
            token={token}
            isSimple={isSimple}
            onStartWithData={onNewProject}
            onStartWithIdea={() => onNavigate("chat")}
            onTutorialCreated={onTutorialCreated}
            onOpenProject={onSelectProject}
            onError={(caught) => {
              if (caught instanceof ApiError && caught.status === 401) {
                onAuthStatus401();
              }
            }}
            getErrorAction={(caught) => quickActionForError(caught, onNavigate)}
          />
        </>
      );
    case "workspace":
      return renderWorkspaceView();
    case "playground":
      return summary && workspaceProps ? (
        <LabErrorBoundary resetKey={`${view}:${selected ?? ""}`} message="模块加载失败，请重试">
          <Suspense fallback={LAZY_FALLBACK}>
            <PlaygroundView
              summary={summary}
              spec={workspaceProps.spec}
              token={token}
              isSimple={isSimple}
              targets={targets}
              onBackToWorkspace={() => onNavigate("workspace")}
              onStatusChange={onPlaygroundStatusChange}
              onOpenLog={onOpenLog}
              onAuthError={onChildAuthError}
            />
          </Suspense>
        </LabErrorBoundary>
      ) : (
        renderEmptyState()
      );
    case "targets":
      return (
        <>
          {renderTopFeedback()}
          <LabErrorBoundary resetKey={view} message="模块加载失败，请重试">
            <Suspense fallback={LAZY_FALLBACK}>
              <TargetsPanel
                token={token}
                onTargetsChanged={onRefresh}
                onAuthError={onChildAuthError}
              />
            </Suspense>
          </LabErrorBoundary>
        </>
      );
    case "chat":
      return (
        <>
          {renderTopFeedback()}
          <LabErrorBoundary resetKey={view} message="模块加载失败，请重试">
            <Suspense fallback={LAZY_FALLBACK}>
              <ChatView
                token={token}
                simpleMode={isSimple}
                initialConversationId={initialConversationId}
                onNavigateDeepLink={onNavigateDeepLink}
                onProjectsChanged={onChatProjectsChanged}
                onAuthError={onChildAuthError}
              />
            </Suspense>
          </LabErrorBoundary>
        </>
      );
    case "doctor":
      return (
        <LabErrorBoundary resetKey={view} message="模块加载失败，请重试">
          <Suspense fallback={LAZY_FALLBACK}>
            <DoctorPanel
              token={token}
              runningJobsCount={runningJobsCount}
              targetOptions={targets.map((entry) => entry.alias)}
              onError={(caught) => {
                if (caught instanceof ApiError && caught.status === 401) {
                  onAuthStatus401();
                }
              }}
              onClose={() => onNavigate("home")}
            />
          </Suspense>
        </LabErrorBoundary>
      );
    case "settings":
      return (
        <LabErrorBoundary resetKey={view} message="模块加载失败，请重试">
          <Suspense fallback={LAZY_FALLBACK}>
            <SettingsPanel
              token={token}
              authRequired={authRequired}
              onTokenChange={onUpdateToken}
              onClose={() => onNavigate("home")}
            />
          </Suspense>
        </LabErrorBoundary>
      );
    default:
      return assertNever(view);
  }
}
