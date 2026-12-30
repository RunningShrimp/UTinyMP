import { Suspense, lazy } from "react";
import { AdvancedLabsPanel } from "../components/AdvancedLabsPanel";
import { DataReports } from "../components/DataReports";
import { LAZY_FALLBACK } from "../components/LabErrorBoundary";
import { RecommendCard } from "../components/RecommendCard";
import type { UiMode } from "../components/TopBar";
import type {
  DistillPlan,
  DistillStatus,
  DistillTrace,
  Job,
  ProjectAction,
  ProjectDeployResult,
  ProjectDetail,
  ProjectSummary,
  Spec,
  Target,
} from "../lib/api";
import { NATURAL_STEPS } from "../lib/domain_ui";
import {
  ACTION_LABELS,
  LOCAL_TARGET,
  projectDisplayName,
  type JobFilter,
  type ScopedJobTarget,
  type TrainConflictState,
} from "./appHelpers";
import {
  AutoPipelineSection,
  ExportStepCard,
  JobMonitorSectionCard,
  JobsCard,
} from "./JobCards";
import {
  BasicInfoCard,
  DeployFeedback,
  DistillCard,
  PipelineCard,
  SpecValidationCard,
  TargetPicker,
  TargetsNavCard,
  TrainConflictBanner,
} from "./WorkspaceCards";

const DataLabPanel = lazy(() =>
  import("../components/DataLabPanel").then((m) => ({ default: m.DataLabPanel })),
);
const DevExportCard = lazy(() =>
  import("../components/DevExportCard").then((m) => ({ default: m.DevExportCard })),
);
const ModelConfigPanel = lazy(() =>
  import("../components/ModelConfigPanel").then((m) => ({ default: m.ModelConfigPanel })),
);
const PlaygroundPanel = lazy(() =>
  import("../components/PlaygroundPanel").then((m) => ({ default: m.PlaygroundPanel })),
);
const ProjectCodePage = lazy(() =>
  import("../components/ProjectCodePage").then((m) => ({ default: m.ProjectCodePage })),
);
const PublicDatasetPanel = lazy(() =>
  import("../components/PublicDatasetPanel").then((m) => ({ default: m.PublicDatasetPanel })),
);
const SynthDataWizard = lazy(() =>
  import("../components/SynthDataWizard").then((m) => ({ default: m.SynthDataWizard })),
);

export type DistillViewState = {
  status: DistillStatus | null;
  plan: DistillPlan | null;
  traces: DistillTrace[];
  traceSource: string;
  busy: boolean;
  onEstimate: () => void;
  onRun: () => void;
  onTraceSourceChange: (source: string) => void;
};

export type SimpleTogglesState = {
  synthWizardOpen: boolean;
  publicHubOpen: boolean;
  recommendDetailsOpen: boolean;
  devToolsOpen: boolean;
  onToggleSynthWizard: () => void;
  onTogglePublicHub: () => void;
  onToggleRecommendDetails: (open: boolean) => void;
  onToggleDevTools: (open: boolean) => void;
};

export type WorkspaceJobsState = {
  jobs: Job[];
  jobFilter: JobFilter;
  confirmStopJobId: string | null;
  seriesTarget: ScopedJobTarget | null;
  logTarget: ScopedJobTarget | null;
  logEpoch: number;
  onFilterChange: (filter: JobFilter) => void;
  onRequestStop: (jobId: string) => void;
  onConfirmStop: (job: Job) => void;
  onCancelStop: () => void;
  onOpenJobLog: (job: Job) => void;
  onShowSeries: (projectName: string, job: Job) => void;
  onSelectSeriesJob: (jobId: string | null) => void;
  onOpenLogById: (jobId: string) => void;
  onCloseLog: () => void;
  onLogDone: (jobId: string, status: string) => void;
  onLogError: (message: string) => void;
  onLogNote: (message: string) => void;
  onRerunStarted: (job: Job) => void;
};

export type WorkspaceDeployState = {
  targets: Target[];
  deployPick: string;
  deployResult: ProjectDeployResult | null;
  deployBusy: boolean;
  trainConflict: TrainConflictState | null;
  stoppingPlayground: boolean;
  onSelectTarget: (target: string) => void;
  onDeploy: () => void;
  onStopPlaygroundAndRetryTrain: () => void;
  onDismissTrainConflict: () => void;
  onStopPlaygroundAndRetryPipeline: (projectName: string, target: string) => Promise<void>;
};

export type WorkspaceHandlers = {
  onOpenTargets: () => void;
  onOpenUploadData: (projectName: string) => void;
  onRunAction: (action: ProjectAction) => void;
  onPipelineActiveChange: (active: boolean) => void;
  onPipelineJobCreated: (jobId?: string) => void;
  onDataOrConfigChanged: () => void;
  onSpecChanged: () => void;
  onJumpToJobLogs: (jobId: string) => void;
  onJumpDataFix: () => void;
  onEvalStarted: (job: Job) => void;
  onExportJobStarted: (job: Job) => void;
  onPlaygroundStatusChange: (running: boolean) => void;
  onChildAuthError: (caught: unknown) => void;
  onChangeUiMode: (mode: UiMode) => void;
};

export type WorkspaceSharedProps = {
  summary: ProjectSummary;
  selected: string | null;
  detail: ProjectDetail | null;
  spec: Spec | null;
  actions: ProjectAction[];
  token: string;
  detailTick: number;
  recommendRefreshKey: number;
  busy: string | null;
  pipelineActive: boolean;
  healthRoot: string | null;
  distill: DistillViewState;
  jobsState: WorkspaceJobsState;
  deployState: WorkspaceDeployState;
  handlers: WorkspaceHandlers;
};

export type SimpleWorkspaceViewProps = WorkspaceSharedProps & {
  toggles: SimpleTogglesState;
};

function renderSharedAutoPipeline(props: WorkspaceSharedProps) {
  const { summary, token, busy, deployState, handlers } = props;
  return (
    <AutoPipelineSection
      projectName={summary.name}
      token={token}
      deployPick={deployState.deployPick}
      disabled={busy !== null || deployState.deployBusy || deployState.stoppingPlayground}
      onPipelineActiveChange={handlers.onPipelineActiveChange}
      onJobCreated={handlers.onPipelineJobCreated}
      onDataOrConfigChanged={handlers.onDataOrConfigChanged}
      onStopPlaygroundAndRetry={deployState.onStopPlaygroundAndRetryPipeline}
      onOpenLogs={handlers.onJumpToJobLogs}
      onJumpDataFix={handlers.onJumpDataFix}
      onError={handlers.onChildAuthError}
    />
  );
}

function renderSharedJobs(props: WorkspaceSharedProps, compact: boolean) {
  const { summary, token, busy, jobsState, handlers } = props;
  return (
    <>
      <JobsCard
        projectName={summary.name}
        compact={compact}
        jobs={jobsState.jobs}
        jobFilter={jobsState.jobFilter}
        confirmStopJobId={jobsState.confirmStopJobId}
        busy={busy}
        onFilterChange={jobsState.onFilterChange}
        onRequestStop={jobsState.onRequestStop}
        onConfirmStop={jobsState.onConfirmStop}
        onCancelStop={jobsState.onCancelStop}
        onOpenLog={jobsState.onOpenJobLog}
        onShowSeries={jobsState.onShowSeries}
      />
      <JobMonitorSectionCard
        projectName={summary.name}
        token={token}
        jobs={jobsState.jobs}
        seriesTarget={jobsState.seriesTarget}
        logTarget={jobsState.logTarget}
        logEpoch={jobsState.logEpoch}
        simpleMode={compact}
        onSelectJob={jobsState.onSelectSeriesJob}
        onOpenLog={jobsState.onOpenLogById}
        onCloseLog={jobsState.onCloseLog}
        onLogDone={jobsState.onLogDone}
        onLogError={jobsState.onLogError}
        onLogNote={jobsState.onLogNote}
        onRerunStarted={jobsState.onRerunStarted}
        onError={handlers.onChildAuthError}
      />
    </>
  );
}

function renderSharedDistill(props: WorkspaceSharedProps) {
  const { summary, distill } = props;
  return (
    <DistillCard
      projectName={summary.name}
      distill={distill.status}
      distillPlan={distill.plan}
      distillTraces={distill.traces}
      traceSource={distill.traceSource}
      distillBusy={distill.busy}
      onEstimate={distill.onEstimate}
      onRun={distill.onRun}
      onTraceSourceChange={distill.onTraceSourceChange}
    />
  );
}

function renderSharedConflictBanner(props: WorkspaceSharedProps) {
  const { busy, pipelineActive, deployState } = props;
  return (
    <TrainConflictBanner
      trainConflict={deployState.trainConflict}
      stoppingPlayground={deployState.stoppingPlayground}
      busy={busy}
      pipelineActive={pipelineActive}
      onStopAndRetry={deployState.onStopPlaygroundAndRetryTrain}
      onDismiss={deployState.onDismissTrainConflict}
    />
  );
}

export function SimpleWorkspaceView(props: SimpleWorkspaceViewProps) {
  const {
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
    deployState,
    handlers,
    toggles,
    jobsState,
  } = props;
  const activeTitle = projectDisplayName(summary);
  const step = spec?.training.steps[0] ?? null;
  const pipeline = spec?.data.pipeline ?? [];
  const dataAction = actions.find((action) => action.id === "data.build") ?? null;
  const trainAction = actions.find((action) => action.id === "train") ?? null;
  const recommendTarget =
    deployState.deployPick === LOCAL_TARGET ? undefined : deployState.deployPick;

  return (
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
        {deployState.targets.length > 0 ? (
          <div className="simple-target-pick">
            <span className="muted small">运行设备</span>
            <TargetPicker
              targets={deployState.targets}
              deployPick={deployState.deployPick}
              onSelectTarget={deployState.onSelectTarget}
            />
          </div>
        ) : null}
      </div>

      {renderSharedAutoPipeline(props)}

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
              onClick={() => handlers.onOpenUploadData(summary.name)}
              disabled={busy !== null}
            >
              拖拽上传新数据
            </button>
            {dataAction ? (
              <button
                type="button"
                className="primary-btn"
                onClick={() => handlers.onRunAction(dataAction)}
                disabled={busy !== null || pipelineActive}
              >
                {busy === dataAction.id ? "启动中…" : "构建数据"}
              </button>
            ) : (
              <span className="muted">当前工程没有可用的构建动作。</span>
            )}
            {pipelineActive ? (
              <span className="muted small">自动流水线执行中，可在上方查看进度或取消</span>
            ) : null}
          </div>
        </section>
        <DataReports
          name={summary.name}
          token={token}
          tick={detailTick}
          simpleMode={true}
          view="data"
          onAuthError={handlers.onChildAuthError}
        />
        <Suspense fallback={LAZY_FALLBACK}>
          <DataLabPanel
            name={summary.name}
            token={token}
            tick={detailTick}
            simpleMode={true}
            onDataChanged={handlers.onDataOrConfigChanged}
            onError={handlers.onChildAuthError}
          />
        </Suspense>
        <section className="card">
          <h3>AI 帮我造数据（两阶段合成工作台）</h3>
          <p className="muted">
            没有现成 Excel 或需要补充推理样本时，可先生成或编辑种子，再预估成本、执行合成、逐条精修并打包入训。
          </p>
          <div className="row-actions">
            <button
              type="button"
              aria-expanded={toggles.synthWizardOpen}
              onClick={toggles.onToggleSynthWizard}
            >
              {toggles.synthWizardOpen ? "收起合成工作台" : "展开合成工作台"}
            </button>
          </div>
          {toggles.synthWizardOpen ? (
            <div style={{ marginTop: "var(--space-4)" }}>
              <Suspense fallback={LAZY_FALLBACK}>
                <SynthDataWizard
                  name={summary.name}
                  token={token}
                  tick={detailTick}
                  simpleMode={true}
                  onPackaged={handlers.onDataOrConfigChanged}
                  onOpenLog={jobsState.onOpenLogById}
                  onAuthError={handlers.onChildAuthError}
                />
              </Suspense>
            </div>
          ) : null}
        </section>
        <section className="card">
          <h3>公开数据集检索与一键导入（ModelScope / HuggingFace）</h3>
          <p className="muted">
            支持检索公开数据集、预览前 20 行与许可证自动审查，确认后快照备份并一键导入。
          </p>
          <div className="row-actions">
            <button
              type="button"
              aria-expanded={toggles.publicHubOpen}
              onClick={toggles.onTogglePublicHub}
            >
              {toggles.publicHubOpen ? "收起公开数据集" : "展开公开数据集"}
            </button>
          </div>
          {toggles.publicHubOpen ? (
            <div style={{ marginTop: "var(--space-4)" }}>
              <Suspense fallback={LAZY_FALLBACK}>
                <PublicDatasetPanel
                  name={summary.name}
                  token={token}
                  onDataChanged={handlers.onDataOrConfigChanged}
                  onAuthError={handlers.onChildAuthError}
                />
              </Suspense>
            </div>
          ) : null}
        </section>
      </div>

      <div id="step-2" className="step-block">
        <h2 className="step-title">第 2 步 · 选型配置</h2>
        <Suspense fallback={LAZY_FALLBACK}>
          <ModelConfigPanel
            name={summary.name}
            token={token}
            refreshKey={recommendRefreshKey}
            projectSpec={spec}
            target={recommendTarget}
            simpleMode={true}
            onConfigSaved={handlers.onDataOrConfigChanged}
            onOpenLog={jobsState.onOpenLogById}
            onError={handlers.onChildAuthError}
          />
        </Suspense>
        <details
          className="card"
          open={toggles.recommendDetailsOpen}
          onToggle={(event) => toggles.onToggleRecommendDetails(event.currentTarget.open)}
        >
          <summary>高级：硬件原始推荐明细</summary>
          {toggles.recommendDetailsOpen ? (
            <RecommendCard
              key={`${summary.name}:${recommendTarget ?? LOCAL_TARGET}:${recommendRefreshKey}`}
              token={token}
              name={summary.name}
              target={recommendTarget}
              onApplied={handlers.onDataOrConfigChanged}
            />
          ) : null}
        </details>
      </div>

      <div id="step-3" className="step-block">
        <h2 className="step-title">第 3 步 · 训练监控</h2>
        <section className="card">
          <h3>启动微调</h3>
          {deployState.targets.length > 0 ? (
            <div className="simple-inline-target">
              <span className="muted small">选择训练设备：</span>
              <TargetPicker
                targets={deployState.targets}
                deployPick={deployState.deployPick}
                onSelectTarget={deployState.onSelectTarget}
              />
            </div>
          ) : null}
          <div className="row-actions">
            {deployState.deployPick === LOCAL_TARGET ? (
              trainAction ? (
                <button
                  type="button"
                  className="primary-btn"
                  onClick={() => handlers.onRunAction(trainAction)}
                  disabled={busy !== null || pipelineActive}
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
                onClick={deployState.onDeploy}
                disabled={deployState.deployBusy || pipelineActive}
              >
                {deployState.deployBusy ? "派发中…" : `在 ${deployState.deployPick} 上开始训练`}
              </button>
            )}
            {pipelineActive ? (
              <span className="muted small">自动流水线执行中，可在上方查看进度或取消</span>
            ) : null}
          </div>
          {renderSharedConflictBanner(props)}
          <DeployFeedback deployResult={deployState.deployResult} isSimple={true} />
        </section>
        {renderSharedJobs(props, true)}
      </div>

      <div id="step-4" className="step-block">
        <h2 className="step-title">第 4 步 · 评测验证</h2>
        <DataReports
          name={summary.name}
          token={token}
          tick={detailTick}
          simpleMode={true}
          view="eval"
          onEvalStarted={handlers.onEvalStarted}
          onAuthError={handlers.onChildAuthError}
        />
        <Suspense fallback={LAZY_FALLBACK}>
          <PlaygroundPanel
            name={summary.name}
            token={token}
            simpleMode={true}
            targets={deployState.targets}
            onStatusChange={handlers.onPlaygroundStatusChange}
            onOpenLog={jobsState.onOpenLogById}
            onAuthError={handlers.onChildAuthError}
          />
        </Suspense>
      </div>

      <div id="step-5" className="step-block">
        <h2 className="step-title">第 5 步 · 导出使用</h2>
        <ExportStepCard
          projectName={summary.name}
          token={token}
          simpleMode={true}
          targets={deployState.targets}
          onExportJobStarted={handlers.onExportJobStarted}
          onOpenLog={jobsState.onOpenLogById}
          onAuthError={handlers.onChildAuthError}
        />
      </div>

      <details
        className="card dev-tools"
        open={toggles.devToolsOpen}
        onToggle={(event) => toggles.onToggleDevTools(event.currentTarget.open)}
      >
        <summary className="dev-tools-summary">
          开发者工具（工程代码 / 远程目标 / Spec 详情 / 蒸馏 / 等价 CLI 命令）
        </summary>
        {toggles.devToolsOpen ? (
          <div className="dev-tools-body">
            <div className="row-actions">
              <button type="button" onClick={() => handlers.onChangeUiMode("developer")}>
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
            <BasicInfoCard summary={summary} spec={spec} />
            <SpecValidationCard detail={detail} selected={selected} />
            <TargetsNavCard
              targetCount={deployState.targets.length}
              onOpenTargets={handlers.onOpenTargets}
            />
            <PipelineCard pipeline={pipeline} />
            {renderSharedDistill(props)}
            <Suspense fallback={LAZY_FALLBACK}>
              <DevExportCard
                name={summary.name}
                token={token}
                onAuthError={handlers.onChildAuthError}
              />
              <ProjectCodePage
                token={token}
                name={summary.name}
                onSpecChanged={handlers.onSpecChanged}
              />
            </Suspense>
          </div>
        ) : null}
      </details>
    </>
  );
}

export function DeveloperWorkspaceView(props: WorkspaceSharedProps) {
  const {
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
    healthRoot,
    deployState,
    handlers,
    jobsState,
  } = props;
  const activeTitle = projectDisplayName(summary);
  const showInlineSlug = Boolean(summary.display_name && summary.display_name !== summary.name);
  const pipeline = spec?.data.pipeline ?? [];
  const recommendTarget =
    deployState.deployPick === LOCAL_TARGET ? undefined : deployState.deployPick;

  return (
    <>
      <h1>
        {activeTitle}
        {showInlineSlug ? (
          <span className="project-slug-inline mono">{summary.name}</span>
        ) : null}
      </h1>
      <p className="banner">
        {healthRoot ? `控制面根目录 ${healthRoot} · ` : ""}
        启动/停止会创建真实任务；危险操作请先在 CLI 里确认参数
      </p>

      <BasicInfoCard summary={summary} spec={spec} />
      {renderSharedAutoPipeline(props)}

      {/* 选型推荐（11a + UX-05）：随目标切换同步按目标硬件计算。 */}
      <div id="dev-model-config">
        <Suspense fallback={LAZY_FALLBACK}>
          <ModelConfigPanel
            name={summary.name}
            token={token}
            refreshKey={recommendRefreshKey}
            projectSpec={spec}
            target={recommendTarget}
            simpleMode={false}
            onConfigSaved={handlers.onDataOrConfigChanged}
            onOpenLog={jobsState.onOpenLogById}
            onError={handlers.onChildAuthError}
          />
        </Suspense>
      </div>
      <RecommendCard
        key={`${summary.name}:${recommendTarget ?? LOCAL_TARGET}:${recommendRefreshKey}`}
        token={token}
        name={summary.name}
        target={recommendTarget}
        onApplied={handlers.onDataOrConfigChanged}
      />

      {/* 工程代码（11c）：文件树/受控编辑/漂移/再生成裁决；Spec 变了刷新详情。 */}
      <div id="dev-code-section">
        <Suspense fallback={LAZY_FALLBACK}>
          <ProjectCodePage
            token={token}
            name={summary.name}
            onSpecChanged={handlers.onSpecChanged}
          />
        </Suspense>
      </div>

      <section className="card">
        <h3>操作</h3>
        {actions.length === 0 ? (
          <p className="muted">没有可用动作。</p>
        ) : (
          <div className="actions">
            <div className="action">
              <button
                type="button"
                onClick={() => handlers.onOpenUploadData(summary.name)}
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
                  onClick={() => handlers.onRunAction(action)}
                  disabled={
                    busy !== null ||
                    (pipelineActive &&
                      (action.id === "data.build" || action.id === "train"))
                  }
                >
                  {ACTION_LABELS[action.id] ?? action.id}
                </button>
                <code className="cli">{action.cli}</code>
              </div>
            ))}
          </div>
        )}
        {renderSharedConflictBanner(props)}
        <p className="banner">
          命令预览即等价 CLI；写操作带 Idempotency-Key，重试不会多起一次。
        </p>
        {deployState.targets.length > 0 ? (
          <>
            <h4>远端派发</h4>
            <TargetPicker
              targets={deployState.targets}
              deployPick={deployState.deployPick}
              onSelectTarget={deployState.onSelectTarget}
            />
            {deployState.deployPick !== LOCAL_TARGET ? (
              <div className="action" style={{ marginTop: 8 }}>
                <button
                  onClick={deployState.onDeploy}
                  disabled={deployState.deployBusy || pipelineActive}
                >
                  {deployState.deployBusy ? "派发中…" : "派发训练"}
                </button>
                <code className="cli">
                  ftflow train {summary.name} --target {deployState.deployPick}
                </code>
              </div>
            ) : null}
            <DeployFeedback deployResult={deployState.deployResult} isSimple={false} />
          </>
        ) : null}
      </section>

      <PipelineCard pipeline={pipeline} />
      <div id="dev-data-reports">
        <DataReports
          name={summary.name}
          token={token}
          tick={detailTick}
          onEvalStarted={handlers.onEvalStarted}
          onAuthError={handlers.onChildAuthError}
        />
      </div>
      <Suspense fallback={LAZY_FALLBACK}>
        <PlaygroundPanel
          name={summary.name}
          token={token}
          simpleMode={false}
          targets={deployState.targets}
          onStatusChange={handlers.onPlaygroundStatusChange}
          onOpenLog={jobsState.onOpenLogById}
          onAuthError={handlers.onChildAuthError}
        />
      </Suspense>
      <div id="dev-export-section">
        <ExportStepCard
          projectName={summary.name}
          token={token}
          simpleMode={false}
          targets={deployState.targets}
          onExportJobStarted={handlers.onExportJobStarted}
          onOpenLog={jobsState.onOpenLogById}
          onAuthError={handlers.onChildAuthError}
        />
      </div>
      <Suspense fallback={LAZY_FALLBACK}>
        <DevExportCard
          name={summary.name}
          token={token}
          onAuthError={handlers.onChildAuthError}
        />
      </Suspense>
      <AdvancedLabsPanel
        name={summary.name}
        token={token}
        onDataChanged={handlers.onDataOrConfigChanged}
        onAuthError={handlers.onChildAuthError}
      />
      {renderSharedDistill(props)}
      <SpecValidationCard detail={detail} selected={selected} />
      {renderSharedJobs(props, false)}
    </>
  );
}

export type PlaygroundViewProps = {
  summary: ProjectSummary;
  spec: Spec | null;
  token: string;
  isSimple: boolean;
  targets?: Target[];
  onBackToWorkspace: () => void;
  onStatusChange: (running: boolean) => void;
  onOpenLog: (jobId: string) => void;
  onAuthError: (caught: unknown) => void;
};

export function PlaygroundView({
  summary,
  spec,
  token,
  isSimple,
  targets = [],
  onBackToWorkspace,
  onStatusChange,
  onOpenLog,
  onAuthError,
}: PlaygroundViewProps) {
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
        <button type="button" onClick={onBackToWorkspace}>
          返回工程工作台
        </button>
      </div>
      <Suspense fallback={LAZY_FALLBACK}>
        <PlaygroundPanel
          name={summary.name}
          token={token}
          simpleMode={isSimple}
          targets={targets}
          onStatusChange={onStatusChange}
          onOpenLog={onOpenLog}
          onAuthError={onAuthError}
        />
      </Suspense>
    </>
  );
}
