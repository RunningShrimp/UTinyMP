import { useCallback, useEffect, useRef, useState } from "react";
import { DataReports } from "./components/DataReports";
import { LogsPanel } from "./components/LogsPanel";
import { MetricChart } from "./components/MetricChart";
import { ProjectCodePage } from "./components/ProjectCodePage";
import { RecommendCard } from "./components/RecommendCard";
import ChatView from "./components/ChatView";
import {
  ApiError,
  addTarget,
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
  startDistill,
  startRun,
  stopJob,
  testTarget,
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

type UiMode = "simple" | "developer";
type ActiveView = "workspace" | "chat";
type JobFilter = "all" | "running" | "succeeded" | "failed" | "other";

const TOKEN_KEY = "ftflow.token";
const UI_MODE_KEY = "ftflow.ui_mode";
const LOCAL_TARGET = "local";
const JOB_POLL_INTERVAL_MS = 5000;

/** 动作 id → 按钮文案：文案是展示层的事，动作集合由后端给。 */
const ACTION_LABELS: Record<string, string> = {
  "data.build": "构建数据",
  train: "开始训练",
};

function readInitialMode(): UiMode {
  return localStorage.getItem(UI_MODE_KEY) === "developer" ? "developer" : "simple";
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
  const [token, setToken] = useState(() => localStorage.getItem(TOKEN_KEY) ?? "");
  const [uiMode, setUiMode] = useState<UiMode>(readInitialMode);
  const [devToolsOpen, setDevToolsOpen] = useState(false);
  // 视图切换不引路由库：两块内容互斥渲染（T-M1-18）。
  const [view, setView] = useState<ActiveView>("workspace");
  const [health, setHealth] = useState<Health | null>(null);
  const [projects, setProjects] = useState<ProjectSummary[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [detail, setDetail] = useState<ProjectDetail | null>(null);
  const [jobs, setJobs] = useState<Job[]>([]);
  const [error, setError] = useState<string | null>(null);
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

  const prevActiveRef = useRef<{ project: string | null; active: boolean }>({
    project: null,
    active: false,
  });

  const isSimple = uiMode === "simple";
  const showDevPanels = !isSimple || devToolsOpen;
  const recommendTarget = deployPick === LOCAL_TARGET ? undefined : deployPick;

  function updateUiMode(next: UiMode): void {
    setUiMode(next);
    localStorage.setItem(UI_MODE_KEY, next);
  }

  function updateToken(value: string): void {
    setToken(value);
    localStorage.setItem(TOKEN_KEY, value);
  }

  const refresh = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [nextHealth, nextProjects, nextTargets] = await Promise.all([
        fetchHealth(token),
        fetchProjects(token),
        fetchTargets(token),
      ]);
      setHealth(nextHealth);
      setProjects(nextProjects);
      setTargets(nextTargets);
      setSelected((previous) =>
        previous && nextProjects.some((entry) => entry.name === previous)
          ? previous
          : (nextProjects[0]?.name ?? null),
      );
      setDetailTick((tick) => tick + 1);
      setJobsTick((tick) => tick + 1);
    } catch (caught) {
      setHealth(null);
      setError(errorText(caught));
    } finally {
      setLoading(false);
    }
  }, [token]);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  // 切换工程时清掉旧工程的日志流、曲线和部署结果。
  useEffect(() => {
    setLogTarget(null);
    setSeriesTarget(null);
    setDeployResult(null);
    setDistillPlan(null);
    prevActiveRef.current = { project: selected, active: false };
  }, [selected]);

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
        if (alive) setError(errorText(caught));
      });
    return () => {
      alive = false;
    };
  }, [selected, token, detailTick]);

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
        if (alive) setError(errorText(caught));
      });
    return () => {
      alive = false;
    };
  }, [selected, token, jobsTick]);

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
        if (alive) setError(errorText(caught));
      });
    return () => {
      alive = false;
    };
  }, [selected, token, traceSource, showDevPanels]);

  const shownJobs = jobs.filter((job) => {
    if (jobFilter === "all") return true;
    if (jobFilter === "running") return isActiveJob(job);
    if (jobFilter === "other") return job.status === "cancelled";
    return job.status === jobFilter;
  });

  const summary = projects.find((entry) => entry.name === selected) ?? null;
  const spec = detail?.spec ?? null;
  const step = spec?.training.steps[0] ?? null;
  const pipeline = spec?.data.pipeline ?? [];
  const actions: ProjectAction[] = detail?.actions ?? [];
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
      setError(errorText(caught));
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
      setError(errorText(caught));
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
      setError(errorText(caught));
    } finally {
      setBusy(null);
    }
  }

  async function runAction(action: ProjectAction): Promise<void> {
    if (!summary) return;
    setBusy(action.id);
    setError(null);
    setNotice(null);
    try {
      const result = await startRun(summary.name, action.id, token);
      const cliSuffix = isSimple ? "" : ` · ${result.cli ?? action.cli}`;
      setNotice(
        `${result.replayed ? "复用已有任务" : "已启动"} ${result.job.id}（${result.job.status}）${cliSuffix}`,
      );
      await reloadJobs(summary.name);
    } catch (caught) {
      setError(errorText(caught));
    } finally {
      setBusy(null);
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
      setError(errorText(caught));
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
      setError(errorText(caught));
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
                {check.ok === false ? "✗" : check.ok === true ? "✓" : "—"} {check.message}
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
        {!detail ? (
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

  return (
    <>
      <header className="topbar">
        <div className="brand">
          ftflow
          <small>控制面</small>
        </div>
        <div className="spacer" />
        <span className={`dot ${health?.ok ? "ok" : "bad"}`} />
        <span className="muted mono">{health ? `v${health.version}` : "未连接"}</span>
        <input
          className="token"
          placeholder="token（可选）"
          value={token}
          onChange={(event) => updateToken(event.target.value)}
        />
        <button onClick={() => void refresh()} disabled={loading}>
          {loading ? "刷新中…" : "刷新"}
        </button>
      </header>

      <div className="layout">
        <aside className="sidebar">
          <h2>工程</h2>
          {projects.length === 0 ? (
            <p className="muted">
              {isSimple
                ? "还没有工程，可切到「对话工作流」描述你的微调目标。"
                : "还没有工程。先跑 `ftflow new <name>`。"}
            </p>
          ) : (
            projects.map((entry) => (
              <button
                key={entry.name}
                className={`project-item ${entry.name === selected ? "active" : ""}`}
                onClick={() => setSelected(entry.name)}
              >
                <span className={entry.valid ? "dot ok" : "dot bad"} />
                <span className="project-name">{entry.name}</span>
                <span className="spacer" />
                <span className={`badge ${entry.valid ? "ok" : "bad"}`}>
                  {entry.valid ? (isSimple ? "就绪" : "valid") : `异常 (${entry.error_count})`}
                </span>
              </button>
            ))
          )}
        </aside>

        <main className={`content ${isSimple ? "mode-simple" : "mode-developer"}`}>
          <div className="chips view-tabs">
            <button
              className={`chip ${view === "workspace" ? "active" : ""}`}
              onClick={() => setView("workspace")}
            >
              工程工作台
            </button>
            <button
              className={`chip ${view === "chat" ? "active" : ""}`}
              onClick={() => setView("chat")}
            >
              对话工作流
            </button>
            <span className="spacer" />
            <div className="mode-toggle" role="group" aria-label="界面模式">
              <button
                className={`chip ${isSimple ? "active" : ""}`}
                onClick={() => updateUiMode("simple")}
              >
                简洁模式
              </button>
              <button
                className={`chip ${!isSimple ? "active" : ""}`}
                onClick={() => updateUiMode("developer")}
              >
                开发者模式
              </button>
            </div>
          </div>

          {view === "chat" ? (
            <ChatView token={token} simpleMode={isSimple} />
          ) : (
            <>
              {error ? (
                <p className="banner" style={{ color: "var(--bad)" }}>
                  {error}
                </p>
              ) : null}
              {notice ? (
                <p className="banner" style={{ color: "var(--ok)" }}>
                  {notice}
                </p>
              ) : null}

              {!isSimple ? renderRemoteTargetsCard() : null}

              {!summary ? (
                <>
                  <div className="empty">
                    {isSimple
                      ? "从左侧选择一个微调工程，按 4 步完成选型、数据准备、一键训练与效果对比；或点击上方「对话工作流」用自然语言开始。"
                      : "选择左侧工程查看 Spec 与任务，或在工程页启动数据管线/训练。"}
                  </div>
                  {isSimple ? (
                    <details
                      className="card dev-tools"
                      open={devToolsOpen}
                      onToggle={(event) => setDevToolsOpen(event.currentTarget.open)}
                    >
                      <summary className="dev-tools-summary">
                        开发者工具（远程服务器配置）
                      </summary>
                      {devToolsOpen ? renderRemoteTargetsCard() : null}
                    </details>
                  ) : null}
                </>
              ) : isSimple ? (
                <>
                  <div className="simple-header">
                    <div>
                      <h1>{summary.name}</h1>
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

                  <nav className="stepper" aria-label="4 步微调主线">
                    <a className="step-pill" href="#step-1">
                      <span className="step-num">1</span> 选型推荐
                    </a>
                    <a className="step-pill" href="#step-2">
                      <span className="step-num">2</span> 构建数据与体检
                    </a>
                    <a className="step-pill" href="#step-3">
                      <span className="step-num">3</span> 一键训练与监控
                    </a>
                    <a className="step-pill" href="#step-4">
                      <span className="step-num">4</span> 评测对比与结论
                    </a>
                  </nav>

                  <div id="step-1" className="step-block">
                    <h2 className="step-title">第 1 步 · 选型推荐</h2>
                    <RecommendCard
                      token={token}
                      name={summary.name}
                      target={recommendTarget}
                      onApplied={() => setDetailTick((tick) => tick + 1)}
                    />
                  </div>

                  <div id="step-2" className="step-block">
                    <h2 className="step-title">第 2 步 · 构建数据与体检</h2>
                    <section className="card">
                      <h3>构建训练数据</h3>
                      <p className="muted">
                        清洗、切分训练集/验证集/测试集，并在下方确认无数据泄漏。
                      </p>
                      <div className="row-actions">
                        {dataAction ? (
                          <button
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
                  </div>

                  <div id="step-3" className="step-block">
                    <h2 className="step-title">第 3 步 · 一键训练与监控</h2>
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
                            className="primary-btn"
                            onClick={() => void handleDeploy()}
                            disabled={deployBusy}
                          >
                            {deployBusy ? "派发中…" : `在 ${deployPick} 上开始训练`}
                          </button>
                        )}
                      </div>
                      {renderDeployFeedback()}
                    </section>
                    {renderJobsCard(summary.name, true)}
                    {renderMonitoringDetails(summary.name)}
                  </div>

                  <div id="step-4" className="step-block">
                    <h2 className="step-title">第 4 步 · 评测对比与结论</h2>
                    <DataReports
                      name={summary.name}
                      token={token}
                      tick={detailTick}
                      simpleMode={true}
                      view="eval"
                    />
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
                  <h1>{summary.name}</h1>
                  <p className="banner">
                    {health?.root ? `控制面根目录 ${health.root} · ` : ""}
                    启动/停止会创建真实任务；危险操作请先在 CLI 里确认参数
                  </p>

                  {renderBasicInfoCard(summary)}

                  {/* 选型推荐（11a + UX-05）：随目标切换同步按目标硬件计算。 */}
                  <RecommendCard
                    token={token}
                    name={summary.name}
                    target={recommendTarget}
                    onApplied={() => setDetailTick((tick) => tick + 1)}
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
                  <DataReports name={summary.name} token={token} tick={detailTick} />
                  {renderDistillCard(summary.name)}
                  {renderSpecValidationCard()}
                  {renderJobsCard(summary.name, false)}
                  {renderMonitoringDetails(summary.name)}
                </>
              )}
            </>
          )}
        </main>
      </div>
    </>
  );
}
