import { useCallback, useEffect, useRef, useState } from "react";
import { DataReports } from "./components/DataReports";
import { MetricChart } from "./components/MetricChart";
import { ProjectCodePage } from "./components/ProjectCodePage";
import { RecommendCard } from "./components/RecommendCard";
import ChatView from "./components/ChatView";
import {
  ApiError,
  errorText,
  fetchHealth,
  fetchJobSeries,
  fetchJobs,
  fetchDistill,
  addTarget,
  removeTarget,
  testTarget,
  fetchTargetStatus,
  deployTarget,
  fetchTargets,
  type Target,
  type TargetProbe,
  fetchDistillTraces,
  fetchProject,
  fetchProjects,
  planDistill,
  startDistill,
  startRun,
  stopJob,
  streamJobLogs,
  deployProject,
  type ProjectDeployResult,
  type Health,
  type DistillPlan,
  type DistillStatus,
  type DistillTrace,
  type Job,
  type JsonObject,
  type ProjectAction,
  type ProjectDetail,
  type ProjectSummary,
  type Series,
} from "./lib/api";

const TOKEN_KEY = "ftflow.token";

/** 动作 id → 按钮文案：文案是展示层的事，动作集合由后端给。 */
const ACTION_LABELS: Record<string, string> = {
  "data.build": "构建数据",
  train: "开始训练",
};

/** 日志缓冲上限：训练日志能很大，浏览器里只留尾巴。 */
const MAX_LOG_CHARS = 200_000;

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

export default function App() {
  const [token, setToken] = useState(() => localStorage.getItem(TOKEN_KEY) ?? "");
  // 视图切换不引路由库：两块内容互斥渲染（T-M1-18）。
  const [view, setView] = useState<"workspace" | "chat">("workspace");
  const [health, setHealth] = useState<Health | null>(null);
  const [projects, setProjects] = useState<ProjectSummary[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [detail, setDetail] = useState<ProjectDetail | null>(null);
  const [jobs, setJobs] = useState<Job[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [busy, setBusy] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [logJob, setLogJob] = useState<string | null>(null);
  const [logText, setLogText] = useState("");
  const [seriesJob, setSeriesJob] = useState<string | null>(null);
  const [series, setSeries] = useState<Series | null>(null);
  const [distill, setDistill] = useState<DistillStatus | null>(null);
  const [distillPlan, setDistillPlan] = useState<DistillPlan | null>(null);
  const [distillTraces, setDistillTraces] = useState<DistillTrace[]>([]);
  const [traceSource, setTraceSource] = useState("");
  const [distillBusy, setDistillBusy] = useState(false);
  const [targets, setTargets] = useState<Target[]>([]);
  const [targetForm, setTargetForm] = useState({ alias: "", host: "", user: "rs", port: "22" });
  const [targetBusy, setTargetBusy] = useState<string | null>(null);
  const [targetNote, setTargetNote] = useState<string | null>(null);
  const [targetProbe, setTargetProbe] = useState<TargetProbe | null>(null);
  const [targetNeedsKey, setTargetNeedsKey] = useState<string | null>(null);
  const [targetHint, setTargetHint] = useState<string | null>(null);
  const logAbort = useRef<AbortController | null>(null);
  // 「应用推荐」会改 Spec：bump 这个计数让工程详情重新拉取（D5 增量，11a）。
  const [detailTick, setDetailTick] = useState(0);
  // 任务中心（pages/jobs.md）：状态过滤 + 非终态任务的 5s 自动刷新。
  const [jobFilter, setJobFilter] = useState<"all" | "running" | "succeeded" | "failed" | "other">(
    "all",
  );
  // 远端派发（pages/jobs.md 远端派发节）：目标 chips + 派发结果（422 checks 渲染）。
  const [deployPick, setDeployPick] = useState("");
  const [deployResult, setDeployResult] = useState<ProjectDeployResult | null>(null);
  const [deployBusy, setDeployBusy] = useState(false);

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

  useEffect(() => {
    if (!selected) {
      setDetail(null);
      setJobs([]);
      return;
    }
    let alive = true;
    Promise.all([fetchProject(selected, token), fetchJobs(selected, token)])
      .then(([nextDetail, nextJobs]) => {
        if (!alive) return;
        setDetail(nextDetail);
        setJobs(nextJobs);
      })
      .catch((caught: unknown) => {
        if (alive) setError(errorText(caught));
      });
    return () => {
      alive = false;
    };
  }, [selected, token, detailTick]);

  // 任务中心自动刷新（pages/jobs.md）：有非终态任务时每 5s 拉一轮；
  // 终态即停表，不打扰（R1：只读刷新，不碰在跑的进程）。
  const hasActiveJob = jobs.some(
    (job) => job.status === "running" || job.status === "queued" || job.status === "lost",
  );
  useEffect(() => {
    if (!selected || !hasActiveJob) return;
    const timer = window.setTimeout(() => setDetailTick((tick) => tick + 1), 5000);
    return () => window.clearTimeout(timer);
  }, [selected, hasActiveJob, detailTick]);

  // 状态过滤（pages/jobs.md）：running 组含 queued/lost（都是「还没落终态」）。
  const shownJobs = jobs.filter((job) => {
    if (jobFilter === "all") return true;
    if (jobFilter === "running")
      return job.status === "running" || job.status === "queued" || job.status === "lost";
    if (jobFilter === "other") return job.status === "cancelled";
    return job.status === jobFilter;
  });

  useEffect(() => {
    if (!selected) {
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
  }, [selected, token, traceSource]);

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

  function updateToken(value: string): void {
    setToken(value);
    localStorage.setItem(TOKEN_KEY, value);
  }

  const summary = projects.find((entry) => entry.name === selected) ?? null;
  const spec = detail?.spec ?? null;
  const step = spec?.training.steps[0] ?? null;
  const pipeline = spec?.data.pipeline ?? [];
  const actions: ProjectAction[] = detail?.actions ?? [];

  async function reloadJobs(name: string): Promise<void> {
    setJobs(await fetchJobs(name, token));
  }

  /** 看一条任务的 loss / 显存折线（US-UI-004）。 */
  async function showSeries(job: Job): Promise<void> {
    if (!summary) return;
    setBusy(job.id);
    setError(null);
    try {
      setSeries(await fetchJobSeries(summary.name, job.id, token));
      setSeriesJob(job.id);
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
      setNotice(
        `${result.replayed ? "复用已有任务" : "已启动"} ${result.job.id}（${result.job.status}）· ${
          result.cli ?? action.cli
        }`,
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
      setNotice(`已停止 ${job.id}${result.cli ? `（${result.cli}）` : ""}`);
      await reloadJobs(summary.name);
    } catch (caught) {
      setError(errorText(caught));
    } finally {
      setBusy(null);
    }
  }

  /** 远端派发（pages/jobs.md）：POST /deploy，202 刷新任务表，422 渲染 checks。 */
  async function handleDeploy(): Promise<void> {
    if (!summary || deployPick === "") return;
    setDeployBusy(true);
    setError(null);
    try {
      const result = await deployProject(summary.name, deployPick, token);
      setDeployResult(result);
      if (result.accepted) setDetailTick((tick) => tick + 1);
    } catch (caught) {
      setError(errorText(caught));
    } finally {
      setDeployBusy(false);
    }
  }

  /** 跟一条任务的日志（SSE）：任务终态后服务端收流，这里刷新任务表。 */
  async function watchLog(job: Job): Promise<void> {
    if (!summary) return;
    logAbort.current?.abort();
    const controller = new AbortController();
    logAbort.current = controller;
    setLogJob(job.id);
    setLogText("");
    try {
      await streamJobLogs(
        summary.name,
        job.id,
        token,
        {
          onText: (text) => setLogText((prev) => (prev + text).slice(-MAX_LOG_CHARS)),
          onDone: (status) => {
            setNotice(`任务 ${job.id} 结束：${status}`);
            void reloadJobs(summary.name);
          },
          onError: (message) => setError(`日志流：${message}`),
          onNote: (message) => {
            setLogText("");
            setNotice(message);
          },
        },
        controller.signal,
      );
    } catch (caught) {
      if (!controller.signal.aborted) setError(errorText(caught));
    }
  }

  useEffect(() => () => logAbort.current?.abort(), []);

  async function handleAddTarget() {
    setTargetBusy("add");
    setTargetNote(null);
    setTargetNeedsKey(null);
    setTargetHint(null);
    try {
      const port = Number(targetForm.port);
      if (!targetForm.alias.trim() || !targetForm.host.trim()) {
        throw new Error("别名与主机都要填");
      }
      if (!Number.isInteger(port) || port < 1 || port > 65535) {
        throw new Error("端口要在 1–65535");
      }
      const created = await addTarget(token, {
        alias: targetForm.alias.trim(),
        host: targetForm.host.trim(),
        user: targetForm.user.trim() || "rs",
        port,
      });
      setTargets((rows) => [...rows, created].sort((a, b) => a.alias.localeCompare(b.alias)));
      setTargetForm({ alias: "", host: "", user: "rs", port: "22" });
      setTargetNote(`已登记 ${created.alias}；下一步点「测试」确认能连上`);
    } catch (caught) {
      setTargetNote(errorText(caught));
    } finally {
      setTargetBusy(null);
    }
  }

  async function handleTestTarget(alias: string, acceptNewHostKey = false) {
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
      // 指纹错误按 type 分族：unconfirmed（首次连接）可确认重试；mismatch（指纹变了）后端无条件
      // 拒绝，再确认也是死循环，只能走普通提示。文案匹配区分不了这两族。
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

  async function handleTargetStatus(alias: string) {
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

  async function handleDeployTarget(alias: string) {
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

  async function handleRemoveTarget(alias: string) {
    setTargetBusy(`remove:${alias}`);
    setTargetNote(null);
    setTargetNeedsKey(null);
    setTargetHint(null);
    try {
      await removeTarget(token, alias);
      setTargets((rows) => rows.filter((row) => row.alias !== alias));
      setTargetNote(`已删除 ${alias}（远端 agent 不会自动停，需要时手动 systemctl --user stop）`);
    } catch (caught) {
      setTargetNote(errorText(caught));
    } finally {
      setTargetBusy(null);
    }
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
        <span className="muted mono">
          {health ? `v${health.version}` : "未连接"}
        </span>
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
            <p className="muted">还没有工程。先跑 `ftflow new &lt;name&gt;`。</p>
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
                  {entry.valid ? "valid" : `invalid (${entry.error_count})`}
                </span>
              </button>
            ))
          )}
        </aside>

        <main className="content">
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
          </div>
          {view === "chat" ? (
            <ChatView token={token} />
          ) : (
            <>
          {error ? <p className="banner" style={{ color: "var(--bad)" }}>{error}</p> : null}
          {notice ? (
            <p className="banner" style={{ color: "var(--ok)" }}>
              {notice}
            </p>
          ) : null}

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
                placeholder="用户"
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
                      const busy = targetBusy?.endsWith(`:${entry.alias}`) ?? false;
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
                                disabled={busy || targetBusy !== null}
                              >
                                测试
                              </button>
                              <button
                                onClick={() => void handleTargetStatus(entry.alias)}
                                disabled={busy || targetBusy !== null}
                              >
                                状态
                              </button>
                              <button
                                onClick={() => void handleDeployTarget(entry.alias)}
                                disabled={busy || targetBusy !== null}
                              >
                                {busy ? "部署中…" : "安装/升级"}
                              </button>
                              <button
                                className="danger"
                                onClick={() => void handleRemoveTarget(entry.alias)}
                                disabled={busy || targetBusy !== null}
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

          {!summary ? (
            <div className="empty">选择左侧工程查看 Spec 与任务，或在工程页启动数据管线/训练。</div>
          ) : (
            <>
              <h1>{summary.name}</h1>
              <p className="banner">
                {health?.root ? `控制面根目录 ${health.root} · ` : ""}
                启动/停止会创建真实任务；危险操作请先在 CLI 里确认参数
              </p>

              <section className="card">
                <h3>基本信息</h3>
                <dl className="kv">
                  <dt>模型</dt>
                  <dd className="mono">{spec?.model.id || "—"}</dd>
                  <dt>训练</dt>
                  <dd>
                    {step ? `${step.task} / ${step.method}` : "—"}
                  </dd>
                  <dt>后端</dt>
                  <dd className="mono">{step?.backend ?? "—"}</dd>
                  <dt>版本</dt>
                  <dd className="mono">{summary.version ?? "—"}</dd>
                  <dt>目标</dt>
                  <dd>{summary.goal ?? "—"}</dd>
                  <dt>apiVersion</dt>
                  <dd className="mono">{spec?.apiVersion || "—"}</dd>
                </dl>
              </section>

              {/* 选型推荐（11a）：只读卡 + 一键应用；可编辑训练表单归 11c。 */}
              <RecommendCard
                token={token}
                name={summary.name}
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
                        <button onClick={() => void runAction(action)} disabled={busy !== null}>
                          {ACTION_LABELS[action.id] ?? action.id}
                        </button>
                        <code className="cli">{action.cli}</code>
                      </div>
                    ))}
                  </div>
                )}
                <p className="banner">命令预览即等价 CLI；写操作带 Idempotency-Key，重试不会多起一次。</p>
                {targets.length > 0 ? (
                  <>
                    <h4>远端派发</h4>
                    <div className="chips" role="group" aria-label="选择派发目标">
                      <button
                        className={`chip ${deployPick === "" ? "active" : ""}`}
                        onClick={() => setDeployPick("")}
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
                    {deployPick !== "" ? (
                      <div className="action">
                        <button onClick={() => void handleDeploy()} disabled={deployBusy}>
                          {deployBusy ? "派发中…" : "派发训练"}
                        </button>
                        <code className="cli">
                          ftflow train {summary.name} --target {deployPick}
                        </code>
                      </div>
                    ) : null}
                    {deployResult && !deployResult.accepted ? (
                      <div className="notice error">
                        <p className="small">
                          预检未过（{deployResult.status}）：{deployResult.detail}
                        </p>
                        <ul className="errors">
                          {deployResult.checks.map((check) => (
                            <li key={check.code}>
                              <span className="mono">{check.code}</span>{" "}
                              {check.ok === false ? "✗" : check.ok === true ? "✓" : "—"}{" "}
                              {check.message}
                            </li>
                          ))}
                        </ul>
                      </div>
                    ) : null}
                    {deployResult && deployResult.accepted ? (
                      <p className="banner">
                        已派发 job {deployResult.jobId}
                        {deployResult.replayed ? "（同键重放）" : ""}；进度见任务表。
                        {deployResult.cli ? ` 等价 CLI：${deployResult.cli}` : ""}
                      </p>
                    ) : null}
                  </>
                ) : null}
              </section>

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

              <DataReports name={summary.name} token={token} tick={detailTick} />

              <section className="card">
                <h3>蒸馏</h3>
                {!distill ? (
                  <p className="muted">读取中…</p>
                ) : (
                  <>
                    <p className="muted">
                      样本 {distill.samples} · 完成 {distill.done} · 失败 {distill.failed} · 缓存{" "}
                      {distill.cached} · 截断 {distill.truncated} · 花费 {distill.spend}{" "}
                      {distill.currency}
                      {distill.traceFile ? ` · ${distill.traceFile}` : ""}
                    </p>
                    <div className="actions">
                      <div className="action">
                        <button onClick={() => void estimateDistill()} disabled={distillBusy}>
                          预估成本
                        </button>
                        <code className="cli">ftflow distill plan {summary.name}</code>
                      </div>
                      <div className="action">
                        <button onClick={() => void runDistill()} disabled={distillBusy}>
                          开始合成
                        </button>
                        <code className="cli">ftflow distill run {summary.name}</code>
                      </div>
                    </div>
                    {distillPlan ? (
                      <p className="banner">
                        预计 {distillPlan.samples} 条：输入 {distillPlan.tokensIn} / 输出{" "}
                        {distillPlan.tokensOut} token，合计 {distillPlan.totalCost}{" "}
                        {distillPlan.currency}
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

              <section className="card">
                <h3>任务（{jobs.length} 条）</h3>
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
                  <p className="muted">还没有任务。`ftflow run {summary.name}` 后会出现在这里。</p>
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
                        <th>显存(MiB)</th>
                        <th>ETA</th>
                        <th>退出码</th>
                        <th>命令</th>
                        <th>操作</th>
                      </tr>
                    </thead>
                    <tbody>
                      {shownJobs.map((job) => (
                        <tr key={job.id}>
                          <td className="mono">{formatTime(job.created_at)}</td>
                          <td className="mono">{job.kind}</td>
                          <td>
                            <span className={`pill ${job.status}`}>{job.status}</span>
                          </td>
                          <td className="mono">{job.metrics?.steps ?? "—"}</td>
                          <td className="mono">{formatNumber(job.metrics?.loss, 4)}</td>
                          <td className="mono">{job.metrics?.vram_mib ?? "—"}</td>
                          <td className="mono">{formatDuration(job.metrics?.eta_s)}</td>
                          <td className="mono">{job.exit_code ?? "—"}</td>
                          <td className="mono" title={job.command}>
                            {job.command.length > 72
                              ? `${job.command.slice(0, 72)}…`
                              : job.command}
                          </td>
                          <td>
                            {job.status === "running" || job.status === "queued" ? (
                              <button
                                onClick={() => void stopRunning(job)}
                                disabled={busy !== null}
                              >
                                停止
                              </button>
                            ) : null}
                            <button onClick={() => void watchLog(job)}>看日志</button>
                            <button
                              onClick={() => void showSeries(job)}
                              disabled={busy !== null}
                            >
                              看曲线
                            </button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                  </div>
                )}
              </section>

              {seriesJob && series ? (
                <section className="card">
                  <h3>曲线 · {seriesJob}</h3>
                  <div className="charts">
                    <MetricChart title="loss" unit="" xLabel="步" points={series.loss} />
                    <MetricChart
                      title="显存"
                      unit=" MiB"
                      xLabel="秒"
                      points={series.vram}
                    />
                  </div>
                </section>
              ) : null}

              {logJob ? (
                <section className="card">
                  <h3>日志 · {logJob}</h3>
                  <pre className="log">{logText || "（暂无输出）"}</pre>
                </section>
              ) : null}
            </>
          )}
            </>
          )}
        </main>
      </div>
    </>
  );
}
