import { useCallback, useEffect, useState } from "react";
import {
  fetchHealth,
  fetchJobs,
  fetchProject,
  fetchProjects,
  type Health,
  type Job,
  type JsonObject,
  type ProjectDetail,
  type ProjectSummary,
} from "./lib/api";

const TOKEN_KEY = "ftflow.token";

function formatTime(iso: string | null): string {
  if (!iso) return "—";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString("zh-CN", { hour12: false });
}

function errorText(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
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
  const [health, setHealth] = useState<Health | null>(null);
  const [projects, setProjects] = useState<ProjectSummary[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [detail, setDetail] = useState<ProjectDetail | null>(null);
  const [jobs, setJobs] = useState<Job[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const refresh = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [nextHealth, nextProjects] = await Promise.all([
        fetchHealth(token),
        fetchProjects(token),
      ]);
      setHealth(nextHealth);
      setProjects(nextProjects);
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
  }, [selected, token]);

  function updateToken(value: string): void {
    setToken(value);
    localStorage.setItem(TOKEN_KEY, value);
  }

  const summary = projects.find((entry) => entry.name === selected) ?? null;
  const spec = detail?.spec ?? null;
  const step = spec?.training.steps[0] ?? null;
  const pipeline = spec?.data.pipeline ?? [];

  return (
    <>
      <header className="topbar">
        <div className="brand">
          ftflow
          <small>控制面 · 只读</small>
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
          {error ? <p className="banner" style={{ color: "var(--bad)" }}>{error}</p> : null}

          {!summary ? (
            <div className="empty">选择左侧工程查看 Spec 与任务；写操作仍走 CLI。</div>
          ) : (
            <>
              <h1>{summary.name}</h1>
              <p className="banner">
                {health?.root ? `控制面根目录 ${health.root} · ` : ""}
                只读视图，运行/训练请在终端执行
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
                <h3>任务（最近 {jobs.length} 条）</h3>
                {jobs.length === 0 ? (
                  <p className="muted">还没有任务。`ftflow run {summary.name}` 后会出现在这里。</p>
                ) : (
                  <table>
                    <thead>
                      <tr>
                        <th>时间</th>
                        <th>类型</th>
                        <th>状态</th>
                        <th>退出码</th>
                        <th>命令</th>
                      </tr>
                    </thead>
                    <tbody>
                      {jobs.map((job) => (
                        <tr key={job.id}>
                          <td className="mono">{formatTime(job.created_at)}</td>
                          <td className="mono">{job.kind}</td>
                          <td>
                            <span className={`pill ${job.status}`}>{job.status}</span>
                          </td>
                          <td className="mono">{job.exit_code ?? "—"}</td>
                          <td className="mono" title={job.command}>
                            {job.command.length > 72
                              ? `${job.command.slice(0, 72)}…`
                              : job.command}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </section>
            </>
          )}
        </main>
      </div>
    </>
  );
}
