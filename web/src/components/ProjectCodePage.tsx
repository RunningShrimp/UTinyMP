import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { EditConfirmCard, unifiedLines } from "./EditConfirmCard";
import {
  errorText,
  fetchProject,
  getDrift,
  getFileTree,
  postRegenerate,
  readProjectFile,
  resolveDrift,
  resolveRegenerate,
  saveProjectFile,
  type DriftReport,
  type EditOutcome,
  type FileState,
  type FileTree,
  type ProjectDetail,
  type ProjectFile,
  type RegenerateResolution,
  type RegenerationPlan,
} from "../lib/api";

// 工程代码页（11c / 04-codegen §6 D5 v1）：文件树带 FileState 徽标 → 只读代码
// 视图；.ftflow-new 暂存与 Spec 重渲染差异用 unified diff；白名单文件经
// EditConfirmCard 受控编辑（保存即 verify）；再生成差异逐文件裁决；漂移二选一。
// 配置段 v1 只读（D5 配置类修改走对话改参数，见 04 §6 v1 裁决）。

type ProjectCodePageProps = {
  token: string;
  name: string;
  /** Spec 被改动（如 drift code_wins）后通知父级刷新工程详情。 */
  onSpecChanged?: () => void;
};

function stateBadge(state: FileState | null): { label: string; cls: string } {
  switch (state) {
    case "generated_clean":
      return { label: "clean", cls: "clean" };
    case "generated_modified":
      return { label: "手改", cls: "modified" };
    case "spec_ahead":
      return { label: "Spec 领先", cls: "ahead" };
    case "diverged":
      return { label: "分叉", cls: "diverged" };
    case "user_added":
      return { label: "新增", cls: "user" };
    default:
      return { label: "缺失", cls: "missing" };
  }
}

function hyperText(params: Record<string, unknown> | null): string {
  if (!params || Object.keys(params).length === 0) return "—";
  return Object.entries(params)
    .map(([key, value]) => `${key}=${String(value)}`)
    .join(" · ");
}

export function ProjectCodePage({ token, name, onSpecChanged }: ProjectCodePageProps) {
  const [tree, setTree] = useState<FileTree | null>(null);
  const [drift, setDrift] = useState<DriftReport | null>(null);
  const [detail, setDetail] = useState<ProjectDetail | null>(null);
  const [plan, setPlan] = useState<RegenerationPlan | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [file, setFile] = useState<ProjectFile | null>(null);
  // 暂存内容绑定文件路径：A 的 sidecar 晚到不能盖到已切到的 B 上。
  const [sidecar, setSidecar] = useState<{ path: string; content: string } | null>(null);
  const openSeq = useRef(0);
  const loadEpochRef = useRef(0);
  const [editing, setEditing] = useState<string | null>(null);
  const [outcome, setOutcome] = useState<EditOutcome | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [pendingConfirm, setPendingConfirm] = useState<
    | { kind: "accept_new"; path: string }
    | { kind: "spec_wins" }
    | null
  >(null);

  const reload = useCallback(async () => {
    const epoch = (loadEpochRef.current += 1);
    setBusy("load");
    setError(null);
    try {
      const [nextTree, nextDrift, nextDetail] = await Promise.all([
        getFileTree(name, token),
        getDrift(name, token),
        fetchProject(name, token),
      ]);
      if (loadEpochRef.current !== epoch) return;
      setTree(nextTree);
      setDrift(nextDrift);
      setDetail(nextDetail);
    } catch (caught) {
      if (loadEpochRef.current !== epoch) return;
      setError(errorText(caught));
    } finally {
      if (loadEpochRef.current === epoch) setBusy(null);
    }
  }, [name, token]);

  useEffect(() => {
    loadEpochRef.current += 1;
    setTree(null);
    setDrift(null);
    setDetail(null);
    setError(null);
    return () => {
      loadEpochRef.current += 1;
    };
  }, [name]);

  useEffect(() => {
    void reload();
  }, [reload]);

  /** 打开一个文件：读磁盘内容；有 .ftflow-new 暂存时一并读出供 diff。 */
  async function open(path: string): Promise<void> {
    const seq = openSeq.current + 1;
    openSeq.current = seq;
    setBusy(`open:${path}`);
    setError(null);
    setEditing(null);
    setOutcome(null);
    setSidecar(null);
    try {
      const next = await readProjectFile(name, path, token);
      if (seq !== openSeq.current) return;
      setFile(next);
      setSelected(path);
      if (tree?.ftflow_new.includes(path)) {
        try {
          const staged = await readProjectFile(name, `${path}.ftflow-new`, token);
          if (seq !== openSeq.current) return;
          setSidecar({ path, content: staged.content });
        } catch {
          if (seq === openSeq.current) setSidecar(null); // 暂存读不到不阻塞查看
        }
      }
    } catch (caught) {
      if (seq === openSeq.current) setError(errorText(caught));
    } finally {
      if (seq === openSeq.current) setBusy(null);
    }
  }

  const diffLines = useMemo(() => {
    if (!file) return null;
    if (sidecar !== null && sidecar.path === file.path && sidecar.content !== file.content) {
      return unifiedLines(
        file.content,
        sidecar.content,
        `${file.path}（磁盘）`,
        `${file.path}.ftflow-new（新渲染）`,
      );
    }
    if (file.rendered !== null && file.rendered !== file.content) {
      return unifiedLines(
        file.content,
        file.rendered,
        `${file.path}（磁盘）`,
        `${file.path}（按当前 Spec 重渲染）`,
      );
    }
    return null;
  }, [file, sidecar]);

  async function refreshSelected(path: string, freshTree: FileTree): Promise<void> {
    setFile(await readProjectFile(name, path, token));
    if (freshTree.ftflow_new.includes(path)) {
      try {
        setSidecar({ path, content: (await readProjectFile(name, `${path}.ftflow-new`, token)).content });
        return;
      } catch {
        setSidecar(null);
        return;
      }
    }
    setSidecar(null);
  }

  async function runRegenerate(): Promise<void> {
    setBusy("regen");
    setError(null);
    setNotice(null);
    try {
      const next = await postRegenerate(name, token);
      setPlan(next);
      const freshTree = await getFileTree(name, token);
      setTree(freshTree);
      if (selected) await refreshSelected(selected, freshTree);
      setNotice(
        next.changed.length === 0
          ? `再生成完成：没有需要裁决的改动（新增 ${next.added.length} · 采纳 ${next.adopted.length}）。`
          : `再生成完成：${next.changed.length} 个文件有差异，已写 .ftflow-new，未覆盖原文件。`,
      );
    } catch (caught) {
      setError(errorText(caught));
    } finally {
      setBusy(null);
    }
  }

  async function decide(
    path: string,
    resolution: RegenerateResolution,
    confirmed = false,
  ): Promise<void> {
    if (resolution === "accept_new" && !confirmed) {
      setPendingConfirm({ kind: "accept_new", path });
      return;
    }
    setPendingConfirm(null);
    setBusy(`decide:${path}`);
    setError(null);
    setNotice(null);
    try {
      const next = await resolveRegenerate(name, { [path]: resolution }, true, token);
      setPlan(next);
      const freshTree = await getFileTree(name, token);
      setTree(freshTree);
      if (selected === path) await refreshSelected(path, freshTree);
      setNotice(
        resolution === "accept_new"
          ? `已覆盖 ${path} 并更新基线（手改丢弃）。`
          : `已采纳 ${path}（退出模板追踪；.ftflow-new 保留，可在 IDE 手工合并）。`,
      );
    } catch (caught) {
      setError(errorText(caught));
    } finally {
      setBusy(null);
    }
  }

  async function handleDrift(
    action: "code_wins" | "spec_wins",
    confirmed = false,
  ): Promise<void> {
    if (action === "spec_wins" && !confirmed) {
      setPendingConfirm({ kind: "spec_wins" });
      return;
    }
    setPendingConfirm(null);
    setBusy("drift");
    setError(null);
    setNotice(null);
    try {
      const result = await resolveDrift(name, action, token);
      await reload();
      onSpecChanged?.();
      if (selected) {
        try {
          setFile(await readProjectFile(name, selected, token));
        } catch {
          setFile(null); // 文件可能被再生成覆盖读取失败，让用户重选
        }
      }
      setNotice(
        action === "code_wins"
          ? `手改已迁移进 Spec：${result.patched.join("、") || "无字段变更"}${
              result.unmigrated.length > 0 ? `；未迁移：${result.unmigrated.join("、")}` : ""
            }`
          : `已按 Spec 再生成：${result.overwritten.join("、") || "无变化"}`,
      );
    } catch (caught) {
      setError(errorText(caught));
    } finally {
      setBusy(null);
    }
  }

  function beginEdit(): void {
    if (!file) return;
    setEditing(file.path);
    setOutcome(null);
  }

  async function confirmEdit(content: string): Promise<void> {
    if (!editing) return;
    setBusy("save");
    setError(null);
    try {
      const result = await saveProjectFile(name, editing, content, token);
      setOutcome(result);
      const freshTree = await getFileTree(name, token);
      setTree(freshTree);
      if (selected === editing) await refreshSelected(editing, freshTree);
    } catch (caught) {
      setError(errorText(caught));
    } finally {
      setBusy(null);
    }
  }

  const spec = detail?.valid && detail.spec ? detail.spec : null;
  const brief = spec?.task.brief ?? null;
  const metrics = spec?.evaluation?.metrics ?? [];
  const selectedRow = plan?.changed.find((row) => row.path === selected) ?? null;

  return (
    <section className="card">
      <h3>工程代码</h3>
      <p className="muted small">
        文件树带状态徽标；手改受保护：再生成只写 <code>.ftflow-new</code> 不覆盖原文件。
        白名单文件可受控编辑——保存即完整 verify，不过自动回滚。禁改文件
        （ftflow.lock、datasets/processed 等）不可读写。
      </p>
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
      {pendingConfirm ? (
        <div className="banner" role="alertdialog" aria-label="确认覆盖手改">
          <span>
            {pendingConfirm.kind === "accept_new"
              ? `接受 ${pendingConfirm.path} 的新渲染？磁盘上的手改将被丢弃。`
              : "按当前 Spec 再生成？磁盘上的手改将被丢弃（要保留请选手改进 Spec）。"}
          </span>
          <div className="row-actions">
            <button
              type="button"
              className="danger"
              disabled={busy !== null}
              onClick={() => {
                if (pendingConfirm.kind === "accept_new") {
                  void decide(pendingConfirm.path, "accept_new", true);
                } else {
                  void handleDrift("spec_wins", true);
                }
              }}
            >
              确认覆盖
            </button>
            <button
              type="button"
              disabled={busy !== null}
              onClick={() => setPendingConfirm(null)}
            >
              取消
            </button>
          </div>
        </div>
      ) : null}
      <div className="row-actions">
        <button onClick={() => void runRegenerate()} disabled={busy !== null}>
          {busy === "regen" ? "再生成中…" : "再生成（出 diff）"}
        </button>
        <button onClick={() => void reload()} disabled={busy !== null}>
          刷新
        </button>
        <code className="cli">ftflow regenerate {name}</code>
      </div>

      <h4>Spec ↔ 生成物漂移</h4>
      {drift === null ? (
        <p className="muted">读取中…</p>
      ) : drift.count === 0 ? (
        <p className="muted small">一致，无漂移。</p>
      ) : (
        <>
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>生成物</th>
                  <th>Spec 指针</th>
                  <th>Spec 值</th>
                  <th>手改值</th>
                </tr>
              </thead>
              <tbody>
                {drift.drifts.map((entry) => (
                  <tr key={`${entry.file}:${entry.pointer}`}>
                    <td className="mono">{entry.file}</td>
                    <td className="mono">{entry.pointer}</td>
                    <td className="mono">{String(entry.spec_value)}</td>
                    <td className="mono">{String(entry.code_value)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="row-actions">
            <button onClick={() => void handleDrift("code_wins")} disabled={busy !== null}>
              手改进 Spec（code_wins）
            </button>
            <button onClick={() => void handleDrift("spec_wins")} disabled={busy !== null}>
              按 Spec 再生成（spec_wins，丢弃手改）
            </button>
          </div>
        </>
      )}

      {plan !== null ? (
        <>
          <h4>再生成裁决</h4>
          {plan.changed.length === 0 ? (
            <p className="muted small">
              没有需要裁决的改动（新增 {plan.added.length} · 未变 {plan.unchanged.length} · 采纳{" "}
              {plan.adopted.length}）。
            </p>
          ) : (
            <div className="table-scroll">
              <table>
                <thead>
                  <tr>
                    <th>文件</th>
                    <th>状态</th>
                    <th>操作</th>
                  </tr>
                </thead>
                <tbody>
                  {plan.changed.map((row) => (
                    <tr key={row.path}>
                      <td className="mono">{row.path}</td>
                      <td>
                        <span className={`file-state ${stateBadge(row.state).cls}`}>
                          {stateBadge(row.state).label}
                        </span>
                      </td>
                      <td>
                        <div className="row-actions">
                          <button
                            onClick={() => void decide(row.path, "accept_new")}
                            disabled={busy !== null}
                          >
                            采纳新渲染
                          </button>
                          <button
                            onClick={() => void decide(row.path, "keep_mine")}
                            disabled={busy !== null}
                          >
                            保留手改
                          </button>
                          <button onClick={() => void open(row.path)} disabled={busy !== null}>
                            看差异
                          </button>
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          {plan.adopted.length > 0 ? (
            <p className="muted small">已采纳（退出模板追踪）：{plan.adopted.join("、")}</p>
          ) : null}
          {selectedRow ? (
            <p className="muted small">
              正在看 {selectedRow.path}：用「采纳新渲染 / 保留手改」裁决，确认前原文件不会被覆盖。
            </p>
          ) : null}
        </>
      ) : null}

      <div className="file-layout">
        <div className="file-tree">
          {tree === null ? (
            <p className="muted">读取中…</p>
          ) : (
            <>
              {tree.files.map((entry) => {
                const badge = stateBadge(entry.state);
                return (
                  <button
                    key={entry.path}
                    className={selected === entry.path ? "active" : ""}
                    onClick={() => void open(entry.path)}
                  >
                    <span className="mono file-path">{entry.path}</span>
                    <span className="spacer" />
                    {entry.adopted ? <span className="badge">adopted</span> : null}
                    <span className={`file-state ${badge.cls}`}>{badge.label}</span>
                  </button>
                );
              })}
              {tree.ftflow_new.map((path) => (
                <button
                  key={`${path}.ftflow-new`}
                  className={selected === `${path}.ftflow-new` ? "active" : ""}
                  onClick={() => void open(`${path}.ftflow-new`)}
                >
                  <span className="mono file-path">{path}.ftflow-new</span>
                  <span className="spacer" />
                  <span className="file-state new">暂存</span>
                </button>
              ))}
              {tree.user_added.length > 0 ? (
                <>
                  <p className="muted small tree-note">
                    用户新增 {tree.user_added_total} 个（永不触碰，只读）
                  </p>
                  {tree.user_added.map((path) => (
                    <button
                      key={`user-added-${path}`}
                      className={selected === path ? "active" : ""}
                      onClick={() => void open(path)}
                    >
                      <span className="mono file-path">{path}</span>
                      <span className="spacer" />
                      <span className="file-state new">用户新增</span>
                    </button>
                  ))}
                </>
              ) : null}
            </>
          )}
        </div>
        <div className="file-view">
          {file === null ? (
            <p className="muted">左侧选一个文件查看内容。</p>
          ) : (
            <>
              <p className="muted small mono">
                {file.path} · {stateBadge(file.state).label}
                {sidecar !== null && sidecar.path === file.path
                  ? " · 有 .ftflow-new 暂存（下方 diff）"
                  : ""}
              </p>
              {editing === file.path ? null : file.editable ? (
                <div className="row-actions">
                  <button onClick={beginEdit} disabled={busy !== null}>
                    编辑
                  </button>
                </div>
              ) : (
                <p className="muted small">
                  只读（白名单外）；改参数请走对话或 CLI，改完再生成。
                </p>
              )}
              {diffLines === null ? (
                <pre className="code-view">{file.content}</pre>
              ) : (
                <pre className="code-view diff">
                  {diffLines.map((line, index) => (
                    <span key={index} className={`diff-line diff-${line.kind}`}>
                      {line.text}
                      {"\n"}
                    </span>
                  ))}
                </pre>
              )}
            </>
          )}
        </div>
      </div>

      {editing !== null && file !== null ? (
        <EditConfirmCard
          key={editing}
          path={editing}
          original={file.content}
          outcome={outcome}
          busy={busy !== null}
          onConfirm={(content) => void confirmEdit(content)}
          onReject={() => {
            setEditing(null);
            setOutcome(null);
          }}
        />
      ) : null}

      <h4>配置（v1 只读）</h4>
      <p className="muted small">
        配置类修改走对话（如「把 epochs 改成 5」→ 改 project.yaml 后按 Spec 再生成）或直接改
        project.yaml；本页 v1 只展示当前生效值。
      </p>
      {spec === null ? (
        <p className="muted">
          {detail === null
            ? busy === "load"
              ? "正在读取工程配置…"
              : error !== null
                ? "读取工程配置失败，请检查控制面连接或稍后重试。"
                : "暂未获取到工程配置。"
            : "Spec 校验不过，无法展示配置。"}
        </p>
      ) : (
        <>
          <dl className="kv">
            <dt>基座</dt>
            <dd className="mono">{spec.model.id}</dd>
            {brief ? (
              <>
                <dt>背景</dt>
                <dd>{brief.background ?? "—"}</dd>
                <dt>目标</dt>
                <dd>{brief.goal ?? "—"}</dd>
                <dt>非目标</dt>
                <dd>{brief.non_goals.join("；") || "—"}</dd>
                <dt>验收</dt>
                <dd>{brief.acceptance.map((item) => item.criterion).join("；") || "—"}</dd>
              </>
            ) : null}
            <dt>超参</dt>
            <dd className="mono">{hyperText(spec.training.hyperparameters)}</dd>
            <dt>cutoff_len</dt>
            <dd className="mono">
              {spec.training.backend_options?.cutoff_len !== undefined
                ? String(spec.training.backend_options.cutoff_len)
                : "—"}
            </dd>
          </dl>
          {metrics.length > 0 ? (
            <div className="chips">
              {metrics.map((metric) => (
                <span className="chip" key={metric}>
                  {metric}
                </span>
              ))}
            </div>
          ) : null}
        </>
      )}
    </section>
  );
}
