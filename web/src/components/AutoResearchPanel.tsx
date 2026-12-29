import { useEffect, useRef, useState } from "react";
import { ApiError, errorText, newIdempotencyKey } from "../lib/api/client";
import {
  createAutoResearchSession,
  listAutoResearchSessions,
  planAutoResearch,
  rollbackAutoResearch,
  type AutoResearchCurrency,
  type AutoResearchFailureCluster,
  type AutoResearchMetricName,
  type AutoResearchPlanRequest,
  type AutoResearchPlanResponse,
  type AutoResearchSession,
} from "../lib/api/v2_ops";

export type AutoResearchPanelProps = {
  name: string;
  token: string;
  onDataChanged?: () => void;
  onAuthError?: (caught: unknown) => void;
};

type FormDraft = {
  metric: AutoResearchMetricName;
  targetValue: string;
  minDelta: string;
  maxBudget: string;
  currency: AutoResearchCurrency;
  maxRounds: string;
  costPerRound: string;
  maxNoImprove: string;
  allowFailureSynth: boolean;
  note: string;
};

const INITIAL_DRAFT: FormDraft = {
  metric: "char_f1",
  targetValue: "0.85",
  minDelta: "0.01",
  maxBudget: "50",
  currency: "CNY",
  maxRounds: "5",
  costPerRound: "10",
  maxNoImprove: "3",
  allowFailureSynth: true,
  note: "",
};

const STATUS_BADGE: Record<AutoResearchSession["status"], { cls: string; label: string }> = {
  active: { cls: "badge warn", label: "进行中" },
  stopped_budget: { cls: "badge", label: "预算/轮次停止" },
  stopped_converged: { cls: "badge ok", label: "已收敛停止" },
  rolled_back: { cls: "badge bad", label: "已回滚" },
};

function forwardAuthError(caught: unknown, onAuthError?: (err: unknown) => void): void {
  if (caught instanceof ApiError && caught.status === 401) {
    onAuthError?.(caught);
  }
}

function parseFinite(raw: string, label: string): number {
  const num = Number(raw.trim());
  if (!raw.trim() || !Number.isFinite(num)) {
    throw new Error(`${label}必须是有限数字`);
  }
  return num;
}

function parseIntInRange(raw: string, label: string, min: number, max: number): number {
  const num = parseFinite(raw, label);
  if (!Number.isInteger(num) || num < min || num > max) {
    throw new Error(`${label}必须是 ${min}..${max} 的整数`);
  }
  return num;
}

function buildPlanPayload(draft: FormDraft, approved: boolean): AutoResearchPlanRequest {
  const minDelta = parseFinite(draft.minDelta, "最小提升幅度 min_delta");
  if (minDelta < 0) throw new Error("min_delta 不能小于 0");
  const maxBudget = parseFinite(draft.maxBudget, "预算上限 max_budget");
  if (maxBudget <= 0 || maxBudget > 10000) throw new Error("max_budget 必须在 (0, 10000] 之间");
  const costPerRound = parseFinite(draft.costPerRound, "单轮预估成本");
  if (costPerRound <= 0) throw new Error("单轮预估成本必须大于 0");
  return {
    goal: {
      metric: draft.metric,
      target_value: parseFinite(draft.targetValue, "目标指标值 target_value"),
      min_delta: minDelta,
    },
    budget: {
      max_budget: maxBudget,
      currency: draft.currency,
      max_rounds: parseIntInRange(draft.maxRounds, "最大轮次 max_rounds", 1, 20),
      cost_per_round_estimate: costPerRound,
      max_consecutive_no_improve: parseIntInRange(
        draft.maxNoImprove,
        "连续无提升上限",
        1,
        10,
      ),
    },
    allow_failure_driven_synth: draft.allowFailureSynth,
    confirm: approved,
    note: draft.note.trim(),
  };
}

function ClusterList({ clusters }: { clusters: AutoResearchFailureCluster[] }) {
  if (clusters.length === 0) {
    return <p className="muted small">当前无低分或退化失败聚类。</p>;
  }
  return (
    <div className="table-scroll">
      <table>
        <thead>
          <tr>
            <th>聚类 ID</th>
            <th className="num">样本数</th>
            <th className="num">平均 F1</th>
            <th className="num">建议补样</th>
            <th>示例提问</th>
          </tr>
        </thead>
        <tbody>
          {clusters.map((item) => (
            <tr key={item.cluster_id}>
              <td className="mono">{item.cluster_id}</td>
              <td className="num">{item.count}</td>
              <td className="num">{item.avg_f1.toFixed(4)}</td>
              <td className="num">{item.suggested_synth_count}</td>
              <td className="small muted">{item.sample_prompts.join(" / ") || "—"}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function PlanPreview({ plan }: { plan: AutoResearchPlanResponse }) {
  const leak = plan.leak_audit;
  return (
    <section className="notice" aria-label="AutoResearch 预演结果">
      <div className="row-actions">
        <strong>预演计划（只读 dry-run）</strong>
        <span className={leak.ok ? "badge ok" : "badge bad"}>
          {leak.ok ? "R2 审计通过" : `R2 异常（码 ${leak.exit_code}）`}
        </span>
        {plan.active_job_ids.length > 0 ? (
          <span className="badge warn">活跃任务：{plan.active_job_ids.join(", ")}</span>
        ) : null}
      </div>
      <dl className="kv small">
        <dt>有效最大轮次</dt>
        <dd className="mono">{plan.effective_max_rounds}</dd>
        <dt>最坏情况总成本</dt>
        <dd className="mono">
          {plan.worst_case_cost_decimal} {plan.budget.currency}
        </dd>
        <dt>R2 审计详情</dt>
        <dd>
          {leak.message || "ok"}（重叠 {leak.overlap_count}
          {leak.missing_splits.length > 0 ? `，缺失分片：${leak.missing_splits.join(", ")}` : ""}）
        </dd>
      </dl>
      {plan.warnings.length > 0 ? (
        <ul className="errors small">
          {plan.warnings.map((msg, idx) => (
            <li key={`${idx}-${msg}`}>{msg}</li>
          ))}
        </ul>
      ) : null}
      <h4>失败聚类预览</h4>
      <ClusterList clusters={plan.failure_clusters} />
    </section>
  );
}

type SessionInspectorProps = {
  session: AutoResearchSession;
  busy: boolean;
  approvedRollback: boolean;
  targetRound: string;
  rollbackNote: string;
  onApprovedRollbackChange: (checked: boolean) => void;
  onTargetRoundChange: (value: string) => void;
  onRollbackNoteChange: (value: string) => void;
  onRollback: () => void;
};

function SessionInspector(props: SessionInspectorProps) {
  const { session, busy, approvedRollback, targetRound, rollbackNote } = props;
  const meta = STATUS_BADGE[session.status];
  const nextMut = session.next_mutation;
  const alreadyRolledBack = session.status === "rolled_back";
  return (
    <section className="notice" aria-label={`会话详情 ${session.run_id}`}>
      <div className="row-actions">
        <strong className="mono">{session.run_id}</strong>
        <span className={meta.cls}>{meta.label}</span>
        {nextMut?.requires_fresh_exp ? (
          <span className="badge warn">需新建实验目录（R9 / requires_fresh_exp）</span>
        ) : null}
      </div>
      <dl className="kv small">
        <dt>累计花费</dt>
        <dd className="mono">
          {session.total_cost} / {session.budget.max_budget} {session.budget.currency}
        </dd>
        <dt>最佳轮次</dt>
        <dd className="mono">
          {session.best_round !== null
            ? `#${session.best_round}（${session.best_metric_value ?? "—"}）`
            : "暂无"}
        </dd>
        <dt>连续无提升</dt>
        <dd className="mono">
          {session.consecutive_no_improve} / {session.budget.max_consecutive_no_improve}
        </dd>
        <dt>停止/状态说明</dt>
        <dd>{session.stop_reason || "—"}</dd>
        <dt>基线实验</dt>
        <dd className="mono">{session.baseline_exp_id ?? "无"}</dd>
      </dl>

      {nextMut ? (
        <div className="banner">
          <strong>下一轮建议变异：</strong>
          <span className="mono">{JSON.stringify(nextMut.changes)}</span>
          <span className="muted"> — {nextMut.rationale}</span>
        </div>
      ) : null}

      <h4>轮次记录（{session.rounds.length}）</h4>
      {session.rounds.length === 0 ? (
        <p className="muted small">尚无已上报轮次。</p>
      ) : (
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th className="num">轮次</th>
                <th>状态</th>
                <th>实验</th>
                <th className="num">指标</th>
                <th className="num">花费</th>
                <th>改善</th>
                <th>说明</th>
              </tr>
            </thead>
            <tbody>
              {session.rounds.map((row) => (
                <tr key={row.round_index}>
                  <td className="num mono">{row.round_index}</td>
                  <td>{row.status}</td>
                  <td className="mono">{row.exp_id ?? "—"}</td>
                  <td className="num mono">{row.metric_value ?? "—"}</td>
                  <td className="num mono">
                    {row.cost_spent} {row.currency}
                  </td>
                  <td>{row.improved ? "是" : "否"}</td>
                  <td className="small muted">{row.reason || "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {!alreadyRolledBack ? (
        <div className="actions">
          <h4>非破坏性回滚（R4 审批）</h4>
          <div className="row-actions">
            <label className="small">
              目标轮次：
              <select
                aria-label="回滚目标轮次"
                value={targetRound}
                onChange={(ev) => props.onTargetRoundChange(ev.target.value)}
              >
                <option value="">基线快照</option>
                {session.rounds.map((row) => (
                  <option key={row.round_index} value={String(row.round_index)}>
                    第 {row.round_index} 轮
                  </option>
                ))}
              </select>
            </label>
            <input
              type="text"
              aria-label="回滚备注"
              placeholder="回滚原因（可选）"
              value={rollbackNote}
              onChange={(ev) => props.onRollbackNoteChange(ev.target.value)}
            />
          </div>
          <label className="small">
            <input
              type="checkbox"
              checked={approvedRollback}
              onChange={(ev) => props.onApprovedRollbackChange(ev.target.checked)}
            />{" "}
            我确认执行非破坏性回滚（仅标记回滚点，不删除历史实验与数据，R4）
          </label>
          <div className="row-actions">
            <button
              type="button"
              className="danger"
              disabled={!approvedRollback || busy}
              onClick={props.onRollback}
            >
              回滚会话
            </button>
          </div>
        </div>
      ) : null}
    </section>
  );
}

/** Safe-AutoResearch 有限预算实验循环控制面板（仅响应显式操作，零挂载自动拉取）。 */
export function AutoResearchPanel(props: AutoResearchPanelProps) {
  const { name, token, onDataChanged, onAuthError } = props;
  const [draft, setDraft] = useState<FormDraft>(INITIAL_DRAFT);
  const [approvedCreate, setApprovedCreate] = useState(false);
  const [approvedRollback, setApprovedRollback] = useState(false);
  const [targetRound, setTargetRound] = useState("");
  const [rollbackNote, setRollbackNote] = useState("");
  const [plan, setPlan] = useState<AutoResearchPlanResponse | null>(null);
  const [sessions, setSessions] = useState<AutoResearchSession[]>([]);
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [okMsg, setOkMsg] = useState<string | null>(null);

  const createKeyRef = useRef<string | null>(null);
  const rollbackKeysRef = useRef<Record<string, string>>({});
  const reqGenRef = useRef(0);

  useEffect(() => {
    reqGenRef.current += 1;
    setPlan(null);
    setSessions([]);
    setSelectedRunId(null);
    setApprovedCreate(false);
    setApprovedRollback(false);
    setTargetRound("");
    setRollbackNote("");
    createKeyRef.current = null;
    rollbackKeysRef.current = {};
    setErrorMsg(null);
    setOkMsg(null);
    setBusy(false);
    return () => {
      reqGenRef.current += 1;
    };
  }, [name]);

  function updateDraft<K extends keyof FormDraft>(key: K, value: FormDraft[K]): void {
    setDraft((prev) => ({ ...prev, [key]: value }));
    createKeyRef.current = null;
    setApprovedCreate(false);
    setPlan(null);
  }

  function handleError(caught: unknown): void {
    forwardAuthError(caught, onAuthError);
    setErrorMsg(errorText(caught));
  }

  async function handlePlan(): Promise<void> {
    setErrorMsg(null);
    setOkMsg(null);
    let payload: AutoResearchPlanRequest;
    try {
      payload = buildPlanPayload(draft, false);
    } catch (caught) {
      setErrorMsg(errorText(caught));
      return;
    }
    const gen = reqGenRef.current;
    setBusy(true);
    try {
      const result = await planAutoResearch(name, payload, token);
      if (reqGenRef.current !== gen) return;
      setPlan(result);
    } catch (caught) {
      if (reqGenRef.current !== gen) return;
      handleError(caught);
    } finally {
      if (reqGenRef.current === gen) setBusy(false);
    }
  }

  async function handleCreate(): Promise<void> {
    if (!approvedCreate) return;
    setErrorMsg(null);
    setOkMsg(null);
    let payload: AutoResearchPlanRequest;
    try {
      payload = buildPlanPayload(draft, true);
    } catch (caught) {
      setErrorMsg(errorText(caught));
      return;
    }
    const key = createKeyRef.current ?? newIdempotencyKey();
    createKeyRef.current = key;
    const gen = reqGenRef.current;
    setBusy(true);
    try {
      const res = await createAutoResearchSession(name, payload, token, key);
      if (reqGenRef.current !== gen) return;
      createKeyRef.current = null;
      setApprovedCreate(false);
      setSessions((prev) => [res.session, ...prev.filter((s) => s.run_id !== res.session.run_id)]);
      setSelectedRunId(res.session.run_id);
      setOkMsg(`已创建会话 ${res.session.run_id}${res.replayed ? "（幂等重放）" : ""}`);
      onDataChanged?.();
    } catch (caught) {
      if (reqGenRef.current !== gen) return;
      handleError(caught);
    } finally {
      if (reqGenRef.current === gen) setBusy(false);
    }
  }

  async function handleLoadSessions(): Promise<void> {
    setErrorMsg(null);
    const gen = reqGenRef.current;
    setBusy(true);
    try {
      const res = await listAutoResearchSessions(name, token);
      if (reqGenRef.current !== gen) return;
      setSessions(res.sessions);
      setSelectedRunId((prev) =>
        prev && res.sessions.some((s) => s.run_id === prev)
          ? prev
          : (res.sessions[0]?.run_id ?? null),
      );
    } catch (caught) {
      if (reqGenRef.current !== gen) return;
      handleError(caught);
    } finally {
      if (reqGenRef.current === gen) setBusy(false);
    }
  }

  async function handleRollback(): Promise<void> {
    const current = sessions.find((s) => s.run_id === selectedRunId);
    if (!current || !approvedRollback) return;
    setErrorMsg(null);
    setOkMsg(null);
    const key = rollbackKeysRef.current[current.run_id] ?? newIdempotencyKey();
    rollbackKeysRef.current[current.run_id] = key;
    const parsedRound = targetRound ? Number(targetRound) : null;
    const gen = reqGenRef.current;
    setBusy(true);
    try {
      const res = await rollbackAutoResearch(
        name,
        current.run_id,
        {
          target_round: parsedRound !== null && Number.isInteger(parsedRound) ? parsedRound : null,
          confirm: true,
          note: rollbackNote.trim(),
        },
        token,
        key,
      );
      if (reqGenRef.current !== gen) return;
      delete rollbackKeysRef.current[current.run_id];
      setApprovedRollback(false);
      setTargetRound("");
      setRollbackNote("");
      setSessions((prev) => prev.map((s) => (s.run_id === res.session.run_id ? res.session : s)));
      setOkMsg(`会话 ${res.session.run_id} 已执行非破坏性回滚`);
      onDataChanged?.();
    } catch (caught) {
      if (reqGenRef.current !== gen) return;
      handleError(caught);
    } finally {
      if (reqGenRef.current === gen) setBusy(false);
    }
  }

  const selectedSession = sessions.find((s) => s.run_id === selectedRunId) ?? null;

  return (
    <section className="card" aria-label="Safe-AutoResearch 预算循环">
      <h3>Safe-AutoResearch 预算循环</h3>
      <p className="muted small">
        创建会话与回滚操作均命中 R4 审批红线，需显式勾选确认并携带幂等键。
      </p>

      <div className="target-form">
        <label className="small">
          目标指标
          <select
            aria-label="目标指标"
            value={draft.metric}
            onChange={(ev) => updateDraft("metric", ev.target.value as AutoResearchMetricName)}
          >
            <option value="char_f1">char_f1</option>
            <option value="eval_loss">eval_loss</option>
            <option value="grpo_reward">grpo_reward</option>
            <option value="judge_win_rate">judge_win_rate</option>
          </select>
        </label>
        <label className="small">
          目标值
          <input
            aria-label="目标值"
            className="short"
            type="number"
            step="any"
            value={draft.targetValue}
            onChange={(ev) => updateDraft("targetValue", ev.target.value)}
          />
        </label>
        <label className="small">
          最小提升
          <input
            aria-label="最小提升"
            className="short"
            type="number"
            step="any"
            value={draft.minDelta}
            onChange={(ev) => updateDraft("minDelta", ev.target.value)}
          />
        </label>
        <label className="small">
          预算上限
          <input
            aria-label="预算上限"
            className="short"
            type="number"
            step="any"
            value={draft.maxBudget}
            onChange={(ev) => updateDraft("maxBudget", ev.target.value)}
          />
        </label>
        <label className="small">
          币种
          <select
            aria-label="币种"
            value={draft.currency}
            onChange={(ev) => updateDraft("currency", ev.target.value as AutoResearchCurrency)}
          >
            <option value="CNY">CNY</option>
            <option value="USD">USD</option>
          </select>
        </label>
        <label className="small">
          最大轮次
          <input
            aria-label="最大轮次"
            className="short"
            type="number"
            value={draft.maxRounds}
            onChange={(ev) => updateDraft("maxRounds", ev.target.value)}
          />
        </label>
        <label className="small">
          单轮预估成本
          <input
            aria-label="单轮预估成本"
            className="short"
            type="number"
            step="any"
            value={draft.costPerRound}
            onChange={(ev) => updateDraft("costPerRound", ev.target.value)}
          />
        </label>
        <label className="small">
          连续无提升上限
          <input
            aria-label="连续无提升上限"
            className="short"
            type="number"
            value={draft.maxNoImprove}
            onChange={(ev) => updateDraft("maxNoImprove", ev.target.value)}
          />
        </label>
        <label className="small">
          备注
          <input
            aria-label="备注"
            type="text"
            value={draft.note}
            onChange={(ev) => updateDraft("note", ev.target.value)}
            placeholder="实验目的（可选）"
          />
        </label>
      </div>

      <div className="actions">
        <label className="small">
          <input
            type="checkbox"
            checked={draft.allowFailureSynth}
            onChange={(ev) => updateDraft("allowFailureSynth", ev.target.checked)}
          />{" "}
          允许失败驱动补样建议（不触碰 test.jsonl）
        </label>
        <label className="small">
          <input
            type="checkbox"
            checked={approvedCreate}
            onChange={(ev) => setApprovedCreate(ev.target.checked)}
          />{" "}
          我已核对预算上限与 R2 审计，批准创建 AutoResearch 会话（R4）
        </label>
        <div className="row-actions">
          <button type="button" disabled={busy} onClick={() => void handlePlan()}>
            预演计划
          </button>
          <button
            type="button"
            className="primary-btn"
            disabled={!approvedCreate || busy}
            onClick={() => void handleCreate()}
          >
            创建会话
          </button>
          <button type="button" disabled={busy} onClick={() => void handleLoadSessions()}>
            加载会话列表
          </button>
        </div>
      </div>

      {errorMsg ? (
        <div className="notice error" role="alert">
          {errorMsg}
        </div>
      ) : null}
      {okMsg ? <p className="banner banner-ok">{okMsg}</p> : null}
      {plan ? <PlanPreview plan={plan} /> : null}

      {sessions.length > 0 ? (
        <div className="actions">
          <h4>历史会话（{sessions.length}）</h4>
          <div className="chips">
            {sessions.map((item) => (
              <button
                key={item.run_id}
                type="button"
                className={item.run_id === selectedRunId ? "chip active mono" : "chip mono"}
                onClick={() => {
                  setSelectedRunId(item.run_id);
                  setApprovedRollback(false);
                  setTargetRound("");
                }}
              >
                {item.run_id}（{STATUS_BADGE[item.status].label}）
              </button>
            ))}
          </div>
          {selectedSession ? (
            <SessionInspector
              session={selectedSession}
              busy={busy}
              approvedRollback={approvedRollback}
              targetRound={targetRound}
              rollbackNote={rollbackNote}
              onApprovedRollbackChange={setApprovedRollback}
              onTargetRoundChange={(val) => {
                setTargetRound(val);
                setApprovedRollback(false);
                delete rollbackKeysRef.current[selectedSession.run_id];
              }}
              onRollbackNoteChange={(val) => {
                setRollbackNote(val);
                setApprovedRollback(false);
                delete rollbackKeysRef.current[selectedSession.run_id];
              }}
              onRollback={() => void handleRollback()}
            />
          ) : null}
        </div>
      ) : null}
    </section>
  );
}
