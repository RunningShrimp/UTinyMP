import { useEffect, useId, useRef, useState } from "react";
import { ApiError, errorText } from "../lib/api/client";
import {
  planDistillV2,
  scoreRulerGroup,
  type DistillV2PlanPayload,
  type DistillV2PlanResult,
  type KlDirection,
  type RulerGroupResult,
} from "../lib/api/v2_data";

const MIN_RULER_CANDIDATES = 2;
const MAX_RULER_CANDIDATES = 16;

const VRAM_LABELS: Record<string, string> = {
  student_weights_gb: "学生权重 (GB)",
  student_overhead_gb: "学生开销 (GB)",
  base_weights_gb: "共享底座权重 (GB)",
  trainable_adapter_gb: "可训练适配器 (GB)",
  ema_adapter_vram_gb: "EMA 适配器显存 (GB)",
  ref_adapter_vram_gb: "参考适配器显存 (GB)",
  activation_gb: "激活值显存 (GB)",
  full_logits_vram_gb: "全量 Logits 显存 (GB)",
  chunked_logits_vram_gb: "分块 Logits 显存 (GB)",
  logits_vram_gb: "实际 Logits 显存 (GB)",
  logits_vram_saved_gb: "分块节省显存 (GB)",
  logits_vram_saved_pct: "显存节省比例 (%)",
  shared_base_saved_gb: "共享底座节省 (GB)",
  chunk_tokens: "分块 Token 数",
  estimated_total_vram_gb: "预计总显存 (GB)",
  teacher_requires_local_vram: "教师占用本地显存",
  assumed_vocab_size: "假设词表大小",
};

const BUDGET_LABELS: Record<string, string> = {
  sample_count: "样本数",
  replay_samples: "回放样本数",
  effective_total_samples: "有效总样本数",
  max_seq_len: "最大序列长度",
  max_total_tokens: "最大总 Token",
  estimated_avg_tokens: "预计平均 Token",
  logprob_cache_gb: "Logprob 缓存 (GB)",
};

export type DistillV2PanelProps = {
  name: string;
  token: string;
  onDataChanged?: () => void;
  onAuthError?: (caught: unknown) => void;
};

type PlanMode = "opd" | "sdft";
type PanelTab = "plan" | "ruler";
type CandidateDraft = { rowId: string; candidate_id: string; output: string };

type OpdDraft = {
  studentModelId: string;
  teacherModelId: string;
  teacherEndpoint: string;
  sampleCount: string;
  maxSeqLen: string;
  klDirection: KlDirection;
  chunkedLogits: boolean;
  topKLogprobs: string;
  temperature: string;
};

type SdftDraft = {
  baseModelId: string;
  sampleCount: string;
  maxSeqLen: string;
  replayRatio: string;
  emaDecay: string;
  klWeight: string;
};

const INITIAL_OPD: OpdDraft = {
  studentModelId: "Qwen/Qwen2.5-7B-Instruct",
  teacherModelId: "Qwen/Qwen2.5-32B-Instruct",
  teacherEndpoint: "http://127.0.0.1:8000/v1",
  sampleCount: "200",
  maxSeqLen: "2048",
  klDirection: "reverse_kl",
  chunkedLogits: true,
  topKLogprobs: "64",
  temperature: "1",
};

const INITIAL_SDFT: SdftDraft = {
  baseModelId: "Qwen/Qwen2.5-7B-Instruct",
  sampleCount: "200",
  maxSeqLen: "2048",
  replayRatio: "0.15",
  emaDecay: "0.995",
  klWeight: "0.1",
};

function forwardAuthError(caught: unknown, onAuthError?: (caught: unknown) => void): void {
  if (caught instanceof ApiError && caught.status === 401) {
    onAuthError?.(caught);
  }
}

function parseStrictInt(raw: string, label: string): number {
  const trimmed = raw.trim();
  if (!/^-?\d+$/.test(trimmed)) {
    throw new Error(`${label}必须是整数`);
  }
  const value = Number.parseInt(trimmed, 10);
  if (!Number.isSafeInteger(value)) {
    throw new Error(`${label}超出安全整数范围`);
  }
  return value;
}

function parseStrictFloat(raw: string, label: string): number {
  const trimmed = raw.trim();
  if (!trimmed) throw new Error(`${label}不能为空`);
  const value = Number(trimmed);
  if (!Number.isFinite(value)) {
    throw new Error(`${label}必须是有限数值`);
  }
  return value;
}

function formatMetric(value: number | boolean): string {
  if (typeof value === "boolean") return value ? "是" : "否";
  return Number.isInteger(value) ? String(value) : value.toFixed(4);
}

function formatSignedScore(value: number): string {
  const sign = value > 0 ? "+" : "";
  return `${sign}${value.toFixed(4)}`;
}

function buildPlanPayload(mode: PlanMode, opd: OpdDraft, sdft: SdftDraft): DistillV2PlanPayload {
  if (mode === "opd") {
    return {
      mode: "opd",
      opd: {
        student_model_id: opd.studentModelId.trim(),
        teacher_model_id: opd.teacherModelId.trim(),
        teacher_endpoint: opd.teacherEndpoint.trim(),
        sample_count: parseStrictInt(opd.sampleCount, "样本数"),
        max_seq_len: parseStrictInt(opd.maxSeqLen, "最大序列长度"),
        kl_direction: opd.klDirection,
        chunked_logits: opd.chunkedLogits,
        top_k_logprobs: parseStrictInt(opd.topKLogprobs, "top_k_logprobs"),
        temperature: parseStrictFloat(opd.temperature, "temperature"),
      },
    };
  }
  return {
    mode: "sdft",
    sdft: {
      base_model_id: sdft.baseModelId.trim(),
      sample_count: parseStrictInt(sdft.sampleCount, "样本数"),
      max_seq_len: parseStrictInt(sdft.maxSeqLen, "最大序列长度"),
      replay_ratio: parseStrictFloat(sdft.replayRatio, "replay_ratio"),
      ema_decay: parseStrictFloat(sdft.emaDecay, "ema_decay"),
      kl_weight: parseStrictFloat(sdft.klWeight, "kl_weight"),
    },
  };
}

function nextCandidateId(existing: CandidateDraft[]): string {
  const used = new Set(existing.map((item) => item.candidate_id.trim()));
  let seq = existing.length + 1;
  while (used.has(`c${seq}`)) seq += 1;
  return `c${seq}`;
}

function OpdPlanFields({
  draft,
  onChange,
}: {
  draft: OpdDraft;
  onChange: (next: OpdDraft) => void;
}) {
  return (
    <div className="config-form-grid">
      <label className="form-field">
        <span>学生模型 ID（student_model_id）</span>
        <input
          type="text"
          value={draft.studentModelId}
          onChange={(ev) => onChange({ ...draft, studentModelId: ev.target.value })}
        />
      </label>
      <label className="form-field">
        <span>教师模型 ID（teacher_model_id）</span>
        <input
          type="text"
          value={draft.teacherModelId}
          onChange={(ev) => onChange({ ...draft, teacherModelId: ev.target.value })}
        />
      </label>
      <label className="form-field">
        <span>教师端点（teacher_endpoint）</span>
        <input
          type="text"
          value={draft.teacherEndpoint}
          onChange={(ev) => onChange({ ...draft, teacherEndpoint: ev.target.value })}
          placeholder="http://127.0.0.1:8000/v1"
        />
      </label>
      <label className="form-field">
        <span>KL 散度方向（kl_direction）</span>
        <select
          value={draft.klDirection}
          onChange={(ev) => onChange({ ...draft, klDirection: ev.target.value as KlDirection })}
        >
          <option value="reverse_kl">reverse_kl</option>
          <option value="forward_kl">forward_kl</option>
          <option value="jsd">jsd</option>
        </select>
      </label>
      <label className="form-field">
        <span>样本数（sample_count）</span>
        <input
          type="number"
          min={1}
          value={draft.sampleCount}
          onChange={(ev) => onChange({ ...draft, sampleCount: ev.target.value })}
        />
      </label>
      <label className="form-field">
        <span>最大序列长度（max_seq_len）</span>
        <input
          type="number"
          min={128}
          value={draft.maxSeqLen}
          onChange={(ev) => onChange({ ...draft, maxSeqLen: ev.target.value })}
        />
      </label>
      <label className="form-field">
        <span>Top-K Logprobs</span>
        <input
          type="number"
          min={1}
          max={256}
          value={draft.topKLogprobs}
          onChange={(ev) => onChange({ ...draft, topKLogprobs: ev.target.value })}
        />
      </label>
      <label className="form-field">
        <span>温度（temperature）</span>
        <input
          type="number"
          min={0.1}
          max={2}
          step={0.1}
          value={draft.temperature}
          onChange={(ev) => onChange({ ...draft, temperature: ev.target.value })}
        />
      </label>
      <label className="config-switch-item">
        <input
          type="checkbox"
          checked={draft.chunkedLogits}
          onChange={(ev) => onChange({ ...draft, chunkedLogits: ev.target.checked })}
        />
        <span>启用分块 Logits（chunked_logits）</span>
      </label>
    </div>
  );
}

function SdftPlanFields({
  draft,
  onChange,
}: {
  draft: SdftDraft;
  onChange: (next: SdftDraft) => void;
}) {
  return (
    <div className="config-form-grid">
      <label className="form-field">
        <span>底座模型 ID（base_model_id）</span>
        <input
          type="text"
          value={draft.baseModelId}
          onChange={(ev) => onChange({ ...draft, baseModelId: ev.target.value })}
        />
      </label>
      <label className="form-field">
        <span>样本数（sample_count）</span>
        <input
          type="number"
          min={1}
          value={draft.sampleCount}
          onChange={(ev) => onChange({ ...draft, sampleCount: ev.target.value })}
        />
      </label>
      <label className="form-field">
        <span>最大序列长度（max_seq_len）</span>
        <input
          type="number"
          min={128}
          value={draft.maxSeqLen}
          onChange={(ev) => onChange({ ...draft, maxSeqLen: ev.target.value })}
        />
      </label>
      <label className="form-field">
        <span>回放比例（replay_ratio）</span>
        <input
          type="number"
          min={0}
          max={0.5}
          step={0.01}
          value={draft.replayRatio}
          onChange={(ev) => onChange({ ...draft, replayRatio: ev.target.value })}
        />
      </label>
      <label className="form-field">
        <span>EMA 衰减（ema_decay）</span>
        <input
          type="number"
          min={0.9}
          max={0.9999}
          step={0.001}
          value={draft.emaDecay}
          onChange={(ev) => onChange({ ...draft, emaDecay: ev.target.value })}
        />
      </label>
      <label className="form-field">
        <span>KL 正则权重（kl_weight）</span>
        <input
          type="number"
          min={0}
          max={2}
          step={0.05}
          value={draft.klWeight}
          onChange={(ev) => onChange({ ...draft, klWeight: ev.target.value })}
        />
      </label>
    </div>
  );
}

function PlanResultView({ result }: { result: DistillV2PlanResult }) {
  const vramEntries = Object.entries(result.vram_estimate);
  const budgetEntries = Object.entries(result.token_budget);

  return (
    <div className="config-summary-card">
      <div className="actions">
        <span className="badge mono">{result.mode.toUpperCase()}</span>
        {result.dry_run ? <span className="badge ok">只读干跑</span> : null}
        <span className={result.requires_external_teacher ? "badge warn" : "badge ok"}>
          {result.requires_external_teacher ? "需要外部教师端点" : "无需外部教师"}
        </span>
        {result.requires_prefix_full_vocab_logprobs ? (
          <span className="badge">需 prefix full-vocab logprobs</span>
        ) : null}
      </div>

      {result.warnings.length > 0 ? (
        <div className="datalab-notice-warn" role="status">
          <ul className="config-warning-list small">
            {result.warnings.map((msg, idx) => (
              <li key={`${idx}-${msg}`}>{msg}</li>
            ))}
          </ul>
        </div>
      ) : null}

      <div className="report-grid">
        <div className="report-block">
          <h4>显存估算</h4>
          <dl className="kv">
            {vramEntries.map(([key, value]) => (
              <div key={key}>
                <dt>{VRAM_LABELS[key] ?? key}</dt>
                <dd className="mono">{formatMetric(value)}</dd>
              </div>
            ))}
          </dl>
        </div>
        <div className="report-block">
          <h4>Token 与样本预算</h4>
          <dl className="kv">
            {budgetEntries.map(([key, value]) => (
              <div key={key}>
                <dt>{BUDGET_LABELS[key] ?? key}</dt>
                <dd className="mono">{formatMetric(value)}</dd>
              </div>
            ))}
          </dl>
        </div>
      </div>

      <div>
        <h4>可移植配方 JSON</h4>
        <pre className="log mono">{JSON.stringify(result.recipe, null, 2)}</pre>
      </div>
    </div>
  );
}

function RulerResultView({ result }: { result: RulerGroupResult }) {
  return (
    <div className="config-summary-card">
      <div className="datalab-strip">
        <div className="actions">
          <span className="badge mono">来源：{result.scoring_source}</span>
          <span className="badge">候选数：{result.group_size}</span>
          <span className="badge mono">均值：{result.mean_score.toFixed(4)}</span>
          <span className="badge mono">标准差：{result.std_score.toFixed(4)}</span>
          <span className={result.tie_detected ? "badge warn" : "badge ok"}>
            {result.tie_detected ? "存在并列第一" : "无并列"}
          </span>
        </div>
        <div className="actions">
          <span className="muted small">胜出：</span>
          {result.winner_ids.map((id) => (
            <span key={id} className="badge ok mono">
              {id}
            </span>
          ))}
        </div>
      </div>

      {result.warnings.length > 0 ? (
        <div className="datalab-notice-warn" role="status">
          <ul className="config-warning-list small">
            {result.warnings.map((msg, idx) => (
              <li key={`${idx}-${msg}`}>{msg}</li>
            ))}
          </ul>
        </div>
      ) : null}

      <div className="datalab-table-wrap">
        <table>
          <thead>
            <tr>
              <th>排名</th>
              <th>候选 ID</th>
              <th>原始分</th>
              <th>零均值相对优势</th>
              <th>字符数 / 惩罚</th>
              <th>准则分 / 参考分</th>
            </tr>
          </thead>
          <tbody>
            {result.results.map((row) => (
              <tr key={row.candidate_id}>
                <td className="mono small">#{row.rank}</td>
                <td className="mono small">{row.candidate_id}</td>
                <td className="mono small">{row.score.toFixed(4)}</td>
                <td className="mono small">{formatSignedScore(row.advantage)}</td>
                <td className="mono small">
                  {row.length_chars} / {row.length_penalty.toFixed(4)}
                </td>
                <td className="mono small">
                  {row.rubric_score === null ? "—" : row.rubric_score.toFixed(4)} /{" "}
                  {row.reference_score === null ? "—" : row.reference_score.toFixed(4)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function PlanSubTab(props: {
  name: string;
  token: string;
  onAuthError?: (caught: unknown) => void;
}) {
  const { name, token, onAuthError } = props;
  const [mode, setMode] = useState<PlanMode>("opd");
  const [opd, setOpd] = useState<OpdDraft>(INITIAL_OPD);
  const [sdft, setSdft] = useState<SdftDraft>(INITIAL_SDFT);
  const [result, setResult] = useState<DistillV2PlanResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const reqGenRef = useRef(0);

  useEffect(() => {
    reqGenRef.current += 1;
    setResult(null);
    setError(null);
    setLoading(false);
  }, [name]);

  function switchMode(next: PlanMode): void {
    reqGenRef.current += 1;
    setMode(next);
    setResult(null);
    setError(null);
    setLoading(false);
  }

  async function handlePlan(): Promise<void> {
    const gen = reqGenRef.current;
    setLoading(true);
    setError(null);
    try {
      const payload = buildPlanPayload(mode, opd, sdft);
      const nextResult = await planDistillV2(token, name, payload);
      if (gen !== reqGenRef.current) return;
      setResult(nextResult);
    } catch (caught) {
      if (gen !== reqGenRef.current) return;
      forwardAuthError(caught, onAuthError);
      setError(`生成干跑规划失败：${errorText(caught)}`);
    } finally {
      if (gen === reqGenRef.current) setLoading(false);
    }
  }

  return (
    <>
      <div className="chips" role="group" aria-label="蒸馏模式">
        <button
          type="button"
          className={mode === "opd" ? "chip active" : "chip"}
          aria-pressed={mode === "opd"}
          disabled={loading}
          onClick={() => switchMode("opd")}
        >
          OPD 在线策略蒸馏
        </button>
        <button
          type="button"
          className={mode === "sdft" ? "chip active" : "chip"}
          aria-pressed={mode === "sdft"}
          disabled={loading}
          onClick={() => switchMode("sdft")}
        >
          SDFT 自蒸馏
        </button>
      </div>

      {mode === "opd" ? (
        <OpdPlanFields draft={opd} onChange={setOpd} />
      ) : (
        <SdftPlanFields draft={sdft} onChange={setSdft} />
      )}

      <div className="actions">
        <button
          type="button"
          className="primary-btn"
          disabled={loading}
          onClick={() => void handlePlan()}
        >
          {loading ? "规划中…" : "生成干跑规划"}
        </button>
      </div>

      {error ? (
        <div className="notice error" role="alert">
          {error}
        </div>
      ) : null}

      {result ? <PlanResultView result={result} /> : null}
    </>
  );
}

function RulerSubTab({ token, onAuthError }: { token: string; onAuthError?: (caught: unknown) => void }) {
  const [question, setQuestion] = useState("");
  const [criteriaText, setCriteriaText] = useState("");
  const [reference, setReference] = useState("");
  const [lengthPenalty, setLengthPenalty] = useState("0.05");
  const nextRowIdRef = useRef(3);
  const [candidates, setCandidates] = useState<CandidateDraft[]>([
    { rowId: "row-1", candidate_id: "c1", output: "" },
    { rowId: "row-2", candidate_id: "c2", output: "" },
  ]);
  const [result, setResult] = useState<RulerGroupResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  function updateCandidate(index: number, patch: Partial<CandidateDraft>): void {
    setCandidates((prev) => prev.map((item, idx) => (idx === index ? { ...item, ...patch } : item)));
  }

  function addCandidate(): void {
    setCandidates((prev) => {
      if (prev.length >= MAX_RULER_CANDIDATES) return prev;
      const rowId = `row-${nextRowIdRef.current}`;
      nextRowIdRef.current += 1;
      return [...prev, { rowId, candidate_id: nextCandidateId(prev), output: "" }];
    });
  }

  function removeCandidate(index: number): void {
    setCandidates((prev) => (prev.length <= MIN_RULER_CANDIDATES ? prev : prev.filter((_, i) => i !== index)));
  }

  async function handleScore(): Promise<void> {
    setLoading(true);
    setError(null);
    try {
      const rubricCriteria = criteriaText
        .split(/\r?\n/)
        .map((line) => line.trim())
        .filter(Boolean);
      const res = await scoreRulerGroup(token, {
        prompt: question.trim(),
        candidates: candidates.map((cand) => ({
          candidate_id: cand.candidate_id.trim(),
          output: cand.output,
        })),
        rubric_criteria: rubricCriteria,
        reference: reference.trim() || null,
        length_penalty: parseStrictFloat(lengthPenalty, "防啰嗦惩罚系数"),
      });
      setResult(res);
    } catch (caught) {
      forwardAuthError(caught, onAuthError);
      setError(`RULER 评分失败：${errorText(caught)}`);
    } finally {
      setLoading(false);
    }
  }

  return (
    <>
      <div className="config-form-grid">
        <label className="form-field">
          <span>评测问题</span>
          <input
            type="text"
            value={question}
            onChange={(ev) => setQuestion(ev.target.value)}
            placeholder="例如：解释 LoRA 的核心原理"
          />
        </label>
        <label className="form-field">
          <span>参考答案（可选）</span>
          <input
            type="text"
            value={reference}
            onChange={(ev) => setReference(ev.target.value)}
            placeholder="可选，用于参考重合度计算"
          />
        </label>
        <label className="form-field">
          <span>防啰嗦惩罚系数（length_penalty）</span>
          <input
            type="number"
            min={0}
            max={0.5}
            step={0.01}
            value={lengthPenalty}
            onChange={(ev) => setLengthPenalty(ev.target.value)}
          />
        </label>
      </div>

      <label className="form-field">
        <span>评分准则（每行一条）</span>
        <textarea
          className="trace-input"
          rows={3}
          value={criteriaText}
          onChange={(ev) => setCriteriaText(ev.target.value)}
          placeholder={"低秩矩阵分解\n冻结基座参数"}
        />
      </label>

      <div className="config-summary-card">
        <div className="datalab-head">
          <span className="small muted">候选回答列表（{candidates.length}/{MAX_RULER_CANDIDATES}）</span>
          <button
            type="button"
            disabled={candidates.length >= MAX_RULER_CANDIDATES}
            onClick={addCandidate}
          >
            添加候选
          </button>
        </div>
        {candidates.map((cand, idx) => (
          <div key={cand.rowId} className="config-form-grid">
            <label className="form-field">
              <span>候选 {idx + 1} ID</span>
              <input
                type="text"
                value={cand.candidate_id}
                onChange={(ev) => updateCandidate(idx, { candidate_id: ev.target.value })}
              />
            </label>
            <label className="form-field">
              <span>候选 {idx + 1} 回答</span>
              <textarea
                className="trace-input"
                rows={2}
                value={cand.output}
                onChange={(ev) => updateCandidate(idx, { output: ev.target.value })}
              />
            </label>
            <div className="row-actions">
              <button
                type="button"
                className="danger"
                disabled={candidates.length <= MIN_RULER_CANDIDATES}
                onClick={() => removeCandidate(idx)}
              >
                移除
              </button>
            </div>
          </div>
        ))}
      </div>

      <div className="actions">
        <button
          type="button"
          className="primary-btn"
          disabled={loading}
          onClick={() => void handleScore()}
        >
          {loading ? "评分中…" : "计算组内相对分"}
        </button>
      </div>

      {error ? (
        <div className="notice error" role="alert">
          {error}
        </div>
      ) : null}

      {result ? <RulerResultView result={result} /> : null}
    </>
  );
}

/** Distill v2.0 规划与 RULER 组内相对评分面板（纯按钮触发，无挂载自动请求）。 */
export function DistillV2Panel({ name, token, onAuthError }: DistillV2PanelProps) {
  const [activeTab, setActiveTab] = useState<PanelTab>("plan");
  const idPrefix = useId();
  const planTabId = `${idPrefix}-tab-plan`;
  const planPanelId = `${idPrefix}-panel-plan`;
  const rulerTabId = `${idPrefix}-tab-ruler`;
  const rulerPanelId = `${idPrefix}-panel-ruler`;

  return (
    <section className="datalab-panel" aria-label="Distill v2.0 规划与 RULER 评分">
      <div className="datalab-head">
        <h3>Distill v2.0 规划与组内评分</h3>
      </div>

      <div className="datalab-tabs" role="tablist" aria-label="Distill v2.0 功能页签">
        <button
          id={planTabId}
          type="button"
          role="tab"
          aria-selected={activeTab === "plan"}
          aria-controls={planPanelId}
          className={activeTab === "plan" ? "datalab-tab active" : "datalab-tab"}
          onClick={() => setActiveTab("plan")}
        >
          OPD / SDFT 干跑规划
        </button>
        <button
          id={rulerTabId}
          type="button"
          role="tab"
          aria-selected={activeTab === "ruler"}
          aria-controls={rulerPanelId}
          className={activeTab === "ruler" ? "datalab-tab active" : "datalab-tab"}
          onClick={() => setActiveTab("ruler")}
        >
          RULER 组内相对评分
        </button>
      </div>

      {activeTab === "plan" ? (
        <div
          id={planPanelId}
          role="tabpanel"
          aria-labelledby={planTabId}
          style={{ display: "contents" }}
        >
          <PlanSubTab name={name} token={token} onAuthError={onAuthError} />
        </div>
      ) : (
        <div
          id={rulerPanelId}
          role="tabpanel"
          aria-labelledby={rulerTabId}
          style={{ display: "contents" }}
        >
          <RulerSubTab token={token} onAuthError={onAuthError} />
        </div>
      )}
    </section>
  );
}
