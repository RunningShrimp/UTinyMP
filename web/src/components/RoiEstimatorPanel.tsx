import { useRef, useState, type FormEvent } from "react";
import { ApiError, errorText } from "../lib/api/client";
import {
  estimateRoi,
  type RoiApiPreset,
  type RoiCurrency,
  type RoiDeployMode,
  type RoiEstimatePayload,
  type RoiEstimateResult,
  type RoiRecommendationType,
  type RoiTaskType,
} from "../lib/api/models";

export type RoiEstimatorPanelProps = {
  token: string;
  onAuthError?: (caught: unknown) => void;
};

type RoiFormState = {
  monthlyRequests: string;
  avgInputTokens: string;
  avgOutputTokens: string;
  currency: RoiCurrency;
  apiPreset: RoiApiPreset;
  deployMode: RoiDeployMode;
  taskType: RoiTaskType;
  monthlyInfraCost: string;
  oneTimeTrainCost: string;
  apiInputPer1m: string;
  apiOutputPer1m: string;
};

type ParseResult<T> = { value?: T; error?: string };

const MAX_MONTHLY_REQUESTS = 1_000_000_000;
const MAX_AVG_TOKENS = 1_000_000;
const MAX_MONEY_AMOUNT = 1_000_000_000;
const POSITIVE_INT_RE = /^\d+$/;
const NON_NEG_DECIMAL_RE = /^(?:\d+\.?\d*|\.\d+)$/;

const CURRENCY_OPTIONS: ReadonlyArray<{ value: RoiCurrency; label: string; symbol: string }> = [
  { value: "CNY", label: "人民币 (CNY)", symbol: "¥" },
  { value: "USD", label: "美元 (USD)", symbol: "$" },
];

const API_PRESET_OPTIONS: ReadonlyArray<{ value: RoiApiPreset; label: string }> = [
  { value: "default", label: "默认 (default)" },
  { value: "frontier", label: "旗舰 (frontier)" },
  { value: "fast", label: "轻量 (fast)" },
];

const DEPLOY_MODE_OPTIONS: ReadonlyArray<{ value: RoiDeployMode; label: string }> = [
  { value: "local_ollama", label: "本地 Ollama (local_ollama)" },
  { value: "cloud_gpu", label: "云卡常驻 (cloud_gpu)" },
];

const TASK_TYPE_OPTIONS: ReadonlyArray<{ value: RoiTaskType; label: string }> = [
  { value: "distill_small_model", label: "小模型蒸馏" },
  { value: "structured_tool_use", label: "结构化工具调用" },
  { value: "domain_style_ocr", label: "领域风格 / OCR 后处理" },
  { value: "dynamic_knowledge_qa", label: "动态知识问答" },
  { value: "other", label: "其他" },
];

const RECOMMENDATION_META: Record<
  RoiRecommendationType,
  { label: string; badgeClass: string }
> = {
  recommend_finetune: { label: "建议微调", badgeClass: "badge ok" },
  try_prompt_rag_first: { label: "建议先做 Prompt+RAG", badgeClass: "badge warn" },
  marginal_roi: { label: "收益临界", badgeClass: "badge" },
};

function defaultFormState(): RoiFormState {
  return {
    monthlyRequests: "50000",
    avgInputTokens: "800",
    avgOutputTokens: "300",
    currency: "CNY",
    apiPreset: "default",
    deployMode: "local_ollama",
    taskType: "distill_small_model",
    monthlyInfraCost: "",
    oneTimeTrainCost: "",
    apiInputPer1m: "",
    apiOutputPer1m: "",
  };
}

function forwardAuthError(caught: unknown, onAuthError?: (err: unknown) => void): void {
  if (caught instanceof ApiError && (caught.status === 401 || caught.status === 403)) {
    onAuthError?.(caught);
  }
}

function formatMoney(amount: string, currency: RoiCurrency): string {
  const symbol = currency === "USD" ? "$" : "¥";
  return `${symbol}${amount} ${currency}`;
}

function parsePositiveInt(raw: string, label: string, max: number): ParseResult<number> {
  const trimmed = raw.trim();
  if (!POSITIVE_INT_RE.test(trimmed)) {
    return { error: `${label}必须是正整数（1–${max}）。` };
  }
  const num = Number(trimmed);
  if (!Number.isSafeInteger(num) || num < 1 || num > max) {
    return { error: `${label}必须在 1 到 ${max} 之间。` };
  }
  return { value: num };
}

function parseOptionalAmount(raw: string, label: string): ParseResult<string | undefined> {
  const trimmed = raw.trim();
  if (!trimmed) return {};
  if (!NON_NEG_DECIMAL_RE.test(trimmed)) {
    return { error: `${label}必须是非负有限数字。` };
  }
  const num = Number(trimmed);
  if (!Number.isFinite(num) || num < 0 || num > MAX_MONEY_AMOUNT) {
    return { error: `${label}必须在 0 到 ${MAX_MONEY_AMOUNT} 之间。` };
  }
  return { value: trimmed };
}

function buildPayload(form: RoiFormState): ParseResult<RoiEstimatePayload> {
  const requests = parsePositiveInt(form.monthlyRequests, "月请求数", MAX_MONTHLY_REQUESTS);
  if (requests.error || requests.value === undefined) return { error: requests.error };
  const inputTokens = parsePositiveInt(form.avgInputTokens, "平均输入 Token", MAX_AVG_TOKENS);
  if (inputTokens.error || inputTokens.value === undefined) return { error: inputTokens.error };
  const outputTokens = parsePositiveInt(form.avgOutputTokens, "平均输出 Token", MAX_AVG_TOKENS);
  if (outputTokens.error || outputTokens.value === undefined) return { error: outputTokens.error };

  const infra = parseOptionalAmount(form.monthlyInfraCost, "自建月度固定成本");
  if (infra.error) return { error: infra.error };
  const trainCost = parseOptionalAmount(form.oneTimeTrainCost, "一次性微调成本");
  if (trainCost.error) return { error: trainCost.error };
  const apiIn = parseOptionalAmount(form.apiInputPer1m, "自定义输入单价");
  if (apiIn.error) return { error: apiIn.error };
  const apiOut = parseOptionalAmount(form.apiOutputPer1m, "自定义输出单价");
  if (apiOut.error) return { error: apiOut.error };

  const payload: RoiEstimatePayload = {
    monthly_requests: requests.value,
    avg_input_tokens: inputTokens.value,
    avg_output_tokens: outputTokens.value,
    currency: form.currency,
    api_preset: form.apiPreset,
    deploy_mode: form.deployMode,
    task_type: form.taskType,
  };
  if (infra.value !== undefined) payload.monthly_infra_cost = infra.value;
  if (trainCost.value !== undefined) payload.one_time_train_cost = trainCost.value;
  if (apiIn.value !== undefined) payload.api_input_per_1m = apiIn.value;
  if (apiOut.value !== undefined) payload.api_output_per_1m = apiOut.value;
  return { value: payload };
}

function RoiResultCard({ result }: { result: RoiEstimateResult }) {
  const meta = RECOMMENDATION_META[result.recommendation];
  const paybackText = result.payback_days !== null ? `${result.payback_days} 天` : "暂不可回本";
  return (
    <section className="notice" aria-label="ROI 测算结果">
      <div className="row-actions">
        <strong>测算结论</strong>
        <span className={meta.badgeClass}>{meta.label}</span>
      </div>
      <dl className="kv small">
        <dt>月度 API 成本</dt>
        <dd className="mono">{formatMoney(result.monthly_api_cost, result.currency)}</dd>
        <dt>月度自建成本</dt>
        <dd className="mono">{formatMoney(result.monthly_self_hosted_cost, result.currency)}</dd>
        <dt>月度节省</dt>
        <dd className="mono">{formatMoney(result.monthly_savings, result.currency)}</dd>
        <dt>一次性训练成本</dt>
        <dd className="mono">{formatMoney(result.one_time_train_cost, result.currency)}</dd>
        <dt>回本周期</dt>
        <dd className="mono">{paybackText}</dd>
        <dt>年度净节省</dt>
        <dd className="mono">{formatMoney(result.annual_net_savings, result.currency)}</dd>
      </dl>
      {result.reasons.length > 0 ? (
        <ul className="warn-list small">
          {result.reasons.map((reason, idx) => (
            <li key={`${idx}-${reason}`}>{reason}</li>
          ))}
        </ul>
      ) : null}
      {result.suggested_baseline ? (
        <div className="banner">
          <strong>微调前建议基线（Prompt+RAG）</strong>
          <div>{result.suggested_baseline}</div>
        </div>
      ) : null}
    </section>
  );
}

/** 微调 ROI 测算面板（纯按需 POST 测算，无挂载自动请求，内置 stale response 防护）。 */
export function RoiEstimatorPanel({ token, onAuthError }: RoiEstimatorPanelProps) {
  const [form, setForm] = useState<RoiFormState>(defaultFormState);
  const [busy, setBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [result, setResult] = useState<RoiEstimateResult | null>(null);
  const reqGenRef = useRef(0);

  const updateForm = (patch: Partial<RoiFormState>) => {
    setForm((prev) => ({ ...prev, ...patch }));
  };

  async function handleSubmit(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault();
    const parsed = buildPayload(form);
    if (parsed.error || !parsed.value) {
      // 校验失败也递增代次，避免旧请求晚到后覆盖当前错误提示。
      reqGenRef.current += 1;
      setBusy(false);
      setErrorMsg(parsed.error ?? "输入参数不合法。");
      return;
    }
    const gen = ++reqGenRef.current;
    setBusy(true);
    setErrorMsg(null);
    try {
      const next = await estimateRoi(parsed.value, token);
      if (gen !== reqGenRef.current) return;
      setResult(next);
    } catch (caught: unknown) {
      if (gen !== reqGenRef.current) return;
      forwardAuthError(caught, onAuthError);
      setErrorMsg(errorText(caught));
    } finally {
      if (gen === reqGenRef.current) setBusy(false);
    }
  }

  return (
    <section className="card" aria-label="微调 ROI 测算器">
      <div className="row-actions">
        <h3>微调 ROI 测算器</h3>
        <span className="badge">{form.currency}</span>
      </div>
      <p className="muted small">
        对比 API 调用与自建推理成本，估算回本周期与年度净节省；内置单价仅为参考估算值，可按需覆盖。
      </p>

      <form onSubmit={(ev) => void handleSubmit(ev)} noValidate>
        <div className="config-form-grid">
          <label className="form-field small">
            <span>月请求数</span>
            <input
              type="text"
              inputMode="numeric"
              className="mono"
              value={form.monthlyRequests}
              onChange={(ev) => updateForm({ monthlyRequests: ev.target.value })}
            />
          </label>
          <label className="form-field small">
            <span>平均输入 Token</span>
            <input
              type="text"
              inputMode="numeric"
              className="mono"
              value={form.avgInputTokens}
              onChange={(ev) => updateForm({ avgInputTokens: ev.target.value })}
            />
          </label>
          <label className="form-field small">
            <span>平均输出 Token</span>
            <input
              type="text"
              inputMode="numeric"
              className="mono"
              value={form.avgOutputTokens}
              onChange={(ev) => updateForm({ avgOutputTokens: ev.target.value })}
            />
          </label>
          <label className="form-field small">
            <span>计价币种</span>
            <select
              value={form.currency}
              onChange={(ev) => updateForm({ currency: ev.target.value as RoiCurrency })}
            >
              {CURRENCY_OPTIONS.map((item) => (
                <option key={item.value} value={item.value}>
                  {item.label}
                </option>
              ))}
            </select>
          </label>
          <label className="form-field small">
            <span>API 定价档位</span>
            <select
              value={form.apiPreset}
              onChange={(ev) => updateForm({ apiPreset: ev.target.value as RoiApiPreset })}
            >
              {API_PRESET_OPTIONS.map((item) => (
                <option key={item.value} value={item.value}>
                  {item.label}
                </option>
              ))}
            </select>
          </label>
          <label className="form-field small">
            <span>部署模式</span>
            <select
              value={form.deployMode}
              onChange={(ev) => updateForm({ deployMode: ev.target.value as RoiDeployMode })}
            >
              {DEPLOY_MODE_OPTIONS.map((item) => (
                <option key={item.value} value={item.value}>
                  {item.label}
                </option>
              ))}
            </select>
          </label>
          <label className="form-field small">
            <span>任务类型</span>
            <select
              value={form.taskType}
              onChange={(ev) => updateForm({ taskType: ev.target.value as RoiTaskType })}
            >
              {TASK_TYPE_OPTIONS.map((item) => (
                <option key={item.value} value={item.value}>
                  {item.label}
                </option>
              ))}
            </select>
          </label>
          <label className="form-field small">
            <span>月度自建成本（可选，{form.currency}）</span>
            <input
              type="text"
              inputMode="decimal"
              className="mono"
              placeholder="留空按参考值估算"
              value={form.monthlyInfraCost}
              onChange={(ev) => updateForm({ monthlyInfraCost: ev.target.value })}
            />
          </label>
          <label className="form-field small">
            <span>一次性训练成本（可选，{form.currency}）</span>
            <input
              type="text"
              inputMode="decimal"
              className="mono"
              placeholder="留空默认 0"
              value={form.oneTimeTrainCost}
              onChange={(ev) => updateForm({ oneTimeTrainCost: ev.target.value })}
            />
          </label>
          <label className="form-field small">
            <span>自定义输入单价 / 1M Token（可选）</span>
            <input
              type="text"
              inputMode="decimal"
              className="mono"
              placeholder="留空按定价档位"
              value={form.apiInputPer1m}
              onChange={(ev) => updateForm({ apiInputPer1m: ev.target.value })}
            />
          </label>
          <label className="form-field small">
            <span>自定义输出单价 / 1M Token（可选）</span>
            <input
              type="text"
              inputMode="decimal"
              className="mono"
              placeholder="留空按定价档位"
              value={form.apiOutputPer1m}
              onChange={(ev) => updateForm({ apiOutputPer1m: ev.target.value })}
            />
          </label>
        </div>

        <div className="row-actions" style={{ marginTop: "var(--space-3)" }}>
          <button type="submit" className="primary-btn" disabled={busy}>
            {busy ? "测算中…" : "开始测算 ROI"}
          </button>
        </div>
      </form>

      {errorMsg ? (
        <div className="notice error" role="alert">
          {errorMsg}
        </div>
      ) : null}
      {result ? <RoiResultCard result={result} /> : null}
    </section>
  );
}
