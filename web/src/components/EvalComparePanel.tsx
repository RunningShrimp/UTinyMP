import { useCallback, useEffect, useRef, useState } from "react";
import {
  ApiError,
  EXIT_CODE_CONCURRENT,
  EXIT_CODE_LEAK,
  errorText,
  fetchAdapters,
  newIdempotencyKey,
  planEvalJudge,
  runEvalJudge,
  runEvaluation,
  type AdapterInfo,
  type EvaluationJudgeReport,
  type EvaluationJudgeSampleResult,
  type EvaluationMetricSummary,
  type EvaluationRankedSample,
  type EvaluationSummary,
  type EvalJudgePlan,
  type Job,
} from "../lib/api";
import { metricDirectionMeta } from "../lib/domain_ui";
import { formatJudgeScore } from "../lib/format";
import {
  AlertTriangleIcon,
  CheckCircleIcon,
  InfoIcon,
  PlayIcon,
  RefreshIcon,
  SparklesIcon,
  XCircleIcon,
} from "./Icons";

const MAX_NEW_TOKEN_OPTIONS = [128, 256, 512, 1024] as const;
const DEFAULT_MAX_NEW_TOKENS = 256;
const DEFAULT_JUDGE_MAX_SAMPLES = 20;
const MIN_JUDGE_SAMPLES = 1;
const MAX_JUDGE_SAMPLES = 50;
const LOW_SAMPLE_THRESHOLD = 30;
const EXIT_CODE_PREFLIGHT = 10;

export type EvalComparePanelProps = {
  name: string;
  token: string;
  simpleMode?: boolean;
  evaluationSummary?: EvaluationSummary | null;
  evaluationJudge?: EvaluationJudgeReport | null;
  onEvalStarted?: (job: Job) => void;
  onAuthError?: (error: unknown) => void;
};

type FeedbackState = {
  kind: "ok" | "error";
  text: string;
};

function forwardAuthError(cause: unknown, onAuthError?: (error: unknown) => void): void {
  if (cause instanceof ApiError && cause.status === 401) {
    onAuthError?.(cause);
  }
}

function clampJudgeSamples(raw: number): number {
  if (!Number.isFinite(raw)) return DEFAULT_JUDGE_MAX_SAMPLES;
  return Math.max(MIN_JUDGE_SAMPLES, Math.min(MAX_JUDGE_SAMPLES, Math.trunc(raw)));
}

function parseJudgeSamplesInput(raw: string): number {
  const trimmed = raw.trim();
  if (!trimmed) return DEFAULT_JUDGE_MAX_SAMPLES;
  return clampJudgeSamples(Number(trimmed));
}

function fmtMetricValue(value: number | null): string {
  if (value === null || !Number.isFinite(value)) return "—";
  return Math.abs(value) >= 10 ? value.toFixed(2) : value.toFixed(4);
}

function fmtDeltaValue(value: number | null): string {
  if (value === null || !Number.isFinite(value)) return "—";
  const sign = value > 0 ? "+" : "";
  return `${sign}${Math.abs(value) >= 10 ? value.toFixed(2) : value.toFixed(4)}`;
}

function formatEvalStartError(cause: unknown): string {
  if (cause instanceof ApiError) {
    const hintPart = cause.hint ? `\n提示：${cause.hint}` : "";
    if (cause.code === EXIT_CODE_LEAK) {
      return `评测前防泄漏门禁未通过（码 11）：${cause.detail}${hintPart}\n请先在第 1 步完成「构建数据」并修复重叠或缺失分片后再运行评测。`;
    }
    if (cause.code === EXIT_CODE_CONCURRENT) {
      return `当前 GPU 或工程正被其它任务占用（码 17）：${cause.detail}${hintPart}\n请等待训练结束或先停止在线试聊后再运行评测。`;
    }
    if (cause.status === 409) {
      return `当前无法启动评测（409）：${cause.detail}${hintPart}`;
    }
  }
  return `运行评测失败：${errorText(cause)}`;
}

function formatJudgeError(cause: unknown): string {
  if (cause instanceof ApiError) {
    const hintPart = cause.hint ? `\n提示：${cause.hint}` : "";
    if (cause.code === EXIT_CODE_PREFLIGHT) {
      return `裁判模型配置未就绪（422 / 预检码 10）：${cause.detail}${hintPart}\n请先在「设置中心」配置 eval_judge 模型地址与模型名（本地无密钥服务如 Ollama/vLLM 可留空 API Key）。`;
    }
    if (cause.status === 422) {
      return `评测数据或参数校验未通过（422）：${cause.detail}${hintPart}`;
    }
    if (cause.status === 502) {
      return `付费裁判本次全部样本调用失败（502）：${cause.detail}${hintPart}\n请检查模型网关连通性、额度或稍后重试。`;
    }
  }
  return `LLM Judge 请求失败：${errorText(cause)}`;
}

function judgeWinnerLabel(winner: string | undefined): string {
  if (winner === "finetuned") return "微调胜";
  if (winner === "base") return "基座胜";
  if (winner === "tie") return "平局";
  return winner ? winner : "未知";
}

function computeWinRateText(report: EvaluationJudgeReport): string {
  const decided = report.wins.finetuned + report.wins.base + report.wins.tie;
  if (decided <= 0) return "—";
  return `${((report.wins.finetuned / decided) * 100).toFixed(1)}%`;
}

function formatConsistencyPercent(rate: number): string {
  const pct = rate * 100;
  const rounded = Number(pct.toFixed(1));
  return Number.isInteger(rounded) ? `${Math.round(pct)}%` : `${rounded.toFixed(1)}%`;
}

function MetricDirectionCard({ metric }: { metric: EvaluationMetricSummary }) {
  const meta = metricDirectionMeta(metric.key);
  const deltaCls =
    metric.improved === true
      ? "eval-compare-delta-ok"
      : metric.improved === false
        ? "eval-compare-delta-bad"
        : "eval-compare-delta-neutral";
  const badgeCls =
    metric.improved === true ? "badge ok" : metric.improved === false ? "badge bad" : "badge";

  return (
    <div className="eval-compare-card">
      <div className="eval-compare-card-head">
        <strong>{metric.label || meta.label}</strong>
        <span className={badgeCls}>{meta.directionLabel}</span>
      </div>
      <div className="eval-compare-card-values">
        <div>
          <div className="muted small">基座</div>
          <div>{fmtMetricValue(metric.base)}</div>
        </div>
        <div>
          <div className="muted small">微调后</div>
          <div>{fmtMetricValue(metric.finetuned)}</div>
        </div>
        <div>
          <div className="muted small">变化</div>
          <div className={deltaCls}>{fmtDeltaValue(metric.delta)}</div>
        </div>
      </div>
      <p className="muted small">{metric.explanation || meta.hint}</p>
    </div>
  );
}

function RankedSampleGroup({
  title,
  samples,
  positive,
}: {
  title: string;
  samples: EvaluationRankedSample[];
  positive: boolean;
}) {
  if (samples.length === 0) return null;
  const deltaCls = positive ? "eval-compare-delta-ok" : "eval-compare-delta-bad";
  return (
    <div className="eval-compare-samples">
      <h5>
        {title}（{samples.length} 条，按字符 F1 变化排序）
      </h5>
      {samples.map((sample) => (
        <details key={`${positive ? "up" : "down"}:${sample.index}`} className="eval-compare-sample-card">
          <summary>
            <span className="badge mono">#{sample.index + 1}</span>{" "}
            <span className={deltaCls}>
              F1 {sample.base_f1.toFixed(3)} → {sample.finetuned_f1.toFixed(3)} ({fmtDeltaValue(sample.delta_f1)})
            </span>{" "}
            <span className="muted small">{sample.prompt.slice(0, 72)}{sample.prompt.length > 72 ? "…" : ""}</span>
          </summary>
          <p className="small">
            <strong>提问：</strong>
            {sample.prompt}
          </p>
          {sample.gold ? (
            <p className="small muted">
              <strong>参考答案：</strong>
              {sample.gold}
            </p>
          ) : null}
          <div className="eval-compare-sample-answers">
            <div>
              <div className="muted small">基座回答（F1 {sample.base_f1.toFixed(3)}）</div>
              <pre className="playground-turn-body">{sample.base_answer || "（空回答）"}</pre>
            </div>
            <div>
              <div className="muted small">微调后回答（F1 {sample.finetuned_f1.toFixed(3)}）</div>
              <pre className="playground-turn-body">{sample.finetuned_answer || "（空回答）"}</pre>
            </div>
          </div>
        </details>
      ))}
    </div>
  );
}

function JudgeSampleCard({ item }: { item: EvaluationJudgeSampleResult }) {
  const isError = item.status !== "ok";
  return (
    <div className={`judge-result-item${isError ? " is-error" : ""}`}>
      <div className="judge-wins-row">
        <span className="badge mono">#{item.index + 1}</span>
        {isError ? (
          <span className="badge bad">
            <XCircleIcon size={13} /> 失败
          </span>
        ) : (
          <span className="badge ok">{judgeWinnerLabel(item.winner)}</span>
        )}
        <span className="judge-score-pill">基座 {formatJudgeScore(item.score_base)}</span>
        <span className="judge-score-pill">微调 {formatJudgeScore(item.score_finetuned)}</span>
        {item.swapped ? <span className="badge">盲测已交换</span> : null}
      </div>
      {item.reason ? <p className="small">{item.reason}</p> : null}
      {item.error ? <p className="small">{item.error}</p> : null}
    </div>
  );
}

function JudgeReportSection({ report }: { report: EvaluationJudgeReport }) {
  const winRate = computeWinRateText(report);
  const consistencyRate = report.position_consistency_rate;
  const hasConsistency =
    typeof consistencyRate === "number" && Number.isFinite(consistencyRate);
  const inconsistentCount = report.inconsistent_count ?? 0;
  const selfPrefWarning = report.self_preference_warning?.trim() || null;
  return (
    <div className="judge-panel">
      <div className="judge-wins-row">
        <span className={`pill ${report.failed_count > 0 && report.judged_count === 0 ? "failed" : "succeeded"}`}>
          {report.status}
        </span>
        <span className="chip">
          模型：<span className="mono">{report.provider} / {report.model || "—"}</span>
        </span>
        <span className="chip">已评 {report.judged_count} / 失败 {report.failed_count}</span>
        <span className="chip">微调胜率：<span className="mono">{winRate}</span></span>
        {hasConsistency ? (
          <span className="chip">
            位置一致率：<span className="mono">{formatConsistencyPercent(consistencyRate)}</span>
            {inconsistentCount > 0 ? `（不一致 ${inconsistentCount} 条）` : ""}
          </span>
        ) : null}
        <span className="badge ok">微调胜 {report.wins.finetuned}</span>
        <span className="badge">基座胜 {report.wins.base}</span>
        <span className="badge">平局 {report.wins.tie}</span>
      </div>
      {selfPrefWarning ? (
        <div className="eval-compare-warning" role="alert">
          <AlertTriangleIcon size={14} /> {selfPrefWarning}
        </div>
      ) : null}
      {report.stopped_reason ? (
        <div className="eval-compare-warning">
          <AlertTriangleIcon size={14} /> 提前停止原因：{report.stopped_reason}
        </div>
      ) : null}
      {report.results.length > 0 ? (
        <div className="judge-results-list">
          {report.results.map((item) => (
            <JudgeSampleCard key={`${item.index}:${item.status}`} item={item} />
          ))}
        </div>
      ) : null}
    </div>
  );
}

function JudgePlanConfirmBox(props: {
  plan: EvalJudgePlan;
  running: boolean;
  onConfirm: () => void;
  onCancel: () => void;
}) {
  const { plan, running, onConfirm, onCancel } = props;
  const ready = plan.configured && plan.sample_count > 0;
  return (
    <div className="judge-plan-box" role="region" aria-label="LLM Judge 费用预估确认">
      <div className="judge-header">
        <strong>
          <InfoIcon size={15} /> 费用预估与付费确认（本次尚未联网调用）
        </strong>
        <span className={ready ? "badge ok" : "badge warn"}>
          {ready ? "配置就绪" : "配置未就绪"}
        </span>
      </div>
      <div className="chips">
        <span className="chip">
          服务商：<span className="mono">{plan.provider || "—"}</span>
        </span>
        <span className="chip">
          模型：<span className="mono">{plan.model || "—"}</span>
        </span>
        <span className="chip">
          样本数：<span className="mono">{plan.sample_count} / {plan.total_available_samples}</span>
        </span>
        <span className="chip">
          预估 Token：输入 {plan.estimated_input_tokens} / 输出 {plan.estimated_output_tokens} / 合计{" "}
          {plan.estimated_total_tokens}
        </span>
        <span className="chip">{plan.blind ? "盲测乱序：开启" : "盲测乱序：关闭"}</span>
        {plan.dual_order ? <span className="chip">双向换序：开启</span> : null}
        {plan.estimated_calls !== undefined ? (
          <span className="chip">
            预计调用：<span className="mono">{plan.estimated_calls}</span> 次
          </span>
        ) : null}
      </div>
      {!plan.configured ? (
        <div className="eval-compare-warning">
          <AlertTriangleIcon size={14} /> 尚未配置有效的裁判模型槽位（eval_judge），请前往「设置中心」完成后再发起调用。
        </div>
      ) : !plan.has_api_key ? (
        <div className="eval-compare-summary small">
          <InfoIcon size={14} /> 当前裁判槽位未配置 API Key，将按无密钥本地服务（如 Ollama/vLLM）发起请求。
        </div>
      ) : null}
      {plan.sample_count <= 0 ? (
        <div className="eval-compare-warning">
          <AlertTriangleIcon size={14} /> 当前没有可供裁判评分的已对齐评测样本，请先完成基座 vs 微调评测。
        </div>
      ) : null}
      <div className="judge-controls">
        <button
          type="button"
          className="primary-btn"
          disabled={running || !ready}
          onClick={onConfirm}
        >
          {running ? "调用付费裁判中…" : "确认调用付费裁判"}
        </button>
        <button type="button" disabled={running} onClick={onCancel}>
          取消
        </button>
      </div>
    </div>
  );
}

/** M1-E 评测对比与解读面板：支持版本与长度选择、指标方向卡、进步/退化样本与两步付费 LLM Judge。 */
export function EvalComparePanel({
  name,
  token,
  simpleMode = false,
  evaluationSummary = null,
  evaluationJudge = null,
  onEvalStarted,
  onAuthError,
}: EvalComparePanelProps) {
  const [adapters, setAdapters] = useState<AdapterInfo[]>([]);
  const [selectedAdapter, setSelectedAdapter] = useState("");
  const [adaptersLoading, setAdaptersLoading] = useState(false);
  const [adaptersError, setAdaptersError] = useState<string | null>(null);
  const [maxNewTokens, setMaxNewTokens] = useState<number>(DEFAULT_MAX_NEW_TOKENS);
  const [evaluating, setEvaluating] = useState(false);
  const [evalFeedback, setEvalFeedback] = useState<FeedbackState | null>(null);

  const [judgeMaxSamplesInput, setJudgeMaxSamplesInput] = useState<string>(
    String(DEFAULT_JUDGE_MAX_SAMPLES),
  );
  const [judgeBlind, setJudgeBlind] = useState(true);
  const [judgeDualOrder, setJudgeDualOrder] = useState(false);
  const [judgePlan, setJudgePlan] = useState<EvalJudgePlan | null>(null);
  const [judgePlanning, setJudgePlanning] = useState(false);
  const [judgeRunning, setJudgeRunning] = useState(false);
  const [judgeError, setJudgeError] = useState<string | null>(null);
  const [judgeNotice, setJudgeNotice] = useState<string | null>(null);
  const [judgeReport, setJudgeReport] = useState<EvaluationJudgeReport | null>(evaluationJudge);

  const epochRef = useRef(0);
  const judgeBusyRef = useRef(false);
  const onAuthErrorRef = useRef(onAuthError);
  onAuthErrorRef.current = onAuthError;

  const loadAdapters = useCallback(
    async (epoch: number) => {
      setAdaptersLoading(true);
      setAdaptersError(null);
      try {
        const res = await fetchAdapters(name, token);
        if (epochRef.current !== epoch) return;
        setAdapters(res.adapters);
        setSelectedAdapter((prev) => {
          if (prev && res.adapters.some((item) => item.path === prev)) {
            return prev;
          }
          if (res.newest) return res.newest;
          return res.adapters[0]?.path ?? "";
        });
      } catch (cause) {
        if (epochRef.current !== epoch) return;
        forwardAuthError(cause, onAuthErrorRef.current);
        setAdaptersError(errorText(cause));
      } finally {
        if (epochRef.current === epoch) setAdaptersLoading(false);
      }
    },
    [name, token],
  );

  useEffect(() => {
    epochRef.current += 1;
    const epoch = epochRef.current;
    judgeBusyRef.current = false;
    setAdapters([]);
    setSelectedAdapter("");
    setAdaptersError(null);
    setEvalFeedback(null);
    setEvaluating(false);
    setJudgePlan(null);
    setJudgePlanning(false);
    setJudgeRunning(false);
    setJudgeError(null);
    setJudgeNotice(null);
    setJudgeReport(null);
    void loadAdapters(epoch);
    return () => {
      epochRef.current += 1;
    };
  }, [name, token, loadAdapters]);

  useEffect(() => {
    setJudgeReport(evaluationJudge);
  }, [evaluationJudge]);

  async function handleRunEval(): Promise<void> {
    if (evaluating) return;
    const epoch = epochRef.current;
    setEvaluating(true);
    setEvalFeedback(null);
    try {
      const result = await runEvaluation(
        name,
        token,
        newIdempotencyKey(),
        selectedAdapter || undefined,
        maxNewTokens,
      );
      if (epochRef.current !== epoch) return;
      const cliPart = !simpleMode && result.cli ? ` · 等价 CLI：${result.cli}` : "";
      setEvalFeedback({
        kind: "ok",
        text: `${result.replayed ? "复用已有评测任务" : "已提交评测任务"} ${result.job.id}（${result.job.status}），完成后将自动刷新结果${cliPart}`,
      });
      onEvalStarted?.(result.job);
    } catch (cause) {
      if (epochRef.current !== epoch) return;
      forwardAuthError(cause, onAuthErrorRef.current);
      setEvalFeedback({ kind: "error", text: formatEvalStartError(cause) });
    } finally {
      if (epochRef.current === epoch) setEvaluating(false);
    }
  }

  async function handlePlanJudge(): Promise<void> {
    if (judgeBusyRef.current) return;
    const epoch = epochRef.current;
    const clamped = parseJudgeSamplesInput(judgeMaxSamplesInput);
    setJudgeMaxSamplesInput(String(clamped));
    judgeBusyRef.current = true;
    setJudgePlanning(true);
    setJudgeError(null);
    setJudgeNotice(null);
    try {
      const plan = await planEvalJudge(name, token, {
        max_samples: clamped,
        blind: judgeBlind,
        dualOrder: judgeDualOrder,
      });
      if (epochRef.current !== epoch) return;
      setJudgePlan(plan);
    } catch (cause) {
      if (epochRef.current !== epoch) return;
      forwardAuthError(cause, onAuthErrorRef.current);
      setJudgePlan(null);
      setJudgeError(formatJudgeError(cause));
    } finally {
      if (epochRef.current === epoch) {
        judgeBusyRef.current = false;
        setJudgePlanning(false);
      }
    }
  }

  async function handleConfirmJudge(): Promise<void> {
    if (judgeBusyRef.current || !judgePlan) return;
    const epoch = epochRef.current;
    const clamped = parseJudgeSamplesInput(judgeMaxSamplesInput);
    setJudgeMaxSamplesInput(String(clamped));
    judgeBusyRef.current = true;
    setJudgeRunning(true);
    setJudgeError(null);
    setJudgeNotice(null);
    try {
      const res = await runEvalJudge(
        name,
        token,
        { max_samples: clamped, blind: judgeBlind, dualOrder: judgeDualOrder },
        newIdempotencyKey(),
      );
      if (epochRef.current !== epoch) return;
      setJudgePlan(null);
      if (res.report) {
        setJudgeReport(res.report);
      }
      setJudgeNotice(
        `${res.replayed ? "已复用裁判结果" : "裁判评分完成"}：已评 ${res.judged_count} 条，失败 ${res.failed_count} 条。`,
      );
    } catch (cause) {
      if (epochRef.current !== epoch) return;
      forwardAuthError(cause, onAuthErrorRef.current);
      setJudgeError(formatJudgeError(cause));
    } finally {
      if (epochRef.current === epoch) {
        judgeBusyRef.current = false;
        setJudgeRunning(false);
      }
    }
  }

  const metricsList = evaluationSummary ? Object.values(evaluationSummary.metrics) : [];
  const lowSampleWarning =
    evaluationSummary?.low_sample_warning ??
    (evaluationSummary && evaluationSummary.sample_count > 0 && evaluationSummary.sample_count < LOW_SAMPLE_THRESHOLD
      ? `当前评测样本量仅 ${evaluationSummary.sample_count} 条（建议不少于 ${LOW_SAMPLE_THRESHOLD} 条），指标波动可能较大。`
      : null);

  return (
    <div className="eval-compare-panel">
      <div className="eval-compare-header">
        <h4>评测版本与指标解读</h4>
        <div className="eval-compare-controls">
          <label className="inline-param">
            <span className="muted small">权重版本</span>
            <select
              value={selectedAdapter}
              onChange={(event) => setSelectedAdapter(event.target.value)}
              disabled={evaluating || adaptersLoading}
            >
              <option value="">默认最新微调权重</option>
              {adapters.map((item) => (
                <option key={item.path} value={item.path}>
                  {item.exp_id || item.name}
                </option>
              ))}
            </select>
          </label>
          <label className="inline-param">
            <span className="muted small">生成上限</span>
            <select
              value={maxNewTokens}
              onChange={(event) => setMaxNewTokens(Number(event.target.value))}
              disabled={evaluating}
            >
              {MAX_NEW_TOKEN_OPTIONS.map((val) => (
                <option key={val} value={val}>
                  {val} tokens
                </option>
              ))}
            </select>
          </label>
          <button
            type="button"
            disabled={adaptersLoading}
            onClick={() => void loadAdapters(epochRef.current)}
            title="刷新可用权重列表"
          >
            <RefreshIcon size={14} /> 刷新版本
          </button>
          <button
            type="button"
            className="primary-btn"
            disabled={evaluating}
            onClick={() => void handleRunEval()}
          >
            <PlayIcon size={14} /> {evaluating ? "提交评测中…" : "运行评测（基座 vs 微调）"}
          </button>
        </div>
      </div>

      {adaptersError ? (
        <div className="notice error" role="alert">
          读取权重版本列表失败：{adaptersError}
        </div>
      ) : null}

      {evalFeedback ? (
        evalFeedback.kind === "error" ? (
          <div className="notice error eval-feedback" role="alert">
            {evalFeedback.text}
          </div>
        ) : (
          <p className="banner ok-banner eval-feedback">
            <CheckCircleIcon size={14} /> {evalFeedback.text}
          </p>
        )
      ) : null}

      {evaluationSummary ? (
        <>
          {evaluationSummary.summary ? (
            <p className="eval-compare-summary">{evaluationSummary.summary}</p>
          ) : null}
          {lowSampleWarning ? (
            <div className="eval-compare-warning">
              <AlertTriangleIcon size={14} /> {lowSampleWarning}
            </div>
          ) : null}
          {evaluationSummary.misaligned_count > 0 ? (
            <div className="eval-compare-warning">
              <AlertTriangleIcon size={14} /> 检测到 {evaluationSummary.misaligned_count} 条基座与微调样本未逐条对齐，排名仅覆盖已对齐样本。
            </div>
          ) : null}
          {metricsList.length > 0 ? (
            <div className="eval-compare-grid">
              {metricsList.map((metric) => (
                <MetricDirectionCard key={metric.key} metric={metric} />
              ))}
            </div>
          ) : null}
          <RankedSampleGroup
            title="进步最明显样本"
            samples={evaluationSummary.improved_samples}
            positive={true}
          />
          <RankedSampleGroup
            title="退化需关注样本"
            samples={evaluationSummary.regressed_samples}
            positive={false}
          />
        </>
      ) : null}

      <div className="judge-panel">
        <div className="judge-header">
          <h4>
            <SparklesIcon size={15} /> 平台侧 LLM Judge 自动盲测评分（两步确认）
          </h4>
          <div className="judge-controls">
            <label className="inline-param">
              <span className="muted small">最大样本数（1–50）</span>
              <input
                type="number"
                min={MIN_JUDGE_SAMPLES}
                max={MAX_JUDGE_SAMPLES}
                value={judgeMaxSamplesInput}
                disabled={judgePlanning || judgeRunning}
                onChange={(event) => {
                  setJudgeMaxSamplesInput(event.target.value);
                  setJudgePlan(null);
                }}
                onBlur={() => {
                  setJudgeMaxSamplesInput(String(parseJudgeSamplesInput(judgeMaxSamplesInput)));
                }}
              />
            </label>
            <label className="inline-param">
              <input
                type="checkbox"
                checked={judgeBlind}
                disabled={judgePlanning || judgeRunning}
                onChange={(event) => {
                  setJudgeBlind(event.target.checked);
                  setJudgePlan(null);
                }}
              />
              <span className="small">盲测打乱顺序</span>
            </label>
            <label className="inline-param">
              <input
                type="checkbox"
                checked={judgeDualOrder}
                disabled={judgePlanning || judgeRunning}
                onChange={(event) => {
                  setJudgeDualOrder(event.target.checked);
                  setJudgePlan(null);
                }}
              />
              <span className="small">双向换序防位置偏见（2× 费用）</span>
            </label>
            <button
              type="button"
              disabled={judgePlanning || judgeRunning}
              onClick={() => void handlePlanJudge()}
            >
              {judgePlanning ? "预估中…" : "预估裁判费用"}
            </button>
          </div>
        </div>
        <p className="muted small">
          调用前会先执行零费用预估（dry_run）；仅在你显式点击「确认调用付费裁判」后才会发送请求。
        </p>

        {judgeError ? (
          <div className="notice error" role="alert">
            {judgeError}
          </div>
        ) : null}
        {judgeNotice ? (
          <p className="banner ok-banner">
            <CheckCircleIcon size={14} /> {judgeNotice}
          </p>
        ) : null}

        {judgePlan ? (
          <JudgePlanConfirmBox
            plan={judgePlan}
            running={judgeRunning}
            onConfirm={() => void handleConfirmJudge()}
            onCancel={() => setJudgePlan(null)}
          />
        ) : null}

        {judgeReport ? <JudgeReportSection report={judgeReport} /> : null}
      </div>
    </div>
  );
}
