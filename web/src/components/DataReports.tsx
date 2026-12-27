/** 数据与报告面板（GUI v2）：数据版本 / 重叠审计 / 评测对比三卡 + 同题问答对比。
 *  设计依据 docs/design-system/ftflow-console/pages/reports.md——
 *  结论字先行，报告缺失显示「未评测/未审计」不造数字。 */

import { useCallback, useEffect, useRef, useState } from "react";
import {
  ApiError,
  EXIT_CODE_CONCURRENT,
  EXIT_CODE_LEAK,
  errorText,
  fetchDatasetVersions,
  fetchReports,
  newIdempotencyKey,
  runEvaluation,
  runLeakageAudit,
  type DatasetVersion,
  type EvaluationJudgeReport,
  type EvaluationReport,
  type EvaluationSample,
  type EvaluationSide,
  type EvaluationSummary,
  type Job,
  type LeakageReport,
} from "../lib/api";
import { EvalComparePanel } from "./EvalComparePanel";

const MAX_COMPARE_SAMPLES = 5;

type DataReportsProps = {
  name: string;
  token: string;
  tick: number;
  /** 简洁模式下弱化 CLI 术语。 */
  simpleMode?: boolean;
  /** all=完整三卡；data=仅数据版本与重叠审计；eval=仅评测对比与同题问答表。 */
  view?: "all" | "data" | "eval";
  /** 评测任务（202）提交后通知父级立即刷新任务列表并启动终态轮询。 */
  onEvalStarted?: (job: Job) => void;
  /** 401 鉴权失败时向上通知控制面更新令牌提示。 */
  onAuthError?: (error: unknown) => void;
};

type EvalFeedback = {
  kind: "ok" | "error";
  text: string;
};

type SamplePair = {
  prompt: string;
  gold: string;
  baseAnswer: string;
  tunedAnswer: string;
  baseF1: number | null;
  tunedF1: number | null;
  deltaF1: number | null;
};

function fmt(value: number | null): string {
  return value === null ? "—" : String(value);
}

function fmtF1Delta(baseF1: number | null, tunedF1: number | null, delta: number | null): {
  text: string;
  cls: string;
} {
  if (baseF1 === null && tunedF1 === null) return { text: "—", cls: "muted" };
  const left = baseF1 === null ? "—" : baseF1.toFixed(3);
  const right = tunedF1 === null ? "—" : tunedF1.toFixed(3);
  if (delta === null) return { text: `${left} → ${right}`, cls: "muted" };
  const sign = delta > 0 ? "+" : "";
  const cls = delta > 0 ? "qa-delta-up" : delta < 0 ? "qa-delta-down" : "muted";
  return { text: `${left} → ${right} (${sign}${delta.toFixed(3)})`, cls };
}

function pairSamples(base: EvaluationSide, finetuned: EvaluationSide): SamplePair[] {
  const baseRows: EvaluationSample[] = base.samples ?? [];
  const tunedRows: EvaluationSample[] = finetuned.samples ?? [];
  const count = Math.min(MAX_COMPARE_SAMPLES, Math.max(baseRows.length, tunedRows.length));
  const pairs: SamplePair[] = [];
  for (let i = 0; i < count; i += 1) {
    const baseItem = baseRows[i];
    const tunedItem =
      tunedRows[i] && (!baseItem || tunedRows[i].prompt === baseItem.prompt)
        ? tunedRows[i]
        : baseItem
          ? tunedRows.find((row) => row.prompt === baseItem.prompt) ?? tunedRows[i]
          : tunedRows[i];
    const prompt = tunedItem?.prompt ?? baseItem?.prompt ?? "";
    if (!prompt) continue;
    const baseF1 = baseItem?.f1 ?? null;
    const tunedF1 = tunedItem?.f1 ?? null;
    const deltaF1 = baseF1 !== null && tunedF1 !== null ? tunedF1 - baseF1 : null;
    pairs.push({
      prompt,
      gold: tunedItem?.gold ?? baseItem?.gold ?? "—",
      baseAnswer: baseItem?.answer ?? "—",
      tunedAnswer: tunedItem?.answer ?? "—",
      baseF1,
      tunedF1,
      deltaF1,
    });
  }
  return pairs;
}

function SampleComparisonTable({
  base,
  finetuned,
}: {
  base: EvaluationSide;
  finetuned: EvaluationSide;
}) {
  const pairs = pairSamples(base, finetuned);
  if (pairs.length === 0) return null;
  return (
    <div className="qa-compare">
      <h4>基座 vs 微调同题问答对比（前 {pairs.length} 条）</h4>
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th>提问</th>
              <th>参考答案</th>
              <th>基座回答</th>
              <th>微调后回答</th>
              <th className="num">字符 F1 变化</th>
            </tr>
          </thead>
          <tbody>
            {pairs.map((pair, idx) => {
              const delta = fmtF1Delta(pair.baseF1, pair.tunedF1, pair.deltaF1);
              return (
                <tr key={`${idx}:${pair.prompt.slice(0, 32)}`}>
                  <td className="qa-cell">{pair.prompt}</td>
                  <td className="qa-cell muted">{pair.gold}</td>
                  <td className="qa-cell">{pair.baseAnswer}</td>
                  <td className="qa-cell">{pair.tunedAnswer}</td>
                  <td className={`mono num ${delta.cls}`}>{delta.text}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function formatEvalError(cause: unknown): string {
  if (cause instanceof ApiError) {
    const hintPart = cause.hint ? `\n提示：${cause.hint}` : "";
    if (cause.code === EXIT_CODE_LEAK) {
      return `评测前防泄漏门禁未通过（码 11）：${cause.detail}${hintPart}\n请先在第 1 步完成「构建数据」，并修复训练集与测试集重叠或缺失分片后再运行评测。`;
    }
    if (cause.code === EXIT_CODE_CONCURRENT) {
      return `当前 GPU 或工程正被其它任务占用（码 17）：${cause.detail}${hintPart}\n请等待训练结束或先停止在线试聊后再运行评测。`;
    }
    if (cause.status === 409) {
      return `当前无法启动评测（409）：${cause.detail}${hintPart}\n请确认数据已构建且无重叠，并且没有其它任务占用显存。`;
    }
    return `运行评测失败：${errorText(cause)}`;
  }
  return `运行评测失败：${errorText(cause)}`;
}

export function DataReports({
  name,
  token,
  tick,
  simpleMode = false,
  view = "all",
  onEvalStarted,
  onAuthError,
}: DataReportsProps) {
  const [versions, setVersions] = useState<DatasetVersion[]>([]);
  const [current, setCurrent] = useState<string | null>(null);
  const [leakage, setLeakage] = useState<LeakageReport | null>(null);
  const [evaluation, setEvaluation] = useState<EvaluationReport | null>(null);
  const [evaluationSummary, setEvaluationSummary] = useState<EvaluationSummary | null>(null);
  const [evaluationJudge, setEvaluationJudge] = useState<EvaluationJudgeReport | null>(null);
  const [auditing, setAuditing] = useState(false);
  const [evaluating, setEvaluating] = useState(false);
  const [note, setNote] = useState<string | null>(null);
  const [evalFeedback, setEvalFeedback] = useState<EvalFeedback | null>(null);
  const loadEpochRef = useRef(0);
  const projectEpochRef = useRef(0);
  const onAuthErrorRef = useRef(onAuthError);
  onAuthErrorRef.current = onAuthError;

  const showData = view === "all" || view === "data";
  const showEval = view === "all" || view === "eval";

  const reload = useCallback(async () => {
    const epoch = (loadEpochRef.current += 1);
    if (showData) {
      const [versionData, reports] = await Promise.all([
        fetchDatasetVersions(name, token),
        fetchReports(name, token),
      ]);
      if (loadEpochRef.current !== epoch) return;
      setVersions(versionData.versions);
      setCurrent(versionData.current);
      setLeakage(reports.leakage);
      setEvaluation(reports.evaluation);
      setEvaluationSummary(reports.evaluation_summary ?? null);
      setEvaluationJudge(reports.evaluation_judge ?? null);
      return;
    }
    const reports = await fetchReports(name, token);
    if (loadEpochRef.current !== epoch) return;
    setLeakage(reports.leakage);
    setEvaluation(reports.evaluation);
    setEvaluationSummary(reports.evaluation_summary ?? null);
    setEvaluationJudge(reports.evaluation_judge ?? null);
  }, [name, token, showData]);

  useEffect(() => {
    projectEpochRef.current += 1;
    loadEpochRef.current += 1;
    setVersions([]);
    setCurrent(null);
    setLeakage(null);
    setEvaluation(null);
    setEvaluationSummary(null);
    setEvaluationJudge(null);
    setAuditing(false);
    setEvaluating(false);
    setNote(null);
    setEvalFeedback(null);
    return () => {
      projectEpochRef.current += 1;
      loadEpochRef.current += 1;
    };
  }, [name]);

  useEffect(() => {
    let alive = true;
    void reload().catch((cause: unknown) => {
      if (!alive) return;
      if (cause instanceof ApiError && cause.status === 401) {
        onAuthErrorRef.current?.(cause);
      }
      setNote("数据与报告读取失败，稍后重试");
    });
    return () => {
      alive = false;
    };
  }, [reload, tick]);

  const runAudit = useCallback(async () => {
    const projectEpoch = projectEpochRef.current;
    setAuditing(true);
    setNote(null);
    try {
      await runLeakageAudit(name, token);
      if (projectEpochRef.current !== projectEpoch) return;
      await reload();
      if (projectEpochRef.current !== projectEpoch) return;
      setNote("审计完成：reports/leakage.json 已更新");
    } catch (cause) {
      if (projectEpochRef.current !== projectEpoch) return;
      if (cause instanceof ApiError && cause.status === 401) {
        onAuthErrorRef.current?.(cause);
      }
      await reload().catch((reloadErr: unknown) => {
        if (
          projectEpochRef.current === projectEpoch &&
          reloadErr instanceof ApiError &&
          reloadErr.status === 401
        ) {
          onAuthErrorRef.current?.(reloadErr);
        }
        // 忽略非 401 二次拉取失败，优先保留主错误
      });
      if (projectEpochRef.current !== projectEpoch) return;
      if (cause instanceof ApiError && cause.code === EXIT_CODE_LEAK) {
        const hintPart = cause.hint ? `（提示：${cause.hint}）` : "";
        setNote(`防泄漏审计未通过（码 11）：${cause.detail}${hintPart}`);
      } else {
        setNote(`审计失败：${errorText(cause)}`);
      }
    } finally {
      if (projectEpochRef.current === projectEpoch) setAuditing(false);
    }
  }, [name, token, reload]);

  const handleRunEval = useCallback(async () => {
    const projectEpoch = projectEpochRef.current;
    setEvaluating(true);
    setEvalFeedback(null);
    try {
      const result = await runEvaluation(name, token, newIdempotencyKey());
      if (projectEpochRef.current !== projectEpoch) return;
      const cliPart = !simpleMode && result.cli ? ` · 等价 CLI：${result.cli}` : "";
      setEvalFeedback({
        kind: "ok",
        text: `${result.replayed ? "复用已有评测任务" : "已提交评测任务"} ${result.job.id}（${result.job.status}），完成后将自动刷新评测对比表${cliPart}`,
      });
      onEvalStarted?.(result.job);
    } catch (cause) {
      if (projectEpochRef.current !== projectEpoch) return;
      if (cause instanceof ApiError && cause.status === 401) {
        onAuthErrorRef.current?.(cause);
      }
      setEvalFeedback({
        kind: "error",
        text: formatEvalError(cause),
      });
    } finally {
      if (projectEpochRef.current === projectEpoch) setEvaluating(false);
    }
  }, [name, token, simpleMode, onEvalStarted]);

  const title =
    view === "data" ? "数据版本与防泄漏体检" : view === "eval" ? "评测对比与结论" : "数据与报告";

  return (
    <section className="card">
      <div className="panel-head">
        <h3>{title}</h3>
        <span className="spacer" />
        {view === "all" ? (
          <button
            type="button"
            className="primary-btn"
            onClick={() => void handleRunEval()}
            disabled={evaluating}
          >
            {evaluating ? "提交评测中…" : "运行评测（基座 vs 微调）"}
          </button>
        ) : null}
      </div>
      {showEval && evalFeedback ? (
        evalFeedback.kind === "error" ? (
          <div className="notice error eval-feedback">{evalFeedback.text}</div>
        ) : (
          <p className="banner ok-banner eval-feedback">{evalFeedback.text}</p>
        )
      ) : null}
      <div className="report-grid">
        {showData ? (
          <>
            <div className="report-block">
              <h4>数据版本</h4>
              {versions.length === 0 ? (
                <p className="muted">还没有数据版本，先构建一次数据。</p>
              ) : (
                <table>
                  <thead>
                    <tr>
                      <th>版本</th>
                      <th>切分比例</th>
                    </tr>
                  </thead>
                  <tbody>
                    {versions.map((row) => (
                      <tr key={row.version}>
                        <td className="mono">
                          {row.version}
                          {row.version === current ? (
                            <span className="badge ok">current</span>
                          ) : null}
                        </td>
                        <td className="muted">
                          {row.split
                            ? `${row.split.strategy ?? "random"} · train ${
                                row.split.ratios.train ?? "—"
                              } / valid ${row.split.ratios.valid ?? "—"} / test ${
                                row.split.ratios.test ?? "—"
                              }`
                            : "—"}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </div>

            <div className="report-block">
              <h4>重叠审计（R2）</h4>
              {leakage === null ? (
                <>
                  <p className="muted">未审计。</p>
                  <button onClick={() => void runAudit()} disabled={auditing}>
                    {auditing ? "审计中…" : "运行审计"}
                  </button>
                </>
              ) : (
                <>
                  <p>
                    <span className={`pill ${leakage.ok ? "succeeded" : "failed"}`}>
                      {leakage.ok ? "无重叠" : `重叠 ${leakage.overlaps.length} 处`}
                    </span>
                  </p>
                  {leakage.missing_splits.length > 0 ? (
                    <p className="muted small">缺少分片：{leakage.missing_splits.join("、")}</p>
                  ) : null}
                  {leakage.reasons.length > 0 ? (
                    <ul className="muted small">
                      {leakage.reasons.map((reason) => (
                        <li key={reason}>{reason}</li>
                      ))}
                    </ul>
                  ) : null}
                  <button onClick={() => void runAudit()} disabled={auditing}>
                    {auditing ? "审计中…" : "重新审计"}
                  </button>
                </>
              )}
            </div>
          </>
        ) : null}

        {showEval ? (
          <div className="report-block">
            <h4>评测对比</h4>
            {evaluation === null || evaluation.finetuned === null ? (
              <p className="muted">
                {simpleMode ? (
                  "训练完成后运行评测，即可在这里对比基座与微调后的问答效果。"
                ) : (
                  <>
                    未评测。等价 CLI：
                    <code className="cli">ftflow eval {name}</code>
                  </>
                )}
              </p>
            ) : (
              <table>
                <thead>
                  <tr>
                    <th></th>
                    <th className="num">loss</th>
                    <th className="num">ppl</th>
                    <th className="num">char_f1</th>
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <td className="muted">基座</td>
                    <td className="mono num">{fmt(evaluation.base.loss)}</td>
                    <td className="mono num">{fmt(evaluation.base.ppl)}</td>
                    <td className="mono num">{fmt(evaluation.base.char_f1)}</td>
                  </tr>
                  <tr>
                    <td className="muted">微调后</td>
                    <td className="mono num">{fmt(evaluation.finetuned.loss)}</td>
                    <td className="mono num">{fmt(evaluation.finetuned.ppl)}</td>
                    <td className="mono num">{fmt(evaluation.finetuned.char_f1)}</td>
                  </tr>
                  <tr>
                    <td className="muted">变化</td>
                    <td className="mono num accent">{fmt(evaluation.delta?.loss ?? null)}</td>
                    <td className="muted num">—</td>
                    <td className="mono num accent">{fmt(evaluation.delta?.char_f1 ?? null)}</td>
                  </tr>
                </tbody>
              </table>
            )}
          </div>
        ) : null}
      </div>

      {showEval && evaluation !== null && evaluation.finetuned !== null ? (
        <SampleComparisonTable base={evaluation.base} finetuned={evaluation.finetuned} />
      ) : null}

      {showEval ? (
        <EvalComparePanel
          name={name}
          token={token}
          simpleMode={simpleMode}
          evaluationSummary={evaluationSummary}
          evaluationJudge={evaluationJudge}
          onEvalStarted={onEvalStarted}
          onAuthError={onAuthError}
        />
      ) : null}

      {note ? <p className="banner">{note}</p> : null}
    </section>
  );
}
