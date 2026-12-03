/** 数据与报告面板（GUI v2）：数据版本 / 重叠审计 / 评测对比三卡 + 同题问答对比。
 *  设计依据 docs/design-system/ftflow-console/pages/reports.md——
 *  结论字先行，报告缺失显示「未评测/未审计」不造数字。 */

import { useCallback, useEffect, useState } from "react";
import {
  errorText,
  fetchDatasetVersions,
  fetchReports,
  runLeakageAudit,
  type DatasetVersion,
  type EvaluationReport,
  type EvaluationSample,
  type EvaluationSide,
  type LeakageReport,
} from "../lib/api";

const MAX_COMPARE_SAMPLES = 5;

type DataReportsProps = {
  name: string;
  token: string;
  tick: number;
  /** 简洁模式下弱化 CLI 术语。 */
  simpleMode?: boolean;
  /** all=完整三卡；data=仅数据版本与重叠审计；eval=仅评测对比与同题问答表。 */
  view?: "all" | "data" | "eval";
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

export function DataReports({
  name,
  token,
  tick,
  simpleMode = false,
  view = "all",
}: DataReportsProps) {
  const [versions, setVersions] = useState<DatasetVersion[]>([]);
  const [current, setCurrent] = useState<string | null>(null);
  const [leakage, setLeakage] = useState<LeakageReport | null>(null);
  const [evaluation, setEvaluation] = useState<EvaluationReport | null>(null);
  const [auditing, setAuditing] = useState(false);
  const [note, setNote] = useState<string | null>(null);

  const showData = view === "all" || view === "data";
  const showEval = view === "all" || view === "eval";

  const reload = useCallback(async () => {
    if (showData) {
      const [versionData, reports] = await Promise.all([
        fetchDatasetVersions(name, token),
        fetchReports(name, token),
      ]);
      setVersions(versionData.versions);
      setCurrent(versionData.current);
      setLeakage(reports.leakage);
      setEvaluation(reports.evaluation);
      return;
    }
    const reports = await fetchReports(name, token);
    setLeakage(reports.leakage);
    setEvaluation(reports.evaluation);
  }, [name, token, showData]);

  useEffect(() => {
    let alive = true;
    void reload().catch(() => {
      if (alive) setNote("数据与报告读取失败，稍后重试");
    });
    return () => {
      alive = false;
    };
  }, [reload, tick]);

  const runAudit = useCallback(async () => {
    setAuditing(true);
    setNote(null);
    try {
      await runLeakageAudit(name, token);
      await reload();
      setNote("审计完成：reports/leakage.json 已更新");
    } catch (cause) {
      setNote(`审计失败：${errorText(cause)}`);
    } finally {
      setAuditing(false);
    }
  }, [name, token, reload]);

  const title =
    view === "data" ? "数据版本与防泄漏体检" : view === "eval" ? "评测对比与结论" : "数据与报告";

  return (
    <section className="card">
      <h3>{title}</h3>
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

      {note ? <p className="banner">{note}</p> : null}
    </section>
  );
}
