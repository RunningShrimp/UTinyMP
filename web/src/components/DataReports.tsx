/** 数据与报告面板（GUI v2）：数据版本 / 重叠审计 / 评测对比三卡。
 *  设计依据 docs/design-system/ftflow-console/pages/reports.md——
 *  结论字先行，报告缺失显示「未评测/未审计」不造数字。 */

import { useCallback, useEffect, useState } from "react";
import {
  fetchDatasetVersions,
  fetchReports,
  runLeakageAudit,
  type DatasetVersion,
  type EvaluationReport,
  type LeakageReport,
} from "../lib/api";

function fmt(value: number | null): string {
  return value === null ? "—" : String(value);
}

export function DataReports({ name, token, tick }: { name: string; token: string; tick: number }) {
  const [versions, setVersions] = useState<DatasetVersion[]>([]);
  const [current, setCurrent] = useState<string | null>(null);
  const [leakage, setLeakage] = useState<LeakageReport | null>(null);
  const [evaluation, setEvaluation] = useState<EvaluationReport | null>(null);
  const [auditing, setAuditing] = useState(false);
  const [note, setNote] = useState<string | null>(null);

  const reload = useCallback(async () => {
    const [versionData, reports] = await Promise.all([
      fetchDatasetVersions(name, token),
      fetchReports(name, token),
    ]);
    setVersions(versionData.versions);
    setCurrent(versionData.current);
    setLeakage(reports.leakage);
    setEvaluation(reports.evaluation);
  }, [name, token]);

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
      setNote(`审计失败：${cause instanceof Error ? cause.message : String(cause)}`);
    } finally {
      setAuditing(false);
    }
  }, [name, token, reload]);

  return (
    <>
      <section className="card">
        <h3>数据与报告</h3>
        <div className="report-grid">
          <div className="report-block">
            <h4>数据版本</h4>
            {versions.length === 0 ? (
              <p className="muted">还没有数据版本。</p>
            ) : (
              <table>
                <thead>
                  <tr>
                    <th>版本</th>
                    <th>split</th>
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

          <div className="report-block">
            <h4>评测对比</h4>
            {evaluation === null || evaluation.finetuned === null ? (
              <p className="muted">
                未评测。等价 CLI：
                <code className="cli">ftflow eval {name}</code>
              </p>
            ) : (
              <table>
                <thead>
                  <tr>
                    <th></th>
                    <th>loss</th>
                    <th>ppl</th>
                    <th>char_f1</th>
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <td className="muted">base</td>
                    <td className="mono num">{fmt(evaluation.base.loss)}</td>
                    <td className="mono num">{fmt(evaluation.base.ppl)}</td>
                    <td className="mono num">{fmt(evaluation.base.char_f1)}</td>
                  </tr>
                  <tr>
                    <td className="muted">finetuned</td>
                    <td className="mono num">{fmt(evaluation.finetuned.loss)}</td>
                    <td className="mono num">{fmt(evaluation.finetuned.ppl)}</td>
                    <td className="mono num">{fmt(evaluation.finetuned.char_f1)}</td>
                  </tr>
                  <tr>
                    <td className="muted">delta</td>
                    <td className="mono num accent">{fmt(evaluation.delta?.loss ?? null)}</td>
                    <td className="muted">—</td>
                    <td className="mono num accent">{fmt(evaluation.delta?.char_f1 ?? null)}</td>
                  </tr>
                </tbody>
              </table>
            )}
          </div>
        </div>
        {note ? <p className="banner">{note}</p> : null}
      </section>
    </>
  );
}
