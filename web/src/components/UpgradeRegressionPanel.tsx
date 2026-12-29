import { useEffect, useRef, useState } from "react";
import { ApiError, asObject, errorText, newIdempotencyKey, readString, type JsonObject } from "../lib/api/client";
import {
  compareModelUpgrade,
  getUpgradeReport,
  listUpgradeReports,
  planModelUpgrade,
  type EvalSnapshotInput,
  type UpgradeModelSource,
  type UpgradePlanResponse,
  type UpgradePrimaryMetric,
  type UpgradeReportResponse,
  type UpgradeReportSummary,
  type UpgradeVerdict,
} from "../lib/api/v2_ops";

export type UpgradeRegressionPanelProps = {
  name: string;
  token: string;
  onDataChanged?: () => void;
  onAuthError?: (caught: unknown) => void;
};

const VERDICT_META: Record<UpgradeVerdict, { cls: string; label: string }> = {
  use_new_base_directly: { cls: "badge ok", label: "可直接切换新基座" },
  upgrade_and_finetune: { cls: "badge ok", label: "建议升级并重训" },
  need_new_finetune: { cls: "badge warn", label: "需基于新基座微调" },
  keep_old: { cls: "badge warn", label: "建议保留旧微调" },
  inconclusive: { cls: "badge bad", label: "结论待定" },
};

function forwardAuthError(caught: unknown, onAuthError?: (err: unknown) => void): void {
  if (caught instanceof ApiError && caught.status === 401) {
    onAuthError?.(caught);
  }
}

function parseSnapshotJson(raw: string, label: string): EvalSnapshotInput {
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch {
    throw new Error(`${label} 不是合法 JSON`);
  }
  const obj = asObject(parsed);
  if (!obj) throw new Error(`${label} 必须是 JSON 对象`);
  const snapLabel = readString(obj, "label")?.trim();
  const modelId = readString(obj, "model_id")?.trim();
  if (!snapLabel || !modelId) {
    throw new Error(`${label} 需包含非空 label 与 model_id`);
  }
  const metricsObj = asObject(obj.metrics);
  if (!metricsObj) throw new Error(`${label}.metrics 必须是 JSON 对象`);
  const metrics: Record<string, number> = {};
  for (const [key, val] of Object.entries(metricsObj)) {
    if (typeof val !== "number" || !Number.isFinite(val)) {
      throw new Error(`${label}.metrics.${key} 必须是有限数字`);
    }
    metrics[key] = val;
  }
  const samplesRaw = obj.samples;
  let samples: JsonObject[] | undefined;
  if (samplesRaw !== undefined) {
    if (!Array.isArray(samplesRaw)) {
      throw new Error(`${label}.samples 必须是数组`);
    }
    samples = samplesRaw.map((row, idx) => {
      const plain = asObject(row);
      if (!plain) throw new Error(`${label}.samples[${idx}] 必须是对象`);
      return plain;
    });
  }
  const rawExpId = obj.exp_id;
  let expId: string | undefined;
  if (rawExpId !== undefined && rawExpId !== null) {
    if (typeof rawExpId !== "string" || !rawExpId.trim()) {
      throw new Error(`${label}.exp_id 必须是非空字符串`);
    }
    expId = rawExpId.trim();
  }
  const result: EvalSnapshotInput = { label: snapLabel, model_id: modelId, metrics };
  if (expId) result.exp_id = expId;
  if (samples) result.samples = samples;
  return result;
}

function fmtNum(value: number | null): string {
  if (value === null || !Number.isFinite(value)) return "—";
  return Number.isInteger(value) ? String(value) : value.toFixed(4);
}

function fmtSigned(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  return `${value > 0 ? "+" : ""}${value.toFixed(4)}`;
}

function PlanView({ plan }: { plan: UpgradePlanResponse }) {
  const test = plan.frozen_test;
  const vram = plan.vram_fit;
  return (
    <section className="notice" aria-label="基座换代规划结果">
      <div className="row-actions">
        <strong>只读升级规划</strong>
        <span className={test.present ? "badge ok" : "badge bad"}>
          {test.present ? "冻结 test.jsonl 就绪" : "缺少 test.jsonl"}
        </span>
        {vram.fits !== null ? (
          <span className={vram.fits ? "badge ok" : "badge warn"}>
            {vram.fits ? "显存预算可容纳" : "显存超出预算"}
          </span>
        ) : null}
      </div>
      <dl className="kv small">
        <dt>模型对比</dt>
        <dd className="mono">
          {plan.current_model.id} → {plan.new_model.id}
        </dd>
        <dt>冻结测试集 SHA-256</dt>
        <dd className="mono">{test.sha256 ?? "无"}</dd>
        <dt>测试集规模</dt>
        <dd className="mono">
          {test.rows} 行 / {test.bytes} 字节
          {test.dataset_version ? `（版本 ${test.dataset_version}）` : ""}
        </dd>
        <dt>显存估算</dt>
        <dd className="mono">
          {vram.estimated_gb} GB
          {vram.budget_gb !== null ? ` / 预算 ${vram.budget_gb} GB（${vram.target}）` : ""}
          {vram.recommended_method ? ` · 建议 ${vram.recommended_method}` : ""}
        </dd>
      </dl>
      {plan.migration_warnings.length > 0 ? (
        <ul className={plan.migration_warnings.some((w) => w.severity === "warning") ? "errors small" : "small muted"}>
          {plan.migration_warnings.map((item) => (
            <li key={`${item.code}-${item.message}`}>
              [{item.severity}] {item.message}
            </li>
          ))}
        </ul>
      ) : null}
      <h4>三步隔离执行计划</h4>
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th className="num">步骤</th>
              <th>动作</th>
              <th>模型</th>
              <th>隔离输出目录</th>
            </tr>
          </thead>
          <tbody>
            {plan.steps.map((step) => (
              <tr key={step.id}>
                <td className="num mono">{step.step}</td>
                <td>
                  {step.title}
                  {step.condition ? <div className="muted small">{step.condition}</div> : null}
                </td>
                <td className="mono small">{step.model_id}</td>
                <td className="mono small">{step.output_dir}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function ReportView({ report }: { report: UpgradeReportResponse }) {
  const verdictMeta = VERDICT_META[report.verdict];
  const sc = report.sample_comparison;
  const deltaEntries = Object.entries(report.metric_deltas);
  return (
    <section className="notice" aria-label="回归对比报告">
      <div className="row-actions">
        <strong>回归判定</strong>
        <span className={verdictMeta.cls}>
          {verdictMeta.label}（{report.verdict}）
        </span>
        {report.test_sha256_verified === true ? (
          <span className="badge ok">SHA-256 核验通过</span>
        ) : null}
        {report.test_sha256_verified === false ? (
          <span className="badge bad">SHA-256 核验失败</span>
        ) : null}
      </div>
      <p className="small">{report.verdict_reason}</p>
      <dl className="kv small">
        <dt>报告 ID</dt>
        <dd className="mono">
          {report.report_id ?? "未落盘（dry-run）"}
          {report.replayed ? "（幂等重放）" : ""}
        </dd>
        <dt>回归率</dt>
        <dd className="mono">
          {(sc.regression_rate * 100).toFixed(2)}%（对比 {report.compared_against}，有效样本{" "}
          {sc.scored_count}）
        </dd>
        <dt>样本统计</dt>
        <dd className="mono">
          提升 {sc.improved} / 回退 {sc.regressed} / 持平 {sc.unchanged}
        </dd>
      </dl>
      {deltaEntries.length > 0 ? (
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>指标</th>
                <th>方向</th>
                <th className="num">old_finetuned</th>
                <th className="num">new_base</th>
                <th className="num">new_finetuned</th>
                <th className="num">new_base vs old</th>
                <th className="num">new_ft vs old</th>
              </tr>
            </thead>
            <tbody>
              {deltaEntries.map(([metric, entry]) => (
                <tr key={metric}>
                  <td className="mono">{metric}</td>
                  <td className="small">{entry.direction}</td>
                  <td className="num mono">{fmtNum(entry.old_finetuned)}</td>
                  <td className="num mono">{fmtNum(entry.new_base)}</td>
                  <td className="num mono">{fmtNum(entry.new_finetuned)}</td>
                  <td className="num mono">{fmtSigned(entry.new_base_vs_old?.gain)}</td>
                  <td className="num mono">{fmtSigned(entry.new_finetuned_vs_old?.gain)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : null}
    </section>
  );
}

/** 基座换代回归面板（只读规划、三方快照对比、冻结测试集哈希锁定与报告列表）。 */
export function UpgradeRegressionPanel(props: UpgradeRegressionPanelProps) {
  const { name, token, onDataChanged, onAuthError } = props;
  const [newModelId, setNewModelId] = useState("");
  const [newModelSource, setNewModelSource] = useState<UpgradeModelSource>("modelscope");
  const [datasetVersion, setDatasetVersion] = useState("");
  const [target, setTarget] = useState("local");

  const [oldJson, setOldJson] = useState("");
  const [newBaseJson, setNewBaseJson] = useState("");
  const [newFtJson, setNewFtJson] = useState("");
  const [primaryMetric, setPrimaryMetric] = useState<UpgradePrimaryMetric>("char_f1");
  const [minGain, setMinGain] = useState("0");
  const [maxRegRate, setMaxRegRate] = useState("0.05");
  const [saveReport, setSaveReport] = useState(true);
  const [lockTestHash, setLockTestHash] = useState(false);

  const [plan, setPlan] = useState<UpgradePlanResponse | null>(null);
  const [report, setReport] = useState<UpgradeReportResponse | null>(null);
  const [reports, setReports] = useState<UpgradeReportSummary[]>([]);
  const [busy, setBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const compareKeyRef = useRef<string | null>(null);
  const reqGenRef = useRef(0);
  const planHashRef = useRef<string | null>(null);

  useEffect(() => {
    reqGenRef.current += 1;
    planHashRef.current = null;
    compareKeyRef.current = null;
    setPlan(null);
    setReport(null);
    setReports([]);
    setLockTestHash(false);
    setErrorMsg(null);
    setBusy(false);
    return () => {
      reqGenRef.current += 1;
    };
  }, [name]);

  function resetCompareKey(): void {
    compareKeyRef.current = null;
  }

  function handleError(caught: unknown): void {
    forwardAuthError(caught, onAuthError);
    setErrorMsg(errorText(caught));
  }

  async function handlePlan(): Promise<void> {
    setErrorMsg(null);
    if (!newModelId.trim()) {
      setErrorMsg("请先输入新基座模型 ID");
      return;
    }
    const gen = reqGenRef.current;
    setBusy(true);
    try {
      const res = await planModelUpgrade(
        name,
        {
          new_model_id: newModelId.trim(),
          new_model_source: newModelSource,
          dataset_version: datasetVersion.trim() || undefined,
          target: target.trim() || "local",
        },
        token,
      );
      if (reqGenRef.current !== gen) return;
      const nextHash = res.frozen_test.sha256;
      const prevHash = planHashRef.current;
      planHashRef.current = nextHash;
      if (!nextHash || nextHash !== prevHash) {
        setLockTestHash(false);
      }
      setPlan(res);
      resetCompareKey();
    } catch (caught) {
      if (reqGenRef.current !== gen) return;
      handleError(caught);
    } finally {
      if (reqGenRef.current === gen) setBusy(false);
    }
  }

  function buildComparePayload(): { payload: Parameters<typeof compareModelUpgrade>[1] } {
    const oldSnap = parseSnapshotJson(oldJson, "old_finetuned 快照");
    const baseSnap = parseSnapshotJson(newBaseJson, "new_base 快照");
    const ftSnap = newFtJson.trim() ? parseSnapshotJson(newFtJson, "new_finetuned 快照") : null;
    const minGainText = minGain.trim();
    const maxRegText = maxRegRate.trim();
    if (!minGainText) {
      throw new Error("min_gain 不能为空");
    }
    if (!maxRegText) {
      throw new Error("max_regression_rate 不能为空");
    }
    const parsedMinGain = Number(minGainText);
    const parsedMaxReg = Number(maxRegText);
    if (!Number.isFinite(parsedMinGain) || parsedMinGain < 0) {
      throw new Error("min_gain 必须是 >= 0 的有限数字");
    }
    if (!Number.isFinite(parsedMaxReg) || parsedMaxReg < 0 || parsedMaxReg > 1) {
      throw new Error("max_regression_rate 必须在 0..1 之间");
    }
    const currentPlanHash = plan?.frozen_test.sha256 ?? null;
    const lockedHash = lockTestHash && currentPlanHash ? currentPlanHash : undefined;
    return {
      payload: {
        old_finetuned: oldSnap,
        new_base: baseSnap,
        new_finetuned: ftSnap,
        primary_metric: primaryMetric,
        min_gain: parsedMinGain,
        max_regression_rate: parsedMaxReg,
        save: saveReport,
        expected_test_sha256: lockedHash,
      },
    };
  }

  async function handleCompare(): Promise<void> {
    setErrorMsg(null);
    let built: ReturnType<typeof buildComparePayload>;
    try {
      built = buildComparePayload();
    } catch (caught) {
      setErrorMsg(errorText(caught));
      return;
    }
    const key = saveReport ? (compareKeyRef.current ?? newIdempotencyKey()) : undefined;
    if (key) compareKeyRef.current = key;
    const gen = reqGenRef.current;
    setBusy(true);
    try {
      const res = await compareModelUpgrade(name, built.payload, token, key);
      if (reqGenRef.current !== gen) return;
      compareKeyRef.current = null;
      setReport(res);
      if (saveReport) onDataChanged?.();
    } catch (caught) {
      if (reqGenRef.current !== gen) return;
      handleError(caught);
    } finally {
      if (reqGenRef.current === gen) setBusy(false);
    }
  }

  async function handleLoadReports(): Promise<void> {
    setErrorMsg(null);
    const gen = reqGenRef.current;
    setBusy(true);
    try {
      const res = await listUpgradeReports(name, token);
      if (reqGenRef.current !== gen) return;
      setReports(res.items);
    } catch (caught) {
      if (reqGenRef.current !== gen) return;
      handleError(caught);
    } finally {
      if (reqGenRef.current === gen) setBusy(false);
    }
  }

  async function handleOpenReport(reportId: string): Promise<void> {
    setErrorMsg(null);
    const gen = reqGenRef.current;
    setBusy(true);
    try {
      const res = await getUpgradeReport(name, reportId, token);
      if (reqGenRef.current !== gen) return;
      setReport(res);
    } catch (caught) {
      if (reqGenRef.current !== gen) return;
      handleError(caught);
    } finally {
      if (reqGenRef.current === gen) setBusy(false);
    }
  }

  const planHash = plan?.frozen_test.sha256 ?? null;

  return (
    <section className="card" aria-label="基座换代回归测试">
      <h3>基座换代回归测试</h3>
      <div className="target-form">
        <label className="small">
          新基座模型 ID
          <input
            aria-label="新基座模型 ID"
            type="text"
            value={newModelId}
            onChange={(ev) => setNewModelId(ev.target.value)}
            placeholder="Qwen/Qwen3-4B"
          />
        </label>
        <label className="small">
          模型来源
          <select
            aria-label="模型来源"
            value={newModelSource}
            onChange={(ev) => setNewModelSource(ev.target.value as UpgradeModelSource)}
          >
            <option value="modelscope">modelscope</option>
            <option value="hf">hf</option>
            <option value="local">local</option>
          </select>
        </label>
        <label className="small">
          数据版本（可选）
          <input
            aria-label="数据版本"
            type="text"
            value={datasetVersion}
            onChange={(ev) => setDatasetVersion(ev.target.value)}
            placeholder="v001"
          />
        </label>
        <label className="small">
          目标算力
          <input
            aria-label="目标算力"
            className="short"
            type="text"
            value={target}
            onChange={(ev) => setTarget(ev.target.value)}
          />
        </label>
      </div>
      <div className="row-actions">
        <button type="button" disabled={busy} onClick={() => void handlePlan()}>
          预演升级规划
        </button>
        <button type="button" disabled={busy} onClick={() => void handleLoadReports()}>
          加载历史报告
        </button>
      </div>

      {plan ? <PlanView plan={plan} /> : null}

      <h4>三方快照 JSON 对比</h4>
      <div className="actions">
        <label className="small">
          old_finetuned JSON
          <textarea
            aria-label="old_finetuned JSON"
            rows={4}
            className="mono"
            value={oldJson}
            onChange={(ev) => {
              setOldJson(ev.target.value);
              resetCompareKey();
            }}
          />
        </label>
        <label className="small">
          new_base JSON
          <textarea
            aria-label="new_base JSON"
            rows={4}
            className="mono"
            value={newBaseJson}
            onChange={(ev) => {
              setNewBaseJson(ev.target.value);
              resetCompareKey();
            }}
          />
        </label>
        <label className="small">
          new_finetuned JSON（可选）
          <textarea
            aria-label="new_finetuned JSON"
            rows={4}
            className="mono"
            value={newFtJson}
            onChange={(ev) => {
              setNewFtJson(ev.target.value);
              resetCompareKey();
            }}
          />
        </label>
        <div className="target-form">
          <label className="small">
            主指标
            <select
              aria-label="主指标"
              value={primaryMetric}
              onChange={(ev) => {
                setPrimaryMetric(ev.target.value as UpgradePrimaryMetric);
                resetCompareKey();
              }}
            >
              <option value="char_f1">char_f1</option>
              <option value="loss">loss</option>
              <option value="ppl">ppl</option>
              <option value="pass_rate">pass_rate</option>
            </select>
          </label>
          <label className="small">
            最小增益
            <input
              aria-label="最小增益"
              className="short"
              type="number"
              step="any"
              value={minGain}
              onChange={(ev) => {
                setMinGain(ev.target.value);
                resetCompareKey();
              }}
            />
          </label>
          <label className="small">
            最大回归率
            <input
              aria-label="最大回归率"
              className="short"
              type="number"
              step="any"
              value={maxRegRate}
              onChange={(ev) => {
                setMaxRegRate(ev.target.value);
                resetCompareKey();
              }}
            />
          </label>
        </div>
        <label className="small">
          <input
            type="checkbox"
            checked={saveReport}
            onChange={(ev) => {
              setSaveReport(ev.target.checked);
              resetCompareKey();
            }}
          />{" "}
          保存不可变报告（save=true，携带 Idempotency-Key）
        </label>
        <label className="small">
          <input
            type="checkbox"
            checked={lockTestHash}
            disabled={!planHash}
            onChange={(ev) => {
              setLockTestHash(ev.target.checked);
              resetCompareKey();
            }}
          />{" "}
          锁定冻结 test.jsonl SHA-256（R2）
          {planHash ? <span className="mono muted">（{planHash.slice(0, 12)}…）</span> : null}
        </label>
        <div className="row-actions">
          <button
            type="button"
            className="primary-btn"
            disabled={busy}
            onClick={() => void handleCompare()}
          >
            执行三方回归对比
          </button>
        </div>
      </div>

      {errorMsg ? (
        <div className="notice error" role="alert">
          {errorMsg}
        </div>
      ) : null}
      {report ? <ReportView report={report} /> : null}

      {reports.length > 0 ? (
        <div className="table-scroll">
          <h4>历史回归报告（{reports.length}）</h4>
          <table>
            <thead>
              <tr>
                <th>报告 ID</th>
                <th>判定</th>
                <th>主指标</th>
                <th className="num">回归率</th>
                <th>时间</th>
                <th>操作</th>
              </tr>
            </thead>
            <tbody>
              {reports.map((item) => {
                const badge = item.verdict ? VERDICT_META[item.verdict] : null;
                return (
                  <tr key={item.report_id}>
                    <td className="mono">{item.report_id}</td>
                    <td>
                      {badge ? (
                        <span className={badge.cls}>{badge.label}</span>
                      ) : (
                        <span className="muted">—</span>
                      )}
                    </td>
                    <td className="mono">{item.primary_metric ?? "—"}</td>
                    <td className="num mono">
                      {item.regression_rate !== null
                        ? `${(item.regression_rate * 100).toFixed(2)}%`
                        : "—"}
                    </td>
                    <td className="small muted">{item.created_at ?? "—"}</td>
                    <td>
                      <button
                        type="button"
                        disabled={busy}
                        onClick={() => void handleOpenReport(item.report_id)}
                      >
                        查看详情
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      ) : null}
    </section>
  );
}
