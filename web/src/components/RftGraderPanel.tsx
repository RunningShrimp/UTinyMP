import { useState } from "react";
import { ApiError, errorText } from "../lib/api/client";
import {
  fetchRftGraderPresets,
  testRftGrader,
  type RftBatchGraderReport,
  type RftGraderSpec,
} from "../lib/api/v2_ops";

export type RftGraderPanelProps = {
  token: string;
  onAuthError?: (caught: unknown) => void;
};

function forwardAuthError(caught: unknown, onAuthError?: (err: unknown) => void): void {
  if (caught instanceof ApiError && caught.status === 401) {
    onAuthError?.(caught);
  }
}

function ReportOutcomes({ report }: { report: RftBatchGraderReport }) {
  const first = report.results[0];
  return (
    <section className="notice" aria-label="RFT 评分试算结果">
      <div className="row-actions">
        <strong>试算结果（{report.grader_name}）</strong>
        <span className={report.passed_count === report.total ? "badge ok" : "badge warn"}>
          通过 {report.passed_count}/{report.total}
        </span>
        {report.dry_run ? <span className="badge warn">dry-run</span> : null}
      </div>
      <dl className="kv small">
        <dt>mean_score</dt>
        <dd className="mono">{report.mean_score.toFixed(4)}</dd>
        <dt>pass_rate</dt>
        <dd className="mono">{(report.pass_rate * 100).toFixed(1)}%</dd>
        <dt>通过阈值</dt>
        <dd className="mono">{report.pass_threshold}</dd>
      </dl>
      {first ? (
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>规则 ID</th>
                <th>类型</th>
                <th className="num">权重</th>
                <th className="num">得分</th>
                <th>判定</th>
                <th>原因</th>
              </tr>
            </thead>
            <tbody>
              {first.outcomes.map((item) => (
                <tr key={item.rule_id}>
                  <td className="mono">{item.rule_id}</td>
                  <td className="mono small">{item.kind}</td>
                  <td className="num mono">{item.weight}</td>
                  <td className="num mono">{item.score.toFixed(4)}</td>
                  <td>
                    <span className={item.passed ? "badge ok" : "badge bad"}>
                      {item.passed ? "通过" : "未通过"}
                    </span>
                  </td>
                  <td className="small">
                    {item.reason || "—"}
                    {item.dry_run ? <span className="badge warn"> dry-run</span> : null}
                    {item.warnings.length > 0 ? (
                      <div className="muted">{item.warnings.join("；")}</div>
                    ) : null}
                    {item.rendered_prompt ? (
                      <details>
                        <summary>查看渲染提示词</summary>
                        <pre className="log">{item.rendered_prompt}</pre>
                      </details>
                    ) : null}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : null}
    </section>
  );
}

/** RFT 声明式评分器试算面板（HTTP 端固定禁用 python_sandbox，零挂载自动拉取）。 */
export function RftGraderPanel(props: RftGraderPanelProps) {
  const { token, onAuthError } = props;
  const [presets, setPresets] = useState<RftGraderSpec[]>([]);
  const [selectedName, setSelectedName] = useState("");
  const [sampleQuestion, setSampleQuestion] = useState("");
  const [modelOutput, setModelOutput] = useState("");
  const [expectedAnswer, setExpectedAnswer] = useState("");
  const [report, setReport] = useState<RftBatchGraderReport | null>(null);
  const [busy, setBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const selectedPreset = presets.find((item) => item.name === selectedName) ?? null;

  function handleError(caught: unknown): void {
    forwardAuthError(caught, onAuthError);
    setErrorMsg(errorText(caught));
  }

  async function handleLoadPresets(): Promise<void> {
    setErrorMsg(null);
    setBusy(true);
    try {
      const items = await fetchRftGraderPresets(token);
      setPresets(items);
      setSelectedName((prev) =>
        prev && items.some((p) => p.name === prev) ? prev : (items[0]?.name ?? ""),
      );
    } catch (caught) {
      handleError(caught);
    } finally {
      setBusy(false);
    }
  }

  async function handleTest(): Promise<void> {
    if (!selectedPreset) {
      setErrorMsg("请先加载并选择一个评分器预设");
      return;
    }
    setErrorMsg(null);
    setBusy(true);
    try {
      const result = await testRftGrader(
        {
          spec: selectedPreset,
          samples: [
            {
              prompt: sampleQuestion,
              response: modelOutput,
              expected: expectedAnswer.trim() ? expectedAnswer : null,
            },
          ],
        },
        token,
      );
      setReport(result);
    } catch (caught) {
      handleError(caught);
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="card" aria-label="RFT 声明式评分器试算">
      <h3>RFT 声明式评分器试算</h3>
      <p className="notice small">
        安全限制：HTTP 试算接口固定禁用 <code className="mono">python_sandbox</code>（
        <code className="mono">allow_python_sandbox: false</code>
        ）；如需执行自定义沙箱脚本，请使用受控本地 CLI 或容器环境。
      </p>

      <div className="row-actions">
        <button type="button" disabled={busy} onClick={() => void handleLoadPresets()}>
          加载预设
        </button>
        <label className="small">
          评分器预设
          <select
            aria-label="评分器预设"
            value={selectedName}
            disabled={presets.length === 0}
            onChange={(ev) => {
              setSelectedName(ev.target.value);
              setReport(null);
            }}
          >
            {presets.length === 0 ? (
              <option value="">（请先加载预设）</option>
            ) : (
              presets.map((item) => (
                <option key={item.name} value={item.name}>
                  {item.name}
                </option>
              ))
            )}
          </select>
        </label>
      </div>

      {selectedPreset ? (
        <div className="banner">
          <div>{selectedPreset.description}</div>
          <div className="chips">
            {selectedPreset.rules.map((rule) => (
              <span key={rule.id} className="chip mono">
                {rule.id}: {rule.kind}（w={rule.weight}）
              </span>
            ))}
          </div>
        </div>
      ) : null}

      <div className="actions">
        <label className="small">
          样本题目
          <textarea
            aria-label="样本题目"
            rows={2}
            value={sampleQuestion}
            onChange={(ev) => setSampleQuestion(ev.target.value)}
            placeholder="输入测试题目（可选）"
          />
        </label>
        <label className="small">
          模型输出
          <textarea
            aria-label="模型输出"
            rows={4}
            className="mono"
            value={modelOutput}
            onChange={(ev) => setModelOutput(ev.target.value)}
            placeholder="粘贴待评分的模型回答"
          />
        </label>
        <label className="small">
          参考答案（可选）
          <input
            aria-label="参考答案"
            type="text"
            value={expectedAnswer}
            onChange={(ev) => setExpectedAnswer(ev.target.value)}
            placeholder="exact_match 规则所需的期望输出"
          />
        </label>
        <div className="row-actions">
          <button
            type="button"
            className="primary-btn"
            disabled={!selectedPreset || busy}
            onClick={() => void handleTest()}
          >
            安全试算评分器
          </button>
        </div>
      </div>

      {errorMsg ? (
        <div className="notice error" role="alert">
          {errorMsg}
        </div>
      ) : null}
      {report ? <ReportOutcomes report={report} /> : null}
    </section>
  );
}
