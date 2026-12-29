import { useCallback, useEffect, useRef, useState } from "react";
import {
  ApiError,
  downloadProjectArchive,
  errorText,
  fetchSweepDetail,
  fetchSweeps,
  verifyProject,
  type SweepDetailResult,
  type SweepSummary,
  type VerifyProjectResult,
} from "../lib/api";
import { verifyCheckLabel } from "../lib/domain_ui";
import { sanitizeLocalCliArg } from "../lib/validation";
import {
  CheckCircleIcon,
  CopyIcon,
  DownloadIcon,
  InfoIcon,
  RefreshIcon,
  ShieldCheckIcon,
  TerminalIcon,
  XCircleIcon,
} from "./Icons";

const ORDERED_GATES = ["SPEC", "G1", "G2", "G3", "G4", "G5", "G6"] as const;

export type DevExportCardProps = {
  name: string;
  token: string;
  onAuthError?: (error: unknown) => void;
};

function forwardAuthError(cause: unknown, onAuthError?: (error: unknown) => void): void {
  if (cause instanceof ApiError && cause.status === 401) {
    onAuthError?.(cause);
  }
}

function collectGateIds(result: VerifyProjectResult): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const gate of ORDERED_GATES) {
    if (gate in result.checks || result.errors.some((item) => item.check.toUpperCase() === gate)) {
      seen.add(gate);
      out.push(gate);
    }
  }
  for (const key of Object.keys(result.checks)) {
    const upper = key.toUpperCase();
    if (!seen.has(upper)) {
      seen.add(upper);
      out.push(key);
    }
  }
  for (const issue of result.errors) {
    const upper = issue.check.toUpperCase();
    if (!seen.has(upper)) {
      seen.add(upper);
      out.push(issue.check);
    }
  }
  return out.length > 0 ? out : [...ORDERED_GATES];
}

function copyText(text: string, label: string, onDone: (msg: string) => void): void {
  const clipboard = typeof navigator !== "undefined" ? navigator.clipboard : undefined;
  if (clipboard && typeof clipboard.writeText === "function") {
    void clipboard.writeText(text).then(
      () => onDone(`已复制 ${label}。`),
      () => onDone(`无法自动写入剪贴板，请手动选中复制 ${label}。`),
    );
    return;
  }
  onDone(`当前浏览器不支持剪贴板 API，请手动选中复制 ${label}。`);
}

function VerifyResultBlock({ result }: { result: VerifyProjectResult }) {
  const gates = collectGateIds(result);
  return (
    <div className="dev-export-card">
      <div className="judge-wins-row">
        <span className={`pill ${result.ok ? "succeeded" : "failed"}`}>
          {result.ok ? "验收通过" : "验收未通过"}
        </span>
        <span className="badge">{result.standalone ? "独立运行（standalone）" : "静态检查"}</span>
        {result.cli ? <code className="cli">{result.cli}</code> : null}
      </div>

      <ul className="dev-export-checks">
        {gates.map((gate) => {
          const gateUpper = gate.toUpperCase();
          const gateErrors = result.errors.filter((item) => item.check.toUpperCase() === gateUpper);
          const gateNotes = result.notes.filter((item) => item.check.toUpperCase() === gateUpper);
          const checkItems = result.checks[gate] ?? result.checks[gateUpper] ?? [];
          const hasError = gateErrors.length > 0;
          return (
            <li key={gate} className={`dev-export-check-row ${hasError ? "is-error" : "is-ok"}`}>
              <div>
                <div>
                  {hasError ? <XCircleIcon size={14} /> : <CheckCircleIcon size={14} />}{" "}
                  <strong>{verifyCheckLabel(gate)}</strong>
                </div>
                {gateErrors.map((err, idx) => (
                  <div key={`${gate}:err:${idx}`} className="small">
                    {err.message}
                  </div>
                ))}
                {gateNotes.map((note, idx) => (
                  <div key={`${gate}:note:${idx}`} className="muted small">
                    {note.message}
                  </div>
                ))}
                {checkItems.length > 0 ? (
                  <div className="muted small mono">{checkItems.join(" · ")}</div>
                ) : null}
              </div>
              <span className={hasError ? "badge bad" : "badge ok"}>
                {hasError ? "失败" : "通过"}
              </span>
            </li>
          );
        })}
      </ul>

      {result.trust_boundary ? (
        <p className="dev-export-hint">
          <InfoIcon size={13} /> {result.trust_boundary}
        </p>
      ) : null}
    </div>
  );
}

/** 开发者验收与交付卡片：G1–G6 契约检查、骨架 ZIP 下载、只读 Sweeps 报告与安全转义 CLI 示例。 */
export function DevExportCard({ name, token, onAuthError }: DevExportCardProps) {
  const [verifyingMode, setVerifyingMode] = useState<"static" | "standalone" | null>(null);
  const [verifyResult, setVerifyResult] = useState<VerifyProjectResult | null>(null);
  const [archiving, setArchiving] = useState(false);

  const [sweeps, setSweeps] = useState<SweepSummary[]>([]);
  const [sweepsLoading, setSweepsLoading] = useState(false);
  const [selectedSweepKey, setSelectedSweepKey] = useState<string | null>(null);
  const [sweepDetail, setSweepDetail] = useState<SweepDetailResult | null>(null);
  const [sweepDetailLoading, setSweepDetailLoading] = useState(false);

  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const epochRef = useRef(0);
  const sweepDetailEpochRef = useRef(0);
  const onAuthErrorRef = useRef(onAuthError);
  onAuthErrorRef.current = onAuthError;

  const loadSweeps = useCallback(
    async (epoch: number) => {
      setSweepsLoading(true);
      try {
        const res = await fetchSweeps(name, token);
        if (epochRef.current !== epoch) return;
        setSweeps(res.sweeps);
      } catch (cause) {
        if (epochRef.current !== epoch) return;
        forwardAuthError(cause, onAuthErrorRef.current);
        setError(`读取 Sweep 列表失败：${errorText(cause)}`);
      } finally {
        if (epochRef.current === epoch) setSweepsLoading(false);
      }
    },
    [name, token],
  );

  useEffect(() => {
    epochRef.current += 1;
    sweepDetailEpochRef.current += 1;
    const epoch = epochRef.current;
    setVerifyingMode(null);
    setVerifyResult(null);
    setArchiving(false);
    setSweeps([]);
    setSelectedSweepKey(null);
    setSweepDetail(null);
    setSweepDetailLoading(false);
    setError(null);
    setNotice(null);
    void loadSweeps(epoch);
    return () => {
      epochRef.current += 1;
      sweepDetailEpochRef.current += 1;
    };
  }, [name, token, loadSweeps]);

  async function handleVerify(standalone: boolean): Promise<void> {
    if (verifyingMode !== null) return;
    const epoch = epochRef.current;
    setVerifyingMode(standalone ? "standalone" : "static");
    setError(null);
    setNotice(null);
    try {
      const result = await verifyProject(name, token, standalone);
      if (epochRef.current !== epoch) return;
      setVerifyResult(result);
    } catch (cause) {
      if (epochRef.current !== epoch) return;
      forwardAuthError(cause, onAuthErrorRef.current);
      setError(`工程验收失败：${errorText(cause)}`);
    } finally {
      if (epochRef.current === epoch) setVerifyingMode(null);
    }
  }

  async function handleDownloadArchive(): Promise<void> {
    if (archiving) return;
    const epoch = epochRef.current;
    setArchiving(true);
    setError(null);
    setNotice(null);
    try {
      const filename = await downloadProjectArchive(name, token);
      if (epochRef.current !== epoch) return;
      setNotice(`已开始下载工程代码骨架包：${filename}`);
    } catch (cause) {
      if (epochRef.current !== epoch) return;
      forwardAuthError(cause, onAuthErrorRef.current);
      setError(`下载骨架 ZIP 失败：${errorText(cause)}`);
    } finally {
      if (epochRef.current === epoch) setArchiving(false);
    }
  }

  async function handleOpenSweep(key: string): Promise<void> {
    const epoch = epochRef.current;
    const detailEpoch = (sweepDetailEpochRef.current += 1);
    setSelectedSweepKey(key);
    setSweepDetail(null);
    setSweepDetailLoading(true);
    setError(null);
    try {
      const detail = await fetchSweepDetail(name, key, token);
      if (epochRef.current !== epoch || sweepDetailEpochRef.current !== detailEpoch) return;
      setSweepDetail(detail);
    } catch (cause) {
      if (epochRef.current !== epoch || sweepDetailEpochRef.current !== detailEpoch) return;
      forwardAuthError(cause, onAuthErrorRef.current);
      setError(`读取 Sweep 详情失败：${errorText(cause)}`);
    } finally {
      if (epochRef.current === epoch && sweepDetailEpochRef.current === detailEpoch) {
        setSweepDetailLoading(false);
      }
    }
  }

  const safeName = sanitizeLocalCliArg(name);
  const cliCommands = [
    `ftflow verify ${safeName}`,
    `ftflow verify ${safeName} --standalone`,
    `ftflow model export ${safeName} --format gguf --quant q4_k_m`,
    `ftflow sweep ${safeName}`,
  ].join("\n");

  return (
    <section className="card dev-export-card">
      <div className="dev-export-header">
        <div>
          <h3>开发者独立验收与骨架导出（G1–G6）</h3>
          <p className="dev-export-hint">
            验证生成工程脱离平台后的独立运行契约，打包不含数据/权重/密钥的代码骨架，并只读查看历史 Sweep 对比报告。
          </p>
        </div>
        <div className="dev-export-actions">
          <button
            type="button"
            disabled={verifyingMode !== null}
            onClick={() => void handleVerify(false)}
          >
            <ShieldCheckIcon size={14} />{" "}
            {verifyingMode === "static" ? "静态验收中…" : "静态验收（G1–G6）"}
          </button>
          <button
            type="button"
            disabled={verifyingMode !== null}
            onClick={() => void handleVerify(true)}
          >
            <ShieldCheckIcon size={14} />{" "}
            {verifyingMode === "standalone" ? "独立验收中…" : "独立运行验收（--standalone）"}
          </button>
          <button
            type="button"
            className="primary-btn"
            disabled={archiving}
            onClick={() => void handleDownloadArchive()}
          >
            <DownloadIcon size={14} /> {archiving ? "打包下载中…" : "下载代码骨架 ZIP"}
          </button>
        </div>
      </div>

      <p className="dev-export-hint">
        骨架 ZIP 自动排除 <code>.env*</code>、<code>*.pem</code>、<code>*.key</code>、
        <code>secrets.json</code>、数据集、权重/artifacts 以及任何符号链接。
      </p>

      {error ? <div className="notice error">{error}</div> : null}
      {notice ? (
        <p className="banner ok-banner">
          <CheckCircleIcon size={14} /> {notice}
        </p>
      ) : null}

      {verifyResult ? <VerifyResultBlock result={verifyResult} /> : null}

      <div className="dev-export-grid">
        <div className="dev-export-card">
          <div className="dev-export-header">
            <h4>历史 Sweep 对比（只读）</h4>
            <button
              type="button"
              disabled={sweepsLoading}
              onClick={() => void loadSweeps(epochRef.current)}
            >
              <RefreshIcon size={13} /> 刷新
            </button>
          </div>
          {sweeps.length === 0 ? (
            <p className="dev-export-hint">
              {sweepsLoading ? "正在读取 Sweep 列表…" : "当前工程暂无 Sweep 对比报告。"}
            </p>
          ) : (
            <ul className="dev-export-checks">
              {sweeps.map((sweep) => (
                <li
                  key={sweep.key}
                  className={`dev-export-check-row ${selectedSweepKey === sweep.key ? "is-ok" : ""}`}
                >
                  <div>
                    <div className="mono">{sweep.key}</div>
                    <div className="muted small">
                      成功 {sweep.succeeded} · 失败 {sweep.failed} · 预检失败 {sweep.preflight_failed}
                    </div>
                  </div>
                  <button
                    type="button"
                    disabled={sweepDetailLoading && selectedSweepKey === sweep.key}
                    onClick={() => void handleOpenSweep(sweep.key)}
                  >
                    查看报告
                  </button>
                </li>
              ))}
            </ul>
          )}
        </div>

        <div className="dev-export-card">
          <div className="dev-export-header">
            <h4>
              <TerminalIcon size={14} /> 等价 CLI 命令预览
            </h4>
            <button type="button" onClick={() => copyText(cliCommands, "CLI 命令", setNotice)}>
              <CopyIcon size={13} /> 复制全部
            </button>
          </div>
          <pre className="export-panel-cmd">{cliCommands}</pre>
        </div>
      </div>

      {sweepDetailLoading ? (
        <p className="dev-export-hint">正在加载 Sweep 报告…</p>
      ) : sweepDetail ? (
        <div className="dev-export-card">
          <div className="dev-export-header">
            <h4 className="mono">Sweep 报告：{sweepDetail.key}</h4>
            <span className="muted small mono">{sweepDetail.summary.finished_at}</span>
          </div>
          <pre className="dev-export-sweep-report">
            {sweepDetail.report_md || "（无 report.md 内容）"}
          </pre>
        </div>
      ) : null}
    </section>
  );
}
