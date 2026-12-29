import { useEffect, useRef, useState } from "react";
import { ApiError, errorText, newIdempotencyKey } from "../lib/api/client";
import {
  importProjectTraces,
  parseProjectTraces,
  type TraceFormat,
  type TraceImportResult,
  type TraceParseResult,
  type TracePiiMode,
  type TracePreviewRow,
  type TraceStripSystemMode,
} from "../lib/api/v2_data";

const ACCEPTED_TRACE_TYPES = ".jsonl,.json";
const MAX_TRACE_BYTES = 20 * 1024 * 1024;
const MESSAGE_SNIPPET_LIMIT = 120;

export type TraceImportPanelProps = {
  name: string;
  token: string;
  onDataChanged?: () => void;
  onAuthError?: (caught: unknown) => void;
};

function forwardAuthError(caught: unknown, onAuthError?: (caught: unknown) => void): void {
  if (caught instanceof ApiError && caught.status === 401) {
    onAuthError?.(caught);
  }
}

function summarizeMessages(row: TracePreviewRow): string {
  return row.messages
    .map((msg) => {
      const snippet =
        msg.content.length > MESSAGE_SNIPPET_LIMIT
          ? `${msg.content.slice(0, MESSAGE_SNIPPET_LIMIT)}…`
          : msg.content;
      return `[${msg.role}] ${snippet}`;
    })
    .join(" | ");
}

function formatRebuildError(err: TraceImportResult["rebuild_error"]): string {
  if (typeof err === "string") return err;
  if (!err) return "";
  const message = typeof err.message === "string" ? err.message : "";
  return message || JSON.stringify(err);
}

function TracePiiBadges({ piiCounts }: { piiCounts: Record<string, number> }) {
  const entries = Object.entries(piiCounts);
  if (entries.length === 0) {
    return <span className="badge ok">未命中 PII</span>;
  }
  return (
    <>
      {entries.map(([category, count]) => (
        <span key={category} className={category === "SECRET" ? "badge bad" : "badge warn"}>
          {category}: {count}
        </span>
      ))}
    </>
  );
}

function TracePreviewSection({ result }: { result: TraceParseResult }) {
  return (
    <div className="config-summary-card">
      {result.secret_detected ? (
        <div className="notice error" role="alert">
          <span className="badge bad">检测到密钥</span>{" "}
          {result.blocked_by_secret
            ? "detect 模式下发现密钥（[SECRET]），导入将被 fail-closed 阻断，请先移除密钥或切换至 redact/reject。"
            : "Trace 中检测到潜在密钥，请确认已脱敏或剔除后再入训。"}
        </div>
      ) : null}

      <div className="datalab-strip">
        <div className="actions">
          <span className="badge mono">格式：{result.format_detected}</span>
          <span className="badge ok">解析 {result.parsed_count} 条</span>
          <span className="badge">跳过 {result.skipped_count} 条</span>
          <span className="badge">剥离 System：{result.stripped_system_count}</span>
          <TracePiiBadges piiCounts={result.pii_counts} />
        </div>
        <span className="muted small">
          脱敏 {result.redacted_pii_count} · 拒绝 {result.rejected_pii_count}
        </span>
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

      {result.preview_rows.length === 0 ? (
        <p className="empty">暂无可预览的对话样本。</p>
      ) : (
        <div className="datalab-table-wrap">
          <table>
            <thead>
              <tr>
                <th>#</th>
                <th>轮数</th>
                <th>对话预览</th>
              </tr>
            </thead>
            <tbody>
              {result.preview_rows.map((row, idx) => (
                <tr key={`trace-row-${idx}`}>
                  <td className="mono small">{idx + 1}</td>
                  <td className="mono small">{row.messages.length}</td>
                  <td className="small">{summarizeMessages(row)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

/** 外部生产 Trace 预览解析、PII/密钥检测与防泄漏导入面板（纯按钮触发，无挂载自动请求）。 */
export function TraceImportPanel({
  name,
  token,
  onDataChanged,
  onAuthError,
}: TraceImportPanelProps) {
  const [content, setContent] = useState("");
  const [loadedFileName, setLoadedFileName] = useState<string | null>(null);
  const [format, setFormat] = useState<TraceFormat>("auto");
  const [stripMode, setStripMode] = useState<TraceStripSystemMode>("repeated");
  const [piiMode, setPiiMode] = useState<TracePiiMode>("redact");
  const [rebuild, setRebuild] = useState(false);
  const [parseResult, setParseResult] = useState<TraceParseResult | null>(null);
  const [importResult, setImportResult] = useState<TraceImportResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [parsing, setParsing] = useState(false);
  const [importing, setImporting] = useState(false);
  const importIdemRef = useRef<{ signature: string; key: string } | null>(null);
  const reqGenRef = useRef(0);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    reqGenRef.current += 1;
    setContent("");
    setLoadedFileName(null);
    if (fileInputRef.current) fileInputRef.current.value = "";
    setParseResult(null);
    setImportResult(null);
    setError(null);
    setParsing(false);
    setImporting(false);
    importIdemRef.current = null;
  }, [name]);

  async function handleFileSelect(file: File | null): Promise<void> {
    if (!file) return;
    if (file.size > MAX_TRACE_BYTES) {
      setError(`Trace 文件超过上限（20 MiB），已拒绝读取：${file.name}`);
      if (fileInputRef.current) fileInputRef.current.value = "";
      return;
    }
    const gen = reqGenRef.current;
    setError(null);
    try {
      const text = await file.text();
      if (gen !== reqGenRef.current) return;
      setContent(text);
      setLoadedFileName(file.name);
      setParseResult(null);
      setImportResult(null);
      importIdemRef.current = null;
    } catch (caught) {
      if (gen !== reqGenRef.current) return;
      setError(`读取 Trace 文件失败：${errorText(caught)}`);
    }
  }

  async function handleParse(): Promise<void> {
    if (!content.trim()) return;
    const gen = reqGenRef.current;
    setParsing(true);
    setError(null);
    try {
      const result = await parseProjectTraces(token, name, {
        content,
        format,
        strip_system_prompt: stripMode,
        pii_mode: piiMode,
      });
      if (gen !== reqGenRef.current) return;
      setParseResult(result);
    } catch (caught) {
      if (gen !== reqGenRef.current) return;
      forwardAuthError(caught, onAuthError);
      setError(`Trace 解析预览失败：${errorText(caught)}`);
    } finally {
      if (gen === reqGenRef.current) setParsing(false);
    }
  }

  async function handleImport(): Promise<void> {
    if (!content.trim()) return;
    const payload = {
      content,
      format,
      strip_system_prompt: stripMode,
      pii_mode: piiMode,
      rebuild,
    };
    const signature = JSON.stringify({ name, ...payload });
    if (!importIdemRef.current || importIdemRef.current.signature !== signature) {
      importIdemRef.current = { signature, key: newIdempotencyKey() };
    }
    const gen = reqGenRef.current;
    setImporting(true);
    setError(null);
    try {
      const result = await importProjectTraces(token, name, payload, importIdemRef.current.key);
      if (gen !== reqGenRef.current) return;
      importIdemRef.current = null;
      setImportResult(result);
      onDataChanged?.();
    } catch (caught) {
      if (gen !== reqGenRef.current) return;
      forwardAuthError(caught, onAuthError);
      setError(`Trace 导入失败：${errorText(caught)}`);
    } finally {
      if (gen === reqGenRef.current) setImporting(false);
    }
  }

  const busy = parsing || importing;
  const hasContent = content.trim().length > 0;

  return (
    <section className="datalab-panel" aria-label="生产 Trace 导入">
      <div className="datalab-head">
        <h3>生产 Trace 解析与导入</h3>
        {loadedFileName ? <span className="badge mono">{loadedFileName}</span> : null}
      </div>

      <div className="config-form-grid">
        <label className="form-field">
          <span>选择 Trace 文件（.jsonl / .json）</span>
          <input
            ref={fileInputRef}
            type="file"
            accept={ACCEPTED_TRACE_TYPES}
            onChange={(ev) => void handleFileSelect(ev.target.files?.[0] ?? null)}
          />
        </label>
        <label className="form-field">
          <span>Trace 格式</span>
          <select value={format} onChange={(ev) => setFormat(ev.target.value as TraceFormat)}>
            <option value="auto">auto（自动识别）</option>
            <option value="langfuse">langfuse</option>
            <option value="phoenix">phoenix</option>
            <option value="openai_jsonl">openai_jsonl</option>
            <option value="litellm">litellm</option>
          </select>
        </label>
        <label className="form-field">
          <span>剥离 System Prompt</span>
          <select
            value={stripMode}
            onChange={(ev) => setStripMode(ev.target.value as TraceStripSystemMode)}
          >
            <option value="repeated">repeated（仅剥离高频重复）</option>
            <option value="all">all（剥离全部）</option>
            <option value="none">none（全部保留）</option>
          </select>
        </label>
        <label className="form-field">
          <span>PII 处理模式</span>
          <select value={piiMode} onChange={(ev) => setPiiMode(ev.target.value as TracePiiMode)}>
            <option value="redact">redact（自动脱敏）</option>
            <option value="reject">reject（含 PII 则拒绝整条）</option>
            <option value="detect">detect（仅检测，密钥阻断导入）</option>
          </select>
        </label>
      </div>

      <label className="form-field">
        <span>Trace 内容（JSON / JSONL）</span>
        <textarea
          className="trace-input mono"
          rows={6}
          value={content}
          onChange={(ev) => {
            setContent(ev.target.value);
            setParseResult(null);
            setImportResult(null);
          }}
          placeholder='粘贴 JSON 或 JSONL，例如：{"messages":[{"role":"user","content":"你好"},{"role":"assistant","content":"您好"}]}'
        />
      </label>

      <div className="actions">
        <button
          type="button"
          disabled={!hasContent || busy}
          onClick={() => void handleParse()}
        >
          {parsing ? "解析中…" : "解析预览"}
        </button>
        <label className="config-switch-item">
          <input
            type="checkbox"
            checked={rebuild}
            onChange={(ev) => setRebuild(ev.target.checked)}
          />
          <span>导入后重建训练集（rebuild）</span>
        </label>
        <button
          type="button"
          className="primary-btn"
          disabled={!hasContent || busy}
          onClick={() => void handleImport()}
        >
          {importing ? "导入中…" : "导入 Trace"}
        </button>
      </div>

      {error ? (
        <div className="notice error" role="alert">
          {error}
        </div>
      ) : null}

      {importResult ? (
        <div className="banner banner-ok" role="status">
          已导入 {importResult.imported_count} 条样本（当前总行数 {importResult.rows}，R2 过滤重叠{" "}
          {importResult.filtered_test_overlap_count} 条
          {importResult.snapshot ? `，快照 ${importResult.snapshot}` : ""}
          {importResult.rebuilt ? "，已重建" : ""}
          {importResult.replayed ? "，幂等重放" : ""}）
          {importResult.secret_detected ? (
            <>
              {" "}
              <span className="badge bad">检测到密钥</span>
            </>
          ) : null}
          {importResult.rebuild_error ? (
            <div className="small muted">
              重建提示：{formatRebuildError(importResult.rebuild_error)}
            </div>
          ) : null}
        </div>
      ) : null}

      {parseResult ? <TracePreviewSection result={parseResult} /> : null}
    </section>
  );
}
