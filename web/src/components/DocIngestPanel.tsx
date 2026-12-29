import { useEffect, useRef, useState } from "react";
import { ApiError, errorText, newIdempotencyKey } from "../lib/api/client";
import {
  fetchDocEngines,
  parseProjectDocument,
  saveDocumentChunksAsSeeds,
  type DocChunkItem,
  type DocEngineChoice,
  type DocEnginesStatus,
  type DocParseResult,
  type DocToSeedsResult,
} from "../lib/api/v2_data";

const ACCEPTED_DOC_TYPES = ".md,.markdown,.txt,.html,.htm,.docx,.pdf";
const DEFAULT_MAX_CHARS = "1500";
const DEFAULT_OVERLAP_CHARS = "150";
const PREVIEW_TEXT_LIMIT = 140;

export type DocIngestPanelProps = {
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

function parseOptionalNonNegInt(raw: string, label: string): number | undefined {
  const trimmed = raw.trim();
  if (!trimmed) return undefined;
  if (!/^\d+$/.test(trimmed)) {
    throw new Error(`${label}必须是非负整数`);
  }
  const parsed = Number.parseInt(trimmed, 10);
  if (!Number.isSafeInteger(parsed)) {
    throw new Error(`${label}超出安全整数范围`);
  }
  return parsed;
}

function truncateText(text: string, limit: number): string {
  return text.length > limit ? `${text.slice(0, limit)}…` : text;
}

function cleanChunksForSave(chunks: DocChunkItem[]) {
  return chunks.map((chunk) => ({
    chunk_id: chunk.chunk_id,
    group_id: chunk.group_id,
    section_title: chunk.section_title,
    text: chunk.text,
    char_count: chunk.char_count,
    estimated_tokens: chunk.estimated_tokens,
  }));
}

function DocEnginesBadges({ engines }: { engines: DocEnginesStatus }) {
  return (
    <div className="datalab-strip">
      <div className="actions">
        <span className={engines.builtin ? "badge ok" : "badge bad"}>
          builtin: {engines.builtin ? "可用" : "不可用"}
        </span>
        <span className={engines.docling ? "badge ok" : "badge"}>
          docling: {engines.docling ? "已安装" : "未安装"}
        </span>
        <span className={engines.mineru ? "badge ok" : "badge"}>
          mineru: {engines.mineru ? "已安装" : "未安装"}
        </span>
      </div>
      <span className="mono muted small">{engines.supported_extensions.join(" ")}</span>
    </div>
  );
}

function DocPreviewTable({ chunks }: { chunks: DocChunkItem[] }) {
  if (chunks.length === 0) {
    return <p className="empty">未提取到可预览切块。</p>;
  }
  return (
    <div className="datalab-table-wrap">
      <table>
        <thead>
          <tr>
            <th>块 ID</th>
            <th>分组 ID</th>
            <th>章节</th>
            <th>字符 / 约 Token</th>
            <th>内容摘要</th>
          </tr>
        </thead>
        <tbody>
          {chunks.map((chunk, idx) => (
            <tr key={chunk.chunk_id ?? `chunk-${idx}`}>
              <td className="mono small">{chunk.chunk_id ?? "—"}</td>
              <td className="mono small">{chunk.group_id ?? "—"}</td>
              <td className="small">{chunk.section_title || "—"}</td>
              <td className="mono small">
                {chunk.char_count ?? chunk.text.length} / {chunk.estimated_tokens ?? "—"}
              </td>
              <td className="small">{truncateText(chunk.text, PREVIEW_TEXT_LIMIT)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function DocPreviewSection(props: {
  preview: DocParseResult;
  instructionPrefix: string;
  saving: boolean;
  busy: boolean;
  onPrefixChange: (value: string) => void;
  onSave: () => void;
}) {
  const { preview, instructionPrefix, saving, busy, onPrefixChange, onSave } = props;
  const splitEntries = Object.entries(preview.split_preview);
  const truncatedPreview = preview.chunks_count > preview.preview_chunks.length;

  return (
    <div className="config-summary-card">
      <div className="datalab-head">
        <div className="actions">
          <span className="badge mono">{preview.filename}</span>
          <span className="badge">{preview.format || "unknown"}</span>
          <span className="badge ok">引擎：{preview.engine_used || "builtin"}</span>
        </div>
        <span className="muted small">
          章节 {preview.sections_count} · 切块 {preview.chunks_count} · 分组 {preview.group_count}
        </span>
      </div>

      {splitEntries.length > 0 ? (
        <div className="actions">
          <span className="muted small">防泄漏分片预览：</span>
          {splitEntries.map(([splitName, count]) => (
            <span key={splitName} className="badge mono">
              {splitName}: {count}
            </span>
          ))}
        </div>
      ) : null}

      {preview.warnings.length > 0 ? (
        <div className="datalab-notice-warn" role="status">
          <ul className="config-warning-list small">
            {preview.warnings.map((msg, idx) => (
              <li key={`${idx}-${msg}`}>{msg}</li>
            ))}
          </ul>
        </div>
      ) : null}

      <DocPreviewTable chunks={preview.preview_chunks} />

      {truncatedPreview ? (
        <p className="muted small">
          当前仅展示并保存前 {preview.preview_chunks.length} 条预览切块（共 {preview.chunks_count} 条）。
        </p>
      ) : null}

      <div className="config-form-grid">
        <label className="form-field">
          <span>指令前缀（可选）</span>
          <input
            type="text"
            value={instructionPrefix}
            onChange={(ev) => onPrefixChange(ev.target.value)}
            placeholder="例如：请依据以下文档内容回答用户问题"
          />
        </label>
      </div>
      <div className="actions">
        <button
          type="button"
          className="primary-btn"
          disabled={busy || preview.preview_chunks.length === 0}
          onClick={onSave}
        >
          {saving ? "写入中…" : "写入蒸馏种子"}
        </button>
      </div>
    </div>
  );
}

/** 非结构化文档摄取、防泄漏切块预览与蒸馏种子桥接面板（纯按钮触发，无挂载自动请求）。 */
export function DocIngestPanel({ name, token, onDataChanged, onAuthError }: DocIngestPanelProps) {
  const [engines, setEngines] = useState<DocEnginesStatus | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [engine, setEngine] = useState<DocEngineChoice>("auto");
  const [maxChars, setMaxChars] = useState(DEFAULT_MAX_CHARS);
  const [overlapChars, setOverlapChars] = useState(DEFAULT_OVERLAP_CHARS);
  const [instructionPrefix, setInstructionPrefix] = useState("");
  const [preview, setPreview] = useState<DocParseResult | null>(null);
  const [saveResult, setSaveResult] = useState<DocToSeedsResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loadingEngines, setLoadingEngines] = useState(false);
  const [parsing, setParsing] = useState(false);
  const [saving, setSaving] = useState(false);
  const seedIdemRef = useRef<{ signature: string; key: string } | null>(null);
  const reqGenRef = useRef(0);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    reqGenRef.current += 1;
    setSelectedFile(null);
    if (fileInputRef.current) fileInputRef.current.value = "";
    setPreview(null);
    setSaveResult(null);
    setError(null);
    setLoadingEngines(false);
    setParsing(false);
    setSaving(false);
    seedIdemRef.current = null;
  }, [name]);

  async function handleDetectEngines(): Promise<void> {
    const gen = reqGenRef.current;
    setLoadingEngines(true);
    setError(null);
    try {
      const detected = await fetchDocEngines(token);
      if (gen !== reqGenRef.current) return;
      setEngines(detected);
    } catch (caught) {
      if (gen !== reqGenRef.current) return;
      forwardAuthError(caught, onAuthError);
      setError(`检测解析引擎失败：${errorText(caught)}`);
    } finally {
      if (gen === reqGenRef.current) setLoadingEngines(false);
    }
  }

  async function handleParseDocument(): Promise<void> {
    if (!selectedFile) return;
    let parsedMaxChars: number | undefined;
    let parsedOverlapChars: number | undefined;
    try {
      parsedMaxChars = parseOptionalNonNegInt(maxChars, "max_chars");
      parsedOverlapChars = parseOptionalNonNegInt(overlapChars, "overlap_chars");
    } catch (caught) {
      setError(`文档解析参数无效：${errorText(caught)}`);
      return;
    }
    const gen = reqGenRef.current;
    setParsing(true);
    setError(null);
    setSaveResult(null);
    seedIdemRef.current = null;
    try {
      const parsed = await parseProjectDocument(token, name, selectedFile, {
        engine,
        maxChars: parsedMaxChars,
        overlapChars: parsedOverlapChars,
      });
      if (gen !== reqGenRef.current) return;
      setPreview(parsed);
    } catch (caught) {
      if (gen !== reqGenRef.current) return;
      forwardAuthError(caught, onAuthError);
      setError(`文档解析失败：${errorText(caught)}`);
    } finally {
      if (gen === reqGenRef.current) setParsing(false);
    }
  }

  async function handleSaveSeeds(): Promise<void> {
    if (!preview || preview.preview_chunks.length === 0) return;
    const payload = {
      chunks: cleanChunksForSave(preview.preview_chunks),
      instruction_prefix: instructionPrefix,
    };
    const signature = JSON.stringify({ name, ...payload });
    // 同载荷失败重试复用同一个 Idempotency-Key，避免服务端重复落盘或误报冲突。
    if (!seedIdemRef.current || seedIdemRef.current.signature !== signature) {
      seedIdemRef.current = { signature, key: newIdempotencyKey() };
    }
    const gen = reqGenRef.current;
    setSaving(true);
    setError(null);
    try {
      const result = await saveDocumentChunksAsSeeds(token, name, payload, seedIdemRef.current.key);
      if (gen !== reqGenRef.current) return;
      seedIdemRef.current = null;
      setSaveResult(result);
      onDataChanged?.();
    } catch (caught) {
      if (gen !== reqGenRef.current) return;
      forwardAuthError(caught, onAuthError);
      setError(`写入蒸馏种子失败：${errorText(caught)}`);
    } finally {
      if (gen === reqGenRef.current) setSaving(false);
    }
  }

  const busy = loadingEngines || parsing || saving;

  return (
    <section className="datalab-panel" aria-label="文档摄取与切块">
      <div className="datalab-head">
        <h3>文档摄取与防泄漏切块</h3>
        <button type="button" disabled={busy} onClick={() => void handleDetectEngines()}>
          {loadingEngines ? "检测中…" : "检测解析引擎"}
        </button>
      </div>

      {engines ? <DocEnginesBadges engines={engines} /> : null}

      <div className="config-form-grid">
        <label className="form-field">
          <span>选择文档文件</span>
          <input
            ref={fileInputRef}
            type="file"
            accept={ACCEPTED_DOC_TYPES}
            onChange={(ev) => {
              const file = ev.target.files?.[0] ?? null;
              setSelectedFile(file);
              setPreview(null);
              setSaveResult(null);
              seedIdemRef.current = null;
            }}
          />
        </label>
        <label className="form-field">
          <span>解析引擎</span>
          <select value={engine} onChange={(ev) => setEngine(ev.target.value as DocEngineChoice)}>
            <option value="auto">auto（自动选择）</option>
            <option value="builtin">builtin（纯标准库）</option>
            <option value="docling">docling（PDF）</option>
            <option value="mineru">mineru（PDF）</option>
          </select>
        </label>
        <label className="form-field">
          <span>单块最大字符数（max_chars）</span>
          <input
            type="number"
            min={200}
            value={maxChars}
            onChange={(ev) => setMaxChars(ev.target.value)}
          />
        </label>
        <label className="form-field">
          <span>块间重叠字符数（overlap_chars）</span>
          <input
            type="number"
            min={0}
            value={overlapChars}
            onChange={(ev) => setOverlapChars(ev.target.value)}
          />
        </label>
      </div>

      <div className="actions">
        <button
          type="button"
          className="primary-btn"
          disabled={!selectedFile || busy}
          onClick={() => void handleParseDocument()}
        >
          {parsing ? "解析中…" : "解析预览"}
        </button>
        {selectedFile ? <span className="muted small mono">{selectedFile.name}</span> : null}
      </div>

      {error ? (
        <div className="notice error" role="alert">
          {error}
        </div>
      ) : null}

      {saveResult ? (
        <div className="banner banner-ok" role="status">
          已写入 {saveResult.written} 条蒸馏种子（分组 {saveResult.group_count}）至{" "}
          <span className="mono">{saveResult.seeds_path}</span>
          {saveResult.backup_path ? `，旧版已备份至 ${saveResult.backup_path}` : ""}
          {saveResult.replayed ? "（幂等重放）" : ""}
        </div>
      ) : null}

      {preview ? (
        <DocPreviewSection
          preview={preview}
          instructionPrefix={instructionPrefix}
          saving={saving}
          busy={busy}
          onPrefixChange={(val) => setInstructionPrefix(val)}
          onSave={() => void handleSaveSeeds()}
        />
      ) : null}
    </section>
  );
}
