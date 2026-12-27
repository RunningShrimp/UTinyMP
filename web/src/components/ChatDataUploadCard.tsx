import { useEffect, useRef, useState, type ChangeEvent, type DragEvent } from "react";
import {
  ApiError,
  uploadConversationData,
  type ChatUploadResult,
} from "../lib/api";
import { formatBytes } from "../lib/m2b_helpers";
import {
  validateUploadCandidate,
  type DeepLinkSpec,
} from "../lib/m2c_helpers";
import { FriendlyErrorBanner } from "./FriendlyErrorBanner";
import {
  ArrowRightIcon,
  CheckCircleIcon,
  CopyIcon,
  DatabaseIcon,
  FolderIcon,
  XIcon,
} from "./Icons";

export type ChatDataUploadCardProps = {
  conversationId: string;
  token: string;
  project: string | null;
  disabled?: boolean;
  onUploaded?: (result: ChatUploadResult) => void;
  onUseStagedPath?: (stagingPath: string, filename: string) => void;
  onNavigateDeepLink?: (link: DeepLinkSpec) => void;
  onAuthError?: (error: unknown) => void;
  onClose?: () => void;
};

type PreviewSummary = { rows: number | null; columns: string[] };

const MAX_DISPLAY_COLUMNS = 8;

function extractPreviewSummary(preview: Readonly<Record<string, unknown>>): PreviewSummary {
  const rawReadiness = preview.readiness;
  const readiness =
    typeof rawReadiness === "object" && rawReadiness !== null && !Array.isArray(rawReadiness)
      ? (rawReadiness as Record<string, unknown>)
      : null;
  const rowsCandidate =
    typeof preview.rows === "number"
      ? preview.rows
      : readiness && typeof readiness.rows === "number"
        ? readiness.rows
        : typeof preview.sample_count === "number"
          ? preview.sample_count
          : null;
  const columns = Array.isArray(preview.columns)
    ? preview.columns.filter((col): col is string => typeof col === "string")
    : [];
  return {
    rows: rowsCandidate !== null && Number.isFinite(rowsCandidate) ? rowsCandidate : null,
    columns,
  };
}

function readResultOrError(file: File): string | null {
  const check = validateUploadCandidate(file.name, file.size);
  return check.ok ? null : check.reason;
}

function useConversationUpload(options: {
  conversationId: string;
  token: string;
  disabled: boolean;
  onUploaded?: (result: ChatUploadResult) => void;
  onAuthError?: (error: unknown) => void;
}) {
  const { conversationId, token, disabled, onUploaded, onAuthError } = options;
  const busyRef = useRef(false);
  const mountedRef = useRef(true);
  const onAuthErrorRef = useRef(onAuthError);
  const [uploading, setUploading] = useState(false);
  const [result, setResult] = useState<ChatUploadResult | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [copied, setCopied] = useState(false);

  useEffect(() => { onAuthErrorRef.current = onAuthError; }, [onAuthError]);
  useEffect(() => { mountedRef.current = true; return () => { mountedRef.current = false; }; }, []);

  const uploadFile = async (file: File): Promise<void> => {
    if (busyRef.current || disabled) return;
    const reason = readResultOrError(file);
    if (reason) { setError(new Error(reason)); return; }
    busyRef.current = true; setUploading(true); setError(null); setCopied(false);
    try {
      const uploaded = await uploadConversationData(conversationId, token, file);
      if (!mountedRef.current) return;
      setResult(uploaded);
      onUploaded?.(uploaded);
    } catch (err) {
      if (err instanceof ApiError && err.status === 401) onAuthErrorRef.current?.(err);
      if (mountedRef.current) setError(err);
    } finally {
      busyRef.current = false;
      if (mountedRef.current) setUploading(false);
    }
  };

  const copyStagingPath = (): void => {
    if (!result || !navigator.clipboard?.writeText) return;
    void navigator.clipboard.writeText(result.staging_path)
      .then(() => { if (mountedRef.current) setCopied(true); })
      .catch(() => { if (mountedRef.current) setCopied(false); });
  };

  return { uploading, result, error, setError, copied, uploadFile, copyStagingPath };
}

function UploadCardHeader(props: { onClose?: () => void }) {
  return (
    <div className="chat-m2c-card-head">
      <div className="chat-m2c-card-title-row">
        <DatabaseIcon size={15} />
        <h4 className="chat-m2c-card-title">上传训练数据</h4>
      </div>
      {props.onClose ? (
        <button
          type="button"
          className="chat-m2c-icon-btn"
          aria-label="关闭上传卡片"
          onClick={props.onClose}
        >
          <XIcon size={14} />
        </button>
      ) : null}
    </div>
  );
}

function UploadDropzone(props: {
  dragging: boolean;
  uploading: boolean;
  disabled: boolean;
  onDragOver: (event: DragEvent<HTMLDivElement>) => void;
  onDragLeave: () => void;
  onDrop: (event: DragEvent<HTMLDivElement>) => void;
  onPick: () => void;
}) {
  const { dragging, uploading, disabled, onDragOver, onDragLeave, onDrop, onPick } = props;
  const zoneClass = dragging ? "chat-m2c-dropzone chat-m2c-dropzone-active" : "chat-m2c-dropzone";
  return (
    <div className={zoneClass} onDragOver={onDragOver} onDragLeave={onDragLeave} onDrop={onDrop}>
      <FolderIcon size={18} />
      <div className="chat-m2c-dropzone-copy">
        <p className="chat-m2c-dropzone-title">
          {uploading ? "正在上传并校验数据..." : "拖拽数据文件到这里，或点击选择"}
        </p>
        <p className="chat-m2c-muted">支持 .jsonl / .json / .csv / .xlsx（最大 100 MiB）</p>
      </div>
      <button type="button" className="chat-m2c-btn" disabled={disabled || uploading} onClick={onPick}>
        选择数据文件
      </button>
    </div>
  );
}

function UploadResultView(props: {
  result: ChatUploadResult;
  copied: boolean;
  disabled: boolean;
  onCopy: () => void;
  onUse: () => void;
}) {
  const { result, copied, disabled, onCopy, onUse } = props;
  const summary = extractPreviewSummary(result.preview);
  const shownCols = summary.columns.slice(0, MAX_DISPLAY_COLUMNS);
  const extraCols = Math.max(0, summary.columns.length - shownCols.length);
  return (
    <div className="chat-m2c-upload-result">
      <div className="chat-m2c-upload-meta">
        <CheckCircleIcon size={15} className="chat-m2c-tone-ok" />
        <span className="chat-m2c-upload-filename">{result.filename}</span>
        <span className="chat-m2c-muted">{formatBytes(result.size_bytes)}</span>
      </div>
      {summary.rows !== null || summary.columns.length > 0 ? (
        <p className="chat-m2c-upload-preview">
          {summary.rows !== null ? `预览样本：${summary.rows} 行` : ""}
          {summary.rows !== null && summary.columns.length > 0 ? " · " : ""}
          {shownCols.length > 0
            ? `列：${shownCols.join("、")}${extraCols > 0 ? ` 等 ${summary.columns.length} 列` : ""}`
            : ""}
        </p>
      ) : null}
      <div className="chat-m2c-staging-row">
        <code className="chat-m2c-staging-path">{result.staging_path}</code>
        <button type="button" className="chat-m2c-btn chat-m2c-btn-quiet" onClick={onCopy}>
          <CopyIcon size={13} />
          <span>{copied ? "已复制" : "复制路径"}</span>
        </button>
      </div>
      <div className="chat-m2c-upload-actions">
        <button
          type="button"
          className="chat-m2c-btn chat-m2c-btn-primary"
          disabled={disabled}
          onClick={onUse}
        >
          <span>使用此数据继续对话</span>
          <ArrowRightIcon size={13} />
        </button>
      </div>
    </div>
  );
}

function DataLabFooterButton(props: { project: string; onNavigate: (link: DeepLinkSpec) => void }) {
  const link: DeepLinkSpec = {
    view: "workspace",
    project: props.project,
    step: "step-1",
    subview: "data_lab",
    label: "前往第 1 步数据工作台",
  };
  return (
    <div className="chat-m2c-upload-footer">
      <button type="button" className="chat-m2c-btn chat-m2c-btn-link" onClick={() => props.onNavigate(link)}>
        <span>前往第 1 步数据工作台</span>
        <ArrowRightIcon size={13} />
      </button>
    </div>
  );
}

function UploadPickerArea(props: {
  uploading: boolean;
  disabled: boolean;
  onFile: (file: File) => void;
}) {
  const { uploading, disabled, onFile } = props;
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);
  const handleInputChange = (event: ChangeEvent<HTMLInputElement>): void => {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (file) onFile(file);
  };
  const handleDrop = (event: DragEvent<HTMLDivElement>): void => {
    event.preventDefault();
    setDragging(false);
    const file = event.dataTransfer.files?.[0];
    if (file) onFile(file);
  };
  return (
    <>
      <input
        ref={fileInputRef}
        type="file"
        accept=".jsonl,.json,.csv,.xlsx"
        className="chat-m2c-upload-input"
        disabled={disabled || uploading}
        onChange={handleInputChange}
      />
      <UploadDropzone
        dragging={dragging}
        uploading={uploading}
        disabled={disabled}
        onDragOver={(e) => { e.preventDefault(); if (!disabled && !uploading) setDragging(true); }}
        onDragLeave={() => setDragging(false)}
        onDrop={handleDrop}
        onPick={() => fileInputRef.current?.click()}
      />
    </>
  );
}

/** 会话内数据上传卡片：建工程前走会话级暂存上传，建工程后附带第 1 步数据工作台深链。 */
export function ChatDataUploadCard(props: ChatDataUploadCardProps) {
  const { conversationId, token, project, disabled = false } = props;
  const { onUploaded, onUseStagedPath, onNavigateDeepLink, onAuthError, onClose } = props;
  const state = useConversationUpload({ conversationId, token, disabled, onUploaded, onAuthError });
  const uploaded = state.result;
  return (
    <section className="chat-m2c-upload-card" aria-label="上传训练数据">
      <UploadCardHeader onClose={onClose} />
      <UploadPickerArea
        uploading={state.uploading}
        disabled={disabled}
        onFile={(file) => void state.uploadFile(file)}
      />
      {state.error ? <FriendlyErrorBanner error={state.error} onDismiss={() => state.setError(null)} /> : null}
      {uploaded ? (
        <UploadResultView
          result={uploaded}
          copied={state.copied}
          disabled={disabled}
          onCopy={state.copyStagingPath}
          onUse={() => onUseStagedPath?.(uploaded.staging_path, uploaded.filename)}
        />
      ) : null}
      {project !== null && onNavigateDeepLink ? (
        <DataLabFooterButton project={project} onNavigate={onNavigateDeepLink} />
      ) : null}
    </section>
  );
}
