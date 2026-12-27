import { useEffect, useState } from "react";
import {
  ApiError,
  errorText,
  installLlamaCpp,
  newIdempotencyKey,
  type LlamaCppStatus,
} from "../lib/api";
import { sanitizeLocalCliArg } from "../lib/m1e_helpers";
import {
  AlertTriangleIcon,
  CheckCircleIcon,
  CopyIcon,
  ShieldCheckIcon,
  XIcon,
} from "./Icons";

export type LlamaCppConfirmModalProps = {
  status: LlamaCppStatus;
  token: string;
  onClose: () => void;
  onInstalled: (status: LlamaCppStatus) => void;
  onAuthError?: (error: unknown) => void;
};

/** llama.cpp 安装与离线配置确认弹窗：摘要未核验时诚实禁用在线下载并展示 FTFLOW_LLAMA_CPP_DIR 指引。 */
export function LlamaCppConfirmModal({
  status,
  token,
  onClose,
  onInstalled,
  onAuthError,
}: LlamaCppConfirmModalProps) {
  const [confirmed, setConfirmed] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [copyMsg, setCopyMsg] = useState<string | null>(null);

  useEffect(() => {
    const handleKey = (event: KeyboardEvent) => {
      if (event.key === "Escape" && !busy) onClose();
    };
    window.addEventListener("keydown", handleKey);
    return () => window.removeEventListener("keydown", handleKey);
  }, [busy, onClose]);

  const envCmd = `export ${status.env_var || "FTFLOW_LLAMA_CPP_DIR"}=${sanitizeLocalCliArg("/path/to/llama.cpp")}`;

  function handleCopyOfflineCmd(): void {
    const clipboard = typeof navigator !== "undefined" ? navigator.clipboard : undefined;
    if (clipboard && typeof clipboard.writeText === "function") {
      void clipboard.writeText(envCmd).then(
        () => setCopyMsg("已复制离线环境变量示例命令。"),
        () => setCopyMsg("无法自动写入剪贴板，请手动选中复制。"),
      );
      return;
    }
    setCopyMsg("当前浏览器不支持剪贴板 API，请手动选中复制。");
  }

  async function handleInstall(): Promise<void> {
    if (!status.download_available || !confirmed || busy) return;
    setBusy(true);
    setError(null);
    try {
      const result = await installLlamaCpp(token, true, newIdempotencyKey());
      onInstalled(result.status);
    } catch (cause) {
      if (cause instanceof ApiError && cause.status === 401) {
        onAuthError?.(cause);
      }
      setError(`安装 llama.cpp 失败：${errorText(cause)}`);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div
      className="modal-backdrop"
      role="presentation"
      onClick={(event) => {
        if (event.target === event.currentTarget && !busy) onClose();
      }}
    >
      <div
        className="llama-modal-dialog"
        role="dialog"
        aria-modal="true"
        aria-labelledby="llama-modal-title"
      >
        <div className="modal-head">
          <div>
            <h2 id="llama-modal-title">llama.cpp 转换工具状态与配置</h2>
            <p className="muted small">
              仅在 GGUF / Ollama 导出时需要转换脚本与量化二进制；打开弹窗不会自动下载任何文件。
            </p>
          </div>
          <button
            type="button"
            className="icon-btn"
            aria-label="关闭弹窗"
            disabled={busy}
            onClick={onClose}
          >
            <XIcon size={16} />
          </button>
        </div>

        <div className="llama-modal-status-grid">
          <div>
            <span className="muted">固定版本标签：</span>
            <span className="mono">{status.pinned_tag || "—"}</span>
          </div>
          <div>
            <span className="muted">平台键：</span>
            <span className="mono">{status.platform_key || "—"}</span>
          </div>
          <div>
            <span className="muted">gguf Python 包：</span>
            <span className={status.gguf_python_available ? "badge ok" : "badge warn"}>
              {status.gguf_python_available ? "已安装" : "未检测到"}
            </span>
          </div>
          <div>
            <span className="muted">SHA-256 清单核验：</span>
            <span className={status.manifest_verified ? "badge ok" : "badge warn"}>
              {status.manifest_verified ? "已核验" : "未核验"}
            </span>
          </div>
          <div>
            <span className="muted">当前状态：</span>
            <span className={status.installed ? "badge ok" : "badge"}>
              {status.installed ? "已就绪" : "未安装"}
            </span>
          </div>
          <div className="llama-modal-status-wide">
            <span className="muted">缓存目录：</span>
            <span className="mono">{status.cache_dir || "—"}</span>
          </div>
        </div>

        {!status.download_available ? (
          <div className="llama-modal-hint" role="alert">
            <p>
              <AlertTriangleIcon size={15} /> 内置发行清单的 SHA-256 摘要尚未完成核验，在线自动下载已安全禁用。
            </p>
            <p className="small">
              {status.offline_hint ||
                `请先在离线环境准备已核验的 llama.cpp 目录，并通过环境变量 ${status.env_var || "FTFLOW_LLAMA_CPP_DIR"} 指向该目录后重启控制面。`}
            </p>
          </div>
        ) : (
          <label className="inline-param">
            <input
              type="checkbox"
              checked={confirmed}
              disabled={busy}
              onChange={(event) => setConfirmed(event.target.checked)}
            />
            <span className="small">
              <ShieldCheckIcon size={14} /> 我确认从官方发布清单下载并校验 SHA-256（版本 {status.pinned_tag}）
            </span>
          </label>
        )}

        <div className="export-panel-field">
          <div className="eval-compare-header">
            <span className="small muted">
              <strong>离线指定目录（{status.env_var || "FTFLOW_LLAMA_CPP_DIR"}）</strong>
            </span>
            <button type="button" onClick={handleCopyOfflineCmd}>
              <CopyIcon size={13} /> 复制示例命令
            </button>
          </div>
          <pre className="export-panel-cmd">{envCmd}</pre>
          {copyMsg ? (
            <p className="muted small">
              <CheckCircleIcon size={13} /> {copyMsg}
            </p>
          ) : null}
        </div>

        {error ? <div className="notice error">{error}</div> : null}

        <div className="llama-modal-actions">
          <button type="button" disabled={busy} onClick={onClose}>
            关闭
          </button>
          <button
            type="button"
            className="primary-btn"
            disabled={!status.download_available || !confirmed || busy}
            onClick={() => void handleInstall()}
          >
            {busy
              ? "正在下载并校验…"
              : status.download_available
                ? "确认下载并安装"
                : "在线安装暂不可用（清单未核验）"}
          </button>
        </div>
      </div>
    </div>
  );
}
