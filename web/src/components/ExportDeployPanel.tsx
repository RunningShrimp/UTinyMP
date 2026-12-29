import { useCallback, useEffect, useRef, useState } from "react";
import {
  ApiError,
  cleanupRemoteExport,
  downloadExportFile,
  errorText,
  fetchAdapters,
  fetchLlamaCppStatus,
  fetchModelExports,
  newIdempotencyKey,
  previewModelExport,
  startModelExport,
  type AdapterInfo,
  type Job,
  type LlamaCppStatus,
  type ModelExportFormat,
  type ModelExportItem,
  type ModelExportPreview,
  type ModelExportQuant,
  type ModelExportRequest,
  type Target,
} from "../lib/api";
import { exportFormatLabel, quantOptionHint, templateFamilyBadge } from "../lib/domain_ui";
import { formatBytes } from "../lib/format";
import { sanitizeLocalCliArg } from "../lib/validation";
import {
  AlertTriangleIcon,
  CheckCircleIcon,
  CopyIcon,
  DownloadIcon,
  PlayIcon,
  RefreshIcon,
  SettingsIcon,
} from "./Icons";
import { LlamaCppConfirmModal } from "./LlamaCppConfirmModal";

const FORMAT_OPTIONS: ModelExportFormat[] = ["merged", "gguf", "ollama"];
const QUANT_OPTIONS: ModelExportQuant[] = ["q4_k_m", "q8_0", "f16"];

export type ExportDeployPanelProps = {
  name: string;
  token: string;
  simpleMode?: boolean;
  targets?: Target[];
  onExportJobStarted?: (job: Job) => void;
  onOpenLog?: (jobId: string) => void;
  onAuthError?: (error: unknown) => void;
};

type JobNotice = {
  jobId: string;
  text: string;
};

function forwardAuthError(cause: unknown, onAuthError?: (error: unknown) => void): void {
  if (cause instanceof ApiError && cause.status === 401) {
    onAuthError?.(cause);
  }
}

function isDownloadableExportFile(relPath: string): boolean {
  const base = relPath.split(/[/\\]/).pop() ?? relPath;
  return base.toLowerCase() !== "cmd.json";
}

function buildExportRequest(opts: {
  format: ModelExportFormat;
  adapter: string;
  quant: ModelExportQuant;
  ollamaName: string;
  registerOllama: boolean;
  target: string;
}): ModelExportRequest {
  const req: ModelExportRequest = { format: opts.format };
  if (opts.adapter.trim()) req.adapter = opts.adapter.trim();
  if (opts.format !== "merged") req.quant = opts.quant;
  if (opts.format === "ollama") {
    if (opts.ollamaName.trim()) req.ollama_name = opts.ollamaName.trim();
    req.register = opts.registerOllama;
  }
  if (opts.target.trim()) req.target = opts.target.trim();
  return req;
}

function copyToClipboard(text: string, label: string, onDone: (message: string) => void): void {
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

function hasOllamaModelfile(item: ModelExportItem): boolean {
  if (item.format === "ollama" || Boolean(item.ollama_command && item.ollama_command.trim())) {
    return true;
  }
  return item.files.some((file) => {
    const base = file.path.replace(/\\/g, "/").split("/").pop() ?? "";
    return base.toLowerCase() === "modelfile";
  });
}

function buildClientGuides(item: ModelExportItem): {
  ollama: string | null;
  lmStudio: string;
  cherry: string;
} {
  const rawDir = (item.local_path || "").trim();
  const displayDir = rawDir || "./artifacts/exports";
  const modelfilePath = `${displayDir.replace(/[/\\]+$/, "") || "./artifacts/exports"}/Modelfile`;
  const modelName = item.export_id || "my-model";
  const ollama = hasOllamaModelfile(item)
    ? item.ollama_command?.trim() ||
      `ollama create ${sanitizeLocalCliArg(modelName)} -f ${sanitizeLocalCliArg(modelfilePath)}\nollama run ${sanitizeLocalCliArg(modelName)}`
    : null;
  const lmStudio = `在 LM Studio 中选择「Local Models」并导入目录：${displayDir}（选择 .gguf 文件加载后开启 Local Server 127.0.0.1:1234/v1）`;
  const cherry = `在 Cherry Studio「模型服务」中选择 Ollama 或 OpenAI 兼容端点，填入本地地址（如 http://127.0.0.1:11434/v1 或 LM Studio 端口）与模型名 ${modelName}`;
  return { ollama, lmStudio, cherry };
}

function ExportPreviewCard(props: {
  preview: ModelExportPreview;
  simpleMode: boolean;
  previewing: boolean;
  starting: boolean;
  onStart: () => void;
  onCancel: () => void;
}) {
  const { preview, simpleMode, previewing, starting, onStart, onCancel } = props;
  const badge = templateFamilyBadge(preview.template, preview.template_warning);
  const autoCleanF16 = preview.format !== "merged" && preview.quant !== "f16";

  return (
    <div className="export-panel-preview" role="region" aria-label="导出预检结果">
      <div className="export-panel-header">
        <strong>导出预检结果（尚未写入权重）</strong>
        <div className="judge-wins-row">
          <span className={badge.isFallback ? "badge warn" : "badge ok"}>{badge.label}</span>
          {preview.target ? <span className="badge">远端：{preview.target}</span> : null}
          {preview.git_ignored !== null ? (
            <span className={preview.git_ignored ? "badge ok" : "badge warn"}>
              {preview.git_ignored ? "已受 Git 忽略保护" : "未被 Git 忽略"}
            </span>
          ) : null}
        </div>
      </div>

      {badge.warning ? (
        <div className="export-panel-warning">
          <AlertTriangleIcon size={14} /> 模板回退告警：{badge.warning}
        </div>
      ) : null}

      {autoCleanF16 ? (
        <div className="export-panel-warning">
          量化档位为 <span className="mono">{preview.quant}</span>：量化完成后将自动清理中间文件{" "}
          <span className="mono">model-f16.gguf</span> 以节省磁盘空间。
        </div>
      ) : null}

      <div className="chips">
        <span className="chip">
          导出 ID：<span className="mono">{preview.export_id || "—"}</span>
        </span>
        <span className="chip">格式：{exportFormatLabel(preview.format)}</span>
        <span className="chip">
          权重版本：<span className="mono">{preview.adapter || "默认最新"}</span>
        </span>
        <span className="chip">
          输出目录：<span className="mono">{preview.local_path || preview.output_dir || "—"}</span>
        </span>
      </div>

      {!simpleMode && preview.commands.length > 0 ? (
        <pre className="export-panel-cmd">{preview.commands.join("\n")}</pre>
      ) : null}

      {!simpleMode && preview.cli ? (
        <p className="muted small">
          等价 CLI：<code className="cli">{preview.cli}</code>
        </p>
      ) : null}

      <div className="export-panel-actions">
        <button
          type="button"
          className="primary-btn"
          disabled={starting || previewing}
          onClick={onStart}
        >
          <PlayIcon size={14} /> {starting ? "正在提交导出…" : "开始后台导出"}
        </button>
        <button type="button" disabled={starting} onClick={onCancel}>
          收起预检
        </button>
      </div>
    </div>
  );
}

function ExportHistoryCard(props: {
  item: ModelExportItem;
  downloadingKey: string | null;
  confirmingCleanup: boolean;
  cleaning: boolean;
  onDownload: (exportId: string, relPath: string) => void;
  onCopy: (text: string, label: string) => void;
  onRequestCleanup: (exportId: string) => void;
  onConfirmCleanup: (exportId: string) => void;
  onCancelCleanup: () => void;
}) {
  const {
    item,
    downloadingKey,
    confirmingCleanup,
    cleaning,
    onDownload,
    onCopy,
    onRequestCleanup,
    onConfirmCleanup,
    onCancelCleanup,
  } = props;
  const tplBadge = templateFamilyBadge(item.template ?? "", item.template_warning);
  const visibleFiles = item.files.filter((file) => isDownloadableExportFile(file.path));
  const guides = buildClientGuides(item);
  const canCleanupRemote = Boolean(item.remote_target && !item.remote_cleaned);

  return (
    <article className="export-panel-item">
      <div className="export-panel-header">
        <div className="judge-wins-row">
          <strong className="mono">{item.export_id}</strong>
          <span className="badge ok">{exportFormatLabel(item.format)}</span>
          {item.quant ? <span className="badge mono">{item.quant}</span> : null}
          {item.template ? (
            <span className={tplBadge.isFallback ? "badge warn" : "badge"}>{tplBadge.label}</span>
          ) : null}
          <span className={item.git_ignored ? "badge ok" : "badge warn"}>
            {item.git_ignored ? "Git 已忽略" : "未在 .gitignore"}
          </span>
          {item.remote_target ? (
            <span className="badge">远端：{item.remote_target}</span>
          ) : null}
          {item.remote_target && item.remote_cleaned ? (
            <span className="badge ok">云端临时产物已清理</span>
          ) : null}
          {item.cleaned_intermediate.length > 0 ? (
            <span className="badge ok">
              已清理中间文件：{item.cleaned_intermediate.join("、")}
            </span>
          ) : null}
        </div>
        <span className="muted small mono">{item.created_at ?? ""}</span>
      </div>

      {canCleanupRemote ? (
        confirmingCleanup ? (
          <div
            className="inline-confirm"
            role="alertdialog"
            aria-label={`确认清理远端导出 ${item.export_id} 临时产物`}
          >
            <span className="inline-confirm-text small">
              确认清理远端「<span className="mono">{item.remote_target}</span>」上本次导出的临时产物？
            </span>
            <div className="inline-confirm-actions">
              <button
                type="button"
                className="danger"
                disabled={cleaning}
                onClick={() => onConfirmCleanup(item.export_id)}
              >
                {cleaning ? "清理中…" : "确认清理"}
              </button>
              <button type="button" disabled={cleaning} onClick={onCancelCleanup}>
                取消
              </button>
            </div>
          </div>
        ) : (
          <div className="export-panel-actions">
            <button
              type="button"
              disabled={cleaning}
              onClick={() => onRequestCleanup(item.export_id)}
            >
              清理云端临时产物
            </button>
          </div>
        )
      ) : null}

      {tplBadge.warning ? (
        <div className="export-panel-warning">
          <AlertTriangleIcon size={14} /> {tplBadge.warning}
        </div>
      ) : null}

      {item.local_path ? (
        <div className="eval-compare-header">
          <span className="small muted">
            本地路径：<span className="mono">{item.local_path}</span>
          </span>
          <button type="button" onClick={() => onCopy(item.local_path, "本地路径")}>
            <CopyIcon size={13} /> 复制路径
          </button>
        </div>
      ) : null}

      {visibleFiles.length > 0 ? (
        <ul className="dev-export-checks">
          {visibleFiles.map((file) => {
            const key = `${item.export_id}:${file.path}`;
            const busy = downloadingKey === key;
            return (
              <li key={key} className="dev-export-check-row">
                <div>
                  <div className="mono">{file.path}</div>
                  <div className="muted small">体积：{formatBytes(file.size)}</div>
                </div>
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => onDownload(item.export_id, file.path)}
                >
                  <DownloadIcon size={13} /> {busy ? "下载中…" : "下载文件"}
                </button>
              </li>
            );
          })}
        </ul>
      ) : (
        <p className="muted small">当前导出记录暂无可下载的产物文件。</p>
      )}

      <details>
        <summary className="small">本地工具接入指引（Ollama / LM Studio / Cherry Studio）</summary>
        <div className="export-panel-list">
          {guides.ollama ? (
            <div className="export-panel-field">
              <div className="eval-compare-header">
                <span className="small muted">
                  <strong>Ollama</strong>
                </span>
                <button
                  type="button"
                  onClick={() => onCopy(guides.ollama ?? "", "Ollama 命令")}
                >
                  <CopyIcon size={13} /> 复制命令
                </button>
              </div>
              <pre className="export-panel-cmd">{guides.ollama}</pre>
            </div>
          ) : item.format === "gguf" ? (
            <div className="export-panel-field">
              <span className="small muted">
                <strong>Ollama</strong>
              </span>
              <p className="muted small">
                GGUF 文件可直接导入 LM Studio；如需 Modelfile 一键注册 Ollama，请改用 Ollama 格式导出。
              </p>
            </div>
          ) : null}
          <div className="export-panel-field">
            <div className="eval-compare-header">
              <span className="small muted">
                <strong>LM Studio</strong>
              </span>
              <button type="button" onClick={() => onCopy(guides.lmStudio, "LM Studio 指引")}>
                <CopyIcon size={13} /> 复制指引
              </button>
            </div>
            <pre className="export-panel-cmd">{guides.lmStudio}</pre>
          </div>
          <div className="export-panel-field">
            <div className="eval-compare-header">
              <span className="small muted">
                <strong>Cherry Studio</strong>
              </span>
              <button type="button" onClick={() => onCopy(guides.cherry, "Cherry Studio 指引")}>
                <CopyIcon size={13} /> 复制指引
              </button>
            </div>
            <pre className="export-panel-cmd">{guides.cherry}</pre>
          </div>
        </div>
      </details>
    </article>
  );
}

/** M1-E 模型导出与本地部署面板：支持 merged/gguf/ollama、五族模板预检、llama.cpp 门控与鉴权单文件下载。 */
export function ExportDeployPanel({
  name,
  token,
  simpleMode = false,
  targets = [],
  onExportJobStarted,
  onOpenLog,
  onAuthError,
}: ExportDeployPanelProps) {
  const [adapters, setAdapters] = useState<AdapterInfo[]>([]);
  const [selectedAdapter, setSelectedAdapter] = useState("");
  const [selectedTarget, setSelectedTarget] = useState("");
  const [format, setFormat] = useState<ModelExportFormat>("gguf");
  const [quant, setQuant] = useState<ModelExportQuant>("q4_k_m");
  const [ollamaName, setOllamaName] = useState("");
  const [registerOllama, setRegisterOllama] = useState(false);

  const [llamaStatus, setLlamaStatus] = useState<LlamaCppStatus | null>(null);
  const [llamaModalOpen, setLlamaModalOpen] = useState(false);
  const [exportsList, setExportsList] = useState<ModelExportItem[]>([]);
  const [loading, setLoading] = useState(false);
  const [previewing, setPreviewing] = useState(false);
  const [starting, setStarting] = useState(false);
  const [downloadingKey, setDownloadingKey] = useState<string | null>(null);
  const [confirmCleanupId, setConfirmCleanupId] = useState<string | null>(null);
  const [cleaningId, setCleaningId] = useState<string | null>(null);

  const [preview, setPreview] = useState<ModelExportPreview | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [jobNotice, setJobNotice] = useState<JobNotice | null>(null);

  const effectiveTarget = targets.some((item) => item.alias === selectedTarget)
    ? selectedTarget
    : "";

  const epochRef = useRef(0);
  const previewEpochRef = useRef(0);
  const onAuthErrorRef = useRef(onAuthError);
  onAuthErrorRef.current = onAuthError;

  const refreshAll = useCallback(
    async (epoch: number) => {
      setLoading(true);
      setError(null);
      try {
        const [adapterRes, llamaRes, exportItems] = await Promise.all([
          fetchAdapters(name, token),
          fetchLlamaCppStatus(token),
          fetchModelExports(name, token),
        ]);
        if (epochRef.current !== epoch) return;
        setAdapters(adapterRes.adapters);
        setSelectedAdapter((prev) => {
          if (prev && adapterRes.adapters.some((item) => item.path === prev)) {
            return prev;
          }
          if (adapterRes.newest) return adapterRes.newest;
          return adapterRes.adapters[0]?.path ?? "";
        });
        setLlamaStatus(llamaRes);
        setExportsList(exportItems);
      } catch (cause) {
        if (epochRef.current !== epoch) return;
        forwardAuthError(cause, onAuthErrorRef.current);
        setError(`读取导出状态失败：${errorText(cause)}`);
      } finally {
        if (epochRef.current === epoch) setLoading(false);
      }
    },
    [name, token],
  );

  useEffect(() => {
    epochRef.current += 1;
    previewEpochRef.current += 1;
    const epoch = epochRef.current;
    setAdapters([]);
    setSelectedAdapter("");
    setSelectedTarget("");
    setLlamaStatus(null);
    setLlamaModalOpen(false);
    setExportsList([]);
    setPreview(null);
    setError(null);
    setNotice(null);
    setJobNotice(null);
    setPreviewing(false);
    setStarting(false);
    setDownloadingKey(null);
    setConfirmCleanupId(null);
    setCleaningId(null);
    setOllamaName("");
    setRegisterOllama(false);
    void refreshAll(epoch);
    return () => {
      epochRef.current += 1;
      previewEpochRef.current += 1;
    };
  }, [name, token, refreshAll]);

  function clearPreview(): void {
    previewEpochRef.current += 1;
    setPreview(null);
    setPreviewing(false);
  }

  async function handlePreview(): Promise<void> {
    if (previewing || starting) return;
    const epoch = epochRef.current;
    const previewEpoch = (previewEpochRef.current += 1);
    setPreviewing(true);
    setError(null);
    setNotice(null);
    try {
      const req = buildExportRequest({
        format,
        adapter: selectedAdapter,
        quant,
        ollamaName,
        registerOllama,
        target: effectiveTarget,
      });
      const result = await previewModelExport(name, token, req);
      if (epochRef.current !== epoch || previewEpochRef.current !== previewEpoch) return;
      setPreview(result);
    } catch (cause) {
      if (epochRef.current !== epoch || previewEpochRef.current !== previewEpoch) return;
      forwardAuthError(cause, onAuthErrorRef.current);
      setPreview(null);
      setError(`导出预检失败：${errorText(cause)}`);
    } finally {
      if (epochRef.current === epoch && previewEpochRef.current === previewEpoch) {
        setPreviewing(false);
      }
    }
  }

  async function handleStartExport(): Promise<void> {
    if (starting || previewing || !preview) return;
    const epoch = epochRef.current;
    setStarting(true);
    setError(null);
    setNotice(null);
    setJobNotice(null);
    try {
      const req = buildExportRequest({
        format,
        adapter: selectedAdapter,
        quant,
        ollamaName,
        registerOllama,
        target: effectiveTarget,
      });
      const result = await startModelExport(name, token, req, newIdempotencyKey());
      if (epochRef.current !== epoch) return;
      clearPreview();
      setJobNotice({
        jobId: result.job.id,
        text: `${result.replayed ? "已复用后台导出任务" : "已启动后台导出任务"} ${result.job.id}（${result.job.status}）`,
      });
      onExportJobStarted?.(result.job);
      const refreshed = await fetchModelExports(name, token).catch((refreshCause: unknown) => {
        if (epochRef.current === epoch) {
          forwardAuthError(refreshCause, onAuthErrorRef.current);
        }
        return null;
      });
      if (epochRef.current === epoch && refreshed) {
        setExportsList(refreshed);
      }
    } catch (cause) {
      if (epochRef.current !== epoch) return;
      forwardAuthError(cause, onAuthErrorRef.current);
      setError(`启动后台导出失败：${errorText(cause)}`);
    } finally {
      if (epochRef.current === epoch) setStarting(false);
    }
  }

  async function handleDownload(exportId: string, relPath: string): Promise<void> {
    const key = `${exportId}:${relPath}`;
    if (downloadingKey !== null) return;
    const epoch = epochRef.current;
    setDownloadingKey(key);
    setError(null);
    setNotice(null);
    try {
      const filename = await downloadExportFile(name, exportId, relPath, token);
      if (epochRef.current !== epoch) return;
      setNotice(`已开始下载导出文件：${filename}`);
    } catch (cause) {
      if (epochRef.current !== epoch) return;
      forwardAuthError(cause, onAuthErrorRef.current);
      setError(`下载导出文件失败：${errorText(cause)}`);
    } finally {
      if (epochRef.current === epoch) setDownloadingKey(null);
    }
  }

  async function handleConfirmCleanup(exportId: string): Promise<void> {
    if (cleaningId !== null) return;
    const epoch = epochRef.current;
    setCleaningId(exportId);
    setError(null);
    setNotice(null);
    try {
      const res = await cleanupRemoteExport(name, exportId, true, token);
      if (epochRef.current !== epoch) return;
      setConfirmCleanupId(null);
      setExportsList((prev) =>
        prev.map((item) =>
          item.export_id === exportId
            ? { ...item, remote_cleaned: res.remote_cleaned }
            : item,
        ),
      );
      setNotice(`已清理导出 ${exportId} 的云端临时产物。`);
    } catch (cause) {
      if (epochRef.current !== epoch) return;
      forwardAuthError(cause, onAuthErrorRef.current);
      setConfirmCleanupId(null);
      setError(`清理云端临时产物失败：${errorText(cause)}`);
    } finally {
      if (epochRef.current === epoch) setCleaningId(null);
    }
  }

  return (
    <section className="card export-panel-root">
      <div className="export-panel-header">
        <div>
          <h3>模型导出与本地部署</h3>
          <p className="muted small">
            先预检五族对话模板与输出目录，再发起后台合并 / GGUF / Ollama 导出任务。
          </p>
        </div>
        <div className="export-panel-actions">
          {llamaStatus ? (
            <span className={llamaStatus.installed ? "badge ok" : "badge warn"}>
              llama.cpp：{llamaStatus.installed ? "已就绪" : "未安装"}
            </span>
          ) : null}
          <button
            type="button"
            disabled={!llamaStatus}
            onClick={() => setLlamaModalOpen(true)}
          >
            <SettingsIcon size={14} /> 配置 llama.cpp
          </button>
          <button
            type="button"
            disabled={loading}
            onClick={() => void refreshAll(epochRef.current)}
          >
            <RefreshIcon size={14} /> {loading ? "刷新中…" : "刷新"}
          </button>
        </div>
      </div>

      {llamaStatus && !llamaStatus.installed && format !== "merged" ? (
        <div className="export-panel-warning">
          <AlertTriangleIcon size={14} /> 当前未检测到 llama.cpp 转换工具；GGUF / Ollama 导出前可通过{" "}
          <span className="mono">{llamaStatus.env_var || "FTFLOW_LLAMA_CPP_DIR"}</span> 指定离线目录，或点击「配置 llama.cpp」查看详情。
        </div>
      ) : null}

      <div className="export-panel-form">
        <div className="export-panel-field">
          <label htmlFor="ftflow-export-adapter">微调权重版本</label>
          <select
            id="ftflow-export-adapter"
            value={selectedAdapter}
            disabled={loading || previewing || starting}
            onChange={(event) => {
              setSelectedAdapter(event.target.value);
              clearPreview();
            }}
          >
            <option value="">默认最新微调权重</option>
            {adapters.map((item) => (
              <option key={item.path} value={item.path}>
                {item.exp_id || item.name}
              </option>
            ))}
          </select>
        </div>

        {targets.length > 0 ? (
          <div className="export-panel-field">
            <label htmlFor="ftflow-export-target">执行位置</label>
            <select
              id="ftflow-export-target"
              value={effectiveTarget}
              disabled={previewing || starting}
              onChange={(event) => {
                setSelectedTarget(event.target.value);
                clearPreview();
              }}
            >
              <option value="">本机</option>
              {targets.map((target) => (
                <option key={target.alias} value={target.alias}>
                  {target.alias}
                </option>
              ))}
            </select>
          </div>
        ) : null}

        <div className="export-panel-field">
          <label htmlFor="ftflow-export-format">导出格式</label>
          <select
            id="ftflow-export-format"
            value={format}
            disabled={previewing || starting}
            onChange={(event) => {
              const value = event.target.value;
              if (value === "merged" || value === "gguf" || value === "ollama") {
                setFormat(value);
                clearPreview();
              }
            }}
          >
            {FORMAT_OPTIONS.map((opt) => (
              <option key={opt} value={opt}>
                {exportFormatLabel(opt)}
              </option>
            ))}
          </select>
        </div>

        {format !== "merged" ? (
          <div className="export-panel-field">
            <label htmlFor="ftflow-export-quant">量化档位</label>
            <select
              id="ftflow-export-quant"
              value={quant}
              disabled={previewing || starting}
              onChange={(event) => {
                const value = event.target.value;
                if (value === "q4_k_m" || value === "q8_0" || value === "f16") {
                  setQuant(value);
                  clearPreview();
                }
              }}
            >
              {QUANT_OPTIONS.map((opt) => (
                <option key={opt} value={opt}>
                  {opt}
                </option>
              ))}
            </select>
            <span className="muted small">{quantOptionHint(quant)}</span>
          </div>
        ) : null}

        {format === "ollama" ? (
          <div className="export-panel-field">
            <label htmlFor="ftflow-export-ollama-name">Ollama 模型名（可选）</label>
            <input
              id="ftflow-export-ollama-name"
              type="text"
              placeholder="例如：my-assistant"
              value={ollamaName}
              disabled={previewing || starting}
              onChange={(event) => {
                setOllamaName(event.target.value);
                clearPreview();
              }}
            />
            <label className="inline-param">
              <input
                type="checkbox"
                checked={registerOllama}
                disabled={previewing || starting}
                onChange={(event) => {
                  setRegisterOllama(event.target.checked);
                  clearPreview();
                }}
              />
              <span className="small">导出后自动注册到本机 Ollama</span>
            </label>
          </div>
        ) : null}
      </div>

      <div className="export-panel-actions">
        <button
          type="button"
          className="primary-btn"
          disabled={previewing || starting}
          onClick={() => void handlePreview()}
        >
          {previewing ? "预检中…" : "预检导出"}
        </button>
      </div>

      {error ? (
        <div className="notice error" role="alert">
          {error}
        </div>
      ) : null}
      {notice ? (
        <p className="banner ok-banner">
          <CheckCircleIcon size={14} /> {notice}
        </p>
      ) : null}
      {jobNotice ? (
        <div className="banner ok-banner">
          <CheckCircleIcon size={14} /> {jobNotice.text}{" "}
          {onOpenLog ? (
            <button type="button" onClick={() => onOpenLog(jobNotice.jobId)}>
              查看日志
            </button>
          ) : null}
        </div>
      ) : null}

      {preview ? (
        <ExportPreviewCard
          preview={preview}
          simpleMode={simpleMode}
          previewing={previewing}
          starting={starting}
          onStart={() => void handleStartExport()}
          onCancel={clearPreview}
        />
      ) : null}

      <div className="export-panel-list">
        <div className="export-panel-header">
          <h4>已导出记录（{exportsList.length}）</h4>
        </div>
        {exportsList.length === 0 ? (
          <p className="muted small">
            还没有已完成的模型导出记录。点击上方「预检导出」即可生成新的导出包。
          </p>
        ) : (
          exportsList.map((item) => (
            <ExportHistoryCard
              key={item.export_id}
              item={item}
              downloadingKey={downloadingKey}
              confirmingCleanup={confirmCleanupId === item.export_id}
              cleaning={cleaningId === item.export_id}
              onDownload={(exportId, relPath) => void handleDownload(exportId, relPath)}
              onCopy={(text, label) => copyToClipboard(text, label, setNotice)}
              onRequestCleanup={(exportId) => {
                setError(null);
                setNotice(null);
                setConfirmCleanupId(exportId);
              }}
              onConfirmCleanup={(exportId) => void handleConfirmCleanup(exportId)}
              onCancelCleanup={() => setConfirmCleanupId(null)}
            />
          ))
        )}
      </div>

      {llamaModalOpen && llamaStatus ? (
        <LlamaCppConfirmModal
          status={llamaStatus}
          token={token}
          onClose={() => setLlamaModalOpen(false)}
          onInstalled={(next) => {
            setLlamaStatus(next);
            setLlamaModalOpen(false);
            setNotice("llama.cpp 已安装并完成校验。");
          }}
          onAuthError={onAuthError}
        />
      ) : null}
    </section>
  );
}
