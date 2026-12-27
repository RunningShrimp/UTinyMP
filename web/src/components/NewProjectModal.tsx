import { useEffect, useRef, useState } from "react";
import type { DragEvent, FormEvent } from "react";
import {
  createProject,
  downloadDataTemplate,
  importUploadedData,
  loadTutorialIntoProject,
  newIdempotencyKey,
  previewUploadedSheet,
  uploadDataFile,
  type CreateProjectMethod,
  type DataTemplateFormat,
  type ImportUploadedDataResult,
  type UploadDataResult,
} from "../lib/api";
import { toApiProjectMethod } from "../lib/m1a_fixes";
import { formatBytes, suggestSlugFromDisplayName } from "../lib/m1b_helpers";
import {
  asImportFormat,
  hasAllowedUploadExtension,
  readinessBadge,
  templateFormats,
} from "../lib/m1c_helpers";
import { FriendlyErrorBanner } from "./FriendlyErrorBanner";

const PROJECT_NAME_RE = /^[a-z][a-z0-9-]{1,38}$/;
const MAX_DISPLAY_NAME_LEN = 80;
const MAX_UPLOAD_BYTES = 100 * 1024 * 1024;
const MAX_PREVIEW_ROWS = 20;
const PREVIEW_CELL_MAX_CHARS = 140;
const DEFAULT_BASE_MODEL_LABEL = "Qwen2.5-0.5B";

type WizardStep = "create" | "upload" | "done";

export type NewProjectModalProps = {
  mode: "create" | "upload";
  token: string;
  /** mode="upload" 时要导入数据的已有工程名。 */
  projectName?: string;
  simpleMode?: boolean;
  /** 第 1 步创建工程成功后立即通知父级刷新工程列表。 */
  onProjectCreated?: (name: string) => void;
  /** 第 2 步导入数据成功后立即通知父级刷新数据状态。 */
  onDataImported?: (name: string) => void;
  /** 关闭弹窗；若传入工程名则由父级自动选中该工程。 */
  onClose: (selectedProject?: string) => void;
};

function assertNever(value: never): never {
  throw new Error(`未处理的向导步骤：${String(value)}`);
}

function hasControlChars(value: string): boolean {
  for (let i = 0; i < value.length; i += 1) {
    const code = value.charCodeAt(i);
    if (code < 0x20 || code === 0x7f) return true;
  }
  return false;
}

function formatPreviewCell(value: unknown): string {
  if (value === null || value === undefined) return "—";
  const raw = typeof value === "string" ? value : JSON.stringify(value);
  if (raw.length <= PREVIEW_CELL_MAX_CHARS) return raw;
  return `${raw.slice(0, PREVIEW_CELL_MAX_CHARS)}…`;
}

function deriveColumns(preview: UploadDataResult): string[] {
  if (preview.columns.length > 0) return preview.columns;
  const seen: string[] = [];
  for (const row of preview.preview_rows) {
    for (const key of Object.keys(row)) {
      if (!seen.includes(key)) seen.push(key);
    }
  }
  return seen;
}

function wizardStepLabel(step: WizardStep): string {
  switch (step) {
    case "create":
      return "1. 建任务";
    case "upload":
      return "2. 拖入数据 & 列映射";
    case "done":
      return "3. 导入完成";
    default:
      return assertNever(step);
  }
}

export function NewProjectModal({
  mode,
  token,
  projectName,
  simpleMode = true,
  onProjectCreated,
  onDataImported,
  onClose,
}: NewProjectModalProps) {
  const [step, setStep] = useState<WizardStep>(mode === "upload" ? "upload" : "create");
  const [activeProject, setActiveProject] = useState(
    mode === "upload" ? (projectName ?? "") : "",
  );

  // 步骤 1：创建工程表单（中文显示名主输入 + 可编辑自动 slug）
  const [displayNameInput, setDisplayNameInput] = useState("");
  const [nameInput, setNameInput] = useState("");
  const [slugManuallyEdited, setSlugManuallyEdited] = useState(false);
  const [formTouched, setFormTouched] = useState(false);
  const [goalInput, setGoalInput] = useState("");
  const [baseModelInput, setBaseModelInput] = useState("");
  const [method, setMethod] = useState<"auto" | CreateProjectMethod>("auto");
  const [createBusy, setCreateBusy] = useState(false);
  const [createError, setCreateError] = useState<unknown>(null);
  const [createdCli, setCreatedCli] = useState<string | null>(null);
  const createKeyRef = useRef<{ signature: string; key: string } | null>(null);

  // 步骤 2：上传预览 & 列映射 & 多 Sheet / 模板 / 内置样例
  const [dragging, setDragging] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [sheetLoading, setSheetLoading] = useState(false);
  const [downloadingFmt, setDownloadingFmt] = useState<DataTemplateFormat | null>(null);
  const [tutorialBusy, setTutorialBusy] = useState(false);
  const [uploadError, setUploadError] = useState<unknown>(null);
  const [preview, setPreview] = useState<UploadDataResult | null>(null);
  const [promptCol, setPromptCol] = useState("");
  const [responseCol, setResponseCol] = useState("");
  const [systemCol, setSystemCol] = useState("");
  const [importing, setImporting] = useState(false);
  const [importError, setImportError] = useState<unknown>(null);
  const importKeyRef = useRef<{ signature: string; key: string } | null>(null);
  const tutorialKeyRef = useRef<{ project: string; key: string } | null>(null);
  const tutorialBusyRef = useRef(false);
  const sheetEpochRef = useRef(0);
  const mountedRef = useRef(true);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  // 步骤 3：导入结果
  const [importResult, setImportResult] = useState<ImportUploadedDataResult | null>(null);

  const anyBusy = createBusy || uploading || sheetLoading || importing || tutorialBusy;
  const trimmedDisplay = displayNameInput.trim();
  const trimmedName = nameInput.trim();
  const displayTooLong = displayNameInput.length > MAX_DISPLAY_NAME_LEN;
  const displayHasCtrl = hasControlChars(displayNameInput);
  const isNameValid = trimmedName.length === 0 || PROJECT_NAME_RE.test(trimmedName);
  const hasIdentity = trimmedDisplay.length > 0 || trimmedName.length > 0;
  const canCreate = hasIdentity && !displayTooLong && !displayHasCtrl && isNameValid;
  const suggestedSlug = suggestSlugFromDisplayName(trimmedDisplay);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      sheetEpochRef.current += 1;
    };
  }, []);

  useEffect(() => {
    function handleKeyDown(event: KeyboardEvent): void {
      if (event.key === "Escape" && !anyBusy) {
        onClose(activeProject || undefined);
      }
    }
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [anyBusy, activeProject, onClose]);

  function handleDisplayNameChange(nextValue: string): void {
    setDisplayNameInput(nextValue);
    if (!slugManuallyEdited) {
      setNameInput(suggestSlugFromDisplayName(nextValue));
    }
  }

  async function handleCreateSubmit(event: FormEvent): Promise<void> {
    event.preventDefault();
    setFormTouched(true);
    if (!hasIdentity) {
      setCreateError(new Error("请填写中文显示名或英文标识（slug），至少填写一项。"));
      return;
    }
    if (displayTooLong || displayHasCtrl) {
      setCreateError(new Error(`中文显示名不能超过 ${MAX_DISPLAY_NAME_LEN} 个字符，且不能包含控制字符。`));
      return;
    }
    if (!isNameValid) {
      setCreateError(
        new Error("英文标识（slug）格式不合法：须以小写字母开头，2–39 位，仅含小写字母、数字和连字符 -"),
      );
      return;
    }
    const payload = {
      name: trimmedName || null,
      display_name: trimmedDisplay || null,
      goal: goalInput.trim() || null,
      base_model: baseModelInput.trim() || null,
      task: "sft" as const,
      method: toApiProjectMethod(method),
    };
    const signature = JSON.stringify(payload);
    if (!createKeyRef.current || createKeyRef.current.signature !== signature) {
      createKeyRef.current = { signature, key: newIdempotencyKey() };
    }
    setCreateBusy(true);
    setCreateError(null);
    try {
      const result = await createProject(token, payload, createKeyRef.current.key);
      createKeyRef.current = null;
      const createdName = result.project.name || trimmedName;
      setActiveProject(createdName);
      setCreatedCli(result.cli || null);
      onProjectCreated?.(createdName);
      setStep("upload");
    } catch (caught) {
      setCreateError(caught);
    } finally {
      setCreateBusy(false);
    }
  }

  async function handleSelectedFile(file: File | null): Promise<void> {
    if (!file || !activeProject) return;
    setUploadError(null);
    setImportError(null);
    if (!hasAllowedUploadExtension(file.name)) {
      setUploadError(new Error("仅支持 .jsonl、.json、.csv 或 .xlsx 格式的数据文件。"));
      return;
    }
    if (file.size === 0) {
      setUploadError(new Error("所选文件为空，请选择包含训练数据的文件。"));
      return;
    }
    if (file.size > MAX_UPLOAD_BYTES) {
      setUploadError(
        new Error(`文件大小（${formatBytes(file.size)}）超过 100 MiB 上限，请拆分或精简后再上传。`),
      );
      return;
    }
    sheetEpochRef.current += 1;
    const uploadEpoch = sheetEpochRef.current;
    setUploading(true);
    try {
      const result = await uploadDataFile(activeProject, token, file);
      if (!mountedRef.current || sheetEpochRef.current !== uploadEpoch) return;
      setPreview(result);
      setPromptCol(result.suggested_mapping.prompt ?? "");
      setResponseCol(result.suggested_mapping.response ?? "");
      setSystemCol(result.suggested_mapping.system ?? "");
      importKeyRef.current = null;
    } catch (caught) {
      if (!mountedRef.current || sheetEpochRef.current !== uploadEpoch) return;
      setUploadError(caught);
    } finally {
      if (mountedRef.current && sheetEpochRef.current === uploadEpoch) {
        setUploading(false);
      }
    }
  }

  async function handleSheetChange(nextSheet: string): Promise<void> {
    if (!preview || !activeProject || nextSheet === preview.selected_sheet) return;
    sheetEpochRef.current += 1;
    const epoch = sheetEpochRef.current;
    setSheetLoading(true);
    setUploadError(null);
    setImportError(null);
    try {
      const refreshed = await previewUploadedSheet(
        activeProject,
        token,
        preview.upload_id,
        nextSheet,
      );
      if (!mountedRef.current || sheetEpochRef.current !== epoch) return;
      setPreview(refreshed);
      setPromptCol(refreshed.suggested_mapping.prompt ?? "");
      setResponseCol(refreshed.suggested_mapping.response ?? "");
      setSystemCol(refreshed.suggested_mapping.system ?? "");
      importKeyRef.current = null;
    } catch (caught) {
      if (!mountedRef.current || sheetEpochRef.current !== epoch) return;
      setUploadError(caught);
    } finally {
      if (mountedRef.current && sheetEpochRef.current === epoch) {
        setSheetLoading(false);
      }
    }
  }

  async function handleDownloadTemplate(fmt: DataTemplateFormat): Promise<void> {
    if (downloadingFmt !== null) return;
    setDownloadingFmt(fmt);
    setUploadError(null);
    try {
      await downloadDataTemplate(fmt, token);
    } catch (caught) {
      if (mountedRef.current) setUploadError(caught);
    } finally {
      if (mountedRef.current) setDownloadingFmt(null);
    }
  }

  async function handleLoadTutorial(): Promise<void> {
    if (!activeProject || tutorialBusyRef.current || anyBusy) return;
    tutorialBusyRef.current = true;
    setTutorialBusy(true);
    setUploadError(null);
    setImportError(null);
    if (!tutorialKeyRef.current || tutorialKeyRef.current.project !== activeProject) {
      tutorialKeyRef.current = { project: activeProject, key: newIdempotencyKey() };
    }
    try {
      const result = await loadTutorialIntoProject(
        activeProject,
        token,
        tutorialKeyRef.current.key,
      );
      tutorialKeyRef.current = null;
      if (!mountedRef.current) return;
      setImportResult(result);
      onDataImported?.(activeProject);
      setStep("done");
    } catch (caught) {
      if (mountedRef.current) setImportError(caught);
    } finally {
      tutorialBusyRef.current = false;
      if (mountedRef.current) setTutorialBusy(false);
    }
  }

  function handleDrop(event: DragEvent<HTMLDivElement>): void {
    event.preventDefault();
    event.stopPropagation();
    setDragging(false);
    if (uploading || sheetLoading || importing || tutorialBusy) return;
    const dropped = event.dataTransfer.files[0] ?? null;
    void handleSelectedFile(dropped);
  }

  function handleDragOver(event: DragEvent<HTMLDivElement>): void {
    event.preventDefault();
    event.stopPropagation();
    if (!dragging) setDragging(true);
  }

  function handleDragLeave(event: DragEvent<HTMLDivElement>): void {
    event.preventDefault();
    event.stopPropagation();
    if (
      event.relatedTarget instanceof Node &&
      event.currentTarget.contains(event.relatedTarget)
    ) {
      return;
    }
    setDragging(false);
  }

  async function handleConfirmImport(): Promise<void> {
    if (!preview || !activeProject) return;
    const isChat = preview.detected_format === "chat";
    if (!isChat && (!promptCol || !responseCol)) {
      setImportError(new Error("请先选择「提问（prompt）」与「回答（response）」对应的列。"));
      return;
    }
    const payload = {
      upload_id: preview.upload_id,
      format: asImportFormat(preview.format),
      sheet: preview.selected_sheet ?? null,
      mapping: isChat
        ? null
        : {
            prompt: promptCol,
            response: responseCol,
            system: systemCol || null,
          },
    };
    const signature = JSON.stringify(payload);
    if (!importKeyRef.current || importKeyRef.current.signature !== signature) {
      importKeyRef.current = { signature, key: newIdempotencyKey() };
    }
    setImporting(true);
    setImportError(null);
    try {
      const result = await importUploadedData(
        activeProject,
        token,
        payload,
        importKeyRef.current.key,
      );
      if (!mountedRef.current) return;
      setImportResult(result);
      onDataImported?.(activeProject);
      setStep("done");
    } catch (caught) {
      if (mountedRef.current) setImportError(caught);
    } finally {
      if (mountedRef.current) setImporting(false);
    }
  }

  function resetUpload(): void {
    sheetEpochRef.current += 1;
    setPreview(null);
    setSheetLoading(false);
    setPromptCol("");
    setResponseCol("");
    setSystemCol("");
    setUploadError(null);
    setImportError(null);
    importKeyRef.current = null;
    if (fileInputRef.current) fileInputRef.current.value = "";
  }

  function renderStepIndicator() {
    if (mode === "upload") return null;
    const steps: WizardStep[] = ["create", "upload", "done"];
    const currentIndex = steps.indexOf(step);
    return (
      <div className="wizard-steps" aria-label="向导进度">
        {steps.map((item, idx) => {
          const stateClass =
            idx < currentIndex ? "done" : idx === currentIndex ? "active" : "pending";
          return (
            <span key={item} className={`wizard-step-pill ${stateClass}`}>
              {wizardStepLabel(item)}
            </span>
          );
        })}
      </div>
    );
  }

  function renderCreateStep() {
    const showNameInvalid = trimmedName.length > 0 && !isNameValid;
    const showIdentityEmpty = formTouched && !hasIdentity;
    const pureNonAscii = trimmedDisplay.length > 0 && suggestedSlug === "";
    return (
      <form className="modal-form" onSubmit={(event) => void handleCreateSubmit(event)}>
        <div className="modal-body">
          <p className="muted small">
            直接填写中文项目名称即可开始；系统会自动生成英文目录标识（slug），也可以按需微调。建好后立即可以拖入本地数据。
          </p>

          <div className="form-field">
            <label htmlFor="ftflow-new-display-name">
              项目名称（中文显示名） <span className="required-mark">*</span>
            </label>
            <input
              id="ftflow-new-display-name"
              type="text"
              autoFocus
              maxLength={MAX_DISPLAY_NAME_LEN}
              placeholder="例如：客服售后问答助手"
              value={displayNameInput}
              onChange={(event) => handleDisplayNameChange(event.target.value)}
              onBlur={() => setFormTouched(true)}
              disabled={createBusy}
            />
            {displayHasCtrl ? (
              <span className="field-error">显示名不能包含控制字符或换行。</span>
            ) : displayTooLong ? (
              <span className="field-error">显示名长度不能超过 {MAX_DISPLAY_NAME_LEN} 个字符。</span>
            ) : showIdentityEmpty ? (
              <span className="field-error">请填写中文项目名称（或下方英文标识）。</span>
            ) : (
              <span className="field-hint">
                支持中文与空格，会展示在侧边栏与任务标题中，随时可以在「管理工程」里重命名。
              </span>
            )}
          </div>

          <div className="form-field">
            <div className="slug-label-row">
              <label htmlFor="ftflow-new-name">英文目录标识（slug，可选）</label>
              {slugManuallyEdited && trimmedDisplay ? (
                <button
                  type="button"
                  className="link-btn"
                  disabled={createBusy}
                  onClick={() => {
                    setSlugManuallyEdited(false);
                    setNameInput(suggestSlugFromDisplayName(displayNameInput));
                  }}
                >
                  按名称重新生成
                </button>
              ) : null}
            </div>
            <input
              id="ftflow-new-name"
              type="text"
              maxLength={39}
              placeholder={
                pureNonAscii ? "留空自动生成（例如 proj-xxxxxxxx）" : "例如：cs-faq-bot（留空自动生成）"
              }
              value={nameInput}
              onChange={(event) => {
                setSlugManuallyEdited(true);
                setNameInput(event.target.value);
              }}
              disabled={createBusy}
            />
            {showNameInvalid ? (
              <span className="field-error">
                格式不符合要求：必须以小写字母开头，长度 2–39 位，仅允许小写字母、数字和连字符
                -（如 cs-faq-bot）。
              </span>
            ) : pureNonAscii && trimmedName === "" ? (
              <span className="field-hint">
                纯中文名称留空后，服务端会确定性生成稳定的 <code className="mono">proj-&lt;8位哈希&gt;</code> 目录标识；也可手动输入英文短名。
              </span>
            ) : (
              <span className="field-hint">
                以小写字母开头，2–39 位，仅含 a-z / 0-9 / -；留空将由服务端自动派生。
              </span>
            )}
          </div>

          <div className="form-field">
            <label htmlFor="ftflow-new-goal">任务目标（中文一句话）</label>
            <input
              id="ftflow-new-goal"
              type="text"
              placeholder="例如：客服售后常见问答微调"
              value={goalInput}
              onChange={(event) => setGoalInput(event.target.value)}
              disabled={createBusy}
            />
            <span className="field-hint">
              会写入项目清单，方便后续推荐超参与回溯实验目标。
            </span>
          </div>

          <div className="form-grid-2">
            <div className="form-field">
              <label htmlFor="ftflow-new-model">基座模型（可选）</label>
              <input
                id="ftflow-new-model"
                type="text"
                placeholder={`留空默认 ${DEFAULT_BASE_MODEL_LABEL}`}
                value={baseModelInput}
                onChange={(event) => setBaseModelInput(event.target.value)}
                disabled={createBusy}
              />
              <span className="field-hint">
                留空默认使用 <code className="mono">{DEFAULT_BASE_MODEL_LABEL}</code>，后续也可由硬件选型调整。
              </span>
            </div>

            <div className="form-field">
              <label htmlFor="ftflow-new-method">微调方式</label>
              <select
                id="ftflow-new-method"
                value={method}
                onChange={(event) => {
                  const val = event.target.value;
                  if (val === "auto" || val === "lora" || val === "qlora" || val === "full") {
                    setMethod(val);
                  }
                }}
                disabled={createBusy}
              >
                <option value="auto">自动探测（推荐）</option>
                <option value="qlora">QLoRA（显存占用最低）</option>
                <option value="lora">LoRA（标准低秩微调）</option>
                <option value="full">Full（全参数微调，需大显存）</option>
              </select>
              <span className="field-hint">默认 SFT 监督微调，建议保持自动探测，按硬件自动选型。</span>
            </div>
          </div>

          {createError !== null ? <FriendlyErrorBanner error={createError} /> : null}
        </div>

        <div className="modal-foot">
          <button
            type="button"
            onClick={() => onClose()}
            disabled={createBusy}
          >
            取消
          </button>
          <span className="spacer" />
          <button
            type="submit"
            className="primary-btn"
            disabled={createBusy || !canCreate}
          >
            {createBusy ? "正在创建工程…" : "创建项目并进入下一步"}
          </button>
        </div>
      </form>
    );
  }

  function renderUploadStep() {
    const columns = preview ? deriveColumns(preview) : [];
    const displayRows = preview ? preview.preview_rows.slice(0, MAX_PREVIEW_ROWS) : [];
    const isChat = preview?.detected_format === "chat";
    const sameColumnWarning =
      !isChat && promptCol !== "" && responseCol !== "" && promptCol === responseCol;
    const uploadBusy = uploading || sheetLoading || importing || tutorialBusy;
    const canConfirmImport =
      preview !== null &&
      !uploadBusy &&
      (isChat || (promptCol.trim() !== "" && responseCol.trim() !== ""));
    const previewReadiness = preview?.readiness ?? null;
    const previewBadge = previewReadiness ? readinessBadge(previewReadiness) : null;

    return (
      <>
        <div className="modal-body">
          <p className="muted small">
            目标工程：
            {trimmedDisplay ? (
              <>
                <strong>{trimmedDisplay}</strong>（<span className="mono">{activeProject}</span>）
              </>
            ) : (
              <strong className="mono">{activeProject}</strong>
            )}
            {createdCli && !simpleMode ? (
              <>
                {" · "}
                <code className="cli">{createdCli}</code>
              </>
            ) : null}
          </p>

          <div className="m1c-template-bar">
            <div className="m1c-template-actions">
              <span className="muted small">没有现成文件？先下载模板或加载示例：</span>
              {templateFormats().map((item) => (
                <button
                  key={item.fmt}
                  type="button"
                  disabled={downloadingFmt !== null || tutorialBusy}
                  onClick={() => void handleDownloadTemplate(item.fmt)}
                >
                  {downloadingFmt === item.fmt ? "正在下载…" : item.label}
                </button>
              ))}
            </div>
            <button
              type="button"
              disabled={uploadBusy || !activeProject}
              onClick={() => void handleLoadTutorial()}
            >
              {tutorialBusy ? "正在加载示例…" : "加载内置示例数据"}
            </button>
          </div>

          <input
            ref={fileInputRef}
            type="file"
            accept=".jsonl,.json,.csv,.xlsx"
            className="visually-hidden"
            onChange={(event) => {
              const picked = event.target.files?.[0] ?? null;
              event.target.value = "";
              void handleSelectedFile(picked);
            }}
          />

          {!preview ? (
            <div
              className={`dropzone ${dragging ? "dragging" : ""}`}
              role="button"
              tabIndex={0}
              aria-label="拖拽数据文件到此处或点击选择文件"
              onDragEnter={handleDragOver}
              onDragOver={handleDragOver}
              onDragLeave={handleDragLeave}
              onDrop={handleDrop}
              onClick={() => {
                if (!uploadBusy) fileInputRef.current?.click();
              }}
              onKeyDown={(event) => {
                if ((event.key === "Enter" || event.key === " ") && !uploadBusy) {
                  event.preventDefault();
                  fileInputRef.current?.click();
                }
              }}
            >
              <p className="dropzone-title">
                {uploading ? "正在上传并解析前 20 行预览…" : "拖入数据文件到这里，或点击选择本地文件"}
              </p>
              <p className="muted small">
                支持 <code className="mono">.jsonl</code> / <code className="mono">.json</code> /{" "}
                <code className="mono">.csv</code> / <code className="mono">.xlsx</code>，单文件上限{" "}
                <strong>100 MiB</strong>。上传预览不会修改现有训练数据，确认后才会安全归档导入。
              </p>
              <button
                type="button"
                className="primary-btn"
                disabled={uploadBusy}
                onClick={(event) => {
                  event.stopPropagation();
                  fileInputRef.current?.click();
                }}
              >
                {uploading ? "上传解析中…" : "选择本地文件"}
              </button>
            </div>
          ) : (
            <div className="upload-preview-section">
              <div className="upload-meta-bar">
                <div className="chips">
                  <span className="badge ok">已上传预览</span>
                  <span className="mono">{preview.filename}</span>
                  <span className="chip">{formatBytes(preview.size_bytes)}</span>
                  <span className="chip">格式：{preview.format || "未知"}</span>
                  <span className="chip">
                    识别结构：{isChat ? "标准对话（chat）" : "表格/键值（需列映射）"}
                  </span>
                  <span className="chip">预览样例：{preview.sample_count} 行</span>
                </div>
                <button type="button" onClick={resetUpload} disabled={uploadBusy}>
                  重选文件
                </button>
              </div>

              {preview.sheets.length > 0 ? (
                <div className="m1c-sheet-bar">
                  <label htmlFor="ftflow-xlsx-sheet" className="small">
                    <strong>Excel 工作表（Sheet）</strong>
                  </label>
                  <select
                    id="ftflow-xlsx-sheet"
                    value={preview.selected_sheet ?? preview.sheets[0]?.name ?? ""}
                    disabled={uploadBusy}
                    onChange={(event) => void handleSheetChange(event.target.value)}
                  >
                    {preview.sheets.map((sheet) => (
                      <option key={sheet.name} value={sheet.name}>
                        {sheet.is_empty
                          ? `${sheet.name}（空表）`
                          : `${sheet.name}（约 ${sheet.estimated_rows} 行）`}
                      </option>
                    ))}
                  </select>
                  {sheetLoading ? <span className="muted small">正在切换工作表预览…</span> : null}
                </div>
              ) : null}

              {previewReadiness && previewBadge ? (
                <div className={`m1c-readiness-banner ${previewBadge.cssClass}`}>
                  <span className={`badge ${previewBadge.cssClass}`}>{previewBadge.label}</span>
                  <div className="m1c-readiness-text">
                    <strong>{previewReadiness.message}</strong>
                    {previewReadiness.advice ? (
                      <span className="muted small">{previewReadiness.advice}</span>
                    ) : null}
                  </div>
                </div>
              ) : null}

              {preview.warnings.length > 0 ? (
                <div className="notice">
                  <p className="small">
                    <strong>解析提示：</strong>
                  </p>
                  <ul className="warn-list">
                    {preview.warnings.map((warning) => (
                      <li key={warning}>{warning}</li>
                    ))}
                  </ul>
                </div>
              ) : null}

              <div className="mapping-panel">
                <h4>字段映射</h4>
                {isChat ? (
                  <p className="banner ok-banner">
                    已是标准对话格式，无需手选列（包含标准对话消息结构，直接点击下方「确认导入」即可）。
                  </p>
                ) : (
                  <>
                    <div className="mapping-grid">
                      <div className="form-field">
                        <label htmlFor="ftflow-map-prompt">
                          哪一列是提问（prompt） <span className="required-mark">*</span>
                        </label>
                        <select
                          id="ftflow-map-prompt"
                          value={promptCol}
                          onChange={(event) => setPromptCol(event.target.value)}
                          disabled={uploadBusy}
                        >
                          <option value="">请选择提问列…</option>
                          {columns.map((col) => (
                            <option key={col} value={col}>
                              {col}
                            </option>
                          ))}
                        </select>
                      </div>

                      <div className="form-field">
                        <label htmlFor="ftflow-map-response">
                          哪一列是回答（response） <span className="required-mark">*</span>
                        </label>
                        <select
                          id="ftflow-map-response"
                          value={responseCol}
                          onChange={(event) => setResponseCol(event.target.value)}
                          disabled={uploadBusy}
                        >
                          <option value="">请选择回答列…</option>
                          {columns.map((col) => (
                            <option key={col} value={col}>
                              {col}
                            </option>
                          ))}
                        </select>
                      </div>

                      <div className="form-field">
                        <label htmlFor="ftflow-map-system">系统设定列（可选）</label>
                        <select
                          id="ftflow-map-system"
                          value={systemCol}
                          onChange={(event) => setSystemCol(event.target.value)}
                          disabled={uploadBusy}
                        >
                          <option value="">不使用系统设定列</option>
                          {columns.map((col) => (
                            <option key={col} value={col}>
                              {col}
                            </option>
                          ))}
                        </select>
                      </div>
                    </div>
                    {sameColumnWarning ? (
                      <div className="notice">
                        提问列与回答列当前选择了同一列（{promptCol}），请确认列映射是否正确。
                      </div>
                    ) : null}
                  </>
                )}
              </div>

              {displayRows.length > 0 && columns.length > 0 ? (
                <div className="preview-block">
                  <h4>数据预览（前 {displayRows.length} 行）</h4>
                  <div className="preview-table-wrap">
                    <table>
                      <thead>
                        <tr>
                          <th className="num">#</th>
                          {columns.map((col) => (
                            <th key={col}>
                              <span className="mono">{col}</span>
                              {!isChat && col === promptCol ? (
                                <span className="badge ok">提问</span>
                              ) : null}
                              {!isChat && col === responseCol ? (
                                <span className="badge ok">回答</span>
                              ) : null}
                              {!isChat && col === systemCol ? (
                                <span className="badge warn">系统</span>
                              ) : null}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {displayRows.map((row, rowIdx) => (
                          <tr key={rowIdx}>
                            <td className="mono num muted">{rowIdx + 1}</td>
                            {columns.map((col) => {
                              const formatted = formatPreviewCell(row[col]);
                              return (
                                <td key={col} className="preview-cell" title={formatted}>
                                  {formatted}
                                </td>
                              );
                            })}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              ) : (
                <p className="muted small">没有可展示的预览样例行。</p>
              )}
            </div>
          )}

          {uploadError !== null ? <FriendlyErrorBanner error={uploadError} /> : null}
          {importError !== null ? <FriendlyErrorBanner error={importError} /> : null}
        </div>

        <div className="modal-foot">
          {mode === "create" ? (
            <button
              type="button"
              onClick={() => onClose(activeProject || undefined)}
              disabled={uploadBusy}
            >
              暂不上传，直接进入工作台
            </button>
          ) : (
            <button
              type="button"
              onClick={() => onClose()}
              disabled={uploadBusy}
            >
              取消
            </button>
          )}
          <span className="spacer" />
          <button
            type="button"
            className="primary-btn"
            disabled={!canConfirmImport}
            onClick={() => void handleConfirmImport()}
          >
            {importing ? "正在安全导入…" : "确认导入"}
          </button>
        </div>
      </>
    );
  }

  function renderDoneStep() {
    const readiness = importResult?.readiness ?? null;
    const badge = readiness ? readinessBadge(readiness) : null;
    return (
      <>
        <div className="modal-body">
          <div className="done-summary">
            <span className="badge ok">导入成功</span>
            <h4>
              已向工程{" "}
              {trimmedDisplay ? (
                <>
                  <strong>{trimmedDisplay}</strong>（<span className="mono">{activeProject}</span>）
                </>
              ) : (
                <span className="mono">{activeProject}</span>
              )}{" "}
              成功导入{" "}
              {importResult?.rows ?? 0} 条训练样本
            </h4>
            {readiness && badge ? (
              <div className={`m1c-readiness-banner ${badge.cssClass}`}>
                <span className={`badge ${badge.cssClass}`}>{badge.label}</span>
                <div className="m1c-readiness-text">
                  <strong>{readiness.message}</strong>
                  {readiness.advice ? <span className="muted small">{readiness.advice}</span> : null}
                </div>
              </div>
            ) : null}
            <dl className="kv">
              <dt>导入条数</dt>
              <dd className="mono">{importResult?.rows ?? 0} 条</dd>
              <dt>异常跳过</dt>
              <dd className="mono">
                {importResult?.bad_rows ?? 0} 条
                {(importResult?.bad_rows ?? 0) > 0 ? "（详情已写入 import.json 报告）" : ""}
              </dd>
              <dt>数据格式</dt>
              <dd className="mono">{importResult?.format || "—"}</dd>
              {importResult?.sheet ? (
                <>
                  <dt>来源工作表</dt>
                  <dd className="mono">{importResult.sheet}</dd>
                </>
              ) : null}
              <dt>内容校验</dt>
              <dd className="mono">
                {importResult?.sha256 ? `${importResult.sha256.slice(0, 16)}…` : "—"}
              </dd>
              {importResult?.snapshot ? (
                <>
                  <dt>旧版归档</dt>
                  <dd className="mono">{importResult.snapshot}（旧数据已快照保留）</dd>
                </>
              ) : null}
            </dl>
            {!simpleMode && importResult?.cli ? (
              <p className="banner">
                等价 CLI：<code className="cli">{importResult.cli}</code>
              </p>
            ) : null}
          </div>
        </div>

        <div className="modal-foot">
          <span className="spacer" />
          <button
            type="button"
            className="primary-btn"
            onClick={() => onClose(activeProject || undefined)}
          >
            {mode === "create" ? "进入工作台开始微调" : "完成并返回工作台"}
          </button>
        </div>
      </>
    );
  }

  function renderStepBody() {
    switch (step) {
      case "create":
        return renderCreateStep();
      case "upload":
        return renderUploadStep();
      case "done":
        return renderDoneStep();
      default:
        return assertNever(step);
    }
  }

  const modalTitle =
    mode === "upload" ? `上传并导入数据 · ${activeProject}` : "新建微调任务向导";

  return (
    <div
      className="modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-labelledby="ftflow-wizard-title"
      onClick={(event) => {
        if (event.target === event.currentTarget && !anyBusy) {
          onClose(activeProject || undefined);
        }
      }}
    >
      <div className="modal-dialog">
        <div className="modal-head">
          <div>
            <h2 id="ftflow-wizard-title">{modalTitle}</h2>
            {renderStepIndicator()}
          </div>
          <button
            type="button"
            aria-label="关闭弹窗"
            onClick={() => onClose(activeProject || undefined)}
            disabled={anyBusy}
          >
            关闭
          </button>
        </div>
        {renderStepBody()}
      </div>
    </div>
  );
}
