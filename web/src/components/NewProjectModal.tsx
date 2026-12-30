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
import { suggestSlugFromDisplayName, toApiProjectMethod } from "../lib/domain_ui";
import { formatBytes } from "../lib/format";
import {
  PROJECT_NAME_RE,
  asImportFormat,
  hasAllowedUploadExtension,
  hasControlChars,
} from "../lib/validation";
import { CreateStepCard, DoneStepCard, UploadStepCard } from "./NewProjectSteps";
import {
  MAX_DISPLAY_NAME_LEN,
  MAX_UPLOAD_BYTES,
  assertNever,
  wizardStepLabel,
  type WizardStep,
} from "./newProjectHelpers";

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
    setSheetLoading(false);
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

  function renderStepBody() {
    switch (step) {
      case "create":
        return (
          <CreateStepCard
            displayNameInput={displayNameInput}
            nameInput={nameInput}
            slugManuallyEdited={slugManuallyEdited}
            formTouched={formTouched}
            goalInput={goalInput}
            baseModelInput={baseModelInput}
            method={method}
            createBusy={createBusy}
            createError={createError}
            trimmedDisplay={trimmedDisplay}
            trimmedName={trimmedName}
            displayTooLong={displayTooLong}
            displayHasCtrl={displayHasCtrl}
            isNameValid={isNameValid}
            hasIdentity={hasIdentity}
            canCreate={canCreate}
            suggestedSlug={suggestedSlug}
            onDisplayNameChange={handleDisplayNameChange}
            onTouch={() => setFormTouched(true)}
            onSlugChange={(next) => {
              setSlugManuallyEdited(true);
              setNameInput(next);
            }}
            onResetSlug={() => {
              setSlugManuallyEdited(false);
              setNameInput(suggestSlugFromDisplayName(displayNameInput));
            }}
            onGoalChange={setGoalInput}
            onBaseModelChange={setBaseModelInput}
            onMethodChange={setMethod}
            onSubmit={(event) => void handleCreateSubmit(event)}
            onCancel={() => onClose()}
          />
        );
      case "upload":
        return (
          <UploadStepCard
            mode={mode}
            simpleMode={simpleMode}
            trimmedDisplay={trimmedDisplay}
            activeProject={activeProject}
            createdCli={createdCli}
            downloadingFmt={downloadingFmt}
            tutorialBusy={tutorialBusy}
            dragging={dragging}
            uploading={uploading}
            sheetLoading={sheetLoading}
            importing={importing}
            preview={preview}
            promptCol={promptCol}
            responseCol={responseCol}
            systemCol={systemCol}
            uploadError={uploadError}
            importError={importError}
            fileInputRef={fileInputRef}
            onDownloadTemplate={(fmt) => void handleDownloadTemplate(fmt)}
            onLoadTutorial={() => void handleLoadTutorial()}
            onSelectedFile={(file) => void handleSelectedFile(file)}
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
            onDrop={handleDrop}
            onResetUpload={resetUpload}
            onSheetChange={(nextSheet) => void handleSheetChange(nextSheet)}
            onPromptColChange={setPromptCol}
            onResponseColChange={setResponseCol}
            onSystemColChange={setSystemCol}
            onConfirmImport={() => void handleConfirmImport()}
            onCancel={() => onClose(mode === "create" ? activeProject || undefined : undefined)}
          />
        );
      case "done":
        return (
          <DoneStepCard
            mode={mode}
            simpleMode={simpleMode}
            trimmedDisplay={trimmedDisplay}
            activeProject={activeProject}
            importResult={importResult}
            onFinish={() => onClose(activeProject || undefined)}
          />
        );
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
