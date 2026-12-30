import type { DragEvent, FormEvent, RefObject } from "react";
import type {
  CreateProjectMethod,
  DataReadiness,
  DataTemplateFormat,
  ImportUploadedDataResult,
  UploadDataResult,
} from "../lib/api";
import { readinessBadge, templateFormats } from "../lib/domain_ui";
import { formatBytes } from "../lib/format";
import { FriendlyErrorBanner } from "./FriendlyErrorBanner";
import {
  DEFAULT_BASE_MODEL_LABEL,
  MAX_DISPLAY_NAME_LEN,
  MAX_PREVIEW_ROWS,
  deriveColumns,
  formatPreviewCell,
} from "./newProjectHelpers";

export function renderReadinessBanner(
  readiness: DataReadiness | null,
  context: "preview" | "done",
) {
  if (!readiness) return null;
  const badge = readinessBadge(readiness);
  return (
    <div
      className={`m1c-readiness-banner ${badge.cssClass}`}
      role="status"
      aria-label={context === "preview" ? "预览数据就绪度" : "导入数据就绪度"}
    >
      <span className={`badge ${badge.cssClass}`}>{badge.label}</span>
      <div className="m1c-readiness-text">
        <strong>{readiness.message}</strong>
        {readiness.advice ? <span className="muted small">{readiness.advice}</span> : null}
      </div>
    </div>
  );
}

export type CreateStepCardProps = {
  displayNameInput: string;
  nameInput: string;
  slugManuallyEdited: boolean;
  formTouched: boolean;
  goalInput: string;
  baseModelInput: string;
  method: "auto" | CreateProjectMethod;
  createBusy: boolean;
  createError: unknown;
  trimmedDisplay: string;
  trimmedName: string;
  displayTooLong: boolean;
  displayHasCtrl: boolean;
  isNameValid: boolean;
  hasIdentity: boolean;
  canCreate: boolean;
  suggestedSlug: string;
  onDisplayNameChange: (next: string) => void;
  onTouch: () => void;
  onSlugChange: (next: string) => void;
  onResetSlug: () => void;
  onGoalChange: (next: string) => void;
  onBaseModelChange: (next: string) => void;
  onMethodChange: (next: "auto" | CreateProjectMethod) => void;
  onSubmit: (event: FormEvent) => void;
  onCancel: () => void;
};

export function CreateStepCard(props: CreateStepCardProps) {
  const showNameInvalid = props.trimmedName.length > 0 && !props.isNameValid;
  const showIdentityEmpty = props.formTouched && !props.hasIdentity;
  const pureNonAscii = props.trimmedDisplay.length > 0 && props.suggestedSlug === "";

  return (
    <form className="modal-form" onSubmit={props.onSubmit}>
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
            value={props.displayNameInput}
            onChange={(event) => props.onDisplayNameChange(event.target.value)}
            onBlur={props.onTouch}
            disabled={props.createBusy}
          />
          {props.displayHasCtrl ? (
            <span className="field-error">显示名不能包含控制字符或换行。</span>
          ) : props.displayTooLong ? (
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
            {props.slugManuallyEdited && props.trimmedDisplay ? (
              <button
                type="button"
                className="link-btn"
                disabled={props.createBusy}
                onClick={props.onResetSlug}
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
            value={props.nameInput}
            onChange={(event) => props.onSlugChange(event.target.value)}
            disabled={props.createBusy}
          />
          {showNameInvalid ? (
            <span className="field-error">
              格式不符合要求：必须以小写字母开头，长度 2–39 位，仅允许小写字母、数字和连字符
              -（如 cs-faq-bot）。
            </span>
          ) : pureNonAscii && props.trimmedName === "" ? (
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
            value={props.goalInput}
            onChange={(event) => props.onGoalChange(event.target.value)}
            disabled={props.createBusy}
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
              value={props.baseModelInput}
              onChange={(event) => props.onBaseModelChange(event.target.value)}
              disabled={props.createBusy}
            />
            <span className="field-hint">
              留空默认使用 <code className="mono">{DEFAULT_BASE_MODEL_LABEL}</code>，后续也可由硬件选型调整。
            </span>
          </div>

          <div className="form-field">
            <label htmlFor="ftflow-new-method">微调方式</label>
            <select
              id="ftflow-new-method"
              value={props.method}
              onChange={(event) => {
                const val = event.target.value;
                if (val === "auto" || val === "lora" || val === "qlora" || val === "full") {
                  props.onMethodChange(val);
                }
              }}
              disabled={props.createBusy}
            >
              <option value="auto">自动探测（推荐）</option>
              <option value="qlora">QLoRA（显存占用最低）</option>
              <option value="lora">LoRA（标准低秩微调）</option>
              <option value="full">Full（全参数微调，需大显存）</option>
            </select>
            <span className="field-hint">默认 SFT 监督微调，建议保持自动探测，按硬件自动选型。</span>
          </div>
        </div>

        {props.createError !== null ? <FriendlyErrorBanner error={props.createError} /> : null}
      </div>

      <div className="modal-foot">
        <button type="button" onClick={props.onCancel} disabled={props.createBusy}>
          取消
        </button>
        <span className="spacer" />
        <button
          type="submit"
          className="primary-btn"
          disabled={props.createBusy || !props.canCreate}
        >
          {props.createBusy ? "正在创建工程…" : "创建项目并进入下一步"}
        </button>
      </div>
    </form>
  );
}

type UploadPreviewCardProps = {
  preview: UploadDataResult;
  isChat: boolean;
  columns: string[];
  displayRows: Record<string, unknown>[];
  promptCol: string;
  responseCol: string;
  systemCol: string;
  sameColumnWarning: boolean;
  sheetLoading: boolean;
  uploadBusy: boolean;
  onResetUpload: () => void;
  onSheetChange: (nextSheet: string) => void;
  onPromptColChange: (next: string) => void;
  onResponseColChange: (next: string) => void;
  onSystemColChange: (next: string) => void;
};

function UploadPreviewCard(props: UploadPreviewCardProps) {
  const { preview, isChat, columns, displayRows, uploadBusy } = props;
  return (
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
        <button type="button" onClick={props.onResetUpload} disabled={uploadBusy}>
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
            onChange={(event) => props.onSheetChange(event.target.value)}
          >
            {preview.sheets.map((sheet) => (
              <option key={sheet.name} value={sheet.name}>
                {sheet.is_empty
                  ? `${sheet.name}（空表）`
                  : `${sheet.name}（约 ${sheet.estimated_rows} 行）`}
              </option>
            ))}
          </select>
          {props.sheetLoading ? <span className="muted small">正在切换工作表预览…</span> : null}
        </div>
      ) : null}

      {renderReadinessBanner(preview.readiness, "preview")}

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
                  value={props.promptCol}
                  onChange={(event) => props.onPromptColChange(event.target.value)}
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
                  value={props.responseCol}
                  onChange={(event) => props.onResponseColChange(event.target.value)}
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
                  value={props.systemCol}
                  onChange={(event) => props.onSystemColChange(event.target.value)}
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
            {props.sameColumnWarning ? (
              <div className="notice">
                提问列与回答列当前选择了同一列（{props.promptCol}），请确认列映射是否正确。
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
                      {!isChat && col === props.promptCol ? (
                        <span className="badge ok">提问</span>
                      ) : null}
                      {!isChat && col === props.responseCol ? (
                        <span className="badge ok">回答</span>
                      ) : null}
                      {!isChat && col === props.systemCol ? (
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
  );
}

export type UploadStepCardProps = {
  mode: "create" | "upload";
  simpleMode: boolean;
  trimmedDisplay: string;
  activeProject: string;
  createdCli: string | null;
  downloadingFmt: DataTemplateFormat | null;
  tutorialBusy: boolean;
  dragging: boolean;
  uploading: boolean;
  sheetLoading: boolean;
  importing: boolean;
  preview: UploadDataResult | null;
  promptCol: string;
  responseCol: string;
  systemCol: string;
  uploadError: unknown;
  importError: unknown;
  fileInputRef: RefObject<HTMLInputElement | null>;
  onDownloadTemplate: (fmt: DataTemplateFormat) => void;
  onLoadTutorial: () => void;
  onSelectedFile: (file: File | null) => void;
  onDragOver: (event: DragEvent<HTMLDivElement>) => void;
  onDragLeave: (event: DragEvent<HTMLDivElement>) => void;
  onDrop: (event: DragEvent<HTMLDivElement>) => void;
  onResetUpload: () => void;
  onSheetChange: (nextSheet: string) => void;
  onPromptColChange: (next: string) => void;
  onResponseColChange: (next: string) => void;
  onSystemColChange: (next: string) => void;
  onConfirmImport: () => void;
  onCancel: () => void;
};

export function UploadStepCard(props: UploadStepCardProps) {
  const columns = props.preview ? deriveColumns(props.preview) : [];
  const displayRows = props.preview ? props.preview.preview_rows.slice(0, MAX_PREVIEW_ROWS) : [];
  const isChat = props.preview?.detected_format === "chat";
  const sameColumnWarning =
    !isChat && props.promptCol !== "" && props.responseCol !== "" && props.promptCol === props.responseCol;
  const uploadBusy = props.uploading || props.sheetLoading || props.importing || props.tutorialBusy;
  const canConfirmImport =
    props.preview !== null &&
    !uploadBusy &&
    (isChat || (props.promptCol.trim() !== "" && props.responseCol.trim() !== ""));

  return (
    <>
      <div className="modal-body">
        <p className="muted small">
          目标工程：
          {props.trimmedDisplay ? (
            <>
              <strong>{props.trimmedDisplay}</strong>（<span className="mono">{props.activeProject}</span>）
            </>
          ) : (
            <strong className="mono">{props.activeProject}</strong>
          )}
          {props.createdCli && !props.simpleMode ? (
            <>
              {" · "}
              <code className="cli">{props.createdCli}</code>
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
                disabled={props.downloadingFmt !== null || props.tutorialBusy}
                onClick={() => props.onDownloadTemplate(item.fmt)}
              >
                {props.downloadingFmt === item.fmt ? "正在下载…" : item.label}
              </button>
            ))}
          </div>
          <button
            type="button"
            disabled={uploadBusy || !props.activeProject}
            onClick={props.onLoadTutorial}
          >
            {props.tutorialBusy ? "正在加载示例…" : "加载内置示例数据"}
          </button>
        </div>

        <input
          ref={props.fileInputRef}
          type="file"
          accept=".jsonl,.json,.csv,.xlsx"
          className="visually-hidden"
          onChange={(event) => {
            const picked = event.target.files?.[0] ?? null;
            event.target.value = "";
            props.onSelectedFile(picked);
          }}
        />

        {!props.preview ? (
          <div
            className={`dropzone ${props.dragging ? "dragging" : ""}`}
            role="button"
            tabIndex={0}
            aria-label="拖拽数据文件到此处或点击选择文件"
            onDragEnter={props.onDragOver}
            onDragOver={props.onDragOver}
            onDragLeave={props.onDragLeave}
            onDrop={props.onDrop}
            onClick={() => {
              if (!uploadBusy) props.fileInputRef.current?.click();
            }}
            onKeyDown={(event) => {
              if ((event.key === "Enter" || event.key === " ") && !uploadBusy) {
                event.preventDefault();
                props.fileInputRef.current?.click();
              }
            }}
          >
            <p className="dropzone-title">
              {props.uploading ? "正在上传并解析前 20 行预览…" : "拖入数据文件到这里，或点击选择本地文件"}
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
                props.fileInputRef.current?.click();
              }}
            >
              {props.uploading ? "上传解析中…" : "选择本地文件"}
            </button>
          </div>
        ) : (
          <UploadPreviewCard
            preview={props.preview}
            isChat={isChat}
            columns={columns}
            displayRows={displayRows}
            promptCol={props.promptCol}
            responseCol={props.responseCol}
            systemCol={props.systemCol}
            sameColumnWarning={sameColumnWarning}
            sheetLoading={props.sheetLoading}
            uploadBusy={uploadBusy}
            onResetUpload={props.onResetUpload}
            onSheetChange={props.onSheetChange}
            onPromptColChange={props.onPromptColChange}
            onResponseColChange={props.onResponseColChange}
            onSystemColChange={props.onSystemColChange}
          />
        )}

        {props.uploadError !== null ? <FriendlyErrorBanner error={props.uploadError} /> : null}
        {props.importError !== null ? <FriendlyErrorBanner error={props.importError} /> : null}
      </div>

      <div className="modal-foot">
        <button type="button" onClick={props.onCancel} disabled={uploadBusy}>
          {props.mode === "create" ? "暂不上传，直接进入工作台" : "取消"}
        </button>
        <span className="spacer" />
        <button
          type="button"
          className="primary-btn"
          disabled={!canConfirmImport}
          onClick={props.onConfirmImport}
        >
          {props.importing ? "正在安全导入…" : "确认导入"}
        </button>
      </div>
    </>
  );
}

export type DoneStepCardProps = {
  mode: "create" | "upload";
  simpleMode: boolean;
  trimmedDisplay: string;
  activeProject: string;
  importResult: ImportUploadedDataResult | null;
  onFinish: () => void;
};

export function DoneStepCard(props: DoneStepCardProps) {
  const { importResult } = props;
  return (
    <>
      <div className="modal-body">
        <div className="done-summary">
          <span className="badge ok">导入成功</span>
          <h4>
            已向工程{" "}
            {props.trimmedDisplay ? (
              <>
                <strong>{props.trimmedDisplay}</strong>（<span className="mono">{props.activeProject}</span>）
              </>
            ) : (
              <span className="mono">{props.activeProject}</span>
            )}{" "}
            成功导入 {importResult?.rows ?? 0} 条训练样本
          </h4>
          {renderReadinessBanner(importResult?.readiness ?? null, "done")}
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
          {!props.simpleMode && importResult?.cli ? (
            <p className="banner">
              等价 CLI：<code className="cli">{importResult.cli}</code>
            </p>
          ) : null}
        </div>
      </div>

      <div className="modal-foot">
        <span className="spacer" />
        <button type="button" className="primary-btn" onClick={props.onFinish}>
          {props.mode === "create" ? "进入工作台开始微调" : "完成并返回工作台"}
        </button>
      </div>
    </>
  );
}
