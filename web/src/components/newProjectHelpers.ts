/** 新建工程向导纯逻辑常量、类型与无 React 辅助函数（从 NewProjectModal.tsx 拆分）。 */

import type { UploadDataResult } from "../lib/api";

export const MAX_DISPLAY_NAME_LEN = 80;
export const MAX_UPLOAD_BYTES = 100 * 1024 * 1024;
export const MAX_PREVIEW_ROWS = 20;
export const PREVIEW_CELL_MAX_CHARS = 140;
export const DEFAULT_BASE_MODEL_LABEL = "Qwen2.5-0.5B";

export type WizardStep = "create" | "upload" | "done";

export function assertNever(value: never): never {
  throw new Error(`未处理的向导步骤：${String(value)}`);
}

export function formatPreviewCell(value: unknown): string {
  if (value === null || value === undefined) return "—";
  let raw: string;
  if (typeof value === "string") {
    raw = value;
  } else {
    try {
      raw = JSON.stringify(value) ?? "—";
    } catch {
      return "[对象]";
    }
  }
  if (raw.length <= PREVIEW_CELL_MAX_CHARS) return raw;
  return `${raw.slice(0, PREVIEW_CELL_MAX_CHARS)}…`;
}

export function deriveColumns(preview: UploadDataResult): string[] {
  if (preview.columns.length > 0) return preview.columns;
  const seen: string[] = [];
  for (const row of preview.preview_rows) {
    for (const key of Object.keys(row)) {
      if (!seen.includes(key)) seen.push(key);
    }
  }
  return seen;
}

export function wizardStepLabel(step: WizardStep): string {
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
