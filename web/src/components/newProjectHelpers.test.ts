import { describe, expect, it } from "vitest";
import type { UploadDataResult } from "../lib/api";
import {
  DEFAULT_BASE_MODEL_LABEL,
  MAX_DISPLAY_NAME_LEN,
  MAX_PREVIEW_ROWS,
  MAX_UPLOAD_BYTES,
  PREVIEW_CELL_MAX_CHARS,
  deriveColumns,
  formatPreviewCell,
  wizardStepLabel,
} from "./newProjectHelpers";

const makePreview = (overrides: Partial<UploadDataResult> = {}): UploadDataResult => ({
  upload_id: "u1",
  filename: "data.jsonl",
  format: "jsonl",
  detected_format: "jsonl",
  size_bytes: 128,
  columns: [],
  suggested_mapping: { prompt: null, response: null, system: null },
  preview_rows: [],
  warnings: [],
  sample_count: 0,
  sheets: [],
  selected_sheet: null,
  readiness: null,
  ...overrides,
});

describe("newProjectHelpers", () => {
  it("exports expected wizard constants", () => {
    expect(MAX_DISPLAY_NAME_LEN).toBe(80);
    expect(MAX_UPLOAD_BYTES).toBe(100 * 1024 * 1024);
    expect(MAX_PREVIEW_ROWS).toBe(20);
    expect(PREVIEW_CELL_MAX_CHARS).toBe(140);
    expect(DEFAULT_BASE_MODEL_LABEL).toBe("Qwen2.5-0.5B");
  });

  it("formatPreviewCell handles nullish, strings, JSON values, and truncation", () => {
    expect(formatPreviewCell(null)).toBe("—");
    expect(formatPreviewCell(undefined)).toBe("—");
    expect(formatPreviewCell("hello")).toBe("hello");
    expect(formatPreviewCell({ a: 1 })).toBe('{"a":1}');
    const longText = "x".repeat(PREVIEW_CELL_MAX_CHARS + 10);
    expect(formatPreviewCell(longText)).toBe(`${"x".repeat(PREVIEW_CELL_MAX_CHARS)}…`);
    const circular: Record<string, unknown> = {};
    circular.self = circular;
    expect(formatPreviewCell(circular)).toBe("[对象]");
  });

  it("deriveColumns prefers explicit columns and otherwise preserves unique row key order", () => {
    expect(
      deriveColumns(
        makePreview({
          columns: ["q", "a"],
          preview_rows: [{ ignored: "1" }],
        }),
      ),
    ).toEqual(["q", "a"]);

    expect(
      deriveColumns(
        makePreview({
          columns: [],
          preview_rows: [
            { prompt: "hi", response: "yo" },
            { response: "ok", system: "sys" },
          ],
        }),
      ),
    ).toEqual(["prompt", "response", "system"]);

    expect(deriveColumns(makePreview())).toEqual([]);
  });

  it("wizardStepLabel returns Chinese step titles for every step", () => {
    expect(wizardStepLabel("create")).toBe("1. 建任务");
    expect(wizardStepLabel("upload")).toBe("2. 拖入数据 & 列映射");
    expect(wizardStepLabel("done")).toBe("3. 导入完成");
  });
});
