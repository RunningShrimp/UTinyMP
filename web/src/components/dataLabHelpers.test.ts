import { describe, expect, it } from "vitest";
import type { DataMutationBaseResult, DataSampleItem, Reports } from "../lib/api";
import {
  buildMutationNotice,
  computeNextOffsetAfterMutation,
  computeProfileSummary,
  computeSampleIssues,
  fallbackImportRejects,
  formatLeakageSummary,
  isDedupeBlocked,
  isDeleteAllBlocked,
  LEAKAGE_OVERLAP_CAP,
  validateEditorMessages,
} from "./dataLabHelpers";

const baseSample = (overrides: Partial<DataSampleItem> = {}): DataSampleItem => ({
  row_index: 1,
  prompt: "你好",
  messages: [
    { role: "user", content: "你好" },
    { role: "assistant", content: "您好，请问有什么可以帮您？" },
  ],
  row: {},
  ...overrides,
});

const baseMutationResult = (
  overrides: Partial<DataMutationBaseResult> = {},
): DataMutationBaseResult => ({
  ok: true,
  snapshot: "v002",
  rows: 10,
  readiness: null,
  profile_warning: null,
  rebuilt: true,
  rebuild_error: null,
  leakage: { ok: true, missing_splits: [], overlaps: [], reasons: [] },
  audit_ref: "agent/audit/demo.jsonl",
  replayed: false,
  ...overrides,
});

describe("dataLabHelpers", () => {
  it("computeProfileSummary handles empty and populated reports", () => {
    const empty = computeProfileSummary(null);
    expect(empty.hasProfile).toBe(false);
    expect(empty.rows).toBeNull();
    expect(empty.minChars).toBe(4);
    expect(empty.maxChars).toBe(8192);

    const reports: Reports = {
      profile: {
        rows: 42,
        token_method: "tiktoken",
        fields: [
          {
            name: "messages[].content",
            tokens: { p50: 10, p95: 30, max: 50, avg: 15 },
            length: { p50: 20, p95: 60, max: 100, avg: 25 },
            open_questions: ["存在空行", "存在空行"],
          },
        ],
        quality: { duplicate_rows: 2, short_rows: 1, long_rows: 3, min_chars: 5, max_chars: 500 },
      },
      data_quality: {
        version: "v003",
        input_rows: 45,
        kept_rows: 42,
        rejected_rows: 1,
        deduped_rows: 2,
        filtered_rows: 0,
      },
      readiness: null,
      rejects_count: 1,
      import_report: null,
      evaluation: null,
      leakage: null,
    };
    const summary = computeProfileSummary(reports);
    expect(summary.hasProfile).toBe(true);
    expect(summary.rows).toBe(42);
    expect(summary.tokenMethod).toBe("tiktoken");
    expect(summary.tokens?.p95).toBe(30);
    expect(summary.duplicateRows).toBe(2);
    expect(summary.minChars).toBe(5);
    expect(summary.maxChars).toBe(500);
    expect(summary.questions).toEqual([{ field: "messages[].content", text: "存在空行" }]);
    expect(summary.qualityVersion).toBe("v003");
    expect(summary.qualityLine).toContain("输入 45");
  });

  it("computeSampleIssues flags overlap only on raw, duplicates, and length bounds", () => {
    const sample = baseSample({
      row_index: 7,
      prompt: "dup",
      messages: [{ role: "user", content: "ab" }],
    });
    const rawIssues = computeSampleIssues(sample, {
      split: "raw",
      minChars: 4,
      maxChars: 100,
      overlapRows: new Set([7]),
      dupPrompts: new Set(["dup"]),
    });
    expect(rawIssues.map((b) => b.label)).toEqual(["重叠", "重复", "过短"]);

    const trainIssues = computeSampleIssues(
      baseSample({ row_index: 7, prompt: "ok", messages: [{ role: "user", content: "x".repeat(120) }] }),
      {
        split: "train",
        minChars: 4,
        maxChars: 100,
        overlapRows: new Set([7]),
        dupPrompts: new Set(),
      },
    );
    expect(trainIssues.map((b) => b.label)).toEqual(["过长"]);
  });

  it("validateEditorMessages enforces non-empty roles and user+assistant presence", () => {
    expect(validateEditorMessages([])).toContain("至少保留一条");
    expect(
      validateEditorMessages([{ role: "invalid", content: "hi" }]),
    ).toContain("角色非法");
    expect(validateEditorMessages([{ role: "user", content: "   " }])).toContain("不能为空");
    expect(validateEditorMessages([{ role: "user", content: "hi" }])).toContain(
      "user 与 assistant",
    );
    expect(
      validateEditorMessages([
        { role: "system", content: "sys" },
        { role: "user", content: "hi" },
        { role: "assistant", content: "hello" },
      ]),
    ).toBeNull();
  });

  it("formatLeakageSummary formats missing splits, overlap cap, failure, and pass", () => {
    expect(formatLeakageSummary(null)).toBeNull();
    expect(
      formatLeakageSummary({ ok: true, missing_splits: [], overlaps: [], reasons: [] }),
    ).toBe("防泄漏审计通过（0 条重叠）");
    expect(
      formatLeakageSummary({ ok: false, missing_splits: [], overlaps: [], reasons: [] }),
    ).toBe("防泄漏审计未通过");
    const cappedOverlaps = Array.from({ length: LEAKAGE_OVERLAP_CAP }, (_, i) => ({
      a: `train:${i}`,
      b: `test:${i}`,
      prompt: `p${i}`,
    }));
    const text = formatLeakageSummary({
      ok: false,
      missing_splits: ["valid"],
      overlaps: cappedOverlaps,
      reasons: ["存在泄漏"],
    });
    expect(text).toContain("缺少分片：valid");
    expect(text).toContain(`检测到 ${LEAKAGE_OVERLAP_CAP} 条跨分片重叠`);
    expect(text).toContain("实际可能更多");
    expect(text).toContain("存在泄漏");
  });

  it("buildMutationNotice distinguishes ok, noOp, rebuild error, skipped, leakage, and warning", () => {
    expect(buildMutationNotice("完成", baseMutationResult({ replayed: true }), "明细").detail).toContain(
      "幂等重放",
    );
    expect(buildMutationNotice("无操作", baseMutationResult(), "无变化", true).kind).toBe("info");
    expect(
      buildMutationNotice(
        "保存",
        baseMutationResult({
          rebuilt: false,
          rebuild_error: { code: 5, message: "bad", hint: "fix" },
        }),
        "明细",
      ).rebuildError,
    ).toBe("码 5：bad（fix）");
    expect(
      buildMutationNotice("保存", baseMutationResult({ rebuilt: false }), "明细").title,
    ).toContain("重建与审计已跳过");
    expect(
      buildMutationNotice(
        "保存",
        baseMutationResult({
          leakage: { ok: false, missing_splits: [], overlaps: [], reasons: ["dup"] },
        }),
        "明细",
      ).title,
    ).toContain("防泄漏审计未通过");
    expect(
      buildMutationNotice("保存", baseMutationResult({ profile_warning: "画像失败" }), "明细").kind,
    ).toBe("warn");
  });

  it("computeNextOffsetAfterMutation clamps page offsets and resets filtered views", () => {
    expect(
      computeNextOffsetAfterMutation({ offset: 0, query: "", page: null, nextRows: 0 }),
    ).toBe(0);
    expect(
      computeNextOffsetAfterMutation({ offset: 20, query: "", page: null, nextRows: undefined }),
    ).toBe(20);
    expect(
      computeNextOffsetAfterMutation({
        offset: 20,
        query: "hello",
        page: {
          split: "raw",
          readonly: false,
          query: "hello",
          offset: 20,
          limit: 20,
          total: 25,
          items: [],
        },
        nextRows: 10,
      }),
    ).toBe(0);
    expect(
      computeNextOffsetAfterMutation({ offset: 40, query: "", page: null, nextRows: 21 }),
    ).toBe(20);
    expect(
      computeNextOffsetAfterMutation({ offset: 20, query: "", page: null, nextRows: 35 }),
    ).toBe(20);
  });

  it("fallbackImportRejects normalizes valid entries and skips non-objects", () => {
    expect(fallbackImportRejects(null)).toEqual([]);
    const reports: Reports = {
      profile: null,
      data_quality: null,
      readiness: null,
      rejects_count: 2,
      import_report: {
        rejected_samples: [
          "bad-entry",
          { line: 3, reason: "json error", raw: "{oops" },
          { line: 5, reason: "empty" },
        ],
      },
      evaluation: null,
      leakage: null,
    };
    expect(fallbackImportRejects(reports)).toEqual([
      { line: 3, reason: "json error", raw: "{oops" },
      { line: 5, reason: "empty" },
    ]);
  });

  it("isDeleteAllBlocked and isDedupeBlocked guard minimum dataset row thresholds", () => {
    expect(isDeleteAllBlocked(null, 5)).toBe(false);
    expect(isDeleteAllBlocked(5, 0)).toBe(false);
    expect(isDeleteAllBlocked(5, 4)).toBe(false);
    expect(isDeleteAllBlocked(5, 5)).toBe(true);
    expect(isDeleteAllBlocked(3, 4)).toBe(true);

    expect(isDedupeBlocked(null)).toBe(false);
    expect(isDedupeBlocked(0)).toBe(true);
    expect(isDedupeBlocked(2)).toBe(true);
    expect(isDedupeBlocked(3)).toBe(false);
    expect(isDedupeBlocked(10)).toBe(false);
  });
});
