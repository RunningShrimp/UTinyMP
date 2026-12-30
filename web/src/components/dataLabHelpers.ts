/** 数据工作台纯逻辑类型、常量与无 React 辅助函数（从 DataLabPanel.tsx 拆分，便于单测）。 */

import {
  asObject,
  type DataDedupeResult,
  type DataMutationBaseResult,
  type DataOverlapsReport,
  type DataSampleItem,
  type DataSampleMessage,
  type DataSampleSplit,
  type DataSamplesPage,
  type ImportRejectedSample,
  type JsonObject,
  type LeakageReport,
  type Reports,
} from "../lib/api";

export type WorkbenchTab = "samples" | "rejects" | "overlaps";

export type MutationNoticeState = {
  kind: "ok" | "warn" | "info";
  title: string;
  detail: string;
  snapshot?: string | null;
  leakageSummary?: string | null;
  warning?: string | null;
  rebuildError?: string | null;
};

export type ConfirmTarget = { kind: "delete"; rows: number[] } | { kind: "dedupe" } | null;

export type EditorMessageDraft = DataSampleMessage & { key: number };

export type LengthDist = {
  p50: number | null;
  p95: number | null;
  max: number | null;
  avg: number | null;
};

export type ProfileSummary = {
  hasProfile: boolean;
  rows: number | null;
  tokenMethod: string;
  tokens: LengthDist | null;
  chars: LengthDist | null;
  duplicateRows: number;
  shortRows: number;
  longRows: number;
  minChars: number;
  maxChars: number;
  rejectsCount: number;
  questions: { field: string; text: string }[];
  qualityVersion: string | null;
  qualityLine: string | null;
};

export type SampleIssueBadge = {
  label: string;
  tone: "warn" | "bad";
  title: string;
};

export type SampleTabHandlers = {
  onSplitChange: (next: DataSampleSplit) => void;
  onQueryInputChange: (next: string) => void;
  onSearchSubmit: () => void;
  onSearchClear: () => void;
  onBatchDelete: () => void;
  onToggleRow: (rowIndex: number) => void;
  onStartEdit: (item: DataSampleItem) => void;
  onRequestDelete: (rowIndex: number) => void;
  onPageChange: (nextOffset: number) => void;
  onEditorChange: (next: EditorMessageDraft[]) => void;
  onEditorAdd: () => void;
  onEditorSave: () => void;
  onEditorCancel: () => void;
  onConfirmAction: () => void;
  onCancelConfirm: () => void;
};

export const PAGE_LIMIT = 20;
export const REJECTS_LIMIT = 50;
export const OVERLAPS_LIMIT = 200;
export const LEAKAGE_OVERLAP_CAP = 50;
export const DEFAULT_MIN_CHARS = 4;
export const DEFAULT_MAX_CHARS = 8192;
export const PREVIEW_MAX_CHARS = 220;
export const REJECT_RAW_MAX_CHARS = 300;
export const MIN_SPLIT_ROWS = 3;
export const ROLE_OPTIONS = ["system", "user", "assistant"] as const;
export const SPLIT_OPTIONS: readonly { value: DataSampleSplit; label: string }[] = [
  { value: "raw", label: "raw（可编辑）" },
  { value: "train", label: "train（只读）" },
  { value: "valid", label: "valid（只读）" },
  { value: "test", label: "test（只读）" },
];

export function asNum(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

export function asStr(value: unknown): string | null {
  return typeof value === "string" ? value : null;
}

export function fmtNum(value: number | null | undefined): string {
  return value === null || value === undefined ? "—" : String(value);
}

export function fmtDist(dist: LengthDist | null): string {
  return dist ? `${fmtNum(dist.p50)} / ${fmtNum(dist.p95)} / ${fmtNum(dist.max)}` : "—";
}

export function truncateText(text: string, maxLen = PREVIEW_MAX_CHARS): string {
  return text.length <= maxLen ? text : `${text.slice(0, maxLen)}…`;
}

export function readDist(value: unknown): LengthDist | null {
  const obj = asObject(value);
  if (!obj) return null;
  return { p50: asNum(obj.p50), p95: asNum(obj.p95), max: asNum(obj.max), avg: asNum(obj.avg) };
}

export function pickPrimaryField(profile: JsonObject): JsonObject | null {
  const rawFields = profile.fields;
  if (!Array.isArray(rawFields)) return null;
  const fields = rawFields.map(asObject).filter((item): item is JsonObject => item !== null);
  for (const fieldName of ["messages[].content", "content", "text", "messages"]) {
    const found = fields.find((item) => asStr(item.name) === fieldName);
    if (found) return found;
  }
  return fields.find((item) => asObject(item.tokens) !== null) ?? null;
}

export function collectQuestions(profile: JsonObject): { field: string; text: string }[] {
  const rawFields = profile.fields;
  if (!Array.isArray(rawFields)) return [];
  const seen = new Set<string>();
  const out: { field: string; text: string }[] = [];
  for (const entry of rawFields) {
    const obj = asObject(entry);
    const field = obj ? (asStr(obj.name) ?? "字段") : "字段";
    const qs = obj && Array.isArray(obj.open_questions) ? obj.open_questions : [];
    for (const q of qs) {
      const text = asStr(q);
      const key = `${field}:${text ?? ""}`;
      if (text && !seen.has(key)) {
        seen.add(key);
        out.push({ field, text });
      }
    }
  }
  return out;
}

export function formatQualityLine(
  qualityReport: JsonObject | null,
): { version: string | null; line: string | null } {
  if (!qualityReport) return { version: null, line: null };
  const input = fmtNum(asNum(qualityReport.input_rows));
  const kept = fmtNum(asNum(qualityReport.kept_rows));
  const rejected = fmtNum(asNum(qualityReport.rejected_rows));
  const deduped = fmtNum(asNum(qualityReport.deduped_rows));
  const filtered = fmtNum(asNum(qualityReport.filtered_rows));
  return {
    version: asStr(qualityReport.version),
    line: `输入 ${input} · 保留 ${kept} · 坏行 ${rejected} · 去重 ${deduped} · 过滤 ${filtered}`,
  };
}

export function computeProfileSummary(reports: Reports | null): ProfileSummary {
  const profile = reports?.profile ?? null;
  const quality = profile ? asObject(profile.quality) : null;
  const primary = profile ? pickPrimaryField(profile) : null;
  const built = formatQualityLine(reports?.data_quality ?? null);
  return {
    hasProfile: profile !== null,
    rows: reports?.readiness
      ? asNum(reports.readiness.rows)
      : profile
        ? asNum(profile.rows)
        : null,
    tokenMethod: (profile ? asStr(profile.token_method) : null) ?? "cjk-aware (estimate)",
    tokens: primary ? readDist(primary.tokens) : null,
    chars: primary ? readDist(primary.length) : null,
    duplicateRows: quality ? (asNum(quality.duplicate_rows) ?? 0) : 0,
    shortRows: quality ? (asNum(quality.short_rows) ?? 0) : 0,
    longRows: quality ? (asNum(quality.long_rows) ?? 0) : 0,
    minChars: quality ? (asNum(quality.min_chars) ?? DEFAULT_MIN_CHARS) : DEFAULT_MIN_CHARS,
    maxChars: quality ? (asNum(quality.max_chars) ?? DEFAULT_MAX_CHARS) : DEFAULT_MAX_CHARS,
    rejectsCount: reports?.rejects_count ?? 0,
    questions: profile ? collectQuestions(profile) : [],
    qualityVersion: built.version,
    qualityLine: built.line,
  };
}

export function resolveRawTotalRows(
  reports: Reports | null,
  page: DataSamplesPage | null,
  view: { split: DataSampleSplit; query: string },
): number | null {
  const readinessRows = reports?.readiness ? asNum(reports.readiness.rows) : null;
  if (readinessRows !== null) return readinessRows;
  if (
    page &&
    page.split === "raw" &&
    page.query === "" &&
    view.split === "raw" &&
    view.query === ""
  ) {
    return page.total;
  }
  return reports?.profile ? asNum(reports.profile.rows) : null;
}

export function bodyLengthOfSample(item: DataSampleItem): number {
  if (item.messages.length > 0) {
    return item.messages.map((msg) => msg.content).join("\n").length;
  }
  return Object.values(item.row)
    .filter((value): value is string => typeof value === "string")
    .join("\n").length;
}

export function collectOverlapRawRows(overlaps: DataOverlapsReport | null): Set<number> {
  const out = new Set<number>();
  if (!overlaps) return out;
  for (const item of overlaps.overlaps) {
    for (const rawRow of item.raw_rows) out.add(rawRow);
  }
  return out;
}

export function collectPageDuplicates(items: readonly DataSampleItem[]): Set<string> {
  const counts = new Map<string, number>();
  for (const item of items) {
    const key = item.prompt.trim();
    if (key) counts.set(key, (counts.get(key) ?? 0) + 1);
  }
  const dupes = new Set<string>();
  for (const [key, count] of counts) {
    if (count > 1) dupes.add(key);
  }
  return dupes;
}

export function computeSampleIssues(
  item: DataSampleItem,
  ctx: {
    split: DataSampleSplit;
    minChars: number;
    maxChars: number;
    overlapRows: Set<number>;
    dupPrompts: Set<string>;
  },
): SampleIssueBadge[] {
  const badges: SampleIssueBadge[] = [];
  if (ctx.split === "raw" && ctx.overlapRows.has(item.row_index)) {
    badges.push({
      label: "重叠",
      tone: "bad",
      title: "与验证或测试集存在内容重叠，请查看「重复与防泄漏处理」分页",
    });
  }
  const trimmedPrompt = item.prompt.trim();
  if (trimmedPrompt && ctx.dupPrompts.has(trimmedPrompt)) {
    badges.push({ label: "重复", tone: "warn", title: "当前页内存在相同提示词样本" });
  }
  const len = bodyLengthOfSample(item);
  if (len < ctx.minChars) {
    badges.push({ label: "过短", tone: "warn", title: `正文长度 ${len} 小于阈值 ${ctx.minChars}` });
  } else if (len > ctx.maxChars) {
    badges.push({ label: "过长", tone: "warn", title: `正文长度 ${len} 大于阈值 ${ctx.maxChars}` });
  }
  return badges;
}

export function validateEditorMessages(messages: readonly DataSampleMessage[]): string | null {
  if (messages.length === 0) return "至少保留一条对话消息。";
  let hasUser = false;
  let hasAssistant = false;
  for (let i = 0; i < messages.length; i += 1) {
    const item = messages[i];
    if (!ROLE_OPTIONS.some((role) => role === item.role)) {
      return `第 ${i + 1} 条消息的角色非法，仅支持 system / user / assistant。`;
    }
    if (item.content.trim() === "") return `第 ${i + 1} 条消息内容不能为空。`;
    if (item.role === "user") hasUser = true;
    if (item.role === "assistant") hasAssistant = true;
  }
  return hasUser && hasAssistant ? null : "消息列表中至少需要各包含 1 条 user 与 assistant。";
}

export function normalizeMessages(messages: readonly DataSampleMessage[]): DataSampleMessage[] {
  return messages.map((item) => ({ role: item.role, content: item.content.trim() }));
}

export function formatLeakageSummary(leakage: LeakageReport | null): string | null {
  if (!leakage) return null;
  const parts: string[] = [];
  if (leakage.missing_splits.length > 0) {
    parts.push(`缺少分片：${leakage.missing_splits.join(" / ")}`);
  }
  const count = leakage.overlaps.length;
  if (count > 0) {
    const capNote = count >= LEAKAGE_OVERLAP_CAP
      ? `（明细最多显示 ${LEAKAGE_OVERLAP_CAP} 条，实际可能更多）`
      : "";
    parts.push(`检测到 ${count} 条跨分片重叠${capNote}`);
  }
  if (!leakage.ok) {
    const reasonsText = leakage.reasons.filter((reason) => reason.trim() !== "").join("；");
    if (reasonsText) parts.push(reasonsText);
    else if (parts.length === 0) parts.push("防泄漏审计未通过");
  } else if (parts.length === 0) {
    parts.push("防泄漏审计通过（0 条重叠）");
  }
  return parts.join("；");
}

export function buildMutationNotice(
  title: string,
  res: DataMutationBaseResult,
  detail: string,
  noOp = false,
): MutationNoticeState {
  const replayTag = res.replayed ? "（幂等重放）" : "";
  const fullDetail = `${detail}${replayTag}`;
  const leakageSummary = formatLeakageSummary(res.leakage);
  if (noOp) return { kind: "info", title, detail: fullDetail, snapshot: res.snapshot };
  if (!res.rebuilt && res.rebuild_error) {
    const hintPart = res.rebuild_error.hint ? `（${res.rebuild_error.hint}）` : "";
    return {
      kind: "warn",
      title: `${title}（原数据已保存，重建未完成）`,
      detail: fullDetail,
      snapshot: res.snapshot,
      leakageSummary,
      warning: res.profile_warning,
      rebuildError: `码 ${res.rebuild_error.code}：${res.rebuild_error.message}${hintPart}`,
    };
  }
  if (!res.rebuilt && !res.rebuild_error) {
    return {
      kind: "warn",
      title: `${title}（原数据已保存，重建与审计已跳过）`,
      detail: `${fullDetail} 未执行阶段 2 重建与 R2 防泄漏审计（例如当前不足 ${MIN_SPLIT_ROWS} 条样本），validated/ 分片暂未更新。`,
      snapshot: res.snapshot,
      leakageSummary,
      warning: res.profile_warning,
    };
  }
  if (res.leakage && !res.leakage.ok) {
    return {
      kind: "warn",
      title: `${title}（防泄漏审计未通过）`,
      detail: fullDetail,
      snapshot: res.snapshot,
      leakageSummary,
      warning: res.profile_warning,
    };
  }
  if (res.profile_warning) {
    return {
      kind: "warn",
      title,
      detail: fullDetail,
      snapshot: res.snapshot,
      leakageSummary,
      warning: res.profile_warning,
    };
  }
  return { kind: "ok", title, detail: fullDetail, snapshot: res.snapshot, leakageSummary };
}

export function buildTutorialNotice(res: {
  status: string;
  rows: number;
  bad_rows: number;
  replayed: boolean;
  snapshot: string | null;
}): MutationNoticeState {
  const isDup = res.status === "duplicate";
  return {
    kind: isDup ? "info" : "ok",
    title: isDup ? "内置客服样例已存在（未重复写入）" : "已加载内置客服样例",
    detail: `当前导入 ${res.rows} 条有效样本，坏行 ${res.bad_rows} 条${res.replayed ? "（幂等重放）" : ""}。`,
    snapshot: res.snapshot,
  };
}

export function buildDedupeNotice(res: DataDedupeResult): MutationNoticeState {
  const noOp = res.removed_count === 0;
  const detail = noOp
    ? `未发现需要合并的重复或近似重复簇（保留 ${res.kept_rows.length} 条），未修改原数据。`
    : `合并 ${res.cluster_count} 个重复簇，移除 ${res.removed_count} 条，保留 ${res.kept_rows.length} 条。`;
  return buildMutationNotice("全局 R2 自动去重完成", res, detail, noOp);
}

export function fallbackImportRejects(reports: Reports | null): ImportRejectedSample[] {
  const raw = reports?.import_report?.rejected_samples;
  if (!Array.isArray(raw)) return [];
  return raw.flatMap((entry) => {
    const obj = asObject(entry);
    if (!obj) return [];
    const line = asNum(obj.line) ?? 0;
    const reason = asStr(obj.reason) ?? "";
    const preview = asStr(obj.raw);
    return preview !== null ? [{ line, reason, raw: preview }] : [{ line, reason }];
  });
}

export function computeNextOffsetAfterMutation(params: {
  offset: number;
  query: string;
  page: DataSamplesPage | null;
  nextRows: number | undefined;
}): number {
  const { offset, query, page, nextRows } = params;
  if (offset <= 0 || nextRows === undefined) return offset;
  if (query !== "" && page && page.offset > 0 && nextRows <= page.offset) {
    return 0;
  }
  if (nextRows <= offset) {
    return Math.max(0, Math.floor((Math.max(nextRows, 1) - 1) / PAGE_LIMIT) * PAGE_LIMIT);
  }
  return offset;
}

export function draftsFromSample(
  item: DataSampleItem,
  allocKey: () => number,
): EditorMessageDraft[] {
  if (item.messages.length > 0) {
    return item.messages.map((m) => ({ key: allocKey(), role: m.role, content: m.content }));
  }
  return [
    { key: allocKey(), role: "user", content: item.prompt },
    { key: allocKey(), role: "assistant", content: "" },
  ];
}

export function isDeleteAllBlocked(rawTotalRows: number | null, count: number): boolean {
  return rawTotalRows !== null && count > 0 && count >= rawTotalRows;
}

export function isDedupeBlocked(rows: number | null): boolean {
  return rows !== null && rows < MIN_SPLIT_ROWS;
}
