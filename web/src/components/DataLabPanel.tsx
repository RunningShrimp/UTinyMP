/** 交互式数据工作台（M1-C / ADR-0026）：画像、模板/示例加载、分片样本编辑、坏行排查与 R2 去重。 */

import { useCallback, useEffect, useMemo, useRef, useState, type RefObject } from "react";
import {
  ApiError,
  asObject,
  dedupeData,
  deleteDataSamples,
  downloadDataTemplate,
  editDataSample,
  fetchDataOverlaps,
  fetchDataRejects,
  fetchDataSamples,
  fetchReports,
  loadTutorialIntoProject,
  newIdempotencyKey,
  type DataDedupeResult,
  type DataDeleteResult,
  type DataMutationBaseResult,
  type DataOverlapItem,
  type DataOverlapsReport,
  type DataReadiness,
  type DataRejectsReport,
  type DataSampleItem,
  type DataSampleMessage,
  type DataSampleSplit,
  type DataSamplesPage,
  type DataTemplateFormat,
  type ImportRejectedSample,
  type JsonObject,
  type LeakageReport,
  type Reports,
} from "../lib/api";
import { readinessBadge, templateFormats } from "../lib/m1c_helpers";
import { FriendlyErrorBanner } from "./FriendlyErrorBanner";
import {
  AlertTriangleIcon,
  CheckCircleIcon,
  DatabaseIcon,
  DownloadIcon,
  InfoIcon,
  LockIcon,
  PencilIcon,
  RefreshIcon,
  SparklesIcon,
  TrashIcon,
  XCircleIcon,
} from "./Icons";

export type DataLabPanelProps = {
  name: string;
  token: string;
  tick: number;
  simpleMode?: boolean;
  onDataChanged?: () => void;
  onError?: (caught: unknown) => void;
};

type WorkbenchTab = "samples" | "rejects" | "overlaps";

type MutationNoticeState = {
  kind: "ok" | "warn" | "info";
  title: string;
  detail: string;
  snapshot?: string | null;
  leakageSummary?: string | null;
  warning?: string | null;
  rebuildError?: string | null;
};

type ConfirmTarget = { kind: "delete"; rows: number[] } | { kind: "dedupe" } | null;

type EditorMessageDraft = DataSampleMessage & { key: number };

type LengthDist = {
  p50: number | null;
  p95: number | null;
  max: number | null;
  avg: number | null;
};

type ProfileSummary = {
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

type SampleIssueBadge = {
  label: string;
  tone: "warn" | "bad";
  title: string;
};

type SampleTabHandlers = {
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

const PAGE_LIMIT = 20;
const REJECTS_LIMIT = 50;
const OVERLAPS_LIMIT = 200;
const LEAKAGE_OVERLAP_CAP = 50;
const DEFAULT_MIN_CHARS = 4;
const DEFAULT_MAX_CHARS = 8192;
const PREVIEW_MAX_CHARS = 220;
const REJECT_RAW_MAX_CHARS = 300;
const MIN_SPLIT_ROWS = 3;
const ROLE_OPTIONS = ["system", "user", "assistant"] as const;
const SPLIT_OPTIONS: readonly { value: DataSampleSplit; label: string }[] = [
  { value: "raw", label: "raw（可编辑）" },
  { value: "train", label: "train（只读）" },
  { value: "valid", label: "valid（只读）" },
  { value: "test", label: "test（只读）" },
];

function asNum(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function asStr(value: unknown): string | null {
  return typeof value === "string" ? value : null;
}

function fmtNum(value: number | null | undefined): string {
  return value === null || value === undefined ? "—" : String(value);
}

function fmtDist(dist: LengthDist | null): string {
  return dist ? `${fmtNum(dist.p50)} / ${fmtNum(dist.p95)} / ${fmtNum(dist.max)}` : "—";
}

function truncateText(text: string, maxLen = PREVIEW_MAX_CHARS): string {
  return text.length <= maxLen ? text : `${text.slice(0, maxLen)}…`;
}

function readDist(value: unknown): LengthDist | null {
  const obj = asObject(value);
  if (!obj) return null;
  return { p50: asNum(obj.p50), p95: asNum(obj.p95), max: asNum(obj.max), avg: asNum(obj.avg) };
}

function pickPrimaryField(profile: JsonObject): JsonObject | null {
  const rawFields = profile.fields;
  if (!Array.isArray(rawFields)) return null;
  const fields = rawFields.map(asObject).filter((item): item is JsonObject => item !== null);
  for (const fieldName of ["messages[].content", "content", "text", "messages"]) {
    const found = fields.find((item) => asStr(item.name) === fieldName);
    if (found) return found;
  }
  return fields.find((item) => asObject(item.tokens) !== null) ?? null;
}

function collectQuestions(profile: JsonObject): { field: string; text: string }[] {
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

function formatQualityLine(qualityReport: JsonObject | null): { version: string | null; line: string | null } {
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

function computeProfileSummary(reports: Reports | null): ProfileSummary {
  const profile = reports?.profile ?? null;
  const quality = profile ? asObject(profile.quality) : null;
  const primary = profile ? pickPrimaryField(profile) : null;
  const built = formatQualityLine(reports?.data_quality ?? null);
  return {
    hasProfile: profile !== null,
    rows: reports?.readiness ? asNum(reports.readiness.rows) : (profile ? asNum(profile.rows) : null),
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

function resolveRawTotalRows(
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

function bodyLengthOfSample(item: DataSampleItem): number {
  if (item.messages.length > 0) {
    return item.messages.map((msg) => msg.content).join("\n").length;
  }
  return Object.values(item.row)
    .filter((value): value is string => typeof value === "string")
    .join("\n").length;
}

function collectOverlapRawRows(overlaps: DataOverlapsReport | null): Set<number> {
  const out = new Set<number>();
  if (!overlaps) return out;
  for (const item of overlaps.overlaps) {
    for (const rawRow of item.raw_rows) out.add(rawRow);
  }
  return out;
}

function collectPageDuplicates(items: readonly DataSampleItem[]): Set<string> {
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

function computeSampleIssues(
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
    badges.push({ label: "重叠", tone: "bad", title: "与验证或测试集存在内容重叠，请查看「重复与防泄漏处理」分页" });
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

function validateEditorMessages(messages: readonly DataSampleMessage[]): string | null {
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

function normalizeMessages(messages: readonly DataSampleMessage[]): DataSampleMessage[] {
  return messages.map((item) => ({ role: item.role, content: item.content.trim() }));
}

function formatLeakageSummary(leakage: LeakageReport | null): string | null {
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

function buildMutationNotice(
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
    return { kind: "warn", title, detail: fullDetail, snapshot: res.snapshot, leakageSummary, warning: res.profile_warning };
  }
  return { kind: "ok", title, detail: fullDetail, snapshot: res.snapshot, leakageSummary };
}

function buildTutorialNotice(res: { status: string; rows: number; bad_rows: number; replayed: boolean; snapshot: string | null }): MutationNoticeState {
  const isDup = res.status === "duplicate";
  return {
    kind: isDup ? "info" : "ok",
    title: isDup ? "内置客服样例已存在（未重复写入）" : "已加载内置客服样例",
    detail: `当前导入 ${res.rows} 条有效样本，坏行 ${res.bad_rows} 条${res.replayed ? "（幂等重放）" : ""}。`,
    snapshot: res.snapshot,
  };
}

function buildDedupeNotice(res: DataDedupeResult): MutationNoticeState {
  const noOp = res.removed_count === 0;
  const detail = noOp
    ? `未发现需要合并的重复或近似重复簇（保留 ${res.kept_rows.length} 条），未修改原数据。`
    : `合并 ${res.cluster_count} 个重复簇，移除 ${res.removed_count} 条，保留 ${res.kept_rows.length} 条。`;
  return buildMutationNotice("全局 R2 自动去重完成", res, detail, noOp);
}

function fallbackImportRejects(reports: Reports | null): ImportRejectedSample[] {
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

function useKeyRef() {
  const ref = useRef<{ sig: string; key: string } | null>(null);
  const obtain = useCallback((sig: string): string => {
    if (!ref.current || ref.current.sig !== sig) {
      ref.current = { sig, key: newIdempotencyKey() };
    }
    return ref.current.key;
  }, []);
  const clear = useCallback((): void => {
    ref.current = null;
  }, []);
  return useMemo(() => ({ obtain, clear }), [obtain, clear]);
}

type EpochLoaderParams<T> = {
  enabled: boolean;
  trigger: string;
  fetcher: () => Promise<T>;
  onErrorRef: RefObject<((caught: unknown) => void) | undefined>;
  mountedRef: RefObject<boolean>;
};

function useEpochLoader<T>(params: EpochLoaderParams<T>) {
  const { enabled, trigger, fetcher, onErrorRef, mountedRef } = params;
  const epochRef = useRef(0);
  const [data, setData] = useState<T | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<unknown>(null);

  const reload = useCallback(async () => {
    if (!enabled) return;
    const epoch = (epochRef.current += 1);
    setLoading(true);
    setError(null);
    try {
      const next = await fetcher();
      if (!mountedRef.current || epochRef.current !== epoch) return;
      setData(next);
    } catch (caught) {
      if (!mountedRef.current || epochRef.current !== epoch) return;
      setError(caught);
      onErrorRef.current?.(caught);
    } finally {
      if (mountedRef.current && epochRef.current === epoch) setLoading(false);
    }
  }, [enabled, fetcher, mountedRef, onErrorRef]);

  useEffect(() => {
    void reload();
  }, [reload, trigger]);

  return useMemo(() => ({ data, loading, error }), [data, loading, error]);
}

type OverviewPayload = {
  reports: Reports;
  rejects: DataRejectsReport;
  overlaps: DataOverlapsReport;
};

function useWorkbenchOverview(params: {
  name: string;
  token: string;
  trigger: string;
  onErrorRef: RefObject<((caught: unknown) => void) | undefined>;
  mountedRef: RefObject<boolean>;
}) {
  const { name, token, trigger, onErrorRef, mountedRef } = params;
  const fetcher = useCallback(async (): Promise<OverviewPayload> => {
    const [reports, rejects, overlaps] = await Promise.all([
      fetchReports(name, token),
      fetchDataRejects(name, token, REJECTS_LIMIT),
      fetchDataOverlaps(name, token, OVERLAPS_LIMIT),
    ]);
    return { reports, rejects, overlaps };
  }, [name, token]);
  const state = useEpochLoader({ enabled: Boolean(name), trigger, fetcher, onErrorRef, mountedRef });
  return useMemo(() => ({
    reports: state.data?.reports ?? null,
    rejects: state.data?.rejects ?? null,
    overlaps: state.data?.overlaps ?? null,
    loading: state.loading,
    error: state.error,
  }), [state]);
}

function useSamplesLoader(params: {
  name: string;
  token: string;
  trigger: string;
  split: DataSampleSplit;
  offset: number;
  query: string;
  onErrorRef: RefObject<((caught: unknown) => void) | undefined>;
  mountedRef: RefObject<boolean>;
}) {
  const { name, token, trigger, split, offset, query, onErrorRef, mountedRef } = params;
  const fetcher = useCallback(
    () => fetchDataSamples(name, token, { split, offset, limit: PAGE_LIMIT, query }),
    [name, token, split, offset, query],
  );
  return useEpochLoader({ enabled: Boolean(name), trigger, fetcher, onErrorRef, mountedRef });
}

function forwardActionError(
  caught: unknown,
  mounted: boolean,
  onError: ((err: unknown) => void) | undefined,
): void {
  if (mounted || (caught instanceof ApiError && caught.status === 401)) {
    onError?.(caught);
  }
}

function useActionRunner(params: {
  name: string;
  mountedRef: RefObject<boolean>;
  onErrorRef: RefObject<((caught: unknown) => void) | undefined>;
}) {
  const { name, mountedRef, onErrorRef } = params;
  const busyRef = useRef(false);
  const [busy, setBusy] = useState(false);
  const [actionError, setActionError] = useState<unknown>(null);

  const clearActionError = useCallback(() => {
    setActionError(null);
  }, []);

  const runAction = useCallback(
    async <T,>(task: () => Promise<T>, onOk: (result: T) => Promise<void>): Promise<boolean> => {
      if (!name || busyRef.current) return false;
      busyRef.current = true;
      setBusy(true);
      setActionError(null);
      try {
        const result = await task();
        if (!mountedRef.current) return true;
        await onOk(result);
        return true;
      } catch (caught) {
        if (mountedRef.current) setActionError(caught);
        forwardActionError(caught, mountedRef.current, onErrorRef.current);
        return false;
      } finally {
        busyRef.current = false;
        if (mountedRef.current) setBusy(false);
      }
    },
    [name, mountedRef, onErrorRef],
  );

  return useMemo(
    () => ({ busy, actionError, setActionError, clearActionError, runAction }),
    [busy, actionError, clearActionError, runAction],
  );
}

function useTemplateDownloader(params: {
  token: string;
  mountedRef: RefObject<boolean>;
  onErrorRef: RefObject<((caught: unknown) => void) | undefined>;
  setActionError: (err: unknown) => void;
}) {
  const { token, mountedRef, onErrorRef, setActionError } = params;
  const busyRef = useRef(false);
  const [downloadingFmt, setDownloadingFmt] = useState<DataTemplateFormat | null>(null);
  const downloadTemplate = useCallback(
    async (fmt: DataTemplateFormat) => {
      if (busyRef.current) return;
      busyRef.current = true;
      setDownloadingFmt(fmt);
      setActionError(null);
      try {
        await downloadDataTemplate(fmt, token);
      } catch (caught) {
        if (mountedRef.current) setActionError(caught);
        forwardActionError(caught, mountedRef.current, onErrorRef.current);
      } finally {
        busyRef.current = false;
        if (mountedRef.current) setDownloadingFmt(null);
      }
    },
    [token, mountedRef, onErrorRef, setActionError],
  );
  return useMemo(() => ({ downloadingFmt, downloadTemplate }), [downloadingFmt, downloadTemplate]);
}

function useRowMutations(ctx: {
  name: string;
  token: string;
  runAction: ReturnType<typeof useActionRunner>["runAction"];
  onSuccess: (notice: MutationNoticeState, nextRows?: number) => Promise<void>;
}) {
  const { name, token, runAction, onSuccess } = ctx;
  const editKey = useKeyRef();
  const deleteKey = useKeyRef();
  const saveEdit = useCallback(async (rowIndex: number, messages: DataSampleMessage[]) => {
    const cleaned = normalizeMessages(messages);
    const key = editKey.obtain(`${name}:${rowIndex}:${JSON.stringify(cleaned)}`);
    await runAction(
      () => editDataSample(name, token, rowIndex, { messages: cleaned, rebuild: true }, key),
      async (res) => {
        editKey.clear();
        await onSuccess(buildMutationNotice(`已更新第 ${rowIndex} 行样本`, res, `当前 raw.jsonl 共 ${res.rows} 条。`));
      },
    );
  }, [name, token, editKey, runAction, onSuccess]);
  const confirmDelete = useCallback(async (rows: number[]) => {
    const sorted = [...rows].sort((a, b) => a - b);
    const key = deleteKey.obtain(`${name}:${sorted.join(",")}`);
    await runAction(
      () => deleteDataSamples(name, token, { row_indices: sorted, confirm: true, rebuild: true }, key),
      async (res: DataDeleteResult) => {
        deleteKey.clear();
        await onSuccess(buildMutationNotice(`已删除 ${res.removed_count} 条样本`, res, `当前 raw.jsonl 剩余 ${res.rows} 条。`), res.rows);
      },
    );
  }, [name, token, deleteKey, runAction, onSuccess]);
  return useMemo(() => ({ saveEdit, confirmDelete }), [saveEdit, confirmDelete]);
}

function useDataLabMutations(params: {
  name: string;
  token: string;
  mountedRef: RefObject<boolean>;
  onErrorRef: RefObject<((caught: unknown) => void) | undefined>;
  onSuccess: (notice: MutationNoticeState, nextRows?: number) => Promise<void>;
}) {
  const { name, token, mountedRef, onErrorRef, onSuccess } = params;
  const runner = useActionRunner({ name, mountedRef, onErrorRef });
  const downloader = useTemplateDownloader({ token, mountedRef, onErrorRef, setActionError: runner.setActionError });
  const rowOps = useRowMutations({ name, token, runAction: runner.runAction, onSuccess });
  const tutorialKey = useKeyRef();
  const dedupeKey = useKeyRef();

  const loadTutorial = useCallback(async () => {
    const key = tutorialKey.obtain(name);
    await runner.runAction(
      () => loadTutorialIntoProject(name, token, key),
      async (res) => { tutorialKey.clear(); await onSuccess(buildTutorialNotice(res)); },
    );
  }, [name, token, tutorialKey, runner, onSuccess]);

  const confirmDedupe = useCallback(async () => {
    const key = dedupeKey.obtain(name);
    await runner.runAction(
      () => dedupeData(name, token, { confirm: true, rebuild: true }, key),
      async (res: DataDedupeResult) => { dedupeKey.clear(); await onSuccess(buildDedupeNotice(res), res.rows); },
    );
  }, [name, token, dedupeKey, runner, onSuccess]);

  return {
    busy: runner.busy,
    actionError: runner.actionError,
    clearActionError: runner.clearActionError,
    downloadingFmt: downloader.downloadingFmt,
    downloadTemplate: downloader.downloadTemplate,
    loadTutorial,
    saveEdit: rowOps.saveEdit,
    confirmDelete: rowOps.confirmDelete,
    confirmDedupe,
  };
}

function computeNextOffsetAfterMutation(params: {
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

function draftsFromSample(item: DataSampleItem, allocKey: () => number): EditorMessageDraft[] {
  if (item.messages.length > 0) {
    return item.messages.map((m) => ({ key: allocKey(), role: m.role, content: m.content }));
  }
  return [
    { key: allocKey(), role: "user", content: item.prompt },
    { key: allocKey(), role: "assistant", content: "" },
  ];
}

function useEditorState() {
  const nextMsgKeyRef = useRef(1);
  const [selectedRows, setSelectedRows] = useState<number[]>([]);
  const [highlightRow, setHighlightRow] = useState<number | null>(null);
  const [editingRow, setEditingRow] = useState<number | null>(null);
  const [editingMessages, setEditingMessages] = useState<EditorMessageDraft[]>([]);
  const [editorError, setEditorError] = useState<string | null>(null);
  const [confirmTarget, setConfirmTarget] = useState<ConfirmTarget>(null);

  const allocKey = useCallback((): number => {
    const id = nextMsgKeyRef.current;
    nextMsgKeyRef.current += 1;
    return id;
  }, []);
  const resetTransient = useCallback(() => {
    setSelectedRows([]);
    setEditingRow(null);
    setEditingMessages([]);
    setEditorError(null);
    setConfirmTarget(null);
  }, []);
  const toggleRow = useCallback((rowIndex: number) => {
    setSelectedRows((prev) =>
      prev.includes(rowIndex) ? prev.filter((id) => id !== rowIndex) : [...prev, rowIndex],
    );
  }, []);
  const startEdit = useCallback((item: DataSampleItem) => {
    setConfirmTarget(null);
    setEditorError(null);
    setEditingRow(item.row_index);
    setEditingMessages(draftsFromSample(item, allocKey));
  }, [allocKey]);
  const addMessage = useCallback(() => {
    setEditingMessages((prev) => [...prev, { key: allocKey(), role: "user", content: "" }]);
  }, [allocKey]);

  return {
    selectedRows, highlightRow, editingRow, editingMessages, editorError, confirmTarget,
    setHighlightRow, setEditingMessages, setEditorError, setConfirmTarget,
    resetTransient, toggleRow, startEdit, addMessage,
  };
}

function ReadinessIcon({ tone }: { tone: "ok" | "warn" | "bad" }) {
  if (tone === "ok") return <CheckCircleIcon size={16} />;
  if (tone === "warn") return <AlertTriangleIcon size={16} />;
  return <XCircleIcon size={16} />;
}

function NoticeIcon({ kind }: { kind: MutationNoticeState["kind"] }) {
  if (kind === "ok") return <CheckCircleIcon size={15} />;
  if (kind === "warn") return <AlertTriangleIcon size={15} />;
  return <InfoIcon size={15} />;
}

function DataLabHeaderStrip(props: {
  readiness: DataReadiness | null;
  downloadingFmt: DataTemplateFormat | null;
  busy: boolean;
  onDownload: (fmt: DataTemplateFormat) => void;
  onLoadTutorial: () => void;
  onRefresh: () => void;
}) {
  const badge = readinessBadge(props.readiness);
  return (
    <>
      <div className="datalab-head">
        <h3>
          <DatabaseIcon size={16} /> 数据工作台{" "}
          <span className={`badge ${badge.cssClass}`}>{badge.label}</span>
        </h3>
        <button type="button" onClick={props.onRefresh} disabled={props.busy}>
          <RefreshIcon size={14} /> 刷新数据
        </button>
      </div>
      <div className="datalab-strip">
        <div className="datalab-actions">
          {templateFormats().map((item) => (
            <button key={item.fmt} type="button" disabled={props.downloadingFmt !== null} onClick={() => props.onDownload(item.fmt)}>
              <DownloadIcon size={14} />
              {props.downloadingFmt === item.fmt ? "下载中…" : item.label}
            </button>
          ))}
        </div>
        <button type="button" className="primary-btn" disabled={props.busy} onClick={props.onLoadTutorial}>
          <SparklesIcon size={14} /> 加载内置客服样例
        </button>
      </div>
      {props.readiness ? (
        <div className={`m1c-readiness-banner ${badge.tone}`} role="status">
          <ReadinessIcon tone={badge.tone} />
          <div className="m1c-readiness-text">
            <strong>{props.readiness.message || badge.label}</strong>
            <span className="muted">
              当前有效 {props.readiness.rows} 条（最低 {props.readiness.min_required} 条，推荐 {props.readiness.recommended_min} 条）
              {props.readiness.advice ? ` · ${props.readiness.advice}` : ""}
            </span>
          </div>
        </div>
      ) : null}
    </>
  );
}

function MutationNoticeBanner(props: { notice: MutationNoticeState; onDismiss: () => void }) {
  const { notice } = props;
  return (
    <div className={`datalab-notice ${notice.kind}`} role="status">
      <div className="datalab-head">
        <strong><NoticeIcon kind={notice.kind} /> {notice.title}</strong>
        <button type="button" onClick={props.onDismiss}>收起</button>
      </div>
      <div className="muted">{notice.detail}</div>
      {notice.snapshot || notice.leakageSummary ? (
        <div className="muted">
          {notice.snapshot ? `已备份快照：${notice.snapshot}` : ""}
          {notice.snapshot && notice.leakageSummary ? " · " : ""}
          {notice.leakageSummary ?? ""}
        </div>
      ) : null}
      {notice.rebuildError ? <div className="datalab-notice-warn">阶段 2 重建未完成：{notice.rebuildError}</div> : null}
      {notice.warning ? <div className="datalab-notice-warn">画像提示：{notice.warning}</div> : null}
    </div>
  );
}

function ProfileOverview({ summary }: { summary: ProfileSummary }) {
  if (!summary.hasProfile) {
    return (
      <div className="datalab-empty">
        尚未生成数据画像（<code>reports/profile.json</code>）。请先导入数据文件，或点击上方「加载内置客服样例」。
      </div>
    );
  }
  return (
    <div className="datalab-section">
      <div className="datalab-profile-grid">
        <div className="datalab-stat">
          <div className="datalab-stat-label">有效样本数</div>
          <div className="datalab-stat-value">{fmtNum(summary.rows)}</div>
        </div>
        <div className="datalab-stat">
          <div className="datalab-stat-label">Token p50 / p95 / max</div>
          <div className="datalab-stat-value">{fmtDist(summary.tokens)}</div>
          <div className="muted">{summary.tokenMethod}</div>
        </div>
        <div className="datalab-stat">
          <div className="datalab-stat-label">字符 p50 / p95 / max</div>
          <div className="datalab-stat-value">{fmtDist(summary.chars)}</div>
        </div>
        <div className="datalab-stat">
          <div className="datalab-stat-label">重复 / 过短 / 过长 / 坏行</div>
          <div className="datalab-stat-value">
            {summary.duplicateRows} / {summary.shortRows} / {summary.longRows} / {summary.rejectsCount}
          </div>
        </div>
      </div>
      {summary.qualityLine ? (
        <div className="muted">构建报告{summary.qualityVersion ? `（${summary.qualityVersion}）` : ""}：{summary.qualityLine}</div>
      ) : null}
      {summary.questions.length > 0 ? (
        <details className="datalab-details">
          <summary>字段质量待确认提示（{summary.questions.length} 条）</summary>
          <ul>
            {summary.questions.map((item) => (
              <li key={`${item.field}:${item.text}`}><span className="mono">{item.field}</span>：{item.text}</li>
            ))}
          </ul>
        </details>
      ) : null}
    </div>
  );
}

function SampleEditorRow(props: {
  idx: number;
  msg: EditorMessageDraft;
  busy: boolean;
  canRemove: boolean;
  onUpdate: (patch: Partial<DataSampleMessage>) => void;
  onRemove: () => void;
}) {
  return (
    <div className="datalab-editor-msg">
      <select
        aria-label={`第 ${props.idx + 1} 条消息角色`}
        value={props.msg.role}
        disabled={props.busy}
        onChange={(event) => props.onUpdate({ role: event.target.value })}
      >
        {ROLE_OPTIONS.map((role) => <option key={role} value={role}>{role}</option>)}
      </select>
      <textarea
        aria-label={`第 ${props.idx + 1} 条消息内容`}
        value={props.msg.content}
        disabled={props.busy}
        onChange={(event) => props.onUpdate({ content: event.target.value })}
      />
      <button type="button" disabled={props.busy || !props.canRemove} onClick={props.onRemove}>移除</button>
    </div>
  );
}

function SampleEditorForm(props: {
  rowIndex: number;
  messages: EditorMessageDraft[];
  error: string | null;
  busy: boolean;
  onChange: (next: EditorMessageDraft[]) => void;
  onAdd: () => void;
  onSave: () => void;
  onCancel: () => void;
}) {
  const updateByKey = (key: number, patch: Partial<DataSampleMessage>) => {
    props.onChange(props.messages.map((item) => (item.key === key ? { ...item, ...patch } : item)));
  };
  return (
    <div className="datalab-editor">
      <div className="datalab-head">
        <strong>编辑第 {props.rowIndex} 行样本</strong>
        <span className="muted">保存前自动创建 <code>vNNN</code> 快照并重建分片、复跑 R2 审计</span>
      </div>
      {props.messages.map((msg, idx) => (
        <SampleEditorRow
          key={msg.key}
          idx={idx}
          msg={msg}
          busy={props.busy}
          canRemove={props.messages.length > 1}
          onUpdate={(patch) => updateByKey(msg.key, patch)}
          onRemove={() => props.onChange(props.messages.filter((item) => item.key !== msg.key))}
        />
      ))}
      {props.error ? <div className="datalab-notice-warn" role="alert">{props.error}</div> : null}
      <div className="datalab-actions">
        <button type="button" disabled={props.busy} onClick={props.onAdd}>
          新增一轮
        </button>
        <button type="button" className="primary-btn" disabled={props.busy} onClick={props.onSave}>
          {props.busy ? "保存中…" : "保存并重建"}
        </button>
        <button type="button" disabled={props.busy} onClick={props.onCancel}>取消</button>
      </div>
    </div>
  );
}

function InlineConfirmBox(props: {
  target: Exclude<ConfirmTarget, null>;
  busy: boolean;
  onConfirm: () => void;
  onCancel: () => void;
}) {
  const { target } = props;
  if (target.kind === "delete") {
    const rowText = target.rows.map((r) => `第 ${r} 行`).join("、");
    return (
      <div className="datalab-confirm-box" role="alertdialog" aria-label="确认删除样本">
        <strong><AlertTriangleIcon size={15} /> R4 确认：将删除 {target.rows.length} 条样本</strong>
        <div className="muted">
          目标行：{rowText}。删除前会生成不可变 <code>vNNN</code> 快照，随后重建分片并复跑 R2 防泄漏审计；不允许删空全部样本。
        </div>
        <div className="datalab-actions">
          <button type="button" className="datalab-btn-danger" disabled={props.busy} onClick={props.onConfirm}>
            {props.busy ? "执行中…" : "确认删除"}
          </button>
          <button type="button" disabled={props.busy} onClick={props.onCancel}>取消</button>
        </div>
      </div>
    );
  }
  return (
    <div className="datalab-confirm-box" role="alertdialog" aria-label="确认全局自动去重">
      <strong><AlertTriangleIcon size={15} /> R4 确认：一键自动去重并修复泄漏</strong>
      <div className="muted">
        将对 <code>raw.jsonl</code> 进行全局聚类，自动合并完全重复与近似重复的样本。
        保留优先级：<code>test</code> 集 &gt; <code>valid</code> 集 &gt; 最早的 <code>raw</code> 行；绝不直接修改 <code>validated/test.jsonl</code>。
        覆盖前会生成不可变 <code>vNNN</code> 快照，随后重建分片并复跑 R2 审计；若去重后不足 {MIN_SPLIT_ROWS} 条将拒绝覆盖。
      </div>
      <div className="datalab-actions">
        <button type="button" className="primary-btn" disabled={props.busy} onClick={props.onConfirm}>
          {props.busy ? "执行中…" : "确认去重并重建"}
        </button>
        <button type="button" disabled={props.busy} onClick={props.onCancel}>取消</button>
      </div>
    </div>
  );
}

function SampleMessagesPreview({ messages }: { messages: DataSampleMessage[] }) {
  if (messages.length === 0) return <span className="muted">（无对话消息）</span>;
  const hasMore = messages.length > 2 || messages.some((m) => m.content.length > PREVIEW_MAX_CHARS);
  return (
    <div className="datalab-msg-list">
      {messages.slice(0, 2).map((msg, idx) => (
        <div key={idx} className="datalab-msg-row">
          <span className="badge">{msg.role || "unknown"}</span>
          <span>{truncateText(msg.content)}</span>
        </div>
      ))}
      {hasMore ? (
        <details className="datalab-details">
          <summary>展开完整对话（{messages.length} 轮）</summary>
          <div className="datalab-msg-list">
            {messages.map((msg, idx) => (
              <div key={idx} className="datalab-msg-row">
                <span className="badge">{msg.role || "unknown"}</span>
                <span>{msg.content}</span>
              </div>
            ))}
          </div>
        </details>
      ) : null}
    </div>
  );
}

function SampleIssueBadges({ issues }: { issues: SampleIssueBadge[] }) {
  if (issues.length === 0) return <span className="muted">—</span>;
  return (
    <div className="datalab-badge-group">
      {issues.map((issue) => (
        <span key={issue.label} className={`badge ${issue.tone}`} title={issue.title}>{issue.label}</span>
      ))}
    </div>
  );
}

function SampleRowItem(props: {
  item: DataSampleItem;
  readonly: boolean;
  selected: boolean;
  highlighted: boolean;
  issues: SampleIssueBadge[];
  busy: boolean;
  disableDeleteAll: boolean;
  onToggle: (rowIndex: number) => void;
  onEdit: (item: DataSampleItem) => void;
  onDelete: (rowIndex: number) => void;
}) {
  const { item } = props;
  const disabled = props.readonly || props.busy;
  const deleteReason = props.disableDeleteAll ? "至少需保留 1 条样本，不可删空" : undefined;
  return (
    <tr className={props.highlighted ? "datalab-row-highlight" : undefined}>
      <td>
        <input type="checkbox" className="datalab-checkbox" aria-label={`选择第 ${item.row_index} 行`} checked={props.selected} disabled={disabled} onChange={() => props.onToggle(item.row_index)} />
      </td>
      <td className="mono">第 {item.row_index} 行</td>
      <td><SampleMessagesPreview messages={item.messages} /></td>
      <td><SampleIssueBadges issues={props.issues} /></td>
      <td>
        <div className="datalab-actions">
          <button type="button" disabled={disabled} onClick={() => props.onEdit(item)}><PencilIcon size={13} /> 编辑</button>
          <button
            type="button"
            className="datalab-btn-danger"
            disabled={disabled || props.disableDeleteAll}
            title={deleteReason}
            aria-label={deleteReason ? `无法删除第 ${item.row_index} 行：${deleteReason}` : `删除第 ${item.row_index} 行`}
            onClick={() => props.onDelete(item.row_index)}
          >
            <TrashIcon size={13} /> 删除
          </button>
        </div>
      </td>
    </tr>
  );
}

function SplitPills(props: { split: DataSampleSplit; onSplitChange: (next: DataSampleSplit) => void }) {
  return (
    <div className="datalab-split-pills" role="group" aria-label="样本分片切换">
      {SPLIT_OPTIONS.map((opt) => (
        <button key={opt.value} type="button" className={`datalab-pill${props.split === opt.value ? " active" : ""}`} aria-pressed={props.split === opt.value} onClick={() => props.onSplitChange(opt.value)}>
          {opt.label}
        </button>
      ))}
      {props.split !== "raw" ? (
        <span className="badge warn"><LockIcon size={12} /> 只读（validated/{props.split}.jsonl）</span>
      ) : null}
    </div>
  );
}

function SamplesToolbar(props: {
  split: DataSampleSplit;
  queryInput: string;
  selectedCount: number;
  deleteAllBlocked: boolean;
  busy: boolean;
  onSplitChange: (next: DataSampleSplit) => void;
  onQueryInputChange: (next: string) => void;
  onSearchSubmit: () => void;
  onSearchClear: () => void;
  onBatchDelete: () => void;
}) {
  const readonly = props.split !== "raw";
  const batchReason = props.deleteAllBlocked ? "不能删除全部样本，至少保留 1 条" : undefined;
  return (
    <div className="datalab-toolbar">
      <SplitPills split={props.split} onSplitChange={props.onSplitChange} />
      <form className="datalab-search-group" onSubmit={(event) => { event.preventDefault(); props.onSearchSubmit(); }}>
        <input type="search" aria-label="搜索样本内容" placeholder="搜索提示词或回复关键字" value={props.queryInput} onChange={(event) => props.onQueryInputChange(event.target.value)} />
        <button type="submit">搜索</button>
        <button type="button" onClick={props.onSearchClear}>清除</button>
        <button
          type="button"
          className="datalab-btn-danger"
          disabled={readonly || props.busy || props.selectedCount === 0 || props.deleteAllBlocked}
          title={batchReason}
          aria-label={batchReason ? `无法批量删除：${batchReason}` : `批量删除已选 ${props.selectedCount} 条`}
          onClick={props.onBatchDelete}
        >
          <TrashIcon size={13} /> 批量删除（{props.selectedCount}）
        </button>
      </form>
    </div>
  );
}

function PaginationBar(props: { offset: number; total: number; shown: number; disabled: boolean; onPageChange: (nextOffset: number) => void }) {
  const start = props.total === 0 ? 0 : props.offset + 1;
  const end = Math.min(props.total, props.offset + props.shown);
  return (
    <div className="datalab-pagination">
      <span>第 {start}–{end} 条 / 共 {props.total} 条</span>
      <div className="datalab-actions">
        <button type="button" disabled={props.disabled || props.offset <= 0} onClick={() => props.onPageChange(Math.max(0, props.offset - PAGE_LIMIT))}>
          上一页
        </button>
        <button type="button" disabled={props.disabled || props.offset + PAGE_LIMIT >= props.total} onClick={() => props.onPageChange(props.offset + PAGE_LIMIT)}>
          下一页
        </button>
      </div>
    </div>
  );
}

function SamplesTableCard(props: {
  page: DataSamplesPage;
  split: DataSampleSplit;
  rawTotalRows: number | null;
  selectedRows: number[];
  highlightRow: number | null;
  issueCtx: { minChars: number; maxChars: number; overlapRows: Set<number> };
  busy: boolean;
  onToggleRow: (rowIndex: number) => void;
  onEdit: (item: DataSampleItem) => void;
  onDelete: (rowIndex: number) => void;
  onPageChange: (nextOffset: number) => void;
}) {
  const readonly = props.split !== "raw" || props.page.readonly;
  const dupPrompts = useMemo(() => collectPageDuplicates(props.page.items), [props.page.items]);
  const selectedSet = useMemo(() => new Set(props.selectedRows), [props.selectedRows]);
  const disableDeleteAll = props.rawTotalRows !== null && props.rawTotalRows <= 1;
  if (props.page.items.length === 0) {
    return <div className="datalab-empty">当前筛选条件下暂无样本。{props.split !== "raw" ? "请先完成数据构建以生成分片。" : ""}</div>;
  }
  return (
    <>
      <div className="datalab-table-wrap">
        <table>
          <thead><tr><th>选择</th><th>行号</th><th>对话内容</th><th>标记</th><th>操作</th></tr></thead>
          <tbody>
            {props.page.items.map((item) => (
              <SampleRowItem
                key={`${props.split}:${item.row_index}`}
                item={item}
                readonly={readonly}
                selected={selectedSet.has(item.row_index)}
                highlighted={props.highlightRow === item.row_index && props.split === "raw"}
                issues={computeSampleIssues(item, { split: props.split, ...props.issueCtx, dupPrompts })}
                busy={props.busy}
                disableDeleteAll={disableDeleteAll}
                onToggle={props.onToggleRow}
                onEdit={props.onEdit}
                onDelete={props.onDelete}
              />
            ))}
          </tbody>
        </table>
      </div>
      <PaginationBar offset={props.page.offset} total={props.page.total} shown={props.page.items.length} disabled={props.busy} onPageChange={props.onPageChange} />
    </>
  );
}

function RejectsTable(props: {
  title: string;
  totalCount: number;
  rows: { line: number; reason: string; raw: string }[];
}) {
  return (
    <div className="datalab-section">
      <div className="datalab-subhead">
        <strong>{props.title}</strong>
        <span className="muted">共 {props.totalCount} 条</span>
      </div>
      {props.rows.length === 0 ? (
        <div className="datalab-empty">无坏行记录。</div>
      ) : (
        <div className="datalab-table-wrap">
          <table>
            <thead><tr><th>行号</th><th>原因</th><th>原始内容预览</th></tr></thead>
            <tbody>
              {props.rows.map((row, idx) => (
                <tr key={`${row.line}:${idx}`}>
                  <td className="mono">第 {row.line} 行</td>
                  <td>{row.reason || "—"}</td>
                  <td><pre className="datalab-pre">{truncateText(row.raw || "—", REJECT_RAW_MAX_CHARS)}</pre></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {props.rows.length < props.totalCount ? (
        <div className="muted">仅展示前 {props.rows.length} 条，共 {props.totalCount} 条。</div>
      ) : null}
    </div>
  );
}

function RejectsSection(props: { rejects: DataRejectsReport | null; reports: Reports | null; loading: boolean }) {
  if (props.loading && !props.rejects) return <div className="datalab-empty">正在读取坏行记录…</div>;
  const importSamples = props.rejects ? props.rejects.import_rejected_samples : fallbackImportRejects(props.reports);
  const importTotal = props.rejects?.import_rejected_count
    ?? asNum(props.reports?.import_report?.rejected)
    ?? importSamples.length;
  const importRows = importSamples.map((item) => ({ line: item.line, reason: item.reason, raw: item.raw ?? "" }));
  const buildRows = (props.rejects?.build_rejects ?? []).map((item) => ({
    line: asNum(item.line) ?? 0,
    reason: asStr(item.reason) ?? "",
    raw: asStr(item.raw) ?? (item.row !== undefined ? JSON.stringify(item.row) : JSON.stringify(item)),
  }));
  return (
    <div className="datalab-section">
      <RejectsTable title="导入阶段坏行（import.json）" totalCount={importTotal} rows={importRows} />
      <RejectsTable title="构建阶段坏行（rejects.jsonl）" totalCount={props.rejects?.build_rejects_count ?? buildRows.length} rows={buildRows} />
    </div>
  );
}

function OverlapRow(props: { item: DataOverlapItem; onJumpRawRow: (rowIndex: number) => void }) {
  const { item } = props;
  const isExact = item.kind === "exact";
  return (
    <tr>
      <td><span className={`badge ${isExact ? "bad" : "warn"}`}>{isExact ? "完全重复" : "近似重复"}</span></td>
      <td className="mono">{item.score.toFixed(3)}</td>
      <td className="mono">{item.split}[{item.row}] vs {item.other_split}[{item.test_row}]（0-based）</td>
      <td>
        <div className="datalab-badge-group">
          {item.raw_rows.length === 0 ? <span className="muted">未匹配到原始行</span> : item.raw_rows.map((rowNo) => (
            <button key={rowNo} type="button" className="datalab-pill" onClick={() => props.onJumpRawRow(rowNo)}>
              第 {rowNo} 行
            </button>
          ))}
        </div>
      </td>
      <td>{truncateText(item.prompt || "—")}</td>
    </tr>
  );
}

function OverlapsTable(props: { overlaps: DataOverlapsReport; onJumpRawRow: (rowIndex: number) => void }) {
  return (
    <>
      <div className="datalab-table-wrap">
        <table>
          <thead><tr><th>类型</th><th>相似度</th><th>分片位置（0-based）</th><th>原始行（1-based）</th><th>提示词预览</th></tr></thead>
          <tbody>
            {props.overlaps.overlaps.map((item, idx) => (
              <OverlapRow key={`${item.split}:${item.row}:${item.other_split}:${item.test_row}:${idx}`} item={item} onJumpRawRow={props.onJumpRawRow} />
            ))}
          </tbody>
        </table>
      </div>
      {props.overlaps.truncated ? (
        <div className="muted">共 {props.overlaps.total} 条冲突，当前展示前 {props.overlaps.overlaps.length} 条。</div>
      ) : null}
    </>
  );
}

function OverlapsSection(props: {
  overlaps: DataOverlapsReport | null;
  liveRows: number | null;
  loading: boolean;
  busy: boolean;
  confirmTarget: ConfirmTarget;
  onOpenDedupeConfirm: () => void;
  onConfirmDedupe: () => void;
  onCancelConfirm: () => void;
  onJumpRawRow: (rowIndex: number) => void;
}) {
  const tooFewRows = props.liveRows !== null && props.liveRows < MIN_SPLIT_ROWS;
  const dedupeReason = tooFewRows ? `当前有效样本不足 ${MIN_SPLIT_ROWS} 条，暂无法执行去重重建` : undefined;
  return (
    <div className="datalab-section">
      <div className="datalab-toolbar">
        <span className="muted">
          点击「第 N 行」可跳转至 raw 分片对应样本（1-based）；分片下标标记为 0-based，仅作定位参考。
          {dedupeReason ? ` ${dedupeReason}。` : ""}
        </span>
        <button
          type="button"
          className="primary-btn"
          disabled={props.busy || tooFewRows}
          title={dedupeReason}
          aria-label={dedupeReason ? `无法自动去重：${dedupeReason}` : "一键自动去重并修复泄漏"}
          onClick={props.onOpenDedupeConfirm}
        >
          一键自动去重并修复泄漏
        </button>
      </div>
      {props.confirmTarget?.kind === "dedupe" ? (
        <InlineConfirmBox target={props.confirmTarget} busy={props.busy} onConfirm={props.onConfirmDedupe} onCancel={props.onCancelConfirm} />
      ) : null}
      {props.loading && !props.overlaps ? (
        <div className="datalab-empty">正在读取泄漏冲突…</div>
      ) : !props.overlaps || props.overlaps.overlaps.length === 0 ? (
        <div className="datalab-empty">当前未检测到跨分片泄漏冲突。</div>
      ) : (
        <OverlapsTable overlaps={props.overlaps} onJumpRawRow={props.onJumpRawRow} />
      )}
    </div>
  );
}

function isDeleteAllBlocked(rawTotalRows: number | null, count: number): boolean {
  return rawTotalRows !== null && count > 0 && count >= rawTotalRows;
}

function isDedupeBlocked(rows: number | null): boolean {
  return rows !== null && rows < MIN_SPLIT_ROWS;
}

function SamplesTabView(props: {
  samplesState: { page: DataSamplesPage | null; loading: boolean; error: unknown };
  view: { split: DataSampleSplit; queryInput: string; selectedRows: number[]; highlightRow: number | null; editingRow: number | null; editingMessages: EditorMessageDraft[]; editorError: string | null; confirmTarget: ConfirmTarget; busy: boolean };
  summary: ProfileSummary;
  rawTotalRows: number | null;
  overlapRows: Set<number>;
  handlers: SampleTabHandlers;
}) {
  const { handlers, samplesState, view } = props;
  const deleteAllBlocked = isDeleteAllBlocked(props.rawTotalRows, view.selectedRows.length);
  return (
    <div className="datalab-section">
      <SamplesToolbar
        split={view.split}
        queryInput={view.queryInput}
        selectedCount={view.selectedRows.length}
        deleteAllBlocked={deleteAllBlocked}
        busy={view.busy}
        onSplitChange={handlers.onSplitChange}
        onQueryInputChange={handlers.onQueryInputChange}
        onSearchSubmit={handlers.onSearchSubmit}
        onSearchClear={handlers.onSearchClear}
        onBatchDelete={handlers.onBatchDelete}
      />
      {deleteAllBlocked && view.split === "raw" ? <div className="datalab-notice-warn">已选中全部样本，不允许删空数据集，请至少取消勾选 1 条。</div> : null}
      {view.editingRow !== null && view.split === "raw" ? (
        <SampleEditorForm rowIndex={view.editingRow} messages={view.editingMessages} error={view.editorError} busy={view.busy} onChange={handlers.onEditorChange} onAdd={handlers.onEditorAdd} onSave={handlers.onEditorSave} onCancel={handlers.onEditorCancel} />
      ) : null}
      {view.confirmTarget?.kind === "delete" && view.split === "raw" ? (
        <InlineConfirmBox target={view.confirmTarget} busy={view.busy} onConfirm={handlers.onConfirmAction} onCancel={handlers.onCancelConfirm} />
      ) : null}
      {samplesState.error ? <FriendlyErrorBanner error={samplesState.error} /> : null}
      {samplesState.loading && !samplesState.page ? <div className="datalab-empty">正在读取样本列表…</div> : samplesState.page ? (
        <SamplesTableCard
          page={samplesState.page}
          split={view.split}
          rawTotalRows={props.rawTotalRows}
          selectedRows={view.selectedRows}
          highlightRow={view.highlightRow}
          issueCtx={{ minChars: props.summary.minChars, maxChars: props.summary.maxChars, overlapRows: props.overlapRows }}
          busy={view.busy}
          onToggleRow={handlers.onToggleRow}
          onEdit={handlers.onStartEdit}
          onDelete={handlers.onRequestDelete}
          onPageChange={handlers.onPageChange}
        />
      ) : null}
    </div>
  );
}

function DataLabTabs(props: { activeTab: WorkbenchTab; rejectsCount: number; overlapsCount: number; onSelect: (tab: WorkbenchTab) => void }) {
  const tabs: readonly { id: WorkbenchTab; label: string }[] = [
    { id: "samples", label: "样本浏览与在线编辑" },
    { id: "rejects", label: `坏行排查（${props.rejectsCount}）` },
    { id: "overlaps", label: `重复与防泄漏处理（${props.overlapsCount}）` },
  ];
  return (
    <div className="datalab-tabs" role="tablist" aria-label="数据工作台分页">
      {tabs.map((tab) => (
        <button
          key={tab.id}
          id={`datalab-tab-${tab.id}`}
          type="button"
          role="tab"
          aria-selected={props.activeTab === tab.id}
          aria-controls={`datalab-panel-${tab.id}`}
          className={`datalab-tab${props.activeTab === tab.id ? " active" : ""}`}
          onClick={() => props.onSelect(tab.id)}
        >
          {tab.label}
        </button>
      ))}
    </div>
  );
}

function useControllerRefs(
  onError: DataLabPanelProps["onError"],
  onDataChanged: DataLabPanelProps["onDataChanged"],
) {
  const mountedRef = useRef(true);
  const onErrorRef = useRef(onError);
  const onDataChangedRef = useRef(onDataChanged);
  useEffect(() => {
    mountedRef.current = true;
    return () => { mountedRef.current = false; };
  }, []);
  useEffect(() => { onErrorRef.current = onError; }, [onError]);
  useEffect(() => { onDataChangedRef.current = onDataChanged; }, [onDataChanged]);
  return { mountedRef, onErrorRef, onDataChangedRef };
}

function useDataLabController({ name, token, tick, onDataChanged, onError }: DataLabPanelProps) {
  const { mountedRef, onErrorRef, onDataChangedRef } = useControllerRefs(onError, onDataChanged);
  const [localTick, setLocalTick] = useState(0);
  const [activeTab, setActiveTab] = useState<WorkbenchTab>("samples");
  const [split, setSplit] = useState<DataSampleSplit>("raw");
  const [offset, setOffset] = useState(0);
  const [queryInput, setQueryInput] = useState("");
  const [query, setQuery] = useState("");
  const [notice, setNotice] = useState<MutationNoticeState | null>(null);
  const editor = useEditorState();
  const { resetTransient } = editor;

  useEffect(() => { resetTransient(); }, [split, offset, query, resetTransient]);
  const trigger = `${tick}:${localTick}`;
  const overview = useWorkbenchOverview({ name, token, trigger, onErrorRef, mountedRef });
  const samples = useSamplesLoader({ name, token, trigger, split, offset, query, onErrorRef, mountedRef });
  const bumpLocalTick = useCallback(() => { setLocalTick((prev) => prev + 1); }, []);

  useEffect(() => {
    const pg = samples.data;
    if (!pg || samples.loading || pg.split !== split || pg.query !== query || pg.offset !== offset) return;
    if (pg.items.length === 0 && pg.total > 0 && offset > 0) {
      setOffset(Math.floor((pg.total - 1) / PAGE_LIMIT) * PAGE_LIMIT);
    }
  }, [samples.data, samples.loading, split, query, offset]);

  const onSuccess = useCallback(async (nextNotice: MutationNoticeState, nextRows?: number) => {
    setNotice(nextNotice);
    resetTransient();
    const nextOffset = computeNextOffsetAfterMutation({ offset, query, page: samples.data, nextRows });
    if (nextOffset !== offset) setOffset(nextOffset);
    setLocalTick((prev) => prev + 1);
    // DataLabPanel self-refreshes via localTick so offset changes never trigger stale imperative reloads;
    // when parent onDataChanged synchronously bumps tick, React batches both into one fetch per loader.
    onDataChangedRef.current?.();
  }, [offset, query, samples.data, resetTransient, onDataChangedRef]);

  const mutations = useDataLabMutations({ name, token, mountedRef, onErrorRef, onSuccess });
  return {
    activeTab, setActiveTab, split, setSplit, offset, setOffset,
    queryInput, setQueryInput, query, setQuery, notice, setNotice,
    bumpLocalTick, editor, overview, samples, mutations,
  };
}

function buildSampleHandlers(
  ctrl: ReturnType<typeof useDataLabController>,
  rawTotalRows: number | null,
): SampleTabHandlers {
  const { split, setSplit, setOffset, queryInput, setQueryInput, setQuery, editor, mutations, samples } = ctrl;
  const writeBlocked = split !== "raw" || (samples.data?.split === split && samples.data.readonly);
  const handleSaveEdit = () => {
    if (editor.editingRow === null || writeBlocked) return;
    const err = validateEditorMessages(editor.editingMessages);
    if (err) { editor.setEditorError(err); return; }
    editor.setEditorError(null);
    void mutations.saveEdit(editor.editingRow, editor.editingMessages);
  };
  const handleConfirm = () => {
    if (!editor.confirmTarget) return;
    if (editor.confirmTarget.kind === "delete") {
      if (!writeBlocked && !isDeleteAllBlocked(rawTotalRows, editor.confirmTarget.rows.length)) {
        void mutations.confirmDelete(editor.confirmTarget.rows);
      }
      return;
    }
    if (isDedupeBlocked(rawTotalRows)) return;
    void mutations.confirmDedupe();
  };
  return {
    onSplitChange: (next) => { mutations.clearActionError(); setSplit(next); setOffset(0); editor.setHighlightRow(null); },
    onQueryInputChange: setQueryInput,
    onSearchSubmit: () => { mutations.clearActionError(); setOffset(0); setQuery(queryInput.trim()); editor.setHighlightRow(null); },
    onSearchClear: () => { mutations.clearActionError(); setQueryInput(""); setQuery(""); setOffset(0); editor.setHighlightRow(null); },
    onBatchDelete: () => {
      if (writeBlocked || editor.selectedRows.length === 0 || isDeleteAllBlocked(rawTotalRows, editor.selectedRows.length)) return;
      editor.setConfirmTarget({ kind: "delete", rows: [...editor.selectedRows].sort((a, b) => a - b) });
    },
    onToggleRow: (rowNo) => { if (!writeBlocked) editor.toggleRow(rowNo); },
    onStartEdit: (item) => { if (!writeBlocked) editor.startEdit(item); },
    onRequestDelete: (rowNo) => {
      if (!writeBlocked && !(rawTotalRows !== null && rawTotalRows <= 1)) {
        editor.setConfirmTarget({ kind: "delete", rows: [rowNo] });
      }
    },
    onPageChange: (nextOffset) => { setOffset(nextOffset); editor.setHighlightRow(null); },
    onEditorChange: editor.setEditingMessages,
    onEditorAdd: editor.addMessage,
    onEditorSave: handleSaveEdit,
    onEditorCancel: editor.resetTransient,
    onConfirmAction: handleConfirm,
    onCancelConfirm: () => editor.setConfirmTarget(null),
  };
}

function DataLabTabBody(props: {
  ctrl: ReturnType<typeof useDataLabController>;
  summary: ProfileSummary;
  rawTotalRows: number | null;
  visiblePage: DataSamplesPage | null;
  overlapRows: Set<number>;
  onJumpRawRow: (rowNo: number) => void;
}) {
  const { ctrl, summary, rawTotalRows, visiblePage, overlapRows } = props;
  const content = ctrl.activeTab === "samples" ? (
    <SamplesTabView
      samplesState={{ page: visiblePage, loading: ctrl.samples.loading, error: ctrl.samples.error }}
      view={{ split: ctrl.split, queryInput: ctrl.queryInput, selectedRows: ctrl.editor.selectedRows, highlightRow: ctrl.editor.highlightRow, editingRow: ctrl.editor.editingRow, editingMessages: ctrl.editor.editingMessages, editorError: ctrl.editor.editorError, confirmTarget: ctrl.editor.confirmTarget, busy: ctrl.mutations.busy }}
      summary={summary}
      rawTotalRows={rawTotalRows}
      overlapRows={overlapRows}
      handlers={buildSampleHandlers(ctrl, rawTotalRows)}
    />
  ) : ctrl.activeTab === "rejects" ? (
    <RejectsSection rejects={ctrl.overview.rejects} reports={ctrl.overview.reports} loading={ctrl.overview.loading} />
  ) : (
    <OverlapsSection
      overlaps={ctrl.overview.overlaps}
      liveRows={rawTotalRows}
      loading={ctrl.overview.loading}
      busy={ctrl.mutations.busy}
      confirmTarget={ctrl.editor.confirmTarget}
      onOpenDedupeConfirm={() => ctrl.editor.setConfirmTarget({ kind: "dedupe" })}
      onConfirmDedupe={() => {
        if (isDedupeBlocked(rawTotalRows)) return;
        void ctrl.mutations.confirmDedupe();
      }}
      onCancelConfirm={() => ctrl.editor.setConfirmTarget(null)}
      onJumpRawRow={props.onJumpRawRow}
    />
  );
  return (
    <div role="tabpanel" id={`datalab-panel-${ctrl.activeTab}`} aria-labelledby={`datalab-tab-${ctrl.activeTab}`}>
      {content}
    </div>
  );
}

function performJumpRawRow(
  ctrl: ReturnType<typeof useDataLabController>,
  rowNo: number,
  rawTotalRows: number | null,
): void {
  if (rowNo < 1) return;
  if (rawTotalRows !== null && rowNo > rawTotalRows) {
    ctrl.setNotice({
      kind: "warn",
      title: `无法定位第 ${rowNo} 行样本`,
      detail: `当前原始数据集共 ${rawTotalRows} 行，冲突记录引用的行号已超出范围，请先刷新数据后再查看。`,
    });
    return;
  }
  ctrl.setActiveTab("samples");
  ctrl.editor.resetTransient();
  ctrl.mutations.clearActionError();
  ctrl.setSplit("raw");
  ctrl.setQueryInput("");
  ctrl.setQuery("");
  ctrl.setOffset(Math.floor((rowNo - 1) / PAGE_LIMIT) * PAGE_LIMIT);
  ctrl.editor.setHighlightRow(rowNo);
}

function DataLabPanelInner(props: DataLabPanelProps) {
  const ctrl = useDataLabController(props);
  const summary = useMemo(() => computeProfileSummary(ctrl.overview.reports), [ctrl.overview.reports]);
  const overlapRows = useMemo(() => collectOverlapRawRows(ctrl.overview.overlaps), [ctrl.overview.overlaps]);
  const visiblePage = ctrl.samples.data && ctrl.samples.data.split === ctrl.split ? ctrl.samples.data : null;
  const rawTotalRows = useMemo(
    () => resolveRawTotalRows(ctrl.overview.reports, visiblePage, { split: ctrl.split, query: ctrl.query }),
    [ctrl.overview.reports, visiblePage, ctrl.split, ctrl.query],
  );
  const totalRejects = ctrl.overview.rejects
    ? ctrl.overview.rejects.import_rejected_count + ctrl.overview.rejects.build_rejects_count
    : summary.rejectsCount;
  const selectTab = (tab: WorkbenchTab) => {
    ctrl.setActiveTab(tab);
    ctrl.editor.resetTransient();
    ctrl.mutations.clearActionError();
  };
  const jumpRawRow = (rowNo: number) => { performJumpRawRow(ctrl, rowNo, rawTotalRows); };
  return (
    <section className="datalab-panel" aria-label="交互式数据工作台">
      <DataLabHeaderStrip
        readiness={ctrl.overview.reports?.readiness ?? null}
        downloadingFmt={ctrl.mutations.downloadingFmt}
        busy={ctrl.mutations.busy || ctrl.overview.loading}
        onDownload={(fmt) => { void ctrl.mutations.downloadTemplate(fmt); }}
        onLoadTutorial={() => { void ctrl.mutations.loadTutorial(); }}
        onRefresh={() => { ctrl.mutations.clearActionError(); ctrl.bumpLocalTick(); }}
      />
      {ctrl.mutations.actionError ? <FriendlyErrorBanner error={ctrl.mutations.actionError} /> : null}
      {ctrl.overview.error ? <FriendlyErrorBanner error={ctrl.overview.error} /> : null}
      {ctrl.notice ? <MutationNoticeBanner notice={ctrl.notice} onDismiss={() => ctrl.setNotice(null)} /> : null}
      <ProfileOverview summary={summary} />
      <DataLabTabs activeTab={ctrl.activeTab} rejectsCount={totalRejects} overlapsCount={ctrl.overview.overlaps?.total ?? 0} onSelect={selectTab} />
      <DataLabTabBody ctrl={ctrl} summary={summary} rawTotalRows={rawTotalRows} visiblePage={visiblePage} overlapRows={overlapRows} onJumpRawRow={jumpRawRow} />
    </section>
  );
}

export function DataLabPanel(props: DataLabPanelProps) {
  return <DataLabPanelInner key={props.name} {...props} />;
}
