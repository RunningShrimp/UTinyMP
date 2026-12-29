/** 两阶段 AI 合成数据向导共享类型、常量与纯辅助函数。 */

import {
  ApiError,
  asObject,
  newIdempotencyKey,
  readNumber,
  readString,
  type DistillPlan,
  type DistillReportResponse,
  type DistillSeed,
  type Job,
  type JsonObject,
} from "../../lib/api";
import { needsApprovalForRun, type Tone } from "../../lib/domain_ui";
import { formatCurrencyMap, formatDistillCost } from "../../lib/format";
import { buildPayloadKey, type DistillProgress } from "../../lib/validation";

export type WizardStage = "stage1" | "stage2";

export type MutatingAction =
  | "generateDistillSeeds"
  | "saveDistillSeeds"
  | "startDistill"
  | "editDistillSample"
  | "deleteDistillSample"
  | "packageDistillDataset";

export type KeyEntry = { fingerprint: string; key: string };

export type SeedRowDraft = {
  localKey: number;
  id: string;
  input: string;
  extra: Record<string, unknown>;
};

export type SeedGenEstimateSnapshot = {
  goal: string;
  count: number;
  style: string;
  append: boolean;
};

export type SampleFilters = {
  status: "" | "ok" | "failed";
  source: "" | "raw" | "summary" | "none";
  verdict: "" | "pass" | "fail" | "skip";
};

export type SampleEditDraft = {
  sampleId: string;
  content: string;
  reasoningContent: string;
  verdict: "" | "pass" | "fail" | "skip";
};

export type BannerNotice = {
  tone: "ok" | "warn" | "info";
  text: string;
};

export type IdempotentActionOptions<T> = {
  action: MutatingAction;
  scope?: string;
  payload: unknown;
  errorPrefix: string;
  setBusy: (busy: boolean) => void;
  execute: (idempotencyKey: string) => Promise<T>;
  onSuccess: (result: T, epoch: number) => void;
};

export type ReportSummary = {
  cost: number | null;
  currency: string;
  costsByCurrency: Record<string, number> | null;
  teacherCostsByCurrency: Record<string, number> | null;
  judgeCostsByCurrency: Record<string, number> | null;
  judgeTokensIn: number | null;
  judgeTokensOut: number | null;
  unpricedCurrencies: string[];
  warnings: string[];
  hasUnpriced: boolean | undefined;
  judgePriceUnverified: boolean | undefined;
  passRate: number | null;
  degraded: number | null;
  truncated: number | null;
};

export const DEFAULT_SEED_GEN_COUNT = 10;
export const MIN_SEED_GEN_COUNT = 1;
export const MAX_SEED_GEN_COUNT = 100;
export const GOAL_MAX_LENGTH = 2000;
export const STYLE_MAX_LENGTH = 1000;
export const DEFAULT_PLAN_TOKENS = 1000;
export const DEFAULT_CONCURRENCY = 4;
export const MIN_CONCURRENCY = 1;
export const MAX_CONCURRENCY = 64;
export const SAMPLES_PAGE_LIMIT = 20;
export const MAX_PROGRESS_LOG_CHARS = 32_000;
export const PROGRESS_PERCENT_MIN = 0;
export const PROGRESS_PERCENT_MAX = 100;
export const INPUT_PREVIEW_MAX_CHARS = 140;
export const DISTILL_JOB_KIND = "distill.run";
export const VERSION_PATTERN = /^(?:v)?[0-9]{1,6}$/;
export const ACTIVE_JOB_STATUSES = new Set(["queued", "running"]);
export const VERDICT_VALUES = new Set(["pass", "fail", "skip"]);

export const EMPTY_FILTERS: SampleFilters = { status: "", source: "", verdict: "" };

export const STATUS_FILTER_OPTIONS: readonly { value: SampleFilters["status"]; label: string }[] = [
  { value: "", label: "全部状态" },
  { value: "ok", label: "成功 (ok)" },
  { value: "failed", label: "失败 (failed)" },
];

export const SOURCE_FILTER_OPTIONS: readonly { value: SampleFilters["source"]; label: string }[] = [
  { value: "", label: "全部来源" },
  { value: "raw", label: "raw" },
  { value: "summary", label: "summary" },
  { value: "none", label: "none（无思考链）" },
];

export const VERDICT_FILTER_OPTIONS: readonly { value: SampleFilters["verdict"]; label: string }[] = [
  { value: "", label: "全部判定" },
  { value: "pass", label: "pass" },
  { value: "fail", label: "fail" },
  { value: "skip", label: "skip" },
];

export function isAuthError(caught: unknown): boolean {
  return caught instanceof ApiError && caught.status === 401;
}

export function sameFilters(a: SampleFilters, b: SampleFilters): boolean {
  return a.status === b.status && a.source === b.source && a.verdict === b.verdict;
}

export function needsPlanApproval(plan: DistillPlan | null): boolean {
  if (!plan) return false;
  return needsApprovalForRun({
    unpriced: plan.unpriced,
    judgePriceUnverified: plan.judgePriceUnverified,
    hasBudget: plan.hasBudget,
  });
}

export function nextIdempotencyKey(
  store: Map<string, KeyEntry>,
  scope: string,
  action: MutatingAction,
  payload: unknown,
): string {
  const fingerprint = buildPayloadKey(action, payload);
  const existing = store.get(scope);
  if (existing && existing.fingerprint === fingerprint) {
    return existing.key;
  }
  const key = newIdempotencyKey();
  store.set(scope, { fingerprint, key });
  return key;
}

export function releaseIdempotencyKey(
  store: Map<string, KeyEntry>,
  scope: string,
  usedKey: string,
): void {
  if (store.get(scope)?.key === usedKey) {
    store.delete(scope);
  }
}

export function parseBoundedInt(raw: string, min: number, max: number): number | null {
  const trimmed = raw.trim();
  if (!/^[0-9]+$/.test(trimmed)) return null;
  const value = Number(trimmed);
  if (!Number.isSafeInteger(value) || value < min || value > max) return null;
  return value;
}

export function parsePositiveInt(raw: string): number | null {
  const trimmed = raw.trim();
  if (!/^[0-9]+$/.test(trimmed)) return null;
  const value = Number(trimmed);
  if (!Number.isSafeInteger(value) || value < 1) return null;
  return value;
}

export function truncatePreview(text: string, maxLen = INPUT_PREVIEW_MAX_CHARS): string {
  const singleLine = text.replace(/\s+/g, " ").trim();
  if (singleLine.length <= maxLen) return singleLine;
  return `${singleLine.slice(0, maxLen)}…`;
}

export function toSeedRowDrafts(seeds: DistillSeed[], seqRef: { current: number }): SeedRowDraft[] {
  return seeds.map((seed) => {
    const extra: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(seed)) {
      if (k !== "id" && k !== "input") extra[k] = v;
    }
    seqRef.current += 1;
    return {
      localKey: seqRef.current,
      id: typeof seed.id === "string" ? seed.id : "",
      input: seed.input,
      extra,
    };
  });
}

export function buildSeedsPayload(rows: SeedRowDraft[]): { seeds: DistillSeed[]; errors: string[] } {
  const seeds: DistillSeed[] = [];
  const errors: string[] = [];
  const seenIds = new Set<string>();
  for (let i = 0; i < rows.length; i += 1) {
    const row = rows[i];
    const lineNo = i + 1;
    const cleanInput = row.input.trim();
    if (!cleanInput || row.input.includes("\0")) {
      errors.push(`第 ${lineNo} 条种子：input 不能为空且不能包含空字节`);
      continue;
    }
    const cleanId = row.id.trim();
    if (row.id.includes("\0")) {
      errors.push(`第 ${lineNo} 条种子：id 不能包含空字节`);
      continue;
    }
    if (cleanId) {
      if (seenIds.has(cleanId)) {
        errors.push(`第 ${lineNo} 条种子：id 重复（${cleanId}）`);
        continue;
      }
      seenIds.add(cleanId);
    }
    const item: DistillSeed = { ...row.extra, input: cleanInput };
    if (cleanId) item.id = cleanId;
    seeds.push(item);
  }
  return { seeds, errors };
}

export function clampPercent(progress: DistillProgress): number {
  if (progress.total <= 0) return PROGRESS_PERCENT_MIN;
  const raw = Math.round((progress.completed / progress.total) * PROGRESS_PERCENT_MAX);
  return Math.min(PROGRESS_PERCENT_MAX, Math.max(PROGRESS_PERCENT_MIN, raw));
}

export function findDistillJobs(list: Job[]): { running: Job | null; latest: Job | null } {
  const distillJobs = list
    .filter((job) => job.kind === DISTILL_JOB_KIND)
    .sort((a, b) => b.created_at.localeCompare(a.created_at));
  const running = distillJobs.find((job) => ACTIVE_JOB_STATUSES.has(job.status)) ?? null;
  return { running, latest: distillJobs[0] ?? null };
}

export function formatBreakdownText(
  map: Record<string, number> | null | undefined,
  unpricedNote: boolean,
): string {
  const text = formatCurrencyMap(map);
  if (text !== "—") return text;
  return unpricedNote ? "未核价（仅按 token）" : "—";
}

function readNumMap(obj: JsonObject | null, key: string): Record<string, number> | null {
  if (!obj) return null;
  const raw = asObject(obj[key]);
  if (!raw) return null;
  const out: Record<string, number> = {};
  for (const [entryKey, entryVal] of Object.entries(raw)) {
    if (typeof entryVal === "number" && Number.isFinite(entryVal)) {
      out[entryKey] = entryVal;
    }
  }
  return Object.keys(out).length > 0 ? out : null;
}

function readStrList(obj: JsonObject | null, key: string): string[] {
  if (!obj || !Array.isArray(obj[key])) return [];
  return (obj[key] as unknown[]).filter(
    (item): item is string => typeof item === "string" && item.trim().length > 0,
  );
}

export function readBoolean(obj: JsonObject | null, key: string): boolean | undefined {
  if (!obj) return undefined;
  const val = obj[key];
  return typeof val === "boolean" ? val : undefined;
}

export function parseReportSummary(reportResp: DistillReportResponse | null): ReportSummary | null {
  const obj = reportResp?.present ? reportResp.report : null;
  if (!obj) return null;
  return {
    cost: readNumber(obj, "cost"),
    currency: readString(obj, "currency") ?? "",
    costsByCurrency: readNumMap(obj, "costs_by_currency"),
    teacherCostsByCurrency: readNumMap(obj, "teacher_costs_by_currency"),
    judgeCostsByCurrency: readNumMap(obj, "judge_costs_by_currency"),
    judgeTokensIn: readNumber(obj, "judge_tokens_in"),
    judgeTokensOut: readNumber(obj, "judge_tokens_out"),
    unpricedCurrencies: readStrList(obj, "unpriced_currencies"),
    warnings: readStrList(obj, "warnings"),
    hasUnpriced: readBoolean(obj, "has_unpriced"),
    judgePriceUnverified: readBoolean(obj, "judge_price_unverified"),
    passRate: readNumber(obj, "pass_rate"),
    degraded: readNumber(obj, "degraded"),
    truncated: readNumber(obj, "truncated"),
  };
}

export function badgeClassName(tone: Tone): string {
  return `synth-status-badge is-${tone}`;
}

export function toVerdictDraft(raw: string): SampleEditDraft["verdict"] {
  const norm = raw.trim().toLowerCase();
  if (norm === "pass" || norm === "fail" || norm === "skip") return norm;
  return "";
}

export function isLocalProvider(provider: string | null | undefined): boolean {
  return ["ollama", "vllm"].includes((provider ?? "").trim().toLowerCase());
}

export function formatSampleCost(
  cost: number | null,
  currency: string | null,
  unpriced: boolean,
): string {
  if (unpriced) return "未核价（仅按 token）";
  if (!currency) return "—";
  return formatDistillCost(cost, currency);
}
