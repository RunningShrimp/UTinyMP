import {
  ApiError,
  newIdempotencyKey,
  type DatasetHubAdapterInfo,
  type DatasetHubPreviewResult,
  type DatasetSearchCandidate,
  type DatasetSearchSource,
  type LeakageReport,
} from "../lib/api";
import { normalizeLicenseClient } from "../lib/validation";

export type ScopedKey = { fingerprint: string; key: string };
export type BusyFlags = { search: boolean; importing: boolean };
export type ImportModalTarget = { source: DatasetSearchSource; datasetId: string; license: string };
export type ImportOptionsDraft = { config: string; split: string; revision: string };
export type CopyFeedback = { key: string; status: "ok" | "fail" };

export const DEFAULT_HUB_SOURCE: DatasetSearchSource = "modelscope";
export const PREVIEW_ROW_LIMIT = 20;
export const CELL_MAX_CHARS = 160;
export const CELL_TITLE_MAX_CHARS = 500;
export const COPY_FEEDBACK_MS = 2000;
export const EMPTY_IMPORT_OPTIONS: ImportOptionsDraft = { config: "", split: "", revision: "" };

export const LICENSE_ALLOW_OPTIONS = [
  "mit",
  "apache-2.0",
  "bsd-2-clause",
  "bsd-3-clause",
  "cc-by-4.0",
  "cc-by-sa-4.0",
  "cdla-permissive-1.0",
  "cc0-1.0",
  "wtfpl",
  "opl-1.0",
] as const;

export function shouldResetIdempotencyKey(caught: unknown): boolean {
  return (
    caught instanceof ApiError &&
    caught.status >= 400 &&
    caught.status < 500 &&
    caught.status !== 408 &&
    caught.status !== 409
  );
}

export function isSearchSource(value: string): value is DatasetSearchSource {
  return value === "modelscope" || value === "hf";
}

export function isSelectableAdapter(adapter: DatasetHubAdapterInfo): boolean {
  return adapter.available && isSearchSource(adapter.id);
}

export function pickDefaultSource(adapters: DatasetHubAdapterInfo[]): DatasetSearchSource | null {
  const preferred = adapters.find(
    (item) => item.id === DEFAULT_HUB_SOURCE && isSelectableAdapter(item),
  );
  if (preferred && isSearchSource(preferred.id)) return preferred.id;
  const fallback = adapters.find((item) => isSelectableAdapter(item));
  return fallback && isSearchSource(fallback.id) ? fallback.id : null;
}

export function resolveActiveSource(
  prev: DatasetSearchSource | null,
  list: DatasetHubAdapterInfo[],
  next: DatasetSearchSource | null,
): DatasetSearchSource | null {
  if (prev && list.some((item) => item.id === prev && isSelectableAdapter(item))) return prev;
  return next;
}

export function getCandidateDatasetId(candidate: DatasetSearchCandidate): string {
  const preferred = candidate.dataset_id?.trim();
  return preferred || candidate.name.trim() || candidate.id;
}

export function getCandidateCardKey(
  source: DatasetSearchSource,
  candidate: DatasetSearchCandidate,
  datasetId: string,
): string {
  return `${source}:${candidate.id.trim() || datasetId}`;
}

export function resolveCandidateSource(
  candidate: DatasetSearchCandidate,
  fallback: DatasetSearchSource,
): DatasetSearchSource {
  return isSearchSource(candidate.source) ? candidate.source : fallback;
}

export function formatLicense(license: string): string {
  return license.trim() || "unknown";
}

export function licenseBadgeTone(license: string, denied: boolean): string {
  if (denied) return "bad";
  if (normalizeLicenseClient(license).includes("unknown")) return "";
  return "ok-soft";
}

export function normalizeLicenses(licenses: string[]): string[] {
  return [...new Set(licenses)].sort();
}

export function formatCell(value: unknown): { display: string; title: string } {
  let full = "-";
  if (typeof value === "string") full = value;
  else if (value !== null && value !== undefined) {
    if (typeof value === "object") {
      try {
        full = JSON.stringify(value) ?? "-";
      } catch {
        full = "[对象]";
      }
    } else {
      full = String(value);
    }
  }
  const display = full.length > CELL_MAX_CHARS ? `${full.slice(0, CELL_MAX_CHARS)}…` : full;
  const title =
    full.length > CELL_TITLE_MAX_CHARS ? `${full.slice(0, CELL_TITLE_MAX_CHARS - 1)}…` : full;
  return { display, title };
}

export function resolveScopedKey(ref: { current: ScopedKey | null }, fingerprint: string): string {
  if (ref.current?.fingerprint === fingerprint) return ref.current.key;
  const nextKey = newIdempotencyKey();
  ref.current = { fingerprint, key: nextKey };
  return nextKey;
}

export function buildSearchFingerprint(
  source: DatasetSearchSource,
  query: string,
  licenses: string[],
): string {
  return JSON.stringify({
    source,
    query: query.trim(),
    license_allow: normalizeLicenses(licenses),
  });
}

export function buildImportFingerprint(
  target: ImportModalTarget,
  options: ImportOptionsDraft,
): string {
  return JSON.stringify({
    source: target.source,
    dataset_id: target.datasetId,
    confirm: true,
    config: options.config.trim(),
    split: options.split.trim(),
    revision: options.revision.trim(),
  });
}

export function forwardAuthError(caught: unknown, onAuthError?: (err: unknown) => void): void {
  if (caught instanceof ApiError && caught.status === 401) onAuthError?.(caught);
}

export function isDeniedByPreview(
  preview: DatasetHubPreviewResult | null,
  source: DatasetSearchSource,
  datasetId: string,
): boolean {
  return (
    preview !== null &&
    preview.source === source &&
    preview.dataset_id === datasetId &&
    preview.license_denied
  );
}

export function formatLeakageSummary(leakage: LeakageReport): string {
  if (leakage.ok) return "通过（无泄漏）";
  const parts: string[] = [];
  if (leakage.overlaps.length > 0) parts.push(`重叠 ${leakage.overlaps.length} 条`);
  if (leakage.missing_splits.length > 0) parts.push(`缺分片：${leakage.missing_splits.join("、")}`);
  if (leakage.reasons.length > 0) parts.push(leakage.reasons.join("；"));
  return parts.length > 0 ? `未通过（${parts.join("，")}）` : "未通过";
}
