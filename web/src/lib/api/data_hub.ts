import type { components } from "../api.generated";
import {
  asObject,
  buildQuery,
  getJson,
  parseObjectList,
  postJson,
  readArray,
  readFinite,
  readNumber,
  readString,
  setNonEmptyField,
  stringRows,
  type JsonObject,
} from "./client";

// ---------------------------------------------------------------- 共享数据契约（防泄露/就绪度/重建错误）

export type LeakageReport = {
  ok: boolean;
  missing_splits: string[];
  overlaps: unknown[];
  reasons: string[];
};

export function parseLeakage(value: unknown): LeakageReport | null {
  const obj = asObject(value);
  if (!obj) return null;
  const list = (key: string) =>
    readArray(obj, key).filter((item): item is string => typeof item === "string");
  return {
    ok: obj.ok === true,
    missing_splits: list("missing_splits"),
    overlaps: readArray(obj, "overlaps"),
    reasons: list("reasons"),
  };
}

export type DataReadiness = {
  status: "blocked" | "low" | "ready";
  rows: number;
  min_required: number;
  recommended_min: number;
  message: string;
  advice: string;
};

export function parseReadiness(value: unknown): DataReadiness | null {
  const obj = asObject(value);
  if (!obj) return null;
  const rows = readNumber(obj, "rows");
  if (rows === null) return null;
  const rawStatus = readString(obj, "status");
  const status: DataReadiness["status"] =
    rawStatus === "ready" || rawStatus === "low" || rawStatus === "blocked"
      ? rawStatus
      : "blocked";
  return {
    status,
    rows,
    min_required: readNumber(obj, "min_required") ?? 3,
    recommended_min: readNumber(obj, "recommended_min") ?? 20,
    message: readString(obj, "message") ?? "",
    advice: readString(obj, "advice") ?? "",
  };
}

export type RebuildError = {
  code: number;
  message: string;
  hint: string;
};

export function parseRebuildError(value: unknown): RebuildError | null {
  const obj = asObject(value);
  if (!obj) return null;
  return {
    code: readNumber(obj, "code") ?? 0,
    message: readString(obj, "message") ?? "",
    hint: readString(obj, "hint") ?? "",
  };
}

// ---------------------------------------------------------------- 公开数据集检索与导入（Dataset Hub）

export type DatasetHubAdapterInfo = {
  id: string;
  display_name: string;
  available: boolean;
  requires_token: boolean;
  note: string;
};

export type DatasetSearchSource = components["schemas"]["DatasetHubImportRequest"]["source"];

export type DatasetSearchOptions = {
  query: string;
  source: DatasetSearchSource;
  limit?: number;
  license_allow?: string[];
  idempotencyKey?: string;
};

export type DatasetSearchCandidate = {
  id: string;
  name: string;
  source: string;
  collect_type: string;
  collect_id: string;
  dataset_id: string | null;
  license: string;
  est_bytes: number | null;
  rows: number | null;
  downloads: number | null;
  updated_at: string | null;
  evidence: string | null;
  description: string;
  score: number | null;
  requires_confirm: boolean;
};

export type DatasetSearchResult = {
  search_id: string;
  query: string;
  source: string;
  candidates: DatasetSearchCandidate[];
  excluded_deny: string[];
  replayed: boolean;
};

export type DatasetHubPreviewOptions = {
  source: DatasetSearchSource;
  dataset_id: string;
  limit?: number;
  config?: string;
  split?: string;
  revision?: string;
};

export type DatasetHubPreviewResult = {
  source: string;
  dataset_id: string;
  revision: string | null;
  config: string | null;
  split: string | null;
  columns: string[];
  rows: JsonObject[];
  row_count: number;
  truncated: boolean;
  license: string;
  license_denied: boolean;
  denied_reasons: string[];
};

export type DatasetHubImportOptions = {
  source: DatasetSearchSource;
  dataset_id: string;
  confirm: boolean;
  config?: string;
  split?: string;
  revision?: string;
  mapping?: Record<string, string | null>;
  idempotencyKey?: string;
};

export type DatasetHubImportResult = {
  ok: boolean;
  source: string;
  dataset_id: string;
  revision: string | null;
  license: string;
  imported_file: string | null;
  rows: number;
  bad_rows: number;
  snapshot: string | null;
  status: string;
  readiness: DataReadiness | null;
  rebuilt: boolean;
  leakage: LeakageReport | null;
  rebuild_error: RebuildError | null;
  warnings: string[];
  audit_ref: string;
  replayed: boolean;
};


function normalizeLicenseText(raw: unknown): string {
  if (typeof raw === "string") return raw.trim() || "unknown";
  if (Array.isArray(raw)) {
    const parts = raw
      .filter((item): item is string => typeof item === "string")
      .map((item) => item.trim())
      .filter((item) => item.length > 0);
    return parts.length > 0 ? parts.join(", ") : "unknown";
  }
  return "unknown";
}


function parseDatasetHubAdapter(value: unknown): DatasetHubAdapterInfo | null {
  const obj = asObject(value);
  const id = obj ? readString(obj, "id") : null;
  if (!obj || id === null) return null;
  return {
    id,
    display_name: readString(obj, "display_name") ?? id,
    available: obj.available === true,
    requires_token: obj.requires_token === true,
    note: readString(obj, "note") ?? "",
  };
}

function parseDatasetSearchCandidate(value: unknown): DatasetSearchCandidate | null {
  const obj = asObject(value);
  const id = obj ? readString(obj, "id") : null;
  if (!obj || id === null) return null;
  return {
    id,
    name: readString(obj, "name") ?? id,
    source: readString(obj, "source") ?? "",
    collect_type: readString(obj, "collect_type") ?? "",
    collect_id: readString(obj, "collect_id") ?? "",
    dataset_id: readString(obj, "dataset_id"),
    license: normalizeLicenseText(obj.license),
    est_bytes: readFinite(obj, "est_bytes"),
    rows: readFinite(obj, "rows"),
    downloads: readFinite(obj, "downloads"),
    updated_at: readString(obj, "updated_at"),
    evidence: readString(obj, "evidence"),
    description: readString(obj, "description") ?? "",
    score: readFinite(obj, "score"),
    requires_confirm: obj.requires_confirm === true,
  };
}


export async function fetchDatasetHubAdapters(token: string): Promise<DatasetHubAdapterInfo[]> {
  const body = await getJson("/datasets/hub/adapters", token);
  const obj = asObject(body);
  if (!obj) return [];
  return readArray(obj, "adapters")
    .map(parseDatasetHubAdapter)
    .filter((item): item is DatasetHubAdapterInfo => item !== null);
}

/** 检索公开数据集候选（POST /api/projects/{name}/datasets/searches，支持 202 与 200 重放）。 */
export async function searchDatasets(
  name: string,
  token: string,
  opts: DatasetSearchOptions,
): Promise<DatasetSearchResult> {
  const payload: JsonObject = { query: opts.query, source: opts.source };
  if (opts.limit !== undefined) payload.limit = opts.limit;
  if (opts.license_allow && opts.license_allow.length > 0) {
    payload.license_allow = opts.license_allow;
  }
  const body = await postJson(
    `/projects/${encodeURIComponent(name)}/datasets/searches`,
    token,
    payload,
    opts.idempotencyKey,
  );
  const obj = asObject(body);
  const searchId = obj ? readString(obj, "search_id") : null;
  if (!obj || searchId === null) throw new Error("数据集检索响应不合法");
  return {
    search_id: searchId,
    query: readString(obj, "query") ?? opts.query,
    source: readString(obj, "source") ?? opts.source,
    candidates: readArray(obj, "candidates")
      .map(parseDatasetSearchCandidate)
      .filter((item): item is DatasetSearchCandidate => item !== null),
    excluded_deny: stringRows(obj, "excluded_deny"),
    replayed: obj.replayed === true,
  };
}

/** 预览公开数据集前 N 行与许可证状态（GET /api/projects/{name}/datasets/hub/preview）。 */
export async function previewDatasetHub(
  name: string,
  token: string,
  opts: DatasetHubPreviewOptions,
): Promise<DatasetHubPreviewResult> {
  const datasetId = opts.dataset_id.trim();
  const query = buildQuery(
    {
      source: opts.source,
      dataset_id: datasetId,
      limit: opts.limit,
      config: opts.config,
      split: opts.split,
      revision: opts.revision,
    },
    { trim: true },
  );
  const body = await getJson(
    `/projects/${encodeURIComponent(name)}/datasets/hub/preview${query}`,
    token,
  );
  const obj = asObject(body);
  if (!obj) throw new Error("数据集预览响应不合法");
  const rows = parseObjectList(obj, "rows");
  const directReasons = stringRows(obj, "denied_reasons");
  const deniedReasons =
    directReasons.length > 0 ? directReasons : stringRows(obj, "license_denied_matches");
  return {
    source: readString(obj, "source") ?? opts.source,
    dataset_id: readString(obj, "dataset_id") ?? datasetId,
    revision: readString(obj, "revision"),
    config: readString(obj, "config"),
    split: readString(obj, "split"),
    columns: stringRows(obj, "columns"),
    rows,
    row_count: readFinite(obj, "row_count") ?? rows.length,
    truncated: obj.truncated === true,
    license: normalizeLicenseText(obj.license),
    license_denied: obj.license_denied === true,
    denied_reasons: deniedReasons,
  };
}

/** 确认导入公开数据集（POST /api/projects/{name}/datasets/hub/import，需 R4 confirm）。 */
export async function importDatasetHub(
  name: string,
  token: string,
  opts: DatasetHubImportOptions,
): Promise<DatasetHubImportResult> {
  const datasetId = opts.dataset_id.trim();
  const payload: JsonObject = {
    source: opts.source,
    dataset_id: datasetId,
    confirm: opts.confirm,
  };
  setNonEmptyField(payload, "config", opts.config);
  setNonEmptyField(payload, "split", opts.split);
  setNonEmptyField(payload, "revision", opts.revision);
  if (opts.mapping !== undefined) payload.mapping = opts.mapping;
  const body = await postJson(
    `/projects/${encodeURIComponent(name)}/datasets/hub/import`,
    token,
    payload,
    opts.idempotencyKey,
  );
  const obj = asObject(body);
  if (!obj) throw new Error("数据集导入响应不合法");
  return {
    ok: obj.ok === true,
    source: readString(obj, "source") ?? opts.source,
    dataset_id: readString(obj, "dataset_id") ?? datasetId,
    revision: readString(obj, "revision"),
    license: normalizeLicenseText(obj.license),
    imported_file: readString(obj, "imported_file"),
    rows: readFinite(obj, "rows") ?? 0,
    bad_rows: readFinite(obj, "bad_rows") ?? 0,
    snapshot: readString(obj, "snapshot"),
    status: readString(obj, "status") ?? "",
    readiness: parseReadiness(obj.readiness),
    rebuilt: obj.rebuilt === true,
    leakage: parseLeakage(obj.leakage),
    rebuild_error: parseRebuildError(obj.rebuild_error),
    warnings: stringRows(obj, "warnings"),
    audit_ref: readString(obj, "audit_ref") ?? "",
    replayed: obj.replayed === true,
  };
}
