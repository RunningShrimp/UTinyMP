import type { components } from "../api.generated";
import type { DataTemplateFormat } from "../validation";
import {
  BASE,
  asObject,
  authHeaders,
  buildQuery,
  downloadBlob,
  getJson,
  numberRows,
  parseObjectList,
  patchJson,
  postJson,
  readArray,
  readFinite,
  readJson,
  readNumber,
  readObject,
  readString,
  resolveApiUrl,
  setNonEmptyField,
  stringRows,
  type JsonObject,
} from "./client";
import {
  parseEvaluationJudgeReport,
  parseEvaluationSummary,
  type EvaluationJudgeReport,
  type EvaluationSummary,
} from "./eval";

// ---------------------------------------------------- 数据与报告面板（GUI v2）
//
// 数据版本（GET /datasets/versions）与报告文件（GET /files/reports/*.json）。
// 报告文件缺失不是错误：面板显示「未评测/未审计」，不造数字（pages/reports.md）。

export type DatasetVersion = {
  version: string;
  split: { strategy: string | null; ratios: Record<string, number> } | null;
};

export async function fetchDatasetVersions(
  name: string,
  token: string,
): Promise<{ versions: DatasetVersion[]; current: string | null }> {
  const body = await getJson(
    `/projects/${encodeURIComponent(name)}/datasets/versions`,
    token,
  );
  const obj = asObject(body);
  const versions: DatasetVersion[] = [];
  for (const item of obj ? readArray(obj, "versions") : []) {
    const row = asObject(item);
    if (!row) continue;
    const version = readString(row, "version");
    if (version === null) continue;
    const splitObj = asObject(row.split);
    const ratiosObj = splitObj ? asObject(splitObj.ratios) : null;
    const ratios: Record<string, number> = {};
    if (ratiosObj) {
      for (const [key, value] of Object.entries(ratiosObj)) {
        if (typeof value === "number") ratios[key] = value;
      }
    }
    versions.push({
      version,
      split: splitObj
        ? { strategy: readString(splitObj, "strategy"), ratios }
        : null,
    });
  }
  return { versions, current: obj ? readString(obj, "current") : null };
}

/** 触发泄漏审计（R2）：fail-closed 与 CLI 同口径，结果落 reports/leakage.json。 */
export async function runLeakageAudit(name: string, token: string): Promise<void> {
  await postJson(`/projects/${encodeURIComponent(name)}/audits`, token, {
    require_splits: true,
  });
}

export type LeakageReport = {
  ok: boolean;
  missing_splits: string[];
  overlaps: unknown[];
  reasons: string[];
};

function parseLeakage(value: unknown): LeakageReport | null {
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

export type EvaluationSample = {
  prompt: string;
  gold?: string;
  answer?: string;
  f1?: number | null;
};

export type EvaluationSide = {
  loss: number | null;
  ppl: number | null;
  char_f1: number | null;
  samples?: EvaluationSample[];
};

export type EvaluationReport = {
  base: EvaluationSide;
  finetuned: EvaluationSide | null;
  delta: { loss: number | null; char_f1: number | null } | null;
};

function parseEvaluationSamples(value: unknown): EvaluationSample[] {
  if (!Array.isArray(value)) return [];
  const rows: EvaluationSample[] = [];
  for (const item of value) {
    const obj = asObject(item);
    if (!obj) continue;
    const prompt = readString(obj, "prompt");
    if (prompt === null) continue;
    rows.push({
      prompt,
      gold: readString(obj, "gold") ?? undefined,
      answer: readString(obj, "answer") ?? undefined,
      f1: readNumber(obj, "f1"),
    });
  }
  return rows;
}

function parseEvaluation(value: unknown): EvaluationReport | null {
  const obj = asObject(value);
  if (!obj) return null;
  const pick = (source: unknown): EvaluationSide => {
    const row = asObject(source);
    if (!row) return { loss: null, ppl: null, char_f1: null };
    const samples = parseEvaluationSamples(row.samples);
    return {
      loss: readNumber(row, "loss"),
      ppl: readNumber(row, "ppl"),
      char_f1: readNumber(row, "char_f1"),
      ...(samples.length > 0 ? { samples } : {}),
    };
  };
  const deltaObj = asObject(obj.delta);
  return {
    base: pick(obj.base),
    finetuned: asObject(obj.finetuned) ? pick(obj.finetuned) : null,
    delta: deltaObj
      ? { loss: readNumber(deltaObj, "loss"), char_f1: readNumber(deltaObj, "char_f1") }
      : null,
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

function parseReadiness(value: unknown): DataReadiness | null {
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

export type Reports = {
  leakage: LeakageReport | null;
  evaluation: EvaluationReport | null;
  evaluation_summary?: EvaluationSummary | null;
  evaluation_judge?: EvaluationJudgeReport | null;
  profile: JsonObject | null;
  import_report: JsonObject | null;
  data_quality: JsonObject | null;
  rejects_count: number;
  readiness: DataReadiness | null;
};

/** 面板聚合（GET /projects/{name}/reports）：leakage + evaluation + M1-C 工作台画像与实时就绪度。
 *  reports/ 在 FORBIDDEN_FILES（禁改不可读写），不走 /files 读口——专用端点
 *  点名读这些报告文件（GUI 数据与报告面板的数据源）。 */
export async function fetchReports(name: string, token: string): Promise<Reports> {
  const body = await getJson(`/projects/${encodeURIComponent(name)}/reports`, token);
  const obj = asObject(body);
  return {
    leakage: obj ? parseLeakage(obj.leakage) : null,
    evaluation: obj ? parseEvaluation(obj.evaluation) : null,
    ...(obj && "evaluation_summary" in obj
      ? { evaluation_summary: parseEvaluationSummary(obj.evaluation_summary) }
      : {}),
    ...(obj && "evaluation_judge" in obj
      ? { evaluation_judge: parseEvaluationJudgeReport(obj.evaluation_judge) }
      : {}),
    profile: obj ? readObject(obj, "profile") : null,
    import_report: obj ? readObject(obj, "import_report") : null,
    data_quality: obj ? readObject(obj, "data_quality") : null,
    rejects_count: obj ? (readNumber(obj, "rejects_count") ?? 0) : 0,
    readiness: obj ? parseReadiness(obj.readiness) : null,
  };
}


export type UploadSuggestedMapping = {
  prompt: string | null;
  response: string | null;
  system: string | null;
};

export type SheetInfo = {
  name: string;
  estimated_rows: number;
  is_empty: boolean;
};

export type ImportRejectedSample = {
  line: number;
  reason: string;
  raw?: string;
};

export type UploadDataResult = {
  upload_id: string;
  filename: string;
  format: string;
  detected_format: string;
  size_bytes: number;
  columns: string[];
  suggested_mapping: UploadSuggestedMapping;
  preview_rows: Record<string, unknown>[];
  warnings: string[];
  sample_count: number;
  sheets: SheetInfo[];
  selected_sheet: string | null;
  readiness: DataReadiness | null;
};

function parseSuggestedMapping(value: unknown): UploadSuggestedMapping {
  const obj = asObject(value);
  return {
    prompt: obj ? readString(obj, "prompt") : null,
    response: obj ? readString(obj, "response") : null,
    system: obj ? readString(obj, "system") : null,
  };
}

function parseSheetList(value: unknown): SheetInfo[] {
  if (!Array.isArray(value)) return [];
  return value.flatMap((item) => {
    const obj = asObject(item);
    const name = obj ? readString(obj, "name") : null;
    if (!obj || name === null) return [];
    return [
      {
        name,
        estimated_rows: readNumber(obj, "estimated_rows") ?? 0,
        is_empty: obj.is_empty === true,
      },
    ];
  });
}

function parseRejectedSamples(value: unknown): ImportRejectedSample[] {
  if (!Array.isArray(value)) return [];
  return value.flatMap((item) => {
    const obj = asObject(item);
    if (!obj) return [];
    const line = readNumber(obj, "line") ?? 0;
    const reason = readString(obj, "reason") ?? "";
    const raw = readString(obj, "raw");
    return raw !== null ? [{ line, reason, raw }] : [{ line, reason }];
  });
}

function parseUploadPreview(
  body: unknown,
  fallbackFilename: string,
  fallbackSize: number,
): UploadDataResult {
  const obj = asObject(body);
  const uploadId = obj ? readString(obj, "upload_id") : null;
  if (!obj || uploadId === null) throw new Error("上传预览响应不合法");
  const previewRows = readArray(obj, "preview_rows")
    .map(asObject)
    .filter((row): row is Record<string, unknown> => row !== null);
  return {
    upload_id: uploadId,
    filename: readString(obj, "filename") ?? fallbackFilename,
    format: readString(obj, "format") ?? "",
    detected_format: readString(obj, "detected_format") ?? "tabular",
    size_bytes: readNumber(obj, "size_bytes") ?? fallbackSize,
    columns: stringRows(obj, "columns"),
    suggested_mapping: parseSuggestedMapping(obj.suggested_mapping),
    preview_rows: previewRows,
    warnings: stringRows(obj, "warnings"),
    sample_count: readNumber(obj, "sample_count") ?? previewRows.length,
    sheets: parseSheetList(obj.sheets),
    selected_sheet: readString(obj, "selected_sheet"),
    readiness: parseReadiness(obj.readiness),
  };
}

/** 阶段 A：原始二进制流上传数据文件并获取前 20 行预览与建议列映射（ADR-0022 §2 / ADR-0026）。 */
export async function uploadDataFile(
  name: string,
  token: string,
  file: File,
): Promise<UploadDataResult> {
  const response = await fetch(
    resolveApiUrl(`${BASE}/projects/${encodeURIComponent(name)}/data/upload`),
    {
      method: "POST",
      headers: {
        ...authHeaders(token),
        "Content-Type": "application/octet-stream",
        "X-Filename": encodeURIComponent(file.name),
      },
      body: file,
    },
  );
  const body = await readJson(response);
  return parseUploadPreview(body, file.name, file.size);
}

/** 切换 .xlsx 工作表后重新采样已暂存的上传文件（GET .../uploads/{upload_id}/preview?sheet=）。 */
export async function previewUploadedSheet(
  name: string,
  token: string,
  uploadId: string,
  sheet?: string | null,
): Promise<UploadDataResult> {
  const query = buildQuery({ sheet });
  const body = await getJson(
    `/projects/${encodeURIComponent(name)}/data/uploads/${encodeURIComponent(uploadId)}/preview${query}`,
    token,
  );
  return parseUploadPreview(body, uploadId, 0);
}


/** 鉴权下载数据模板（GET /api/data/templates/{fmt}）。 */
export async function downloadDataTemplate(
  fmt: DataTemplateFormat,
  token: string,
): Promise<string> {
  return downloadBlob(`/data/templates/${encodeURIComponent(fmt)}`, token, `ftflow-template.${fmt}`);
}

export type ImportDataFormat = NonNullable<components["schemas"]["DataImportRequest"]["format"]>;

export type ImportColumnMapping = {
  prompt: string;
  response: string;
  system?: string | null;
};

export type ImportUploadedDataPayload = {
  upload_id: string;
  format?: ImportDataFormat | null;
  mapping?: ImportColumnMapping | null;
  sheet?: string | null;
};

export type ImportUploadedDataResult = {
  ok: boolean;
  rows: number;
  bad_rows: number;
  rejected_samples: ImportRejectedSample[];
  format: string;
  sha256: string;
  snapshot: string | null;
  sheet: string | null;
  status: string;
  readiness: DataReadiness | null;
  replayed: boolean;
  cli: string;
};

export type LoadTutorialResult = ImportUploadedDataResult & {
  origin: string;
};

function parseImportResult(body: unknown, errorMessage: string): ImportUploadedDataResult {
  const obj = asObject(body);
  if (!obj) throw new Error(errorMessage);
  return {
    ok: obj.ok === true,
    rows: readNumber(obj, "rows") ?? 0,
    bad_rows: readNumber(obj, "bad_rows") ?? 0,
    rejected_samples: parseRejectedSamples(obj.rejected_samples),
    format: readString(obj, "format") ?? "",
    sha256: readString(obj, "sha256") ?? "",
    snapshot: readString(obj, "snapshot"),
    sheet: readString(obj, "sheet"),
    status: readString(obj, "status") ?? "",
    readiness: parseReadiness(obj.readiness),
    replayed: obj.replayed === true,
    cli: readString(obj, "cli") ?? "",
  };
}

/** 阶段 B：按用户确认的列映射与工作表落盘到 datasets/source/raw.jsonl 并归档快照。 */
export async function importUploadedData(
  name: string,
  token: string,
  payload: ImportUploadedDataPayload,
  idempotencyKey: string,
): Promise<ImportUploadedDataResult> {
  const body = await postJson(
    `/projects/${encodeURIComponent(name)}/data/import`,
    token,
    payload,
    idempotencyKey,
  );
  return parseImportResult(body, "导入数据响应不合法");
}

/** 一键将内置客服问答样例加载到已有工程（POST /api/projects/{name}/data/sample/tutorial）。 */
export async function loadTutorialIntoProject(
  name: string,
  token: string,
  idempotencyKey?: string,
): Promise<LoadTutorialResult> {
  const body = await postJson(
    `/projects/${encodeURIComponent(name)}/data/sample/tutorial`,
    token,
    {},
    idempotencyKey,
  );
  const obj = asObject(body);
  const parsed = parseImportResult(body, "加载示例数据响应不合法");
  return {
    ...parsed,
    origin: obj ? (readString(obj, "origin") ?? "") : "",
  };
}


// ---------------------------------------------------------------- 数据工作台 / 五系列模型目录 / 配置写回（M1-C / ADR-0026）

export type DataSampleSplit = "raw" | "train" | "valid" | "test";

export type DataSampleMessage = {
  role: string;
  content: string;
};

export type DataSampleItem = {
  row_index: number;
  messages: DataSampleMessage[];
  prompt: string;
  row: JsonObject;
};

export type DataSamplesPage = {
  split: DataSampleSplit;
  readonly: boolean;
  total: number;
  offset: number;
  limit: number;
  query: string;
  items: DataSampleItem[];
};

export type FetchDataSamplesParams = {
  offset?: number;
  limit?: number;
  query?: string;
  split?: DataSampleSplit;
};

export type DataRejectsReport = {
  import_rejected_count: number;
  import_rejected_samples: ImportRejectedSample[];
  build_rejects_count: number;
  build_rejects: JsonObject[];
};

export type DataOverlapItem = {
  split: string;
  other_split: string;
  row: number;
  test_row: number;
  kind: string;
  score: number;
  prompt: string;
  raw_rows: number[];
};

export type DataOverlapsReport = {
  total: number;
  truncated: boolean;
  overlaps: DataOverlapItem[];
};

export type RebuildError = {
  code: number;
  message: string;
  hint: string;
};

export type DataMutationBaseResult = {
  ok: boolean;
  snapshot: string | null;
  rows: number;
  readiness: DataReadiness | null;
  profile_warning: string | null;
  rebuilt: boolean;
  rebuild_error: RebuildError | null;
  leakage: LeakageReport | null;
  audit_ref: string;
  replayed: boolean;
};

export type DataDeleteResult = DataMutationBaseResult & {
  removed_count: number;
  deleted_rows: number[];
};

export type DataDedupeResult = DataMutationBaseResult & {
  removed_count: number;
  cluster_count: number;
  kept_rows: number[];
};


function parseSampleMessages(value: unknown): DataSampleMessage[] {
  if (!Array.isArray(value)) return [];
  return value.flatMap((item) => {
    const obj = asObject(item);
    if (!obj) return [];
    const role = readString(obj, "role") ?? "";
    const content = readString(obj, "content") ?? "";
    return [{ role, content }];
  });
}

function parseRebuildError(value: unknown): RebuildError | null {
  const obj = asObject(value);
  if (!obj) return null;
  return {
    code: readNumber(obj, "code") ?? 0,
    message: readString(obj, "message") ?? "",
    hint: readString(obj, "hint") ?? "",
  };
}

function parseMutationBase(obj: JsonObject): DataMutationBaseResult {
  return {
    ok: obj.ok === true,
    snapshot: readString(obj, "snapshot"),
    rows: readNumber(obj, "rows") ?? 0,
    readiness: parseReadiness(obj.readiness),
    profile_warning: readString(obj, "profile_warning"),
    rebuilt: obj.rebuilt === true,
    rebuild_error: parseRebuildError(obj.rebuild_error),
    leakage: parseLeakage(obj.leakage),
    audit_ref: readString(obj, "audit_ref") ?? "",
    replayed: obj.replayed === true,
  };
}

/** 分页检索 raw 或 validated 分片样本（GET /api/projects/{name}/data/samples）。 */
export async function fetchDataSamples(
  name: string,
  token: string,
  params: FetchDataSamplesParams = {},
): Promise<DataSamplesPage> {
  const qs = buildQuery({
    offset: params.offset,
    limit: params.limit,
    query: params.query,
    split: params.split,
  });
  const body = await getJson(`/projects/${encodeURIComponent(name)}/data/samples${qs}`, token);
  const obj = asObject(body);
  if (!obj) throw new Error("样本列表响应不合法");
  const rawSplit = readString(obj, "split");
  const split: DataSampleSplit =
    rawSplit === "train" || rawSplit === "valid" || rawSplit === "test" ? rawSplit : "raw";
  const items: DataSampleItem[] = readArray(obj, "items").flatMap((entry) => {
    const rowObj = asObject(entry);
    const rowIndex = rowObj ? readNumber(rowObj, "row_index") : null;
    if (!rowObj || rowIndex === null) return [];
    return [
      {
        row_index: rowIndex,
        messages: parseSampleMessages(rowObj.messages),
        prompt: readString(rowObj, "prompt") ?? "",
        row: readObject(rowObj, "row") ?? {},
      },
    ];
  });
  return {
    split,
    readonly: obj.readonly === true,
    total: readNumber(obj, "total") ?? items.length,
    offset: readNumber(obj, "offset") ?? (params.offset ?? 0),
    limit: readNumber(obj, "limit") ?? (params.limit ?? 20),
    query: readString(obj, "query") ?? (params.query ?? ""),
    items,
  };
}

/** 汇总导入与构建阶段坏行（GET /api/projects/{name}/data/rejects）。 */
export async function fetchDataRejects(
  name: string,
  token: string,
  limit?: number,
): Promise<DataRejectsReport> {
  const qs = buildQuery({ limit });
  const body = await getJson(`/projects/${encodeURIComponent(name)}/data/rejects${qs}`, token);
  const obj = asObject(body);
  if (!obj) throw new Error("坏行报告响应不合法");
  return {
    import_rejected_count: readNumber(obj, "import_rejected_count") ?? 0,
    import_rejected_samples: parseRejectedSamples(obj.import_rejected_samples),
    build_rejects_count: readNumber(obj, "build_rejects_count") ?? 0,
    build_rejects: readArray(obj, "build_rejects")
      .map(asObject)
      .filter((item): item is JsonObject => item !== null),
  };
}

/** 获取无截断的泄漏冲突列表与 raw_rows 反查（GET /api/projects/{name}/data/overlaps）。 */
export async function fetchDataOverlaps(
  name: string,
  token: string,
  limit?: number,
): Promise<DataOverlapsReport> {
  const qs = buildQuery({ limit });
  const body = await getJson(`/projects/${encodeURIComponent(name)}/data/overlaps${qs}`, token);
  const obj = asObject(body);
  if (!obj) throw new Error("泄漏冲突响应不合法");
  const overlaps: DataOverlapItem[] = readArray(obj, "overlaps").flatMap((entry) => {
    const item = asObject(entry);
    if (!item) return [];
    return [
      {
        split: readString(item, "split") ?? "",
        other_split: readString(item, "other_split") ?? "",
        row: readNumber(item, "row") ?? 0,
        test_row: readNumber(item, "test_row") ?? 0,
        kind: readString(item, "kind") ?? "",
        score: readNumber(item, "score") ?? 0,
        prompt: readString(item, "prompt") ?? "",
        raw_rows: numberRows(item, "raw_rows"),
      },
    ];
  });
  return {
    total: readNumber(obj, "total") ?? overlaps.length,
    truncated: obj.truncated === true,
    overlaps,
  };
}

/** 在线编辑 raw.jsonl 单条样本（PATCH /api/projects/{name}/data/samples/{row_index}）。 */
export async function editDataSample(
  name: string,
  token: string,
  rowIndex: number,
  payload: { messages: DataSampleMessage[]; rebuild?: boolean },
  idempotencyKey?: string,
): Promise<DataMutationBaseResult> {
  const body = await patchJson(
    `/projects/${encodeURIComponent(name)}/data/samples/${encodeURIComponent(String(rowIndex))}`,
    token,
    { messages: payload.messages, rebuild: payload.rebuild ?? true },
    idempotencyKey,
  );
  const obj = asObject(body);
  if (!obj) throw new Error("编辑样本响应不合法");
  return parseMutationBase(obj);
}

export type AppendDataSamplePayload = {
  messages: DataSampleMessage[];
  rebuild?: boolean;
  source_tag?: string;
};

export type AppendDataSampleResult = DataMutationBaseResult & {
  row_index?: number | null;
  source_tag?: string | null;
};

/** 追加单条样本至 raw.jsonl（POST /api/projects/{name}/data/samples，发送 Idempotency-Key）。 */
export async function appendDataSample(
  name: string,
  payload: AppendDataSamplePayload,
  token: string,
  idempotencyKey?: string,
): Promise<AppendDataSampleResult> {
  const bodyPayload: JsonObject = {
    messages: payload.messages,
    rebuild: payload.rebuild ?? false,
  };
  setNonEmptyField(bodyPayload, "source_tag", payload.source_tag);
  const body = await postJson(
    `/projects/${encodeURIComponent(name)}/data/samples`,
    token,
    bodyPayload,
    idempotencyKey,
  );
  const obj = asObject(body);
  if (!obj) throw new Error("追加样本响应不合法");
  return {
    ...parseMutationBase(obj),
    ...("row_index" in obj ? { row_index: readFinite(obj, "row_index") } : {}),
    ...("source_tag" in obj ? { source_tag: readString(obj, "source_tag") } : {}),
  };
}

/** 批量删除 raw.jsonl 指定样本行（POST /api/projects/{name}/data/samples/delete，R4 confirm=true）。 */
export async function deleteDataSamples(
  name: string,
  token: string,
  payload: { row_indices: number[]; confirm: boolean; rebuild?: boolean },
  idempotencyKey?: string,
): Promise<DataDeleteResult> {
  const body = await postJson(
    `/projects/${encodeURIComponent(name)}/data/samples/delete`,
    token,
    {
      row_indices: payload.row_indices,
      confirm: payload.confirm,
      rebuild: payload.rebuild ?? true,
    },
    idempotencyKey,
  );
  const obj = asObject(body);
  if (!obj) throw new Error("删除样本响应不合法");
  return {
    ...parseMutationBase(obj),
    removed_count: readNumber(obj, "removed_count") ?? 0,
    deleted_rows: numberRows(obj, "deleted_rows"),
  };
}

/** 全局 R2 聚类自动去重（POST /api/projects/{name}/data/dedupe，R4 confirm=true）。 */
export async function dedupeData(
  name: string,
  token: string,
  payload: { confirm: boolean; rebuild?: boolean },
  idempotencyKey?: string,
): Promise<DataDedupeResult> {
  const body = await postJson(
    `/projects/${encodeURIComponent(name)}/data/dedupe`,
    token,
    { confirm: payload.confirm, rebuild: payload.rebuild ?? true },
    idempotencyKey,
  );
  const obj = asObject(body);
  if (!obj) throw new Error("自动去重响应不合法");
  return {
    ...parseMutationBase(obj),
    removed_count: readNumber(obj, "removed_count") ?? 0,
    cluster_count: readNumber(obj, "cluster_count") ?? 0,
    kept_rows: numberRows(obj, "kept_rows"),
  };
}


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
