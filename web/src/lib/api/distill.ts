import {
  asObject,
  buildQuery,
  deleteJson,
  getJson,
  postJson,
  postJsonWithoutIdempotency,
  putJson,
  readArray,
  readNumber,
  readNumberRecord,
  readObject,
  readOptionalBoolean,
  readOptionalFiniteNumber,
  readString,
  readStringListOptional,
  readStringRecord,
  type JsonObject,
} from "./client";
import { parseJob, type Job } from "./jobs";

export type DistillStatus = {
  samples: number;
  done: number;
  failed: number;
  cached: number;
  cacheEntries?: number;
  spend: number | null;
  currency: string;
  costsByCurrency?: Record<string, number>;
  teacherCostsByCurrency?: Record<string, number>;
  judgeCostsByCurrency?: Record<string, number>;
  judgeTokensIn?: number;
  judgeTokensOut?: number;
  hasUnpriced?: boolean;
  judgePriceUnverified?: boolean;
  unpricedCurrencies?: string[];
  warnings?: string[];
  tokensIn: number;
  tokensOut: number;
  degraded: number;
  truncated: number;
  traceFile: string | null;
  traceFiles?: string[];
  cli: string | null;
};

export type DistillPlan = {
  samples: number;
  tokensIn: number;
  tokensOut: number;
  priceIn?: number;
  priceOut?: number;
  totalCost: number | null;
  currency: string;
  assumptions: string[];
  priceSource?: string;
  priceVerifiedOn?: string;
  costsByCurrency?: Record<string, number>;
  teacherCostsByCurrency?: Record<string, number>;
  judgeCostsByCurrency?: Record<string, number>;
  judgeTokensInPerSample?: number;
  judgeTokensOutPerSample?: number;
  unpriced?: boolean;
  judgePriceUnverified?: boolean;
  unpricedCurrencies?: string[];
  warnings?: string[];
  hasBudget?: boolean;
  cli: string | null;
};

export type StartDistillOptions = {
  concurrency?: number | null;
  approve?: boolean;
  idempotencyKey?: string;
};

export type DistillTrace = {
  id: string;
  input: string;
  status: string;
  traceSource: string;
  tokensIn: number;
  tokensOut: number;
  cost: number | null;
  truncated: boolean;
  elapsedMs: number;
};

export type DistillSeed = {
  id?: string;
  input: string;
  [key: string]: unknown;
};

export type DistillSeedsResponse = {
  seeds: DistillSeed[];
  count: number;
  path: string;
  snapshots: string[];
};

export type SaveDistillSeedsResponse = {
  ok: boolean;
  count: number;
  path: string;
  snapshot: string | null;
  sha256: string;
  auditRef: string;
  replayed?: boolean;
};

export type SeedGenerateRequest = {
  goal: string;
  count?: number;
  style?: string;
  append?: boolean;
  confirm?: boolean;
  dryRun?: boolean;
  timeoutS?: number;
};

export type SeedGeneratePlanResponse = {
  configured: boolean;
  provider: string;
  baseUrl: string;
  model: string;
  hasApiKey: boolean;
  count: number;
  timeoutS: number;
  append: boolean;
  estimatedTokensIn: number;
  estimatedTokensOut: number;
  requiresConfirm: boolean;
  warnings: string[];
};

export type SeedGenerateResultResponse = {
  ok: boolean;
  generated: number;
  count: number;
  addedSeeds: DistillSeed[];
  seeds: DistillSeed[];
  snapshot: string | null;
  path: string;
  auditRef: string;
  replayed?: boolean;
};

export type DistillReportResponse = {
  present: boolean;
  report: JsonObject | null;
  markdown: string | null;
};

export type DistillSampleQuery = {
  status?: "" | "ok" | "failed";
  source?: "" | "raw" | "summary" | "none";
  verdict?: "" | "pass" | "fail" | "skip";
  offset?: number;
  limit?: number;
};

export type DistillSample = {
  id: string;
  input: string;
  content: string;
  reasoningContent: string;
  verdict: string;
  judge: JsonObject | null;
  error: string | null;
  status: string;
  traceSource: string;
  cost: number | null;
  currency: string | null;
  tokensIn: number;
  tokensOut: number;
  truncated: boolean;
  cacheHit: boolean;
  teacherModel: string | null;
  provider: string | null;
  durationMs: number | null;
  evidence: string | null;
  judgeCost: number | null;
  judgeCurrency: string | null;
  editedFrom: string | null;
  editedAt: string | null;
  auditRef: string | null;
};

export type DistillSamplesResponse = {
  traceFile: string | null;
  traceFiles: string[];
  total: number;
  offset: number;
  limit: number;
  samples: DistillSample[];
};

export type DistillSampleEditPatch = {
  content?: string;
  reasoningContent?: string;
  verdict?: "pass" | "fail" | "skip";
};

export type EditDistillSampleResponse = {
  ok: boolean;
  sampleId: string;
  editedFrom: string;
  traceFile: string;
  sample: DistillSample;
  auditRef: string;
  replayed?: boolean;
};

export type DeleteDistillSampleResponse = {
  ok: boolean;
  sampleId: string;
  editedFrom: string;
  traceFile: string;
  removed: number;
  remaining: number;
  auditRef: string;
  replayed?: boolean;
};

export type PackageDistillRequest = {
  version?: string | null;
  toTraining?: boolean;
  confirm: boolean;
};

export type PackageDistillTraining = {
  dir: string;
  splits: Record<string, number>;
  hashes: Record<string, string>;
  datasetYaml: string;
  backup?: string;
};

export type PackageDistillResponse = {
  version: string;
  path: string;
  rows: number;
  excluded: Record<string, number>;
  inputHash: string;
  training?: PackageDistillTraining;
  warnings: string[];
  auditRef: string;
  replayed?: boolean;
};


function parseDistillSeed(value: unknown): DistillSeed | null {
  const obj = asObject(value);
  if (!obj) return null;
  const input = readString(obj, "input");
  if (input === null) return null;
  const seed: DistillSeed = { ...obj, input };
  if (typeof obj.id === "string") seed.id = obj.id;
  else delete seed.id;
  return seed;
}

function parseDistillSample(value: unknown): DistillSample | null {
  const obj = asObject(value);
  if (!obj) return null;
  const id = readString(obj, "id");
  if (id === null) return null;
  return {
    id,
    input: readString(obj, "input") ?? "",
    content: readString(obj, "content") ?? "",
    reasoningContent: readString(obj, "reasoning_content") ?? "",
    verdict: readString(obj, "verdict") ?? "",
    judge: readObject(obj, "judge"),
    error: readString(obj, "error"),
    status: readString(obj, "status") ?? "",
    traceSource: readString(obj, "trace_source") ?? "none",
    cost: readNumber(obj, "cost"),
    currency: readString(obj, "currency"),
    tokensIn: readNumber(obj, "tokens_in") ?? 0,
    tokensOut: readNumber(obj, "tokens_out") ?? 0,
    truncated: obj.truncated === true,
    cacheHit: obj.cache_hit === true,
    teacherModel: readString(obj, "teacher_model"),
    provider: readString(obj, "provider"),
    durationMs: readNumber(obj, "duration_ms"),
    evidence: readString(obj, "evidence"),
    judgeCost: readNumber(obj, "judge_cost"),
    judgeCurrency: readString(obj, "judge_currency"),
    editedFrom: readString(obj, "edited_from"),
    editedAt: readString(obj, "edited_at"),
    auditRef: readString(obj, "audit_ref"),
  };
}

function parseDistillCostMeta(obj: JsonObject): {
  costsByCurrency?: Record<string, number>;
  teacherCostsByCurrency?: Record<string, number>;
  judgeCostsByCurrency?: Record<string, number>;
  judgePriceUnverified?: boolean;
  unpricedCurrencies?: string[];
  warnings?: string[];
} {
  const costsByCurrency = readNumberRecord(obj, "costs_by_currency");
  const teacherCostsByCurrency = readNumberRecord(obj, "teacher_costs_by_currency");
  const judgeCostsByCurrency = readNumberRecord(obj, "judge_costs_by_currency");
  const judgePriceUnverified = readOptionalBoolean(obj, "judge_price_unverified");
  const unpricedCurrencies = readStringListOptional(obj, "unpriced_currencies");
  const warnings = readStringListOptional(obj, "warnings");
  return {
    ...(costsByCurrency !== undefined ? { costsByCurrency } : {}),
    ...(teacherCostsByCurrency !== undefined ? { teacherCostsByCurrency } : {}),
    ...(judgeCostsByCurrency !== undefined ? { judgeCostsByCurrency } : {}),
    ...(judgePriceUnverified !== undefined ? { judgePriceUnverified } : {}),
    ...(unpricedCurrencies !== undefined ? { unpricedCurrencies } : {}),
    ...(warnings !== undefined ? { warnings } : {}),
  };
}

function parseDistillStatus(body: unknown): DistillStatus {
  const obj = asObject(body);
  if (!obj) {
    return {
      samples: 0,
      done: 0,
      failed: 0,
      cached: 0,
      spend: null,
      currency: "",
      tokensIn: 0,
      tokensOut: 0,
      degraded: 0,
      truncated: 0,
      traceFile: null,
      cli: null,
    };
  }
  const cacheEntries = readOptionalFiniteNumber(obj, "cache_entries");
  const judgeTokensIn = readOptionalFiniteNumber(obj, "judge_tokens_in");
  const judgeTokensOut = readOptionalFiniteNumber(obj, "judge_tokens_out");
  const hasUnpriced = readOptionalBoolean(obj, "has_unpriced");
  const traceFiles = readStringListOptional(obj, "trace_files");
  return {
    samples: readNumber(obj, "samples") ?? 0,
    done: readNumber(obj, "done") ?? 0,
    failed: readNumber(obj, "failed") ?? 0,
    cached: readNumber(obj, "cached") ?? 0,
    ...(cacheEntries !== undefined ? { cacheEntries } : {}),
    spend: readNumber(obj, "spend"),
    currency: readString(obj, "currency") ?? "",
    ...parseDistillCostMeta(obj),
    ...(judgeTokensIn !== undefined ? { judgeTokensIn } : {}),
    ...(judgeTokensOut !== undefined ? { judgeTokensOut } : {}),
    ...(hasUnpriced !== undefined ? { hasUnpriced } : {}),
    tokensIn: readNumber(obj, "tokens_in") ?? 0,
    tokensOut: readNumber(obj, "tokens_out") ?? 0,
    degraded: readNumber(obj, "degraded") ?? 0,
    truncated: readNumber(obj, "truncated") ?? 0,
    traceFile: readString(obj, "trace_file"),
    ...(traceFiles !== undefined ? { traceFiles } : {}),
    cli: readString(obj, "cli"),
  };
}

export function fetchDistill(name: string, token: string): Promise<DistillStatus> {
  return getJson(`/projects/${encodeURIComponent(name)}/distill`, token).then(parseDistillStatus);
}

export async function planDistill(
  name: string,
  token: string,
  tokensPerSample: number,
): Promise<DistillPlan> {
  const body = await postJson(`/projects/${encodeURIComponent(name)}/distill/plan`, token, {
    tokens_per_sample: tokensPerSample,
  });
  const obj = asObject(body);
  if (!obj) throw new Error("预估响应不合法");
  const priceIn = readOptionalFiniteNumber(obj, "price_in");
  const priceOut = readOptionalFiniteNumber(obj, "price_out");
  const priceSource = readString(obj, "price_source");
  const priceVerifiedOn = readString(obj, "price_verified_on");
  const judgeTokensInPerSample = readOptionalFiniteNumber(obj, "judge_tokens_in_per_sample");
  const judgeTokensOutPerSample = readOptionalFiniteNumber(obj, "judge_tokens_out_per_sample");
  const unpriced = readOptionalBoolean(obj, "unpriced");
  const hasBudget = readOptionalBoolean(obj, "has_budget");
  return {
    samples: readNumber(obj, "samples") ?? 0,
    tokensIn: readNumber(obj, "tokens_in_per_sample") ?? 0,
    tokensOut: readNumber(obj, "tokens_out_per_sample") ?? 0,
    ...(priceIn !== undefined ? { priceIn } : {}),
    ...(priceOut !== undefined ? { priceOut } : {}),
    totalCost: readNumber(obj, "total_cost"),
    currency: readString(obj, "currency") ?? "",
    assumptions: readArray(obj, "assumptions").map((item) => String(item)),
    ...(priceSource !== null ? { priceSource } : {}),
    ...(priceVerifiedOn !== null ? { priceVerifiedOn } : {}),
    ...parseDistillCostMeta(obj),
    ...(judgeTokensInPerSample !== undefined ? { judgeTokensInPerSample } : {}),
    ...(judgeTokensOutPerSample !== undefined ? { judgeTokensOutPerSample } : {}),
    ...(unpriced !== undefined ? { unpriced } : {}),
    ...(hasBudget !== undefined ? { hasBudget } : {}),
    cli: readString(obj, "cli"),
  };
}

export async function startDistill(
  name: string,
  token: string,
  limit: number | null,
  options?: StartDistillOptions,
): Promise<{ job: Job; cli: string | null; replayed?: boolean }> {
  const payload: JsonObject = { limit };
  if (options?.concurrency !== undefined && options.concurrency !== null) {
    payload.concurrency = options.concurrency;
  }
  if (options?.approve === true) {
    payload.approve = true;
  }
  const body = await postJson(
    `/projects/${encodeURIComponent(name)}/distill/run`,
    token,
    payload,
    options?.idempotencyKey,
  );
  const obj = asObject(body);
  const job = obj ? parseJob(obj.job) : null;
  if (!obj || !job) throw new Error("蒸馏启动响应不合法");
  return {
    job,
    cli: readString(obj, "cli"),
    ...(typeof obj.replayed === "boolean" ? { replayed: obj.replayed } : {}),
  };
}

export async function fetchDistillTraces(
  name: string,
  token: string,
  source: string,
): Promise<DistillTrace[]> {
  const query = buildQuery({ limit: 100, source });
  const body = await getJson(
    `/projects/${encodeURIComponent(name)}/distill/traces${query}`,
    token,
  );
  const obj = asObject(body);
  if (!obj) return [];
  return readArray(obj, "traces").flatMap((item) => {
    const row = asObject(item);
    if (!row) return [];
    return [
      {
        id: readString(row, "id") ?? "",
        input: readString(row, "input") ?? "",
        status: readString(row, "status") ?? "",
        traceSource: readString(row, "trace_source") ?? "none",
        tokensIn: readNumber(row, "tokens_in") ?? 0,
        tokensOut: readNumber(row, "tokens_out") ?? 0,
        cost: readNumber(row, "cost"),
        truncated: row.truncated === true,
        elapsedMs: readNumber(row, "elapsed_ms") ?? 0,
      },
    ];
  });
}

export async function fetchDistillSeeds(
  name: string,
  token: string,
): Promise<DistillSeedsResponse> {
  const body = await getJson(`/projects/${encodeURIComponent(name)}/distill/seeds`, token);
  const obj = asObject(body);
  if (!obj) throw new Error("种子列表响应不合法");
  return {
    seeds: readArray(obj, "seeds")
      .map(parseDistillSeed)
      .filter((item): item is DistillSeed => item !== null),
    count: readNumber(obj, "count") ?? 0,
    path: readString(obj, "path") ?? "",
    snapshots: readStringListOptional(obj, "snapshots") ?? [],
  };
}

export async function saveDistillSeeds(
  name: string,
  token: string,
  seeds: DistillSeed[],
  idempotencyKey?: string,
): Promise<SaveDistillSeedsResponse> {
  const body = await putJson(
    `/projects/${encodeURIComponent(name)}/distill/seeds`,
    token,
    { seeds },
    idempotencyKey,
  );
  const obj = asObject(body);
  if (!obj) throw new Error("保存种子响应不合法");
  return {
    ok: obj.ok === true,
    count: readNumber(obj, "count") ?? 0,
    path: readString(obj, "path") ?? "",
    snapshot: readString(obj, "snapshot"),
    sha256: readString(obj, "sha256") ?? "",
    auditRef: readString(obj, "audit_ref") ?? "",
    ...(typeof obj.replayed === "boolean" ? { replayed: obj.replayed } : {}),
  };
}

function buildSeedGeneratePayload(request: SeedGenerateRequest): JsonObject {
  const payload: JsonObject = { goal: request.goal };
  if (request.count !== undefined) payload.count = request.count;
  if (request.style !== undefined) payload.style = request.style;
  if (request.append !== undefined) payload.append = request.append;
  if (request.confirm !== undefined) payload.confirm = request.confirm;
  if (request.dryRun !== undefined) payload.dry_run = request.dryRun;
  if (request.timeoutS !== undefined) payload.timeout_s = request.timeoutS;
  return payload;
}

function parseSeedGeneratePlan(obj: JsonObject): SeedGeneratePlanResponse {
  return {
    configured: obj.configured === true,
    provider: readString(obj, "provider") ?? "",
    baseUrl: readString(obj, "base_url") ?? "",
    model: readString(obj, "model") ?? "",
    hasApiKey: obj.has_api_key === true,
    count: readNumber(obj, "count") ?? 0,
    timeoutS: readNumber(obj, "timeout_s") ?? 0,
    append: obj.append === true,
    estimatedTokensIn: readNumber(obj, "estimated_tokens_in") ?? 0,
    estimatedTokensOut: readNumber(obj, "estimated_tokens_out") ?? 0,
    requiresConfirm: obj.requires_confirm === true,
    warnings: readStringListOptional(obj, "warnings") ?? [],
  };
}

function parseSeedGenerateResult(obj: JsonObject): SeedGenerateResultResponse {
  return {
    ok: obj.ok === true,
    generated: readNumber(obj, "generated") ?? 0,
    count: readNumber(obj, "count") ?? 0,
    addedSeeds: readArray(obj, "added_seeds")
      .map(parseDistillSeed)
      .filter((item): item is DistillSeed => item !== null),
    seeds: readArray(obj, "seeds")
      .map(parseDistillSeed)
      .filter((item): item is DistillSeed => item !== null),
    snapshot: readString(obj, "snapshot"),
    path: readString(obj, "path") ?? "",
    auditRef: readString(obj, "audit_ref") ?? "",
    ...(typeof obj.replayed === "boolean" ? { replayed: obj.replayed } : {}),
  };
}

export function generateDistillSeeds(
  name: string,
  token: string,
  request: SeedGenerateRequest & { dryRun: true },
  idempotencyKey?: string,
): Promise<SeedGeneratePlanResponse>;
export function generateDistillSeeds(
  name: string,
  token: string,
  request: SeedGenerateRequest & { dryRun?: false },
  idempotencyKey?: string,
): Promise<SeedGenerateResultResponse>;
export function generateDistillSeeds(
  name: string,
  token: string,
  request: SeedGenerateRequest,
  idempotencyKey?: string,
): Promise<SeedGeneratePlanResponse | SeedGenerateResultResponse>;
export async function generateDistillSeeds(
  name: string,
  token: string,
  request: SeedGenerateRequest,
  idempotencyKey?: string,
): Promise<SeedGeneratePlanResponse | SeedGenerateResultResponse> {
  const path = `/projects/${encodeURIComponent(name)}/distill/seeds/generate`;
  const payload = buildSeedGeneratePayload(request);
  const body =
    request.dryRun === true
      ? await postJsonWithoutIdempotency(path, token, payload)
      : await postJson(path, token, payload, idempotencyKey);
  const obj = asObject(body);
  if (!obj) throw new Error("生成种子响应不合法");
  return request.dryRun === true ? parseSeedGeneratePlan(obj) : parseSeedGenerateResult(obj);
}

export async function fetchDistillReport(
  name: string,
  token: string,
): Promise<DistillReportResponse> {
  const body = await getJson(`/projects/${encodeURIComponent(name)}/distill/report`, token);
  const obj = asObject(body);
  if (!obj) throw new Error("蒸馏报告响应不合法");
  return {
    present: obj.present === true,
    report: readObject(obj, "report"),
    markdown: readString(obj, "markdown"),
  };
}

export async function fetchDistillSamples(
  name: string,
  token: string,
  query?: DistillSampleQuery,
): Promise<DistillSamplesResponse> {
  const suffix = buildQuery({
    status: query?.status,
    source: query?.source,
    verdict: query?.verdict,
    offset: query?.offset,
    limit: query?.limit,
  });
  const body = await getJson(
    `/projects/${encodeURIComponent(name)}/distill/samples${suffix}`,
    token,
  );
  const obj = asObject(body);
  if (!obj) throw new Error("样本列表响应不合法");
  return {
    traceFile: readString(obj, "trace_file"),
    traceFiles: readStringListOptional(obj, "trace_files") ?? [],
    total: readNumber(obj, "total") ?? 0,
    offset: readNumber(obj, "offset") ?? 0,
    limit: readNumber(obj, "limit") ?? 50,
    samples: readArray(obj, "samples")
      .map(parseDistillSample)
      .filter((item): item is DistillSample => item !== null),
  };
}

export async function editDistillSample(
  name: string,
  token: string,
  sampleId: string,
  patch: DistillSampleEditPatch,
  idempotencyKey?: string,
): Promise<EditDistillSampleResponse> {
  const payload: JsonObject = {};
  if (patch.content !== undefined) payload.content = patch.content;
  if (patch.reasoningContent !== undefined) payload.reasoning_content = patch.reasoningContent;
  if (patch.verdict !== undefined) payload.verdict = patch.verdict;
  const path = `/projects/${encodeURIComponent(name)}/distill/samples/${encodeURIComponent(sampleId)}`;
  const body = await putJson(path, token, payload, idempotencyKey);
  const obj = asObject(body);
  const sample = obj ? parseDistillSample(obj.sample) : null;
  if (!obj || !sample) throw new Error("编辑样本响应不合法");
  return {
    ok: obj.ok === true,
    sampleId: readString(obj, "sample_id") ?? sampleId,
    editedFrom: readString(obj, "edited_from") ?? "",
    traceFile: readString(obj, "trace_file") ?? "",
    sample,
    auditRef: readString(obj, "audit_ref") ?? "",
    ...(typeof obj.replayed === "boolean" ? { replayed: obj.replayed } : {}),
  };
}

export async function deleteDistillSample(
  name: string,
  token: string,
  sampleId: string,
  idempotencyKey?: string,
): Promise<DeleteDistillSampleResponse> {
  const path = `/projects/${encodeURIComponent(name)}/distill/samples/${encodeURIComponent(sampleId)}`;
  const body = await deleteJson(path, token, undefined, idempotencyKey);
  const obj = asObject(body);
  if (!obj) throw new Error("删除样本响应不合法");
  return {
    ok: obj.ok === true,
    sampleId: readString(obj, "sample_id") ?? sampleId,
    editedFrom: readString(obj, "edited_from") ?? "",
    traceFile: readString(obj, "trace_file") ?? "",
    removed: readNumber(obj, "removed") ?? 0,
    remaining: readNumber(obj, "remaining") ?? 0,
    auditRef: readString(obj, "audit_ref") ?? "",
    ...(typeof obj.replayed === "boolean" ? { replayed: obj.replayed } : {}),
  };
}

function parsePackageTraining(value: unknown): PackageDistillTraining | undefined {
  const obj = asObject(value);
  if (!obj) return undefined;
  const backup = readString(obj, "backup");
  return {
    dir: readString(obj, "dir") ?? "",
    splits: readNumberRecord(obj, "splits") ?? {},
    hashes: readStringRecord(obj, "hashes"),
    datasetYaml: readString(obj, "dataset_yaml") ?? "",
    ...(backup !== null ? { backup } : {}),
  };
}

export async function packageDistillDataset(
  name: string,
  token: string,
  request: PackageDistillRequest,
  idempotencyKey?: string,
): Promise<PackageDistillResponse> {
  const payload: JsonObject = { confirm: request.confirm };
  if (request.toTraining !== undefined) payload.to_training = request.toTraining;
  const trimmedVersion = request.version?.trim();
  if (trimmedVersion) payload.version = trimmedVersion;
  const body = await postJson(
    `/projects/${encodeURIComponent(name)}/distill/package`,
    token,
    payload,
    idempotencyKey,
  );
  const obj = asObject(body);
  if (!obj) throw new Error("打包响应不合法");
  const training = parsePackageTraining(obj.training);
  return {
    version: readString(obj, "version") ?? "",
    path: readString(obj, "path") ?? "",
    rows: readNumber(obj, "rows") ?? 0,
    excluded: readNumberRecord(obj, "excluded") ?? {},
    inputHash: readString(obj, "input_hash") ?? "",
    ...(training !== undefined ? { training } : {}),
    warnings: readStringListOptional(obj, "warnings") ?? [],
    auditRef: readString(obj, "audit_ref") ?? "",
    ...(typeof obj.replayed === "boolean" ? { replayed: obj.replayed } : {}),
  };
}

