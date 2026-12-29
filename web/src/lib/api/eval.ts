import type { components } from "../api.generated";
import { openSseStream, parseSseJson, type SseFrame } from "../sse";
import {
  ApiError,
  BASE,
  asObject,
  authHeaders,
  getJson,
  postJson,
  postJsonWithoutIdempotency,
  readArray,
  readFinite,
  readNumber,
  readObject,
  readString,
  throwFromResponse,
  type JsonObject,
} from "./client";
import { parseJob, type Job } from "./jobs";

export type RunEvaluationResult = {
  job: Job;
  replayed: boolean;
  cli: string;
};

/** 触发基座 vs 微调评测任务（POST /api/projects/{name}/eval，202）。 */
export async function runEvaluation(
  name: string,
  token: string,
  idempotencyKey: string,
  adapter?: string,
  maxNewTokens?: number,
): Promise<RunEvaluationResult> {
  const payload: JsonObject = {};
  if (adapter) payload.adapter = adapter;
  if (maxNewTokens !== undefined) payload.max_new_tokens = maxNewTokens;
  const body = await postJson(
    `/projects/${encodeURIComponent(name)}/eval`,
    token,
    payload,
    idempotencyKey,
  );
  const obj = asObject(body);
  const job = obj ? parseJob(obj.job) : null;
  if (!obj || !job) throw new Error("评测启动响应不合法");
  return {
    job,
    replayed: obj.replayed === true,
    cli: readString(obj, "cli") ?? "",
  };
}

export type StartPlaygroundOptions = {
  adapter?: string;
  idle_timeout_s?: number;
  target?: string;
};

export type StartPlaygroundResult = {
  running: boolean;
  ready: boolean;
  job_id: string;
  port: number;
  adapter_path: string | null;
  idle_timeout_s: number;
  replayed: boolean;
  cli: string;
  target?: string | null;
  remote_job_id?: string | null;
};

export type PlaygroundStatus = {
  running: boolean;
  ready: boolean;
  job_id: string | null;
  port: number | null;
  model: string | null;
  adapter: boolean;
  adapter_path: string | null;
  device: string | null;
  idle_timeout_s: number;
  endpoint_url?: string | null;
  curl_snippet?: string | null;
  python_snippet?: string | null;
  target?: string | null;
  remote_job_id?: string | null;
};

export type PlaygroundComparePayload = {
  prompt: string;
  system?: string;
  max_tokens?: number;
  temperature?: number;
};

export type PlaygroundAnswer = {
  answer: string;
  mode: string;
  latency_ms: number;
};

export type PlaygroundCompareResult = {
  prompt: string;
  base: PlaygroundAnswer;
  finetuned: PlaygroundAnswer | null;
  has_adapter: boolean;
  device: string | null;
};

export type StopPlaygroundResult = {
  stopped: boolean;
  job_id: string | null;
  cli: string;
};

function parsePlaygroundAnswer(value: unknown): PlaygroundAnswer | null {
  const obj = asObject(value);
  if (!obj) return null;
  const answer = readString(obj, "answer");
  if (answer === null) return null;
  return {
    answer,
    mode: readString(obj, "mode") ?? "base",
    latency_ms: readNumber(obj, "latency_ms") ?? 0,
  };
}

/** 启动在线对比试聊子进程（202，幂等；若训练占卡返回 409 码 17）。 */
export async function startPlayground(
  name: string,
  token: string,
  idempotencyKey: string,
  options?: StartPlaygroundOptions,
): Promise<StartPlaygroundResult> {
  const payload: Record<string, unknown> = {};
  if (options?.adapter) payload.adapter = options.adapter;
  if (options?.idle_timeout_s !== undefined) payload.idle_timeout_s = options.idle_timeout_s;
  const target = options?.target?.trim();
  if (target) payload.target = target;
  const body = await postJson(
    `/projects/${encodeURIComponent(name)}/playground/start`,
    token,
    payload,
    idempotencyKey,
  );
  const obj = asObject(body);
  const jobId = obj ? readString(obj, "job_id") : null;
  if (!obj || jobId === null) throw new Error("试聊启动响应不合法");
  return {
    running: obj.running === true,
    ready: obj.ready === true,
    job_id: jobId,
    port: readNumber(obj, "port") ?? 0,
    adapter_path: readString(obj, "adapter_path"),
    idle_timeout_s: readNumber(obj, "idle_timeout_s") ?? 0,
    replayed: obj.replayed === true,
    cli: readString(obj, "cli") ?? "",
    ...("target" in obj ? { target: readString(obj, "target") } : {}),
    ...("remote_job_id" in obj ? { remote_job_id: readString(obj, "remote_job_id") } : {}),
  };
}

/** 查询当前工程的试聊服务状态与空闲回收配置。 */
export async function getPlaygroundStatus(
  name: string,
  token: string,
): Promise<PlaygroundStatus> {
  const body = await getJson(`/projects/${encodeURIComponent(name)}/playground/status`, token);
  const obj = asObject(body);
  if (!obj) throw new Error("试聊状态响应不合法");
  return {
    running: obj.running === true,
    ready: obj.ready === true,
    job_id: readString(obj, "job_id"),
    port: readNumber(obj, "port"),
    model: readString(obj, "model"),
    adapter: obj.adapter === true,
    adapter_path: readString(obj, "adapter_path"),
    device: readString(obj, "device"),
    idle_timeout_s: readNumber(obj, "idle_timeout_s") ?? 0,
    ...("endpoint_url" in obj ? { endpoint_url: readString(obj, "endpoint_url") } : {}),
    ...("curl_snippet" in obj ? { curl_snippet: readString(obj, "curl_snippet") } : {}),
    ...("python_snippet" in obj ? { python_snippet: readString(obj, "python_snippet") } : {}),
    ...("target" in obj ? { target: readString(obj, "target") } : {}),
    ...("remote_job_id" in obj ? { remote_job_id: readString(obj, "remote_job_id") } : {}),
  };
}

/** 同屏向基座与微调模型发问，返回双路回答与耗时。 */
export async function comparePlayground(
  name: string,
  token: string,
  payload: PlaygroundComparePayload,
): Promise<PlaygroundCompareResult> {
  const requestBody: Record<string, unknown> = { prompt: payload.prompt };
  if (payload.system !== undefined && payload.system.trim() !== "") {
    requestBody.system = payload.system;
  }
  if (payload.max_tokens !== undefined) requestBody.max_tokens = payload.max_tokens;
  if (payload.temperature !== undefined) requestBody.temperature = payload.temperature;
  const body = await postJson(
    `/projects/${encodeURIComponent(name)}/playground/compare`,
    token,
    requestBody,
  );
  const obj = asObject(body);
  const base = obj ? parsePlaygroundAnswer(obj.base) : null;
  if (!obj || !base) throw new Error("对比试聊响应不合法");
  return {
    prompt: readString(obj, "prompt") ?? payload.prompt,
    base,
    finetuned: obj.finetuned ? parsePlaygroundAnswer(obj.finetuned) : null,
    has_adapter: obj.has_adapter === true,
    device: readString(obj, "device"),
  };
}

/** 显式停止试聊服务并释放显存（ADR-0022 §4）。 */
export async function stopPlayground(
  name: string,
  token: string,
): Promise<StopPlaygroundResult> {
  const body = await postJson(`/projects/${encodeURIComponent(name)}/playground/stop`, token, {});
  const obj = asObject(body);
  if (!obj) throw new Error("停止试聊响应不合法");
  return {
    stopped: obj.stopped === true,
    job_id: readString(obj, "job_id"),
    cli: readString(obj, "cli") ?? "",
  };
}


// ------------------------------------------------------------ M1-E：评测解读、流式试聊、模型导出与开发者验收

export type EvaluationMetricSummary = {
  key: string;
  label: string;
  direction: "lower" | "higher" | "neutral";
  explanation: string;
  base: number | null;
  finetuned: number | null;
  delta: number | null;
  improved: boolean | null;
};

export type EvaluationRankedSample = {
  index: number;
  prompt: string;
  gold: string;
  base_answer: string;
  finetuned_answer: string;
  base_f1: number;
  finetuned_f1: number;
  delta_f1: number;
  turns: number | null;
};

export type EvaluationSummary = {
  metrics: Record<string, EvaluationMetricSummary>;
  sample_count: number;
  low_sample_warning: string | null;
  misaligned_count: number;
  summary: string;
  ranking_metric: string;
  improved_samples: EvaluationRankedSample[];
  regressed_samples: EvaluationRankedSample[];
};

export type EvaluationJudgeWins = {
  base: number;
  finetuned: number;
  tie: number;
};

export type EvaluationJudgeSampleResult = {
  index: number;
  status: string;
  swapped: boolean;
  winner?: string;
  raw_winner?: string;
  score_base?: number | null;
  score_finetuned?: number | null;
  reason?: string;
  error?: string;
};

export type EvaluationJudgeReport = {
  version: number;
  status: string;
  provider: string;
  base_url: string;
  model: string;
  blind: boolean;
  dual_order?: boolean;
  seed: number;
  requested_samples: number;
  judged_count: number;
  failed_count: number;
  wins: EvaluationJudgeWins;
  position_consistency_rate?: number | null;
  inconsistent_count?: number;
  self_preference_warning?: string | null;
  stopped_reason: string | null;
  created_at: string;
  results: EvaluationJudgeSampleResult[];
};

function parseMetricDirection(raw: string | null): EvaluationMetricSummary["direction"] {
  if (raw === "lower" || raw === "higher") return raw;
  return "neutral";
}

function parseEvaluationRankedSample(value: unknown): EvaluationRankedSample | null {
  const obj = asObject(value);
  if (!obj) return null;
  const index = readNumber(obj, "index");
  const baseF1 = readNumber(obj, "base_f1");
  const ftF1 = readNumber(obj, "finetuned_f1");
  const deltaF1 = readNumber(obj, "delta_f1");
  if (index === null || baseF1 === null || ftF1 === null || deltaF1 === null) return null;
  return {
    index,
    prompt: readString(obj, "prompt") ?? "",
    gold: readString(obj, "gold") ?? "",
    base_answer: readString(obj, "base_answer") ?? "",
    finetuned_answer: readString(obj, "finetuned_answer") ?? "",
    base_f1: baseF1,
    finetuned_f1: ftF1,
    delta_f1: deltaF1,
    turns: readNumber(obj, "turns"),
  };
}

export function parseEvaluationSummary(value: unknown): EvaluationSummary | null {
  const obj = asObject(value);
  if (!obj) return null;
  const metricsObj = readObject(obj, "metrics") ?? {};
  const metrics: Record<string, EvaluationMetricSummary> = {};
  for (const [key, raw] of Object.entries(metricsObj)) {
    const row = asObject(raw);
    if (!row) continue;
    metrics[key] = {
      key: readString(row, "key") ?? key,
      label: readString(row, "label") ?? key,
      direction: parseMetricDirection(readString(row, "direction")),
      explanation: readString(row, "explanation") ?? "",
      base: readNumber(row, "base"),
      finetuned: readNumber(row, "finetuned"),
      delta: readNumber(row, "delta"),
      improved: typeof row.improved === "boolean" ? row.improved : null,
    };
  }
  return {
    metrics,
    sample_count: readNumber(obj, "sample_count") ?? 0,
    low_sample_warning: readString(obj, "low_sample_warning"),
    misaligned_count: readNumber(obj, "misaligned_count") ?? 0,
    summary: readString(obj, "summary") ?? "",
    ranking_metric: readString(obj, "ranking_metric") ?? "char_f1",
    improved_samples: readArray(obj, "improved_samples")
      .map(parseEvaluationRankedSample)
      .filter((item): item is EvaluationRankedSample => item !== null),
    regressed_samples: readArray(obj, "regressed_samples")
      .map(parseEvaluationRankedSample)
      .filter((item): item is EvaluationRankedSample => item !== null),
  };
}

function parseJudgeWins(value: unknown): EvaluationJudgeWins {
  const obj = asObject(value);
  return {
    base: obj ? (readNumber(obj, "base") ?? 0) : 0,
    finetuned: obj ? (readNumber(obj, "finetuned") ?? 0) : 0,
    tie: obj ? (readNumber(obj, "tie") ?? 0) : 0,
  };
}

function parseJudgeSampleResult(value: unknown): EvaluationJudgeSampleResult | null {
  const obj = asObject(value);
  if (!obj) return null;
  const index = readNumber(obj, "index");
  if (index === null) return null;
  return {
    index,
    status: readString(obj, "status") ?? "error",
    swapped: obj.swapped === true,
    ...("winner" in obj ? { winner: readString(obj, "winner") ?? undefined } : {}),
    ...("raw_winner" in obj ? { raw_winner: readString(obj, "raw_winner") ?? undefined } : {}),
    ...("score_base" in obj ? { score_base: readNumber(obj, "score_base") } : {}),
    ...("score_finetuned" in obj ? { score_finetuned: readNumber(obj, "score_finetuned") } : {}),
    ...("reason" in obj ? { reason: readString(obj, "reason") ?? undefined } : {}),
    ...("error" in obj ? { error: readString(obj, "error") ?? undefined } : {}),
  };
}

export function parseEvaluationJudgeReport(value: unknown): EvaluationJudgeReport | null {
  const obj = asObject(value);
  if (!obj) return null;
  return {
    version: readNumber(obj, "version") ?? 1,
    status: readString(obj, "status") ?? "unknown",
    provider: readString(obj, "provider") ?? "",
    base_url: readString(obj, "base_url") ?? "",
    model: readString(obj, "model") ?? "",
    blind: obj.blind === true,
    ...("dual_order" in obj ? { dual_order: obj.dual_order === true } : {}),
    seed: readNumber(obj, "seed") ?? 0,
    requested_samples: readNumber(obj, "requested_samples") ?? 0,
    judged_count: readNumber(obj, "judged_count") ?? 0,
    failed_count: readNumber(obj, "failed_count") ?? 0,
    wins: parseJudgeWins(obj.wins),
    ...("position_consistency_rate" in obj
      ? { position_consistency_rate: readFinite(obj, "position_consistency_rate") }
      : {}),
    ...("inconsistent_count" in obj
      ? { inconsistent_count: readFinite(obj, "inconsistent_count") ?? 0 }
      : {}),
    ...("self_preference_warning" in obj
      ? { self_preference_warning: readString(obj, "self_preference_warning") }
      : {}),
    stopped_reason: readString(obj, "stopped_reason"),
    created_at: readString(obj, "created_at") ?? "",
    results: readArray(obj, "results")
      .map(parseJudgeSampleResult)
      .filter((item): item is EvaluationJudgeSampleResult => item !== null),
  };
}


export type AdapterInfo = {
  name: string;
  exp_id: string;
  path: string;
  has_config: boolean;
  created_at: string;
};

export type AdaptersResponse = {
  adapters: AdapterInfo[];
  newest: string | null;
};

/** 枚举工程下有效 LoRA adapter（GET /api/projects/{name}/adapters）。 */
export async function fetchAdapters(name: string, token: string): Promise<AdaptersResponse> {
  const body = await getJson(`/projects/${encodeURIComponent(name)}/adapters`, token);
  const obj = asObject(body);
  const adapters = (obj ? readArray(obj, "adapters") : []).flatMap((item): AdapterInfo[] => {
    const row = asObject(item);
    const path = row ? readString(row, "path") : null;
    if (!row || path === null) return [];
    const adapterName = readString(row, "name") ?? path;
    return [
      {
        name: adapterName,
        exp_id: readString(row, "exp_id") ?? adapterName,
        path,
        has_config: row.has_config === true,
        created_at: readString(row, "created_at") ?? "",
      },
    ];
  });
  return {
    adapters,
    newest: obj ? readString(obj, "newest") : null,
  };
}

export type EvalJudgeOptions = {
  max_samples?: number;
  blind?: boolean;
  dualOrder?: boolean;
};

export type EvalJudgePlan = {
  requires_confirm: boolean;
  configured: boolean;
  has_api_key: boolean;
  provider: string;
  base_url: string;
  model: string;
  total_available_samples: number;
  sample_count: number;
  max_samples: number;
  blind: boolean;
  dual_order?: boolean;
  estimated_calls?: number;
  estimated_input_tokens: number;
  estimated_output_tokens: number;
  estimated_total_tokens: number;
  report_path: string;
};

export type EvalJudgeRunResult = {
  ref: string;
  status: string;
  provider: string;
  model: string;
  blind: boolean;
  dual_order?: boolean;
  seed: number;
  judged_count: number;
  failed_count: number;
  wins: EvaluationJudgeWins;
  position_consistency_rate?: number | null;
  inconsistent_count?: number;
  self_preference_warning?: string | null;
  stopped_reason: string | null;
  audit_ref: string;
  replayed: boolean;
  report: EvaluationJudgeReport | null;
};

/** 零联网预估平台侧 LLM Judge 成本与配置状态（dry_run: true，免 Idempotency-Key）。 */
export async function planEvalJudge(
  name: string,
  token: string,
  opts: EvalJudgeOptions = {},
): Promise<EvalJudgePlan> {
  const payload: JsonObject = { dry_run: true };
  if (opts.max_samples !== undefined) payload.max_samples = opts.max_samples;
  if (opts.blind !== undefined) payload.blind = opts.blind;
  if (opts.dualOrder !== undefined) payload.dual_order = opts.dualOrder;
  const body = await postJsonWithoutIdempotency(
    `/projects/${encodeURIComponent(name)}/eval/judge`,
    token,
    payload,
  );
  const obj = asObject(body);
  if (!obj) throw new Error("LLM Judge 预估响应不合法");
  return {
    requires_confirm: obj.requires_confirm !== false,
    configured: obj.configured === true,
    has_api_key: obj.has_api_key === true,
    provider: readString(obj, "provider") ?? "",
    base_url: readString(obj, "base_url") ?? "",
    model: readString(obj, "model") ?? "",
    total_available_samples: readNumber(obj, "total_available_samples") ?? 0,
    sample_count: readNumber(obj, "sample_count") ?? 0,
    max_samples: readNumber(obj, "max_samples") ?? 0,
    blind: obj.blind !== false,
    ...("dual_order" in obj ? { dual_order: obj.dual_order === true } : {}),
    ...("estimated_calls" in obj ? { estimated_calls: readFinite(obj, "estimated_calls") ?? 0 } : {}),
    estimated_input_tokens: readNumber(obj, "estimated_input_tokens") ?? 0,
    estimated_output_tokens: readNumber(obj, "estimated_output_tokens") ?? 0,
    estimated_total_tokens: readNumber(obj, "estimated_total_tokens") ?? 0,
    report_path: readString(obj, "report_path") ?? "",
  };
}

/** 执行确认后的平台侧 LLM Judge（confirm: true，发送 Idempotency-Key）。 */
export async function runEvalJudge(
  name: string,
  token: string,
  opts: EvalJudgeOptions = {},
  idempotencyKey?: string,
): Promise<EvalJudgeRunResult> {
  const payload: JsonObject = { dry_run: false, confirm: true };
  if (opts.max_samples !== undefined) payload.max_samples = opts.max_samples;
  if (opts.blind !== undefined) payload.blind = opts.blind;
  if (opts.dualOrder !== undefined) payload.dual_order = opts.dualOrder;
  const body = await postJson(
    `/projects/${encodeURIComponent(name)}/eval/judge`,
    token,
    payload,
    idempotencyKey,
  );
  const obj = asObject(body);
  if (!obj) throw new Error("LLM Judge 执行响应不合法");
  return {
    ref: readString(obj, "ref") ?? "",
    status: readString(obj, "status") ?? "unknown",
    provider: readString(obj, "provider") ?? "",
    model: readString(obj, "model") ?? "",
    blind: obj.blind === true,
    ...("dual_order" in obj ? { dual_order: obj.dual_order === true } : {}),
    seed: readNumber(obj, "seed") ?? 0,
    judged_count: readNumber(obj, "judged_count") ?? 0,
    failed_count: readNumber(obj, "failed_count") ?? 0,
    wins: parseJudgeWins(obj.wins),
    ...("position_consistency_rate" in obj
      ? { position_consistency_rate: readFinite(obj, "position_consistency_rate") }
      : {}),
    ...("inconsistent_count" in obj
      ? { inconsistent_count: readFinite(obj, "inconsistent_count") ?? 0 }
      : {}),
    ...("self_preference_warning" in obj
      ? { self_preference_warning: readString(obj, "self_preference_warning") }
      : {}),
    stopped_reason: readString(obj, "stopped_reason"),
    audit_ref: readString(obj, "audit_ref") ?? "",
    replayed: obj.replayed === true,
    report: "report" in obj ? parseEvaluationJudgeReport(obj.report) : null,
  };
}

export type PlaygroundChatMessage = components["schemas"]["PlaygroundMessage"];

export type PlaygroundBlockingJob = {
  id: string;
  kind: string;
  status: string;
  project: string;
};

export type PlaygroundStartConflict = {
  kind: "adapter_mismatch" | "target_mismatch" | "blocking_job" | "conflict";
  detail: string;
  hint: string | null;
  code: number | null;
  blocking_job: PlaygroundBlockingJob | null;
  current_adapter: string | null;
  requested_adapter: string | null;
  current_target: string | null;
  requested_target: string | null;
  job_id: string | null;
};

function parseBlockingJob(value: unknown): PlaygroundBlockingJob | null {
  const obj = asObject(value);
  const id = obj ? readString(obj, "id") : null;
  if (!obj || id === null) return null;
  return {
    id,
    kind: readString(obj, "kind") ?? "",
    status: readString(obj, "status") ?? "",
    project: readString(obj, "project") ?? "",
  };
}

/** 解析 POST /playground/start 返回的 409 冲突载荷（R6 阻塞任务 / target 或 adapter 不一致）。 */
export function parsePlaygroundStartConflict(error: unknown): PlaygroundStartConflict | null {
  if (!(error instanceof ApiError) || error.status !== 409) return null;
  const extra = error.extra;
  const blockingJob = extra ? parseBlockingJob(extra.blocking_job) : null;
  const currentAdapter = extra ? readString(extra, "current_adapter") : null;
  const requestedAdapter = extra ? readString(extra, "requested_adapter") : null;
  const currentTarget = extra ? readString(extra, "current_target") : null;
  const requestedTarget = extra ? readString(extra, "requested_target") : null;
  const hasTargetMismatch =
    currentTarget !== null ||
    requestedTarget !== null ||
    (extra !== null && ("current_target" in extra || "requested_target" in extra));
  const jobId = extra ? readString(extra, "job_id") : null;
  const kind: PlaygroundStartConflict["kind"] = hasTargetMismatch
    ? "target_mismatch"
    : currentAdapter !== null || requestedAdapter !== null
      ? "adapter_mismatch"
      : blockingJob !== null || (extra !== null && "blocking_job" in extra)
        ? "blocking_job"
        : "conflict";
  return {
    kind,
    detail: error.detail,
    hint: error.hint,
    code: error.code,
    blocking_job: blockingJob,
    current_adapter: currentAdapter,
    requested_adapter: requestedAdapter,
    current_target: currentTarget,
    requested_target: requestedTarget,
    job_id: jobId,
  };
}

export type PlaygroundLane = "base" | "finetuned";

export type PlaygroundCompareStreamPayload = {
  prompt?: string;
  system?: string;
  messages?: PlaygroundChatMessage[];
  base_messages?: PlaygroundChatMessage[];
  finetuned_messages?: PlaygroundChatMessage[];
  max_tokens?: number;
  temperature?: number;
};

export type PlaygroundStreamEvent =
  | { type: "meta"; prompt: string; has_adapter: boolean; device: string | null }
  | { type: "lane_start"; lane: PlaygroundLane }
  | { type: "delta"; lane: PlaygroundLane; text: string }
  | { type: "lane_done"; lane: PlaygroundLane; mode: string; latency_ms: number }
  | { type: "lane_error"; lane: PlaygroundLane; message: string }
  | { type: "done" };

export type StreamPlaygroundCompareOptions = {
  name: string;
  token: string;
  payload: PlaygroundCompareStreamPayload;
  onEvent: (event: PlaygroundStreamEvent) => void;
  signal?: AbortSignal;
};

function readPlaygroundLane(source: JsonObject): PlaygroundLane | null {
  const lane = readString(source, "lane");
  return lane === "base" || lane === "finetuned" ? lane : null;
}

function parsePlaygroundStreamFrame(frame: SseFrame): PlaygroundStreamEvent | null {
  const obj = asObject(parseSseJson(frame.data));
  if (!obj) return null;
  const type = readString(obj, "type") || frame.event;
  if (type === "meta") {
    return {
      type: "meta",
      prompt: readString(obj, "prompt") ?? "",
      has_adapter: obj.has_adapter === true,
      device: readString(obj, "device"),
    };
  }
  if (type === "done") return { type: "done" };
  const lane = readPlaygroundLane(obj);
  if (!lane) return null;
  if (type === "lane_start") return { type: "lane_start", lane };
  if (type === "delta") return { type: "delta", lane, text: readString(obj, "text") ?? "" };
  if (type === "lane_done") {
    return {
      type: "lane_done",
      lane,
      mode: readString(obj, "mode") ?? lane,
      latency_ms: readNumber(obj, "latency_ms") ?? 0,
    };
  }
  if (type === "lane_error") {
    return { type: "lane_error", lane, message: readString(obj, "message") ?? "生成失败" };
  }
  return null;
}

/** 流式双路对比试聊（POST /playground/compare/stream）：统一走 fetch SSE 客户端。 */
export async function streamPlaygroundCompare(
  opts: StreamPlaygroundCompareOptions,
): Promise<void> {
  let fatalError: unknown = null;
  const handle = openSseStream({
    url: `${BASE}/projects/${encodeURIComponent(opts.name)}/playground/compare/stream`,
    method: "POST",
    headers: {
      ...authHeaders(opts.token),
      "content-type": "application/json",
      Accept: "text/event-stream",
    },
    body: JSON.stringify(opts.payload),
    signal: opts.signal,
    onFrame: (frame) => {
      const parsed = parsePlaygroundStreamFrame(frame);
      if (parsed) opts.onEvent(parsed);
      return true;
    },
    onHttpError: async (response) => {
      try {
        if (!response.ok) await throwFromResponse(response);
        fatalError = new Error("浏览器不支持流式读取");
      } catch (error) {
        fatalError = error;
      }
      return true;
    },
    onNetworkError: (error) => {
      fatalError = error;
    },
  });
  await handle.done;
  if (fatalError !== null) throw fatalError;
}

export type PlaygroundTestSample = {
  prompt: string;
  gold: string;
  messages: PlaygroundChatMessage[];
  turns: number;
};

function parseChatMessages(value: unknown): PlaygroundChatMessage[] {
  if (!Array.isArray(value)) return [];
  const items: PlaygroundChatMessage[] = [];
  for (const raw of value) {
    const row = asObject(raw);
    if (!row) continue;
    const role = readString(row, "role");
    const content = readString(row, "content");
    if (
      (role === "system" || role === "user" || role === "assistant") &&
      content !== null
    ) {
      items.push({ role, content });
    }
  }
  return items;
}

/** 从已校验测试集随机抽取一题用于试聊盲测对比（GET /playground/test-sample）。 */
export async function fetchPlaygroundTestSample(
  name: string,
  token: string,
): Promise<PlaygroundTestSample> {
  const body = await getJson(`/projects/${encodeURIComponent(name)}/playground/test-sample`, token);
  const obj = asObject(body);
  const prompt = obj ? readString(obj, "prompt") : null;
  if (!obj || prompt === null) throw new Error("抽题响应不合法");
  return {
    prompt,
    gold: readString(obj, "gold") ?? "",
    messages: parseChatMessages(obj.messages),
    turns: readNumber(obj, "turns") ?? 1,
  };
}


export type SweepCombo = {
  exp_id: string;
  model: string;
  recipe: string;
  job_id?: string | null;
  status: string;
  exit_code: number | null;
  duration_s: number;
  train_loss: number | null;
  vram_mib?: number | null;
  reason?: string;
  preflight?: boolean;
};

export type SweepSummary = {
  key: string;
  models: string[];
  recipes: string[];
  combos: SweepCombo[];
  succeeded: number;
  failed: number;
  preflight_failed: number;
  finished_at: string;
};

export type SweepsListResult = {
  sweeps: SweepSummary[];
  cli: string;
};

export type SweepDetailResult = {
  key: string;
  summary: SweepSummary;
  report_md: string;
  cli: string;
};

function parseSweepCombo(value: unknown): SweepCombo | null {
  const obj = asObject(value);
  const expId = obj ? readString(obj, "exp_id") : null;
  if (!obj || expId === null) return null;
  return {
    exp_id: expId,
    model: readString(obj, "model") ?? "",
    recipe: readString(obj, "recipe") ?? "",
    ...("job_id" in obj ? { job_id: readString(obj, "job_id") } : {}),
    status: readString(obj, "status") ?? "unknown",
    exit_code: readNumber(obj, "exit_code"),
    duration_s: readNumber(obj, "duration_s") ?? 0,
    train_loss: readNumber(obj, "train_loss"),
    ...("vram_mib" in obj ? { vram_mib: readNumber(obj, "vram_mib") } : {}),
    ...("reason" in obj ? { reason: readString(obj, "reason") ?? undefined } : {}),
    ...("preflight" in obj ? { preflight: obj.preflight === true } : {}),
  };
}

function parseSweepSummary(value: unknown): SweepSummary | null {
  const obj = asObject(value);
  const key = obj ? readString(obj, "key") : null;
  if (!obj || key === null) return null;
  return {
    key,
    models: readArray(obj, "models").filter((item): item is string => typeof item === "string"),
    recipes: readArray(obj, "recipes").filter((item): item is string => typeof item === "string"),
    combos: readArray(obj, "combos")
      .map(parseSweepCombo)
      .filter((item): item is SweepCombo => item !== null),
    succeeded: readNumber(obj, "succeeded") ?? 0,
    failed: readNumber(obj, "failed") ?? 0,
    preflight_failed: readNumber(obj, "preflight_failed") ?? 0,
    finished_at: readString(obj, "finished_at") ?? "",
  };
}

/** 只读枚举工程下历史 Sweep 对比汇总（GET /api/projects/{name}/sweeps）。 */
export async function fetchSweeps(name: string, token: string): Promise<SweepsListResult> {
  const body = await getJson(`/projects/${encodeURIComponent(name)}/sweeps`, token);
  const obj = asObject(body);
  if (!obj) return { sweeps: [], cli: "" };
  return {
    sweeps: readArray(obj, "sweeps")
      .map(parseSweepSummary)
      .filter((item): item is SweepSummary => item !== null),
    cli: readString(obj, "cli") ?? "",
  };
}

/** 只读获取单个 Sweep 的摘要与 Markdown 报告（GET /api/projects/{name}/sweeps/{key}）。 */
export async function fetchSweepDetail(
  name: string,
  key: string,
  token: string,
): Promise<SweepDetailResult> {
  if (!key || key === "." || key === ".." || key.includes("/") || key.includes("\\") || key.includes("\0")) {
    throw new ApiError(400, "非法的 sweep 键");
  }
  const body = await getJson(
    `/projects/${encodeURIComponent(name)}/sweeps/${encodeURIComponent(key)}`,
    token,
  );
  const obj = asObject(body);
  const summary = obj ? parseSweepSummary(obj.summary) : null;
  if (!obj || !summary) throw new Error("Sweep 详情响应不合法");
  return {
    key: readString(obj, "key") ?? key,
    summary,
    report_md: readString(obj, "report_md") ?? "",
    cli: readString(obj, "cli") ?? "",
  };
}

