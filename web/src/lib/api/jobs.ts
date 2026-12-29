import type { components } from "../api.generated";
import type { Point } from "../chart";
import { openSseStream, parseSseJson, type SseFrame } from "../sse";
import {
  ApiError,
  BASE,
  apiErrorFromBody,
  asObject,
  authHeaders,
  downloadBlob,
  errorText,
  getJson,
  isSafeDownloadFilename,
  parseObjectList,
  parseProblem,
  postJson,
  readArray,
  readNumber,
  readObject,
  readString,
  sendJson,
  stringRows,
  throwFromResponse,
  type JsonObject,
} from "./client";

export type Metrics = {
  phase: string | null;
  steps: number | null;
  loss: number | null;
  learning_rate: number | null;
  epoch: number | null;
  vram_mib: number | null;
  elapsed_s: number | null;
  eta_s: number | null;
  epoch_index?: number | null;
  total_epochs?: number | null;
  vram_total_mib?: number | null;
  eval_loss?: number | null;
  grad_norm?: number | null;
  tokens_per_s?: number | null;
  error?: string | null;
};

function parseMetrics(value: unknown): Metrics | null {
  const obj = asObject(value);
  if (!obj) return null;
  return {
    phase: readString(obj, "phase"),
    steps: readNumber(obj, "steps"),
    loss: readNumber(obj, "loss"),
    learning_rate: readNumber(obj, "learning_rate"),
    epoch: readNumber(obj, "epoch"),
    vram_mib: readNumber(obj, "vram_mib"),
    elapsed_s: readNumber(obj, "elapsed_s"),
    eta_s: readNumber(obj, "eta_s"),
    ...("epoch_index" in obj ? { epoch_index: readNumber(obj, "epoch_index") } : {}),
    ...("total_epochs" in obj ? { total_epochs: readNumber(obj, "total_epochs") } : {}),
    ...("vram_total_mib" in obj ? { vram_total_mib: readNumber(obj, "vram_total_mib") } : {}),
    ...("eval_loss" in obj ? { eval_loss: readNumber(obj, "eval_loss") } : {}),
    ...("grad_norm" in obj ? { grad_norm: readNumber(obj, "grad_norm") } : {}),
    ...("tokens_per_s" in obj ? { tokens_per_s: readNumber(obj, "tokens_per_s") } : {}),
    ...("error" in obj ? { error: readString(obj, "error") } : {}),
  };
}

export type Job = {
  id: string;
  project: string;
  kind: string;
  status: string;
  command: string;
  log_path: string;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  exit_code: number | null;
  metrics: Metrics | null;
};

export function parseJob(value: unknown): Job | null {
  const obj = asObject(value);
  if (!obj) return null;
  const id = readString(obj, "id");
  const created = readString(obj, "created_at");
  if (id === null || created === null) return null;
  return {
    id,
    project: readString(obj, "project") ?? "",
    kind: readString(obj, "kind") ?? "",
    status: readString(obj, "status") ?? "",
    command: readString(obj, "command") ?? "",
    log_path: readString(obj, "log_path") ?? "",
    created_at: created,
    started_at: readString(obj, "started_at"),
    finished_at: readString(obj, "finished_at"),
    exit_code: readNumber(obj, "exit_code"),
    metrics: parseMetrics(obj.metrics),
  };
}


export async function fetchJobs(name: string, token: string): Promise<Job[]> {
  const body = await getJson(`/projects/${encodeURIComponent(name)}/jobs`, token);
  const obj = asObject(body);
  if (!obj) return [];
  return readArray(obj, "jobs")
    .map(parseJob)
    .filter((job): job is Job => job !== null);
}


export type Series = {
  loss: Point[];
  vram: Point[];
  eval_loss?: Point[];
  lr?: Point[];
  grad_norm?: Point[];
  epoch?: Point[];
};

function parsePoints(source: JsonObject | null, key: string): Point[] {
  const points: Point[] = [];
  if (!source) return points;
  for (const item of readArray(source, key)) {
    const obj = asObject(item);
    if (!obj) continue;
    const x = readNumber(obj, "x");
    const y = readNumber(obj, "y");
    if (x === null || y === null) continue;
    points.push({ x, y });
  }
  return points;
}

/** 任务详情里的折线序列：loss（按步数）与显存（按秒）。 */
export async function fetchJobSeries(
  name: string,
  jobId: string,
  token: string,
): Promise<Series> {
  const body = await getJson(
    `/projects/${encodeURIComponent(name)}/jobs/${encodeURIComponent(jobId)}`,
    token,
  );
  const obj = asObject(body);
  const series = obj ? readObject(obj, "series") : null;
  return {
    loss: parsePoints(series, "loss"),
    vram: parsePoints(series, "vram"),
  };
}

export type RunResult = {
  job: Job;
  replayed: boolean;
  command: string | null;
  cli: string | null;
};

/** 一键启动：与 `ftflow run` / `ftflow train` 走同一个 describe 与 supervisor。 */
export async function startRun(
  name: string,
  kind: string,
  token: string,
): Promise<RunResult> {
  const body = await postJson(`/projects/${encodeURIComponent(name)}/runs`, token, { kind });
  const obj = asObject(body);
  const job = obj ? parseJob(obj.job) : null;
  if (!obj || !job) throw new Error("启动响应不合法");
  return {
    job,
    replayed: obj.replayed === true,
    command: readString(obj, "command"),
    cli: readString(obj, "cli"),
  };
}

export type StopResult = {
  cli: string | null;
};

export async function stopJob(
  name: string,
  jobId: string,
  token: string,
): Promise<StopResult> {
  const body = await postJson(
    `/projects/${encodeURIComponent(name)}/jobs/${encodeURIComponent(jobId)}/stop`,
    token,
  );
  const obj = asObject(body);
  return { cli: obj ? readString(obj, "cli") : null };
}

// ---------------------------------------------------- 远端派发（05-ops §2）
//
// POST /projects/{name}/deploy：202 派发 / 422 预检 checks[]（字段级可修复
// 清单）。不走 postJson——422 的 checks 要完整带出来给面板渲染，ApiError
// 装不下附加字段。

export type DeployCheck = {
  code: string;
  ok: boolean | null;
  message: string;
};

export type ProjectDeployResult =
  | {
      accepted: true;
      jobId: string;
      replayed: boolean;
      preflight: DeployCheck[];
      cli: string | null;
    }
  | {
      accepted: false;
      status: number;
      detail: string;
      checks: DeployCheck[];
      hint?: string | null;
      code?: number | null;
    };

export async function deployProject(
  name: string,
  target: string,
  token: string,
): Promise<ProjectDeployResult> {
  const parseChecks = (source: JsonObject | null): DeployCheck[] => {
    const checks: DeployCheck[] = [];
    for (const item of source ? readArray(source, "checks") : []) {
      const row = asObject(item);
      if (!row) continue;
      const code = readString(row, "code");
      if (code === null) continue;
      checks.push({
        code,
        ok: typeof row.ok === "boolean" ? row.ok : null,
        message: readString(row, "message") ?? "",
      });
    }
    return checks;
  };
  try {
    const payload = await sendJson(
      "POST",
      `/projects/${encodeURIComponent(name)}/deploy`,
      token,
      { target },
    );
    const obj = asObject(payload);
    const jobId = obj ? readString(obj, "job_id") : null;
    if (!obj || jobId === null) throw new Error("部署响应不合法");
    return {
      accepted: true,
      jobId,
      replayed: obj.replayed === true,
      preflight: parseChecks(obj.preflight ? { checks: obj.preflight } : null),
      cli: readString(obj, "cli"),
    };
  } catch (error) {
    if (error instanceof ApiError) {
      return {
        accepted: false,
        status: error.status,
        detail: error.detail || `部署失败（${error.status}）`,
        checks: parseChecks(error.extra),
        hint: error.hint,
        code: error.code,
      };
    }
    throw error;
  }
}


export type LogHandlers = {
  onText: (text: string) => void;
  onDone: (status: string) => void;
  /** 服务端流内异常：连接不会无声死掉，界面必须把原因说出来。 */
  onError?: (message: string) => void;
  /** 服务端提示（如日志被截断、从头跟随）：调用方应重置已收文本。 */
  onNote?: (message: string) => void;
};

/** 分发单条日志 SSE 帧；JSON 损坏时忽略并回调错误，避免断流。 */
function handleLogFrame(frame: SseFrame, handlers: LogHandlers): void {
  const obj = asObject(parseSseJson(frame.data));
  if (!obj) return;
  const type = readString(obj, "type");
  if (type === "log") {
    const text = readString(obj, "text");
    if (text) handlers.onText(text);
  } else if (type === "done") {
    handlers.onDone(readString(obj, "status") ?? "unknown");
  } else if (type === "error") {
    handlers.onError?.(readString(obj, "message") ?? "日志流异常");
  } else if (type === "note") {
    handlers.onNote?.(readString(obj, "message") ?? "");
  }
}

/** SSE 日志：统一走 fetch SSE 客户端（禁用 EventSource 以免 token 泄露到 URL）。 */
export async function streamJobLogs(
  name: string,
  jobId: string,
  token: string,
  handlers: LogHandlers,
  signal?: AbortSignal,
): Promise<void> {
  let fatalError: unknown = null;
  const handle = openSseStream({
    url: `${BASE}/projects/${encodeURIComponent(name)}/jobs/${encodeURIComponent(jobId)}/logs`,
    headers: authHeaders(token),
    signal,
    onFrame: (frame) => {
      handleLogFrame(frame, handlers);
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


// ------------------------------------------------ M1-D 运行监控、自愈审批与持久化流水线

const JOB_TERMINAL_EVENTS: ReadonlySet<string> = new Set([
  "job.finished",
  "job.failed",
  "job.lost",
]);
const JOB_EVENT_RECONNECT_DELAYS_MS: readonly number[] = [1000, 2000, 5000];
const NON_RETRYABLE_SSE_STATUSES: ReadonlySet<number> = new Set([401, 403, 404]);

export type JobHealthAlert = {
  rule_id: string;
  signal: string;
  severity: string;
  message: string;
  suggestion: string;
};

export type JobHealth = {
  status: "ok" | "warn" | "error" | "unknown";
  summary: string;
  alerts: JobHealthAlert[];
};

export type JobDetailSeries = {
  loss: Point[];
  vram: Point[];
  eval_loss: Point[];
  lr: Point[];
  grad_norm: Point[];
  epoch: Point[];
};

export type JobDetail = Job & {
  attempts: number;
  port: number | null;
  run_dir: string;
  series: JobDetailSeries;
  health: JobHealth;
  error_report: JsonObject | null;
  pending_approval: JsonObject | null;
};

export type JobSignalEvent = {
  seq: number;
  event: string;
  at: string;
  job_id: string;
  project: string;
  data: JsonObject;
};

export type JobEventHandlers = {
  onEvent: (event: JobSignalEvent) => void;
  onError?: (message: string, error?: unknown) => void;
  onGiveup?: () => void;
};

export type RecoveryFix = {
  field: string;
  before: number | string;
  after: number | string;
  reason: string;
};

export type RecoveryOption = {
  id: string;
  label: string;
  description: string;
  fixes: RecoveryFix[];
  requires_new_run: boolean;
  download_gb?: number | null;
  cached?: boolean | null;
};

export type RecoveryPending = {
  action: string;
  reason: string;
  evidence: string[];
  plan: RecoveryFix[];
  options: RecoveryOption[];
  at: string | null;
};

export type RecoveryState = {
  job_id: string;
  run_dir: string;
  recovery_ref: string;
  pending: RecoveryPending | null;
  attempts: JsonObject[];
  oom_heal_count: number;
  max_oom_heals: number;
  last_decision: JsonObject | null;
  accelerator: string | null;
};

export type HealDecisionPayload = {
  approved: boolean;
  note?: string;
  option_id?: string;
  rerun?: boolean;
};

export type RerunError = {
  code: number;
  message: string;
  hint: string;
};

export type HealDecisionResult = {
  action?: string;
  applied?: RecoveryFix[];
  requires_new_run?: boolean;
  option_id?: string | null;
  replayed?: boolean;
  decision?: boolean;
  job_id?: string;
  rerun_job?: Job | null;
  rerun_error?: RerunError | null;
  cli?: string | null;
};

export type PipelineRecord = {
  id: string;
  project: string;
  target: string;
  mode: string;
  status: string;
  current_step: string | null;
  step_state?: string;
  steps: Record<string, string>;
  build_job_id: string | null;
  train_job_id: string | null;
  status_message: string | null;
  error_code: number | null;
  error_detail: string | null;
  error_hint: string | null;
  deploy_checks: DeployCheck[] | null;
  claim_owner: string | null;
  claim_until: string | null;
  created_at: string;
  updated_at: string;
  finished_at: string | null;
};

export type StartPipelinePayload = components["schemas"]["PipelineCreateRequest"];

function parseFinitePoints(source: JsonObject | null, key: string): Point[] {
  return parsePoints(source, key).filter(
    (point) => Number.isFinite(point.x) && Number.isFinite(point.y),
  );
}

function parseJobDetailSeries(value: unknown): JobDetailSeries {
  const obj = asObject(value);
  return {
    loss: parseFinitePoints(obj, "loss"),
    vram: parseFinitePoints(obj, "vram"),
    eval_loss: parseFinitePoints(obj, "eval_loss"),
    lr: parseFinitePoints(obj, "lr"),
    grad_norm: parseFinitePoints(obj, "grad_norm"),
    epoch: parseFinitePoints(obj, "epoch"),
  };
}

function parseJobHealth(value: unknown): JobHealth {
  const obj = asObject(value);
  const rawStatus = obj ? readString(obj, "status") : null;
  const status: JobHealth["status"] =
    rawStatus === "ok" || rawStatus === "warn" || rawStatus === "error" || rawStatus === "unknown"
      ? rawStatus
      : "unknown";
  const alerts: JobHealthAlert[] = readArray(obj ?? {}, "alerts").flatMap((item) => {
    const row = asObject(item);
    if (!row) return [];
    return [
      {
        rule_id: readString(row, "rule_id") ?? "",
        signal: readString(row, "signal") ?? "",
        severity: readString(row, "severity") ?? "warn",
        message: readString(row, "message") ?? "",
        suggestion: readString(row, "suggestion") ?? "",
      },
    ];
  });
  return {
    status,
    summary: obj ? (readString(obj, "summary") ?? "暂无指标采样") : "暂无指标采样",
    alerts,
  };
}

/** 读取任务详情（含扩展曲线、健康解读、脱敏报错与待审批记录）。 */
export async function fetchJobDetail(
  name: string,
  jobId: string,
  token: string,
): Promise<JobDetail> {
  const body = await getJson(
    `/projects/${encodeURIComponent(name)}/jobs/${encodeURIComponent(jobId)}`,
    token,
  );
  const obj = asObject(body);
  const job = parseJob(obj);
  if (!obj || !job) throw new Error("任务详情响应不合法");
  return {
    ...job,
    attempts: readNumber(obj, "attempts") ?? 0,
    port: readNumber(obj, "port"),
    run_dir: readString(obj, "run_dir") ?? "",
    series: parseJobDetailSeries(obj.series),
    health: parseJobHealth(obj.health),
    error_report: readObject(obj, "error_report"),
    pending_approval: readObject(obj, "pending_approval"),
  };
}

type ParsedSignalFrame =
  | { kind: "ignore" }
  | { kind: "error"; message: string; id: number | null }
  | { kind: "event"; event: JobSignalEvent; id: number | null };

function parseNonNegativeInt(raw: string): number | null {
  if (!/^\d+$/.test(raw)) return null;
  const parsed = Number.parseInt(raw, 10);
  return Number.isSafeInteger(parsed) ? parsed : null;
}

function parseJobSignalFrame(frame: SseFrame): ParsedSignalFrame {
  const payload = asObject(parseSseJson(frame.data));
  if (!payload) return { kind: "ignore" };
  const frameId = parseNonNegativeInt(frame.id);
  if (!frame.event && readString(payload, "type") === "error") {
    return { kind: "error", message: readString(payload, "message") ?? "事件流异常", id: frameId };
  }
  const resolvedEvent = frame.event || readString(payload, "event") || "";
  if (!resolvedEvent) return { kind: "ignore" };
  const seqFromBody = readNumber(payload, "seq");
  const seq =
    frameId ?? (seqFromBody !== null && Number.isFinite(seqFromBody) ? seqFromBody : 0);
  return {
    kind: "event",
    id: frameId ?? (seq > 0 ? seq : null),
    event: {
      seq,
      event: resolvedEvent,
      at: readString(payload, "at") ?? "",
      job_id: readString(payload, "job_id") ?? "",
      project: readString(payload, "project") ?? "",
      data: payload,
    },
  };
}

async function readEventError(response: Response): Promise<{ message: string; apiError: ApiError }> {
  const fallback = response.statusText || "请求失败";
  try {
    const raw = (await response.json()) as unknown;
    const problem = parseProblem(raw);
    const apiError = apiErrorFromBody(response.status, raw, problem?.detail || fallback);
    return { message: errorText(apiError), apiError };
  } catch {
    const apiError = new ApiError(response.status, fallback);
    return { message: `${response.status} ${fallback}`, apiError };
  }
}

/** 订阅任务命名 SSE 信号流（统一走 fetch SSE 客户端，支持 Authorization 与 Last-Event-ID）。 */
export function streamJobEvents(
  name: string,
  jobId: string,
  token: string,
  handlers: JobEventHandlers,
  signal?: AbortSignal,
): { close: () => void } {
  const basePath = `${BASE}/projects/${encodeURIComponent(name)}/jobs/${encodeURIComponent(jobId)}/events`;
  const handle = openSseStream({
    url: (cursor) => (cursor ? `${basePath}?last_event_id=${encodeURIComponent(cursor)}` : basePath),
    headers: authHeaders(token),
    signal,
    reconnectDelaysMs: JOB_EVENT_RECONNECT_DELAYS_MS,
    nonRetryableStatuses: NON_RETRYABLE_SSE_STATUSES,
    onGiveup: handlers.onGiveup,
    onHttpError: async (response) => {
      if (!NON_RETRYABLE_SSE_STATUSES.has(response.status)) return false;
      const { message, apiError } = await readEventError(response);
      handlers.onError?.(message, apiError);
      handlers.onGiveup?.();
      return true;
    },
    onFrame: (frame) => {
      const parsed = parseJobSignalFrame(frame);
      if (parsed.kind === "ignore") return false;
      if (parsed.kind === "error") {
        handlers.onError?.(parsed.message);
        return false;
      }
      handlers.onEvent(parsed.event);
      if (JOB_TERMINAL_EVENTS.has(parsed.event.event)) handle.close();
      return true;
    },
  });
  return { close: handle.close };
}

function parseRecoveryFix(value: unknown): RecoveryFix | null {
  const obj = asObject(value);
  const field = obj ? readString(obj, "field") : null;
  if (!obj || field === null) return null;
  const before = obj.before;
  const after = obj.after;
  if (
    (typeof before !== "number" && typeof before !== "string") ||
    (typeof after !== "number" && typeof after !== "string")
  ) {
    return null;
  }
  return { field, before, after, reason: readString(obj, "reason") ?? "" };
}

function parseRecoveryOption(value: unknown): RecoveryOption | null {
  const obj = asObject(value);
  const id = obj ? readString(obj, "id") : null;
  if (!obj || id === null) return null;
  const fixes = readArray(obj, "fixes")
    .map(parseRecoveryFix)
    .filter((item): item is RecoveryFix => item !== null);
  return {
    id,
    label: readString(obj, "label") ?? id,
    description: readString(obj, "description") ?? "",
    fixes,
    requires_new_run: obj.requires_new_run === true,
    ...("download_gb" in obj ? { download_gb: readNumber(obj, "download_gb") } : {}),
    ...("cached" in obj ? { cached: typeof obj.cached === "boolean" ? obj.cached : null } : {}),
  };
}

function parseRecoveryPending(value: unknown): RecoveryPending | null {
  const obj = asObject(value);
  if (!obj) return null;
  return {
    action: readString(obj, "action") ?? "requires_approval",
    reason: readString(obj, "reason") ?? "",
    evidence: stringRows(obj, "evidence"),
    plan: readArray(obj, "plan")
      .map(parseRecoveryFix)
      .filter((item): item is RecoveryFix => item !== null),
    options: readArray(obj, "options")
      .map(parseRecoveryOption)
      .filter((item): item is RecoveryOption => item !== null),
    at: readString(obj, "at"),
  };
}


/** 读取任务只读自愈状态（GET /api/projects/{name}/jobs/{job_id}/recovery）。 */
export async function fetchJobRecovery(
  name: string,
  jobId: string,
  token: string,
): Promise<RecoveryState> {
  const body = await getJson(
    `/projects/${encodeURIComponent(name)}/jobs/${encodeURIComponent(jobId)}/recovery`,
    token,
  );
  const obj = asObject(body);
  if (!obj) throw new Error("自愈状态响应不合法");
  return {
    job_id: readString(obj, "job_id") ?? jobId,
    run_dir: readString(obj, "run_dir") ?? "",
    recovery_ref: readString(obj, "recovery_ref") ?? "",
    pending: parseRecoveryPending(obj.pending),
    attempts: parseObjectList(obj, "attempts"),
    oom_heal_count: readNumber(obj, "oom_heal_count") ?? 0,
    max_oom_heals: readNumber(obj, "max_oom_heals") ?? 2,
    last_decision: readObject(obj, "last_decision"),
    accelerator: readString(obj, "accelerator"),
  };
}

function parseRerunError(value: unknown): RerunError | null {
  const obj = asObject(value);
  if (!obj) return null;
  const message = readString(obj, "message");
  if (message === null) return null;
  return {
    code: readNumber(obj, "code") ?? 0,
    message,
    hint: readString(obj, "hint") ?? "",
  };
}

/** 提交自愈审批决策（可选 rerun=true 立即发起新 run）。 */
export async function decideHeal(
  name: string,
  jobId: string,
  payload: HealDecisionPayload,
  token: string,
  idempotencyKey?: string,
): Promise<HealDecisionResult> {
  const body = await postJson(
    `/projects/${encodeURIComponent(name)}/jobs/${encodeURIComponent(jobId)}/heal/decision`,
    token,
    payload,
    idempotencyKey,
  );
  const obj = asObject(body);
  if (!obj) throw new Error("自愈审批响应不合法");
  const applied = Array.isArray(obj.applied)
    ? obj.applied.map(parseRecoveryFix).filter((item): item is RecoveryFix => item !== null)
    : undefined;
  return {
    action: readString(obj, "action") ?? undefined,
    applied,
    ...(typeof obj.requires_new_run === "boolean"
      ? { requires_new_run: obj.requires_new_run }
      : {}),
    ...("option_id" in obj ? { option_id: readString(obj, "option_id") } : {}),
    ...(typeof obj.replayed === "boolean" ? { replayed: obj.replayed } : {}),
    ...(typeof obj.decision === "boolean" ? { decision: obj.decision } : {}),
    ...(readString(obj, "job_id") ? { job_id: readString(obj, "job_id") ?? undefined } : {}),
    ...("rerun_job" in obj ? { rerun_job: parseJob(obj.rerun_job) } : {}),
    ...("rerun_error" in obj ? { rerun_error: parseRerunError(obj.rerun_error) } : {}),
    ...("cli" in obj ? { cli: readString(obj, "cli") } : {}),
  };
}

function safeJobLogFallback(jobId: string): string {
  const cleaned = jobId.replace(/[^A-Za-z0-9._-]+/g, "_").replace(/^[._-]+|[._-]+$/g, "");
  const candidate = cleaned ? (cleaned.endsWith(".log") ? cleaned : `${cleaned}.log`) : "job.log";
  return isSafeDownloadFilename(candidate) ? candidate : "job.log";
}

/** 鉴权下载脱敏日志（GET /api/projects/{name}/jobs/{job_id}/logs/download）。 */
export async function downloadJobLog(
  name: string,
  jobId: string,
  token: string,
): Promise<string> {
  return downloadBlob(
    `/projects/${encodeURIComponent(name)}/jobs/${encodeURIComponent(jobId)}/logs/download`,
    token,
    safeJobLogFallback(jobId),
  );
}

function parseDeployChecksValue(value: unknown): DeployCheck[] | null {
  if (!Array.isArray(value)) return null;
  return value.flatMap((item) => {
    const row = asObject(item);
    const code = row ? readString(row, "code") : null;
    if (!row || code === null) return [];
    return [
      {
        code,
        ok: typeof row.ok === "boolean" ? row.ok : null,
        message: readString(row, "message") ?? "",
      },
    ];
  });
}

function parsePipelineRecord(value: unknown): PipelineRecord | null {
  const obj = asObject(value);
  const id = obj ? readString(obj, "id") : null;
  if (!obj || id === null) return null;
  const stepsObj = readObject(obj, "steps") ?? {};
  const steps: Record<string, string> = {};
  for (const [key, entry] of Object.entries(stepsObj)) {
    if (typeof entry === "string") steps[key] = entry;
  }
  return {
    id,
    project: readString(obj, "project") ?? "",
    target: readString(obj, "target") ?? "local",
    mode: readString(obj, "mode") ?? "build",
    status: readString(obj, "status") ?? "queued",
    current_step: readString(obj, "current_step"),
    step_state: readString(obj, "step_state") ?? undefined,
    steps,
    build_job_id: readString(obj, "build_job_id"),
    train_job_id: readString(obj, "train_job_id"),
    status_message: readString(obj, "status_message"),
    error_code: readNumber(obj, "error_code"),
    error_detail: readString(obj, "error_detail"),
    error_hint: readString(obj, "error_hint"),
    deploy_checks: parseDeployChecksValue(obj.deploy_checks),
    claim_owner: readString(obj, "claim_owner"),
    claim_until: readString(obj, "claim_until"),
    created_at: readString(obj, "created_at") ?? "",
    updated_at: readString(obj, "updated_at") ?? "",
    finished_at: readString(obj, "finished_at"),
  };
}

/** 发起持久化自动流水线（POST /api/projects/{name}/pipelines）。 */
export async function startPipeline(
  name: string,
  payload: StartPipelinePayload,
  token: string,
  idempotencyKey?: string,
): Promise<PipelineRecord> {
  const body = await postJson(
    `/projects/${encodeURIComponent(name)}/pipelines`,
    token,
    payload,
    idempotencyKey,
  );
  const obj = asObject(body);
  const record = parsePipelineRecord(obj ? obj.pipeline : null);
  if (!record) throw new Error("创建流水线响应不合法");
  return record;
}

/** 查询工程下的持久化自动流水线列表（最新在前）。 */
export async function fetchPipelines(name: string, token: string): Promise<PipelineRecord[]> {
  const body = await getJson(`/projects/${encodeURIComponent(name)}/pipelines`, token);
  const obj = asObject(body);
  if (!obj) return [];
  return readArray(obj, "pipelines")
    .map(parsePipelineRecord)
    .filter((item): item is PipelineRecord => item !== null);
}

/** 取消持久化自动流水线（R1：仅更新状态与释放租约，绝不停止后台已在跑任务）。 */
export async function cancelPipeline(
  name: string,
  pipelineId: string,
  token: string,
  idempotencyKey?: string,
): Promise<PipelineRecord> {
  const body = await postJson(
    `/projects/${encodeURIComponent(name)}/pipelines/${encodeURIComponent(pipelineId)}/cancel`,
    token,
    undefined,
    idempotencyKey,
  );
  const obj = asObject(body);
  const record = parsePipelineRecord(obj ? obj.pipeline : null);
  if (!record) throw new Error("取消流水线响应不合法");
  return record;
}

