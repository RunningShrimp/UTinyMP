import type { Point } from "./chart";

const BASE = "/api";

// 列表翻页上限：后端游标异常时前端不能无限拉下去。
const MAX_LIST_PAGES = 20;

export class ApiError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.status = status;
    this.name = "ApiError";
  }
}

export type JsonObject = Record<string, unknown>;

function asObject(value: unknown): JsonObject | null {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return null;
  return value as JsonObject;
}

function readString(source: JsonObject, key: string): string | null {
  const value = source[key];
  return typeof value === "string" ? value : null;
}

function readNumber(source: JsonObject, key: string): number | null {
  const value = source[key];
  return typeof value === "number" ? value : null;
}

function readObject(source: JsonObject, key: string): JsonObject | null {
  return asObject(source[key]);
}

function readArray(source: JsonObject, key: string): unknown[] {
  const value = source[key];
  return Array.isArray(value) ? value : [];
}

/** RFC 9457 Problem Details；老接口只回 {detail} 时按同样方式兜底。 */
export type ProblemDetails = {
  type: string | null;
  title: string | null;
  status: number | null;
  detail: string | null;
  instance: string | null;
};

export function parseProblem(value: unknown): ProblemDetails | null {
  const obj = asObject(value);
  if (!obj) return null;
  return {
    type: readString(obj, "type"),
    title: readString(obj, "title"),
    status: readNumber(obj, "status"),
    detail: readString(obj, "detail"),
    instance: readString(obj, "instance"),
  };
}

export type Health = {
  ok: boolean;
  version: string;
  root: string | null;
};

function parseHealth(value: unknown): Health | null {
  const obj = asObject(value);
  if (!obj) return null;
  return {
    ok: obj.ok === true,
    version: readString(obj, "version") ?? "",
    root: readString(obj, "root"),
  };
}

export type SpecError = {
  loc: string;
  message: string;
};

export type ProjectSummary = {
  name: string;
  valid: boolean;
  version: string | null;
  goal: string | null;
  error_count: number;
};

function parseSummary(value: unknown): ProjectSummary | null {
  const obj = asObject(value);
  if (!obj) return null;
  const name = readString(obj, "name");
  if (name === null) return null;
  return {
    name,
    valid: obj.valid === true,
    version: readString(obj, "version"),
    goal: readString(obj, "goal"),
    error_count: readNumber(obj, "error_count") ?? 0,
  };
}

export type TrainingStep = {
  task: string;
  method: string;
  backend: string;
};

export type PipelineStep = {
  id: string;
  params: JsonObject | null;
};

export type Spec = {
  apiVersion: string;
  metadata: { name: string; version: string; goal: string | null };
  model: { id: string };
  training: { steps: TrainingStep[] };
  data: { pipeline: PipelineStep[] };
};

export type ProjectAction = {
  id: string;
  cli: string;
};

export type ProjectDetail = {
  name: string;
  valid: boolean;
  errors: SpecError[];
  spec: Spec | null;
  actions: ProjectAction[];
};

function parseTrainingStep(value: unknown): TrainingStep | null {
  const obj = asObject(value);
  if (!obj) return null;
  const task = readString(obj, "task");
  const method = readString(obj, "method");
  const backend = readString(obj, "backend");
  if (task === null || method === null || backend === null) return null;
  return { task, method, backend };
}

function parsePipelineStep(value: unknown): PipelineStep | null {
  const obj = asObject(value);
  if (!obj) return null;
  const id = readString(obj, "id");
  if (id === null) return null;
  return { id, params: readObject(obj, "params") };
}

function parseSpec(value: unknown): Spec | null {
  const obj = asObject(value);
  if (!obj) return null;
  const metadata = readObject(obj, "metadata");
  const model = readObject(obj, "model");
  const training = readObject(obj, "training");
  const data = readObject(obj, "data");
  if (!metadata || !model || !training || !data) return null;
  const steps = readArray(training, "steps")
    .map(parseTrainingStep)
    .filter((step): step is TrainingStep => step !== null);
  const pipeline = readArray(data, "pipeline")
    .map(parsePipelineStep)
    .filter((step): step is PipelineStep => step !== null);
  return {
    apiVersion: readString(obj, "apiVersion") ?? "",
    metadata: {
      name: readString(metadata, "name") ?? "",
      version: readString(metadata, "version") ?? "",
      goal: readString(metadata, "goal"),
    },
    model: { id: readString(model, "id") ?? "" },
    training: { steps },
    data: { pipeline },
  };
}

function parseDetail(value: unknown): ProjectDetail | null {
  const obj = asObject(value);
  if (!obj) return null;
  const name = readString(obj, "name");
  if (name === null) return null;
  const errors = readArray(obj, "errors")
    .map((item): SpecError | null => {
      const error = asObject(item);
      if (!error) return null;
      const loc = readString(error, "loc");
      const message = readString(error, "message");
      if (loc === null || message === null) return null;
      return { loc, message };
    })
    .filter((error): error is SpecError => error !== null);
  const actions = readArray(obj, "actions")
    .map((item): ProjectAction | null => {
      const action = asObject(item);
      if (!action) return null;
      const id = readString(action, "id");
      const cli = readString(action, "cli");
      if (id === null || cli === null) return null;
      return { id, cli };
    })
    .filter((action): action is ProjectAction => action !== null);
  return {
    name,
    valid: obj.valid === true,
    errors,
    spec: parseSpec(obj.spec),
    actions,
  };
}

export type Metrics = {
  phase: string | null;
  steps: number | null;
  loss: number | null;
  learning_rate: number | null;
  epoch: number | null;
  vram_mib: number | null;
  elapsed_s: number | null;
  eta_s: number | null;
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

function parseJob(value: unknown): Job | null {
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

function authHeaders(token: string): HeadersInit {
  return token ? { Authorization: `Bearer ${token}` } : {};
}

async function readJson(response: Response): Promise<unknown> {
  if (!response.ok) {
    let body: unknown = null;
    try {
      body = await response.json();
    } catch {
      body = null;
    }
    const problem = parseProblem(body);
    const detail = problem?.detail ?? problem?.title ?? response.statusText;
    throw new ApiError(response.status, detail ? `${response.status} ${detail}` : String(response.status));
  }
  return (await response.json()) as unknown;
}

async function getJson(path: string, token: string): Promise<unknown> {
  const response = await fetch(`${BASE}${path}`, { headers: authHeaders(token) });
  return readJson(response);
}

/** 写操作一律带 Idempotency-Key：重试不会多起一个训练。 */
function idempotencyKey(): string {
  const cryptoApi = globalThis.crypto;
  if (cryptoApi && typeof cryptoApi.randomUUID === "function") return cryptoApi.randomUUID();
  return `ft-${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

async function deleteJson(path: string, token: string): Promise<unknown> {
  const response = await fetch(`${BASE}${path}`, {
    method: "DELETE",
    headers: authHeaders(token),
  });
  return readJson(response);
}

async function postJson(path: string, token: string, body?: unknown): Promise<unknown> {
  const headers: Record<string, string> = {
    ...(authHeaders(token) as Record<string, string>),
    "Idempotency-Key": idempotencyKey(),
  };
  if (body !== undefined) headers["content-type"] = "application/json";
  const response = await fetch(`${BASE}${path}`, {
    method: "POST",
    headers,
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  return readJson(response);
}

export function fetchHealth(token: string): Promise<Health | null> {
  return getJson("/health", token).then(parseHealth);
}

export async function fetchProjects(token: string): Promise<ProjectSummary[]> {
  const collected: ProjectSummary[] = [];
  let cursor: string | null = null;
  for (let page = 0; page < MAX_LIST_PAGES; page += 1) {
    const query = new URLSearchParams({ limit: "100" });
    if (cursor) query.set("cursor", cursor);
    const body = await getJson(`/projects?${query.toString()}`, token);
    const obj = asObject(body);
    if (!obj) break;
    for (const item of readArray(obj, "projects")) {
      const summary = parseSummary(item);
      if (summary) collected.push(summary);
    }
    const next = readString(obj, "next_cursor");
    if (!next) break;
    cursor = next;
  }
  return collected;
}

export function fetchProject(name: string, token: string): Promise<ProjectDetail | null> {
  return getJson(`/projects/${encodeURIComponent(name)}`, token).then(parseDetail);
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
  if (!obj || !job) throw new ApiError(500, "启动响应不合法");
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

export type LogHandlers = {
  onText: (text: string) => void;
  onDone: (status: string) => void;
};

/** 解析一条 SSE 帧：只认 data 帧，ping 注释帧直接跳过。 */
function handleFrame(frame: string, handlers: LogHandlers): void {
  if (!frame.startsWith("data:")) return;
  const obj = asObject(JSON.parse(frame.slice(5).trim()) as unknown);
  if (!obj) return;
  const type = readString(obj, "type");
  if (type === "log") {
    const text = readString(obj, "text");
    if (text) handlers.onText(text);
  } else if (type === "done") {
    handlers.onDone(readString(obj, "status") ?? "unknown");
  }
}

/** SSE 日志：用 fetch 读流而不是 EventSource。
 *  EventSource 不能带 Authorization 头，token 只能进 URL，而 URL 会进浏览器历史与日志。
 */
export async function streamJobLogs(
  name: string,
  jobId: string,
  token: string,
  handlers: LogHandlers,
  signal?: AbortSignal,
): Promise<void> {
  const response = await fetch(
    `${BASE}/projects/${encodeURIComponent(name)}/jobs/${encodeURIComponent(jobId)}/logs`,
    { headers: authHeaders(token), signal },
  );
  if (!response.ok) {
    await readJson(response);
    return;
  }
  const body = response.body;
  if (!body) throw new ApiError(500, "浏览器不支持流式读取");
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let boundary = buffer.indexOf("\n\n");
    while (boundary >= 0) {
      const frame = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      handleFrame(frame, handlers);
      boundary = buffer.indexOf("\n\n");
    }
  }
}

export type DistillStatus = {
  samples: number;
  done: number;
  failed: number;
  cached: number;
  spend: number;
  currency: string;
  tokensIn: number;
  tokensOut: number;
  degraded: number;
  truncated: number;
  traceFile: string | null;
  cli: string | null;
};

export type DistillPlan = {
  samples: number;
  tokensIn: number;
  tokensOut: number;
  totalCost: number;
  currency: string;
  assumptions: string[];
  cli: string | null;
};

export type DistillTrace = {
  id: string;
  input: string;
  status: string;
  traceSource: string;
  tokensIn: number;
  tokensOut: number;
  cost: number;
  truncated: boolean;
  elapsedMs: number;
};

function parseDistillStatus(body: unknown): DistillStatus {
  const obj = asObject(body);
  return {
    samples: (obj && readNumber(obj, "samples")) ?? 0,
    done: (obj && readNumber(obj, "done")) ?? 0,
    failed: (obj && readNumber(obj, "failed")) ?? 0,
    cached: (obj && readNumber(obj, "cached")) ?? 0,
    spend: (obj && readNumber(obj, "spend")) ?? 0,
    currency: (obj && readString(obj, "currency")) ?? "",
    tokensIn: (obj && readNumber(obj, "tokens_in")) ?? 0,
    tokensOut: (obj && readNumber(obj, "tokens_out")) ?? 0,
    degraded: (obj && readNumber(obj, "degraded")) ?? 0,
    truncated: (obj && readNumber(obj, "truncated")) ?? 0,
    traceFile: obj ? readString(obj, "trace_file") : null,
    cli: obj ? readString(obj, "cli") : null,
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
  if (!obj) throw new ApiError(500, "预估响应不合法");
  return {
    samples: readNumber(obj, "samples") ?? 0,
    tokensIn: readNumber(obj, "tokens_in_per_sample") ?? 0,
    tokensOut: readNumber(obj, "tokens_out_per_sample") ?? 0,
    totalCost: readNumber(obj, "total_cost") ?? 0,
    currency: readString(obj, "currency") ?? "",
    assumptions: readArray(obj, "assumptions").map((item) => String(item)),
    cli: readString(obj, "cli"),
  };
}

export async function startDistill(
  name: string,
  token: string,
  limit: number | null,
): Promise<{ job: Job; cli: string | null }> {
  const body = await postJson(`/projects/${encodeURIComponent(name)}/distill/run`, token, {
    limit,
  });
  const obj = asObject(body);
  const job = obj ? parseJob(obj.job) : null;
  if (!obj || !job) throw new ApiError(500, "蒸馏启动响应不合法");
  return { job, cli: readString(obj, "cli") };
}

export async function fetchDistillTraces(
  name: string,
  token: string,
  source: string,
): Promise<DistillTrace[]> {
  const query = new URLSearchParams({ limit: "100" });
  if (source) query.set("source", source);
  const body = await getJson(
    `/projects/${encodeURIComponent(name)}/distill/traces?${query.toString()}`,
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
        cost: readNumber(row, "cost") ?? 0,
        truncated: row.truncated === true,
        elapsedMs: readNumber(row, "elapsed_ms") ?? 0,
      },
    ];
  });
}

// ---------------------------------------------------------------- 远程目标（M7 远程页）

export type Target = {
  alias: string;
  host: string;
  user: string;
  port: number;
  key: string | null;
  addedAt: string | null;
  version: string | null;
  unit: string | null;
  agentPort: number | null;
};

export type TargetProbe = {
  alias: string;
  host: string;
  system: string;
  python: string;
  gpu: string | null;
  agentDirExists: boolean;
  checkedAt: string;
};

export type TargetStatus = {
  alias: string;
  running: boolean;
  installed: boolean;
  pid: number;
  port: number;
  version: string | null;
  unit: string | null;
  state: string | null;
};

function parseTarget(value: unknown): Target | null {
  const obj = asObject(value);
  if (!obj) return null;
  const alias = readString(obj, "alias");
  const host = readString(obj, "host");
  if (!alias || !host) return null;
  return {
    alias,
    host,
    user: readString(obj, "user") ?? "",
    port: readNumber(obj, "port") ?? 22,
    key: readString(obj, "key"),
    addedAt: readString(obj, "added_at"),
    version: readString(obj, "version"),
    unit: readString(obj, "unit"),
    agentPort: readNumber(obj, "agent_port"),
  };
}

export async function fetchTargets(token: string): Promise<Target[]> {
  const body = await getJson("/targets", token);
  const obj = asObject(body);
  if (!obj) return [];
  return readArray(obj, "targets").flatMap((item) => {
    const target = parseTarget(item);
    return target ? [target] : [];
  });
}

export async function addTarget(
  token: string,
  payload: { alias: string; host: string; user: string; port: number },
): Promise<Target> {
  const body = await postJson("/targets", token, payload);
  const target = parseTarget(body);
  if (!target) throw new ApiError(500, "登记响应不合法");
  return target;
}

export async function removeTarget(token: string, alias: string): Promise<void> {
  await deleteJson(`/targets/${encodeURIComponent(alias)}`, token);
}

export async function testTarget(
  token: string,
  alias: string,
  acceptNewHostKey = false,
): Promise<TargetProbe> {
  const body = await postJson(`/targets/${encodeURIComponent(alias)}/test`, token, {
    accept_new_host_key: acceptNewHostKey,
  });
  const obj = asObject(body);
  if (!obj) throw new ApiError(500, "探测响应不合法");
  return {
    alias: readString(obj, "alias") ?? alias,
    host: readString(obj, "host") ?? "",
    system: readString(obj, "system") ?? "",
    python: readString(obj, "python") ?? "",
    gpu: readString(obj, "gpu"),
    agentDirExists: obj.agent_dir_exists === true,
    checkedAt: readString(obj, "checked_at") ?? "",
  };
}

export async function fetchTargetStatus(token: string, alias: string): Promise<TargetStatus> {
  const body = await getJson(`/targets/${encodeURIComponent(alias)}/status`, token);
  const obj = asObject(body);
  if (!obj) throw new ApiError(500, "状态响应不合法");
  return {
    alias: readString(obj, "alias") ?? alias,
    running: obj.running === true,
    installed: obj.installed !== false,
    pid: readNumber(obj, "pid") ?? 0,
    port: readNumber(obj, "port") ?? 0,
    version: readString(obj, "version"),
    unit: readString(obj, "unit"),
    state: readString(obj, "state"),
  };
}

export type DeployResult = {
  alias: string;
  status: string;
  action: string;
  pid: number | null;
  port: number | null;
  unit: string | null;
};

export async function deployTarget(
  token: string,
  alias: string,
  options: { python: string | null; unit: string; force: boolean },
): Promise<DeployResult> {
  const body = await postJson(`/targets/${encodeURIComponent(alias)}/deploy`, token, {
    python: options.python,
    unit: options.unit,
    force: options.force,
  });
  const obj = asObject(body);
  if (!obj) throw new ApiError(500, "部署响应不合法");
  return {
    alias: readString(obj, "alias") ?? alias,
    status: readString(obj, "status") ?? "",
    action: readString(obj, "action") ?? "",
    pid: readNumber(obj, "pid"),
    port: readNumber(obj, "port"),
    unit: readString(obj, "unit"),
  };
}
