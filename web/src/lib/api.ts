import type { Point } from "./chart";
import type { DataTemplateFormat } from "./m1c_helpers";

export const BASE = "/api";

// 列表翻页上限：后端游标异常时前端不能无限拉下去。
const MAX_LIST_PAGES = 20;

// 后端公共退出码（ADR-0021）：前端按码给出明确引导，不靠中文子串猜。
export const EXIT_CODE_APPROVAL = 6;
export const EXIT_CODE_LEAK = 11;
export const EXIT_CODE_CONCURRENT = 17;

export class ApiError extends Error {
  readonly status: number;
  /** Problem Details 的 detail 原文；不要带状态码前缀，界面自己决定怎么显示。 */
  readonly detail: string;
  /** Problem Details 的 type（如 urn:ftflow:error:host-key-unconfirmed）；老接口没有时为 null。 */
  readonly type: string | null;
  /** 后端附加的操作提示；界面直接展示，不再自己写一份。 */
  readonly hint: string | null;
  /** 服务端领域退出码（ADR-0021/0022，如 11=数据泄漏、17=并发占卡）；缺失时为 null。 */
  readonly code: number | null;
  /** Problem Details 扩展字段（如 409 漂移冲突中的 hand_edited_files / drifts）。 */
  readonly extra: JsonObject | null;

  constructor(
    status: number,
    detail: string,
    type: string | null = null,
    hint: string | null = null,
    code: number | null = null,
    extra: JsonObject | null = null,
  ) {
    super(detail);
    this.status = status;
    this.detail = detail;
    this.type = type;
    this.hint = hint;
    this.code = code;
    this.extra = extra;
    this.name = "ApiError";
  }
}

export type JsonObject = Record<string, unknown>;

/** 统一错误文案：ApiError 带状态码、Problem detail 与后端 hint，其余取 message。 */
export function errorText(error: unknown): string {
  if (error instanceof ApiError) {
    const text = `${error.status} ${error.detail}`;
    return error.hint ? `${text}\n提示：${error.hint}` : text;
  }
  return error instanceof Error ? error.message : String(error);
}

export function asObject(value: unknown): JsonObject | null {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return null;
  return value as JsonObject;
}

export function readString(source: JsonObject, key: string): string | null {
  const value = source[key];
  return typeof value === "string" ? value : null;
}

export function readNumber(source: JsonObject, key: string): number | null {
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
type ProblemDetails = {
  type: string | null;
  title: string | null;
  status: number | null;
  detail: string | null;
  instance: string | null;
  hint?: string | null;
  code?: number | null;
};

function parseProblem(value: unknown): ProblemDetails | null {
  const obj = asObject(value);
  if (!obj) return null;
  return {
    type: readString(obj, "type"),
    title: readString(obj, "title"),
    status: readNumber(obj, "status"),
    detail: readString(obj, "detail"),
    instance: readString(obj, "instance"),
    hint: readString(obj, "hint"),
    code: readNumber(obj, "code"),
  };
}

export type Health = {
  ok: boolean;
  version: string;
  root: string | null;
  auth_required?: boolean;
};

function parseHealth(value: unknown): Health | null {
  const obj = asObject(value);
  if (!obj) return null;
  return {
    ok: obj.ok === true,
    version: readString(obj, "version") ?? "",
    root: readString(obj, "root"),
    ...(typeof obj.auth_required === "boolean"
      ? { auth_required: obj.auth_required }
      : {}),
  };
}

export type SpecError = {
  loc: string;
  message: string;
};

export type ProjectSummary = {
  name: string;
  display_name?: string | null;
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
    display_name: readString(obj, "display_name"),
    valid: obj.valid === true,
    version: readString(obj, "version"),
    goal: readString(obj, "goal"),
    error_count: readNumber(obj, "error_count") ?? 0,
  };
}

export type LoraSpec = {
  rank: number;
  alpha: number;
  target_modules: string;
};

export type TrainingStep = {
  task: string;
  method: string;
  backend: string;
  precision?: string | null;
  lora?: LoraSpec | null;
};

export type TrainingSpec = {
  steps: TrainingStep[];
  hyperparameters: JsonObject | null;
  backend_options: JsonObject | null;
  efficiency?: Record<string, boolean | null> | null;
  target?: string | null;
};

export type RuntimeSpec = {
  mode?: string;
  engine?: string;
  image?: string | null;
  gpu?: string;
};

export type PipelineStep = {
  id: string;
  params: JsonObject | null;
};

// task.brief（ADR-0015）：旧工程没有 task 段，brief 为 null 属正常形态。
export type AcceptanceItem = {
  criterion: string;
  how_to_verify: string;
};

export type TaskBrief = {
  background: string | null;
  goal: string | null;
  non_goals: string[];
  acceptance: AcceptanceItem[];
};

export type Spec = {
  apiVersion: string;
  metadata: { name: string; display_name?: string | null; version: string; goal: string | null };
  model: { id: string; source?: string };
  training: TrainingSpec;
  data: { pipeline: PipelineStep[] };
  evaluation: { metrics: string[] } | null;
  task: { brief: TaskBrief | null };
  runtime?: RuntimeSpec | null;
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

function parseLoraSpec(value: unknown): LoraSpec | null {
  const obj = asObject(value);
  if (!obj) return null;
  const rank = readNumber(obj, "rank");
  const alpha = readNumber(obj, "alpha");
  const targetModules = readString(obj, "target_modules");
  if (rank === null || alpha === null || targetModules === null) return null;
  return { rank, alpha, target_modules: targetModules };
}

function parseTrainingStep(value: unknown): TrainingStep | null {
  const obj = asObject(value);
  if (!obj) return null;
  const task = readString(obj, "task");
  const method = readString(obj, "method");
  const backend = readString(obj, "backend");
  if (task === null || method === null || backend === null) return null;
  return {
    task,
    method,
    backend,
    precision: readString(obj, "precision"),
    lora: parseLoraSpec(obj.lora),
  };
}

function parseSpecEfficiency(value: unknown): Record<string, boolean | null> | null {
  const obj = asObject(value);
  if (!obj) return null;
  const result: Record<string, boolean | null> = {};
  for (const [key, entry] of Object.entries(obj)) {
    if (typeof entry === "boolean" || entry === null) {
      result[key] = entry;
    }
  }
  return result;
}

function parseRuntimeSpec(value: unknown): RuntimeSpec | null {
  const obj = asObject(value);
  if (!obj) return null;
  return {
    mode: readString(obj, "mode") ?? undefined,
    engine: readString(obj, "engine") ?? undefined,
    image: readString(obj, "image"),
    gpu: readString(obj, "gpu") ?? undefined,
  };
}

function parsePipelineStep(value: unknown): PipelineStep | null {
  const obj = asObject(value);
  if (!obj) return null;
  const id = readString(obj, "id");
  if (id === null) return null;
  return { id, params: readObject(obj, "params") };
}

function parseAcceptanceItem(value: unknown): AcceptanceItem | null {
  const obj = asObject(value);
  if (!obj) return null;
  const criterion = readString(obj, "criterion");
  const howToVerify = readString(obj, "how_to_verify");
  if (criterion === null || howToVerify === null) return null;
  return { criterion, how_to_verify: howToVerify };
}

function parseTaskBrief(value: unknown): TaskBrief | null {
  const obj = asObject(value);
  if (!obj) return null;
  return {
    background: readString(obj, "background"),
    goal: readString(obj, "goal"),
    non_goals: readArray(obj, "non_goals").filter(
      (item): item is string => typeof item === "string",
    ),
    acceptance: readArray(obj, "acceptance")
      .map(parseAcceptanceItem)
      .filter((item): item is AcceptanceItem => item !== null),
  };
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
  const task = readObject(obj, "task");
  const evaluation = readObject(obj, "evaluation");
  return {
    apiVersion: readString(obj, "apiVersion") ?? "",
    metadata: {
      name: readString(metadata, "name") ?? "",
      display_name: readString(metadata, "display_name"),
      version: readString(metadata, "version") ?? "",
      goal: readString(metadata, "goal"),
    },
    model: {
      id: readString(model, "id") ?? "",
      ...(readString(model, "source") ? { source: readString(model, "source") ?? undefined } : {}),
    },
    training: {
      steps,
      hyperparameters: readObject(training, "hyperparameters"),
      backend_options: readObject(training, "backend_options"),
      efficiency: parseSpecEfficiency(training.efficiency),
      target: readString(training, "target"),
    },
    data: { pipeline },
    evaluation: evaluation
      ? {
          metrics: readArray(evaluation, "metrics").filter(
            (item): item is string => typeof item === "string",
          ),
        }
      : null,
    task: { brief: task ? parseTaskBrief(task.brief) : null },
    runtime: parseRuntimeSpec(obj.runtime),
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

export function authHeaders(token: string): Record<string, string> {
  return token ? { Authorization: `Bearer ${token}` } : {};
}

async function throwFromResponse(response: Response): Promise<never> {
  let body: unknown = null;
  try {
    body = await response.json();
  } catch {
    body = null;
  }
  const problem = parseProblem(body);
  const fallbackDetail =
    response.status === 413
      ? "文件体积超过上限（最大 100 MiB）"
      : response.statusText || "请求失败";
  const detail = problem?.detail ?? problem?.title ?? fallbackDetail;
  throw new ApiError(
    response.status,
    detail || "请求失败",
    problem?.type ?? null,
    problem?.hint ?? null,
    problem?.code ?? null,
    asObject(body),
  );
}

async function readJson(response: Response): Promise<unknown> {
  if (!response.ok) {
    await throwFromResponse(response);
  }
  return (await response.json()) as unknown;
}

async function getJson(path: string, token: string): Promise<unknown> {
  const response = await fetch(`${BASE}${path}`, { headers: authHeaders(token) });
  return readJson(response);
}

/** 写操作一律带 Idempotency-Key：重试不会多起一个训练。
 *  既有页面用缺省生成；会话域（conversations/messages/approvals）由调用方显式传键。 */
export function newIdempotencyKey(): string {
  const cryptoApi = globalThis.crypto;
  if (cryptoApi && typeof cryptoApi.randomUUID === "function") return cryptoApi.randomUUID();
  return `ft-${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

async function sendJson(
  method: "POST" | "PUT" | "PATCH" | "DELETE",
  path: string,
  token: string,
  body?: unknown,
  key?: string,
): Promise<unknown> {
  const headers: Record<string, string> = {
    ...authHeaders(token),
    "Idempotency-Key": key || newIdempotencyKey(),
  };
  if (body !== undefined) headers["content-type"] = "application/json";
  const response = await fetch(`${BASE}${path}`, {
    method,
    headers,
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  return readJson(response);
}

async function deleteJson(
  path: string,
  token: string,
  body?: unknown,
  key?: string,
): Promise<unknown> {
  return sendJson("DELETE", path, token, body, key);
}

async function postJson(
  path: string,
  token: string,
  body?: unknown,
  key?: string,
): Promise<unknown> {
  return sendJson("POST", path, token, body, key);
}

async function putJson(
  path: string,
  token: string,
  body?: unknown,
  key?: string,
): Promise<unknown> {
  return sendJson("PUT", path, token, body, key);
}

async function patchJson(
  path: string,
  token: string,
  body?: unknown,
  key?: string,
): Promise<unknown> {
  return sendJson("PATCH", path, token, body, key);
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
    profile: obj ? readObject(obj, "profile") : null,
    import_report: obj ? readObject(obj, "import_report") : null,
    data_quality: obj ? readObject(obj, "data_quality") : null,
    rejects_count: obj ? (readNumber(obj, "rejects_count") ?? 0) : 0,
    readiness: obj ? parseReadiness(obj.readiness) : null,
  };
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
  const response = await fetch(`${BASE}/projects/${encodeURIComponent(name)}/deploy`, {
    method: "POST",
    headers: {
      ...authHeaders(token),
      "content-type": "application/json",
      "Idempotency-Key": newIdempotencyKey(),
    },
    body: JSON.stringify({ target }),
  });
  // 不用 readJson：它对非 2xx 抛 ApiError，会把 422 的 checks[] 丢掉——
  // 这里 422 是预期分支（预检清单要渲染），手工解析响应体。
  let payload: unknown = null;
  try {
    payload = await response.json();
  } catch {
    payload = null;
  }
  const obj = asObject(payload);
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
  if (response.status === 202) {
    const jobId = obj ? readString(obj, "job_id") : null;
    if (!obj || jobId === null) throw new Error("部署响应不合法");
    return {
      accepted: true,
      jobId,
      replayed: obj.replayed === true,
      preflight: parseChecks(obj.preflight ? { checks: obj.preflight } : null),
      cli: readString(obj, "cli"),
    };
  }
  return {
    accepted: false,
    status: response.status,
    detail: obj ? (readString(obj, "detail") ?? `部署失败（${response.status}）`) : `部署失败（${response.status}）`,
    checks: parseChecks(obj),
    hint: obj ? readString(obj, "hint") : null,
    code: obj ? readNumber(obj, "code") : null,
  };
}

// --------------------------------------------------------------- 选型（11a）
//
// GET /projects/{name}/recommend 的响应形状（00-overview §4.3、03-selector §5）：
// choices 为空表示没有可行组合；unsupported 非空表示 task 本版不支持；
// spec_diff 只在 applied=true 时有值（判别 union 用 applied 收窄）。

export type RecommendEfficiency = {
  liger: boolean;
  flash_attn: boolean;
  packing: boolean;
  offload_optimizer: boolean;
};

export type RecommendHyperparams = {
  rank: number | null;
  alpha: number | null;
  lr: number;
  epochs: number;
  cutoff_len: number;
  bs: number;
  grad_accum: number;
  scheduler: string;
  warmup_ratio: number;
  efficiency: RecommendEfficiency;
};

export type RecommendChoice = {
  model: string;
  method: string;
  precision: string;
  vram_est_gb: number;
  formula: string;
  rule_id: string;
  basis: string;
  reasons: string[];
  hyperparams: RecommendHyperparams;
};

export type RecommendNote = {
  rule_id: string;
  basis: string;
  message: string;
  model: string | null;
  method: string | null;
  vram_est_gb: number | null;
  formula: string | null;
};

export type SpecDiffChange = {
  loc: string;
  old: unknown;
  new: unknown;
  changed: boolean;
};

export type SpecDiff = {
  path: string;
  changes: SpecDiffChange[];
};

export type HardwareProfile = {
  target: string;
  accelerator: "cuda" | "mps" | "cpu";
  gpu_name: string | null;
  gpu_count: number;
  vram_total_mib: number | null;
  compute_capability: number | null;
  bf16_supported: boolean;
  driver_version: string | null;
  cuda_version: string | null;
  memory_gb: number | null;
  disk_free_gb: number | null;
  arch: "x86_64" | "arm64" | "unknown";
  collected_at: string;
  stale: boolean;
};

export type RecommendPreset = {
  id: string;
  label: string;
  description: string;
  model: string;
  method: string;
  precision: string;
  estimated_minutes: number;
  patch: JsonObject;
};

export type RecommendResult = {
  project: string;
  target: string;
  choices: RecommendChoice[];
  warnings: RecommendNote[];
  alternatives: RecommendNote[];
  unsupported: RecommendNote[];
  hardware?: HardwareProfile | null;
  budget_gb?: number | null;
  sample_count?: number | null;
  explanation?: string | null;
  estimated_minutes?: number | null;
  presets?: RecommendPreset[];
  cached_models?: string[];
} & (
  | { applied: false; spec_diff: null }
  | { applied: true; spec_diff: SpecDiff | null }
);

function parseEfficiency(value: unknown): RecommendEfficiency {
  const obj = asObject(value);
  const bool = (key: string): boolean => obj?.[key] === true;
  return {
    liger: bool("liger"),
    flash_attn: bool("flash_attn"),
    packing: bool("packing"),
    offload_optimizer: bool("offload_optimizer"),
  };
}

function parseHyperparams(value: unknown): RecommendHyperparams {
  const obj = asObject(value) ?? {};
  const efficiency = readObject(obj, "efficiency");
  return {
    rank: readNumber(obj, "rank"),
    alpha: readNumber(obj, "alpha"),
    lr: readNumber(obj, "lr") ?? 0,
    epochs: readNumber(obj, "epochs") ?? 0,
    cutoff_len: readNumber(obj, "cutoff_len") ?? 0,
    bs: readNumber(obj, "bs") ?? 0,
    grad_accum: readNumber(obj, "grad_accum") ?? 0,
    scheduler: readString(obj, "scheduler") ?? "",
    warmup_ratio: readNumber(obj, "warmup_ratio") ?? 0,
    efficiency: parseEfficiency(efficiency),
  };
}

function parseRecommendChoice(value: unknown): RecommendChoice | null {
  const obj = asObject(value);
  const model = obj ? readString(obj, "model") : null;
  const method = obj ? readString(obj, "method") : null;
  if (!obj || model === null || method === null) return null;
  return {
    model,
    method,
    precision: readString(obj, "precision") ?? "",
    vram_est_gb: readNumber(obj, "vram_est_gb") ?? 0,
    formula: readString(obj, "formula") ?? "",
    rule_id: readString(obj, "rule_id") ?? "",
    basis: readString(obj, "basis") ?? "",
    reasons: readArray(obj, "reasons").filter(
      (item): item is string => typeof item === "string",
    ),
    hyperparams: parseHyperparams(obj.hyperparams),
  };
}

function parseRecommendNote(value: unknown): RecommendNote | null {
  const obj = asObject(value);
  const message = obj ? readString(obj, "message") : null;
  if (!obj || message === null) return null;
  return {
    rule_id: readString(obj, "rule_id") ?? "",
    basis: readString(obj, "basis") ?? "",
    message,
    model: readString(obj, "model"),
    method: readString(obj, "method"),
    vram_est_gb: readNumber(obj, "vram_est_gb"),
    formula: readString(obj, "formula"),
  };
}

function parseNotes(value: unknown): RecommendNote[] {
  if (!Array.isArray(value)) return [];
  return value
    .map(parseRecommendNote)
    .filter((note): note is RecommendNote => note !== null);
}

function parseSpecDiff(value: unknown): SpecDiff | null {
  const obj = asObject(value);
  if (!obj) return null;
  const changes = readArray(obj, "changes")
    .map((item): SpecDiffChange | null => {
      const change = asObject(item);
      const loc = change ? readString(change, "loc") : null;
      if (!change || loc === null) return null;
      return {
        loc,
        old: change.old ?? null,
        new: change.new ?? null,
        changed: change.changed === true,
      };
    })
    .filter((change): change is SpecDiffChange => change !== null);
  return { path: readString(obj, "path") ?? "", changes };
}

function parseHardwareProfile(value: unknown): HardwareProfile | null {
  const obj = asObject(value);
  if (!obj) return null;
  const accelRaw = readString(obj, "accelerator");
  const accelerator: HardwareProfile["accelerator"] =
    accelRaw === "cuda" || accelRaw === "mps" || accelRaw === "cpu" ? accelRaw : "cpu";
  const archRaw = readString(obj, "arch");
  const arch: HardwareProfile["arch"] =
    archRaw === "x86_64" || archRaw === "arm64" ? archRaw : "unknown";
  return {
    target: readString(obj, "target") ?? "local",
    accelerator,
    gpu_name: readString(obj, "gpu_name"),
    gpu_count: readNumber(obj, "gpu_count") ?? 1,
    vram_total_mib: readNumber(obj, "vram_total_mib"),
    compute_capability: readNumber(obj, "compute_capability"),
    bf16_supported: obj.bf16_supported === true,
    driver_version: readString(obj, "driver_version"),
    cuda_version: readString(obj, "cuda_version"),
    memory_gb: readNumber(obj, "memory_gb"),
    disk_free_gb: readNumber(obj, "disk_free_gb"),
    arch,
    collected_at: readString(obj, "collected_at") ?? "",
    stale: obj.stale === true,
  };
}

function parseRecommendPreset(value: unknown): RecommendPreset | null {
  const obj = asObject(value);
  const id = obj ? readString(obj, "id") : null;
  if (!obj || id === null) return null;
  return {
    id,
    label: readString(obj, "label") ?? id,
    description: readString(obj, "description") ?? "",
    model: readString(obj, "model") ?? "",
    method: readString(obj, "method") ?? "",
    precision: readString(obj, "precision") ?? "",
    estimated_minutes: readNumber(obj, "estimated_minutes") ?? 0,
    patch: readObject(obj, "patch") ?? {},
  };
}

function parseRecommend(value: unknown, apply: boolean): RecommendResult | null {
  const obj = asObject(value);
  const project = obj ? readString(obj, "project") : null;
  if (!obj || project === null) return null;
  const choices = readArray(obj, "choices")
    .map(parseRecommendChoice)
    .filter((choice): choice is RecommendChoice => choice !== null);
  const presets = Array.isArray(obj.presets)
    ? obj.presets
        .map(parseRecommendPreset)
        .filter((item): item is RecommendPreset => item !== null)
    : undefined;
  const cachedModels = Array.isArray(obj.cached_models) ? stringRows(obj, "cached_models") : undefined;
  const base = {
    project,
    target: readString(obj, "target") ?? "local",
    choices,
    warnings: parseNotes(obj.warnings),
    alternatives: parseNotes(obj.alternatives),
    unsupported: parseNotes(obj.unsupported),
    ...("hardware" in obj ? { hardware: parseHardwareProfile(obj.hardware) } : {}),
    ...("budget_gb" in obj ? { budget_gb: readNumber(obj, "budget_gb") } : {}),
    ...("sample_count" in obj ? { sample_count: readNumber(obj, "sample_count") } : {}),
    ...("explanation" in obj ? { explanation: readString(obj, "explanation") } : {}),
    ...("estimated_minutes" in obj ? { estimated_minutes: readNumber(obj, "estimated_minutes") } : {}),
    ...(presets !== undefined ? { presets } : {}),
    ...(cachedModels !== undefined ? { cached_models: cachedModels } : {}),
  };
  // 判别 union 收窄：dry-run 恒无 diff；apply 的 diff 可为 null（无变化）。
  return apply
    ? { ...base, applied: true, spec_diff: parseSpecDiff(obj.spec_diff) }
    : { ...base, applied: false, spec_diff: null };
}

/** 硬件感知选型（03-selector §5）：GET 只出 dry-run 推荐卡，不改 Spec。 */
export async function getRecommend(
  token: string,
  name: string,
  target?: string,
): Promise<RecommendResult> {
  const params = new URLSearchParams();
  if (target) params.set("target", target);
  const query = params.toString();
  const body = await getJson(
    `/projects/${encodeURIComponent(name)}/recommend${query ? `?${query}` : ""}`,
    token,
  );
  const parsed = parseRecommend(body, false);
  if (!parsed) throw new Error("推荐响应不合法");
  return parsed;
}

/** 应用主推荐（POST /recommend/apply）：写口带 Idempotency-Key，返回 spec_diff。 */
export async function applyRecommend(
  token: string,
  name: string,
  target?: string,
): Promise<RecommendResult> {
  const params = new URLSearchParams();
  if (target) params.set("target", target);
  const query = params.toString();
  const body = await postJson(
    `/projects/${encodeURIComponent(name)}/recommend/apply${query ? `?${query}` : ""}`,
    token,
  );
  const parsed = parseRecommend(body, true);
  if (!parsed) throw new Error("推荐响应不合法");
  return parsed;
}

export type LogHandlers = {
  onText: (text: string) => void;
  onDone: (status: string) => void;
  /** 服务端流内异常：连接不会无声死掉，界面必须把原因说出来。 */
  onError?: (message: string) => void;
  /** 服务端提示（如日志被截断、从头跟随）：调用方应重置已收文本。 */
  onNote?: (message: string) => void;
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
  } else if (type === "error") {
    handlers.onError?.(readString(obj, "message") ?? "日志流异常");
  } else if (type === "note") {
    handlers.onNote?.(readString(obj, "message") ?? "");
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
  if (!body) throw new Error("浏览器不支持流式读取");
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
  if (!obj) throw new Error("预估响应不合法");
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
  if (!obj || !job) throw new Error("蒸馏启动响应不合法");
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
  if (!target) throw new Error("登记响应不合法");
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
  if (!obj) throw new Error("探测响应不合法");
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
  if (!obj) throw new Error("状态响应不合法");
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
  if (!obj) throw new Error("部署响应不合法");
  return {
    alias: readString(obj, "alias") ?? alias,
    status: readString(obj, "status") ?? "",
    action: readString(obj, "action") ?? "",
    pid: readNumber(obj, "pid"),
    port: readNumber(obj, "port"),
    unit: readString(obj, "unit"),
  };
}

// ---------------------------------------------------------------- 会话域（chat，T-M1-17/18）
//
// 契约源：src/ftflow/api/app.py 五条路由 + core/chat.py 消息协议对象
// （docs/design/agent-workflow/09-contracts.md §2/§5 为对照稿）。
// 字段名保持线上形状（snake_case），与 Job 同一口径。

export type ChatDecision = "approve" | "reject";

export type ConversationBrief = TaskBrief;

export type Conversation = {
  id: string;
  title: string;
  state: string;
  stage: string;
  project: string | null;
  job_id: string | null;
  brief: ConversationBrief | null;
  created_at: string;
  updated_at: string;
};

export type ChatTextContent = { text: string };

export type ChatToolCallContent = {
  call_id: string;
  name: string;
  params: JsonObject;
};

export type ChatToolResultContent = {
  call_id: string;
  ok: boolean;
  summary: string;
  job_id: string | null;
  exit_code: number | null;
};

export type ChatApprovalContent = {
  approval_id: string;
  kind: string;
  summary: string;
  diff_ref: string | null;
  expires_at: string;
};

export type ChatStageContent = {
  stage: string;
  from_state: string | null;
  to_state: string;
  note: string | null;
};

export type ChatErrorContent = {
  code: number;
  message: string;
  retryable: boolean;
  hint: string | null;
};

export type ChatFindingEvidence = {
  path: string;
  line: number | null;
  text: string;
};

export type ChatFinding = {
  id: string;
  signal: string;
  severity: string;
  conclusion: string;
  suggestion: string | null;
  evidence: ChatFindingEvidence[];
};

export type ChatTrainReportContent = {
  status: string;
  elapsed_s: number | null;
  epochs: number | null;
  final_loss: number | null;
  eval_loss: number | null;
  vram_peak_mib: number | null;
  tokens_per_s: number | null;
  findings: ChatFinding[];
  evidence: string[];
  buttons: string[];
};

type ChatMessageFields = {
  seq: number;
  role: string;
  refs: string[];
  ts: string;
};

/** 消息协议对象 {seq, role, type, content, refs, ts}；content 按 type 判别（09 §2）。 */
export type ChatMessage =
  | (ChatMessageFields & { type: "text"; content: ChatTextContent })
  | (ChatMessageFields & { type: "tool_call"; content: ChatToolCallContent })
  | (ChatMessageFields & { type: "tool_result"; content: ChatToolResultContent })
  | (ChatMessageFields & { type: "approval"; content: ChatApprovalContent })
  | (ChatMessageFields & { type: "stage"; content: ChatStageContent })
  | (ChatMessageFields & { type: "error"; content: ChatErrorContent })
  | (ChatMessageFields & { type: "train_report"; content: ChatTrainReportContent });

export type CreateConversationResult = {
  conversation: Conversation;
  message: ChatMessage;
};

export type ConversationDetail = {
  conversation: Conversation;
  messages: ChatMessage[];
  /** 卡片当前状态表（approval_id → pending/approved/…）：历史会话恢复时
   * 判断卡片是否还能决策的依据（卡片消息是出卡时的快照）。 */
  approvals: Record<string, string>;
};

/** 会话列表摘要（09 §5）：七字段，不含 brief 全文。 */
export type ConversationSummary = {
  id: string;
  title: string;
  state: string;
  stage: string;
  project: string | null;
  job_id: string | null;
  updated_at: string;
};

export type SendMessageResult = {
  accepted: boolean;
  seq: number;
  replayed: boolean;
};

export type ApprovalDecisionResult = {
  approval_id: string;
  status: string;
  replayed: boolean;
};

function parseConversation(value: unknown): Conversation | null {
  const obj = asObject(value);
  if (!obj) return null;
  const id = readString(obj, "id");
  if (id === null) return null;
  return {
    id,
    title: readString(obj, "title") ?? "",
    state: readString(obj, "state") ?? "",
    stage: readString(obj, "stage") ?? "",
    project: readString(obj, "project"),
    job_id: readString(obj, "job_id"),
    brief: parseTaskBrief(obj.brief),
    created_at: readString(obj, "created_at") ?? "",
    updated_at: readString(obj, "updated_at") ?? "",
  };
}

function parseMessageFields(obj: JsonObject): ChatMessageFields | null {
  const seq = readNumber(obj, "seq");
  const role = readString(obj, "role");
  const ts = readString(obj, "ts");
  if (seq === null || role === null || ts === null) return null;
  return {
    seq,
    role,
    refs: readArray(obj, "refs").filter((item): item is string => typeof item === "string"),
    ts,
  };
}

function parseTextContent(value: unknown): ChatTextContent | null {
  const obj = asObject(value);
  const text = obj ? readString(obj, "text") : null;
  return text === null ? null : { text };
}

function parseToolCallContent(value: unknown): ChatToolCallContent | null {
  const obj = asObject(value);
  if (!obj) return null;
  const callId = readString(obj, "call_id");
  const name = readString(obj, "name");
  if (callId === null || name === null) return null;
  return { call_id: callId, name, params: readObject(obj, "params") ?? {} };
}

function parseToolResultContent(value: unknown): ChatToolResultContent | null {
  const obj = asObject(value);
  if (!obj) return null;
  const callId = readString(obj, "call_id");
  const summary = readString(obj, "summary");
  const ok = obj.ok;
  if (callId === null || summary === null || typeof ok !== "boolean") return null;
  return {
    call_id: callId,
    ok,
    summary,
    job_id: readString(obj, "job_id"),
    exit_code: readNumber(obj, "exit_code"),
  };
}

function parseApprovalContent(value: unknown): ChatApprovalContent | null {
  const obj = asObject(value);
  if (!obj) return null;
  const approvalId = readString(obj, "approval_id");
  const kind = readString(obj, "kind");
  const summary = readString(obj, "summary");
  const expiresAt = readString(obj, "expires_at");
  if (approvalId === null || kind === null || summary === null || expiresAt === null) return null;
  return {
    approval_id: approvalId,
    kind,
    summary,
    diff_ref: readString(obj, "diff_ref"),
    expires_at: expiresAt,
  };
}

function parseStageContent(value: unknown): ChatStageContent | null {
  const obj = asObject(value);
  if (!obj) return null;
  const stage = readString(obj, "stage");
  const toState = readString(obj, "to_state");
  if (stage === null || toState === null) return null;
  return {
    stage,
    to_state: toState,
    from_state: readString(obj, "from_state"),
    note: readString(obj, "note"),
  };
}

function parseErrorContent(value: unknown): ChatErrorContent | null {
  const obj = asObject(value);
  if (!obj) return null;
  const code = readNumber(obj, "code");
  const message = readString(obj, "message");
  const retryable = obj.retryable;
  if (code === null || message === null || typeof retryable !== "boolean") return null;
  return { code, message, retryable, hint: readString(obj, "hint") };
}

function parseFindingEvidence(value: unknown): ChatFindingEvidence | null {
  const obj = asObject(value);
  if (!obj) return null;
  const path = readString(obj, "path");
  if (path === null) return null;
  return {
    path,
    line: readNumber(obj, "line"),
    text: readString(obj, "text") ?? "",
  };
}

function parseChatFinding(value: unknown): ChatFinding | null {
  const obj = asObject(value);
  if (!obj) return null;
  const conclusion = readString(obj, "conclusion") ?? readString(obj, "message") ?? "";
  const signal = readString(obj, "signal") ?? "";
  if (!conclusion && !signal) return null;
  return {
    id: readString(obj, "id") ?? "",
    signal,
    severity: readString(obj, "severity") ?? "info",
    conclusion,
    suggestion: readString(obj, "suggestion"),
    evidence: readArray(obj, "evidence")
      .map(parseFindingEvidence)
      .filter((item): item is ChatFindingEvidence => item !== null),
  };
}

function parseTrainReportContent(value: unknown): ChatTrainReportContent | null {
  const obj = asObject(value);
  if (!obj) return null;
  const status = readString(obj, "status");
  if (status === null) return null;
  return {
    status,
    elapsed_s: readNumber(obj, "elapsed_s"),
    epochs: readNumber(obj, "epochs"),
    final_loss: readNumber(obj, "final_loss"),
    eval_loss: readNumber(obj, "eval_loss"),
    vram_peak_mib: readNumber(obj, "vram_peak_mib"),
    tokens_per_s: readNumber(obj, "tokens_per_s"),
    findings: readArray(obj, "findings")
      .map(parseChatFinding)
      .filter((finding): finding is ChatFinding => finding !== null),
    evidence: readArray(obj, "evidence").filter(
      (item): item is string => typeof item === "string",
    ),
    buttons: readArray(obj, "buttons").filter((item): item is string => typeof item === "string"),
  };
}

/** 消息协议对象解析：type 与 content 形状不符时返回 null（服务端写入时已校验，正常不发生）。 */
export function parseChatMessage(value: unknown): ChatMessage | null {
  const obj = asObject(value);
  if (!obj) return null;
  const fields = parseMessageFields(obj);
  const type = readString(obj, "type");
  if (!fields || type === null) return null;
  if (type === "text") {
    const content = parseTextContent(obj.content);
    return content ? { ...fields, type, content } : null;
  }
  if (type === "tool_call") {
    const content = parseToolCallContent(obj.content);
    return content ? { ...fields, type, content } : null;
  }
  if (type === "tool_result") {
    const content = parseToolResultContent(obj.content);
    return content ? { ...fields, type, content } : null;
  }
  if (type === "approval") {
    const content = parseApprovalContent(obj.content);
    return content ? { ...fields, type, content } : null;
  }
  if (type === "stage") {
    const content = parseStageContent(obj.content);
    return content ? { ...fields, type, content } : null;
  }
  if (type === "error") {
    const content = parseErrorContent(obj.content);
    return content ? { ...fields, type, content } : null;
  }
  if (type === "train_report") {
    const content = parseTrainReportContent(obj.content);
    return content ? { ...fields, type, content } : null;
  }
  return null;
}

/** 新建会话（09 §5 201）：input 必填，title 可选；同键重放返回同一会话与首条消息。 */
export async function createConversation(
  token: string,
  input: string,
  title: string | null,
  idempotencyKey: string,
): Promise<CreateConversationResult> {
  const body = await postJson("/conversations", token, { input, title }, idempotencyKey);
  const obj = asObject(body);
  const conversation = obj ? parseConversation(obj.conversation) : null;
  const message = obj ? parseChatMessage(obj.message) : null;
  if (!obj || !conversation || !message) throw new Error("新建会话响应不合法");
  return { conversation, message };
}

/** 会话详情：conversation 行 + since_seq 之后的消息（M1 前端全量拉，sinceSeq 留增量口）。 */
export async function getConversation(
  token: string,
  cid: string,
  sinceSeq = 0,
): Promise<ConversationDetail> {
  const query = sinceSeq > 0 ? `?since_seq=${sinceSeq}` : "";
  const body = await getJson(`/conversations/${encodeURIComponent(cid)}${query}`, token);
  const obj = asObject(body);
  const conversation = obj ? parseConversation(obj.conversation) : null;
  if (!obj || !conversation) throw new Error("会话详情响应不合法");
  const messages = readArray(obj, "messages")
    .map(parseChatMessage)
    .filter((message): message is ChatMessage => message !== null);
  const approvals: Record<string, string> = {};
  const rawApprovals = asObject(obj.approvals) ?? {};
  for (const [approvalId, status] of Object.entries(rawApprovals)) {
    if (typeof status === "string") approvals[approvalId] = status;
  }
  return { conversation, messages, approvals };
}

/** 会话列表（09 §5）：GUI 恢复/接管既有会话的入口，按 updated_at 倒序。 */
export async function listConversations(
  token: string,
  limit = 20,
): Promise<ConversationSummary[]> {
  const body = await getJson(`/conversations?limit=${limit}`, token);
  const obj = asObject(body);
  if (!obj) throw new Error("会话列表响应不合法");
  return readArray(obj, "conversations")
    .map((item): ConversationSummary | null => {
      const row = asObject(item);
      const id = row ? readString(row, "id") : null;
      if (!row || id === null) return null;
      return {
        id,
        title: readString(row, "title") ?? "",
        state: readString(row, "state") ?? "",
        stage: readString(row, "stage") ?? "",
        project: readString(row, "project"),
        job_id: readString(row, "job_id"),
        updated_at: readString(row, "updated_at") ?? "",
      };
    })
    .filter((row): row is ConversationSummary => row !== null);
}

/** 追加用户消息（09 §5 202）：M1 在请求内同步跑完一回合，返回即含本回合产物。 */
export async function sendMessage(
  token: string,
  cid: string,
  content: string,
  idempotencyKey: string,
): Promise<SendMessageResult> {
  const body = await postJson(
    `/conversations/${encodeURIComponent(cid)}/messages`,
    token,
    { content },
    idempotencyKey,
  );
  const obj = asObject(body);
  if (!obj) throw new Error("发送消息响应不合法");
  return {
    accepted: obj.accepted === true,
    seq: readNumber(obj, "seq") ?? 0,
    replayed: obj.replayed === true,
  };
}

/** 审批决策（09 §3 200）。已决策 409 码 32：ApiError.type=urn:ftflow:error:approval-decided。 */
export async function decideApproval(
  token: string,
  cid: string,
  approvalId: string,
  decision: ChatDecision,
  note: string | null,
  idempotencyKey: string,
): Promise<ApprovalDecisionResult> {
  const body = await postJson(
    `/conversations/${encodeURIComponent(cid)}/approvals/${encodeURIComponent(approvalId)}`,
    token,
    { decision, note },
    idempotencyKey,
  );
  const obj = asObject(body);
  if (!obj) throw new Error("审批决策响应不合法");
  return {
    approval_id: readString(obj, "approval_id") ?? approvalId,
    status: readString(obj, "status") ?? "",
    replayed: obj.replayed === true,
  };
}

// ---------------------------------------------------------------- 代码域（11c）
//
// 契约源：src/ftflow/api/app.py 代码域六条路由（00-overview §4.3、04-codegen
// §4–§6）。FileState 五分类与 core/edits.FileState 同名同义；editable 由后端
// 按 04 §3 提议白名单判定，前端不复制清单。

export type FileState =
  | "generated_clean"
  | "generated_modified"
  | "spec_ahead"
  | "diverged"
  | "user_added";

export type FileTreeEntry = {
  path: string;
  state: FileState | null;
  adopted: boolean;
  editable: boolean;
};

export type FileTree = {
  project: string;
  files: FileTreeEntry[];
  user_added: string[];
  user_added_total: number;
  /** 有 `.ftflow-new` 暂存在场的原文件路径（再生成有改动待裁决）。 */
  ftflow_new: string[];
  adopted: string[];
};

export type ProjectFile = {
  project: string;
  path: string;
  state: FileState | null;
  /** 是否在受控编辑白名单（后端按 04 §3 清单判定，前端不复制）。 */
  editable: boolean;
  content: string;
  /** 按当前 Spec 的重渲染；可渲染集之外为 null。GUI diff 用。 */
  rendered: string | null;
};

/** 一次落盘回执，按后端 applied/rolled_back 判别（EditResult）。 */
export type EditOutcome =
  | { kind: "noop"; edit_id: string; file: string }
  | {
      kind: "applied";
      edit_id: string;
      file: string;
      commit: string;
      verify_report: string;
    }
  | { kind: "rolled_back"; edit_id: string; file: string; verify_report: string };

export type DriftEntry = {
  file: string;
  pointer: string;
  key: string;
  spec_value: unknown;
  code_value: unknown;
};

export type DriftReport = {
  project: string;
  count: number;
  drifts: DriftEntry[];
};

export type RegenChangedFile = {
  path: string;
  state: FileState | null;
  new_ref: string;
};

export type RegenerationPlan = {
  project: string;
  added: string[];
  changed: RegenChangedFile[];
  unchanged: string[];
  adopted: string[];
};

export type RegenerateResolution = "accept_new" | "keep_mine";

export type DriftResolveResult = {
  project: string;
  action: "code_wins" | "spec_wins";
  edit_id: string | null;
  verify_passed: boolean | null;
  rolled_back: boolean;
  commit: string;
  verify_report: string | null;
  written: string[];
  /** 以下按 action 分档：code_wins 给前两个，spec_wins 给后三个。 */
  patched: string[];
  unmigrated: string[];
  overwritten: string[];
  added: string[];
  dropped_edits: string[];
};

function parseFileState(value: unknown): FileState | null {
  return value === "generated_clean" ||
    value === "generated_modified" ||
    value === "spec_ahead" ||
    value === "diverged" ||
    value === "user_added"
    ? value
    : null;
}

function stringRows(obj: JsonObject, key: string): string[] {
  return readArray(obj, key).filter((item): item is string => typeof item === "string");
}

function parseEditOutcome(value: unknown): EditOutcome | null {
  const obj = asObject(value);
  const editId = obj ? readString(obj, "edit_id") : null;
  const file = obj ? readString(obj, "file") : null;
  if (!obj || editId === null || file === null) return null;
  if (obj.applied === true) {
    return {
      kind: "applied",
      edit_id: editId,
      file,
      commit: readString(obj, "commit") ?? "",
      verify_report: readString(obj, "verify_report") ?? "",
    };
  }
  if (obj.rolled_back === true) {
    return {
      kind: "rolled_back",
      edit_id: editId,
      file,
      verify_report: readString(obj, "verify_report") ?? "",
    };
  }
  return { kind: "noop", edit_id: editId, file };
}

/** 文件树（GET /files）：可渲染文件 + FileState 徽标 + user_added/.ftflow-new/adopted。 */
export async function getFileTree(name: string, token: string): Promise<FileTree> {
  const body = await getJson(`/projects/${encodeURIComponent(name)}/files`, token);
  const obj = asObject(body);
  if (!obj) throw new Error("文件树响应不合法");
  const files = readArray(obj, "files").flatMap((item) => {
    const entry = asObject(item);
    const path = entry ? readString(entry, "path") : null;
    if (!entry || path === null) return [];
    return [
      {
        path,
        state: parseFileState(entry.state),
        adopted: entry.adopted === true,
        editable: entry.editable === true,
      },
    ];
  });
  return {
    project: readString(obj, "project") ?? name,
    files,
    user_added: stringRows(obj, "user_added"),
    user_added_total: readNumber(obj, "user_added_total") ?? 0,
    ftflow_new: stringRows(obj, "ftflow_new"),
    adopted: stringRows(obj, "adopted"),
  };
}

/** 只读单文件（GET /files/{path}）：content 磁盘内容，rendered 按 Spec 重渲染。 */
export async function readProjectFile(
  name: string,
  path: string,
  token: string,
): Promise<ProjectFile> {
  const body = await getJson(
    `/projects/${encodeURIComponent(name)}/files/${path
      .split("/")
      .map(encodeURIComponent)
      .join("/")}`,
    token,
  );
  const obj = asObject(body);
  const content = obj ? readString(obj, "content") : null;
  if (!obj || content === null) throw new Error("文件内容响应不合法");
  return {
    project: readString(obj, "project") ?? name,
    path: readString(obj, "path") ?? path,
    state: parseFileState(obj.state),
    editable: obj.editable === true,
    content,
    rendered: readString(obj, "rendered"),
  };
}

/** GUI 受控编辑保存（POST /files/{path}）：落盘走 apply_edit，每次保存即完整 verify。 */
export async function saveProjectFile(
  name: string,
  path: string,
  content: string,
  token: string,
): Promise<EditOutcome> {
  const body = await postJson(
    `/projects/${encodeURIComponent(name)}/files/${path
      .split("/")
      .map(encodeURIComponent)
      .join("/")}`,
    token,
    { content },
  );
  const outcome = parseEditOutcome(body);
  if (!outcome) throw new Error("保存响应不合法");
  return outcome;
}

export async function getDrift(name: string, token: string): Promise<DriftReport> {
  const body = await getJson(`/projects/${encodeURIComponent(name)}/drift`, token);
  const obj = asObject(body);
  if (!obj) throw new Error("漂移响应不合法");
  const drifts = readArray(obj, "drifts").flatMap((item) => {
    const entry = asObject(item);
    const file = entry ? readString(entry, "file") : null;
    const pointer = entry ? readString(entry, "pointer") : null;
    const key = entry ? readString(entry, "key") : null;
    if (!entry || file === null || pointer === null || key === null) return [];
    return [
      {
        file,
        pointer,
        key,
        spec_value: entry.spec_value ?? null,
        code_value: entry.code_value ?? null,
      },
    ];
  });
  return {
    project: readString(obj, "project") ?? name,
    count: readNumber(obj, "count") ?? drifts.length,
    drifts,
  };
}

/** 漂移处置（POST /drift/resolve）：code_wins 手改进 Spec；spec_wins 按 Spec 再生成。 */
export async function resolveDrift(
  name: string,
  action: "code_wins" | "spec_wins",
  token: string,
): Promise<DriftResolveResult> {
  const body = await postJson(
    `/projects/${encodeURIComponent(name)}/drift/resolve`,
    token,
    { action },
  );
  const obj = asObject(body);
  if (!obj) throw new Error("漂移处置响应不合法");
  return {
    project: readString(obj, "project") ?? name,
    action: action,
    edit_id: readString(obj, "edit_id"),
    verify_passed:
      obj.verify_passed === true ? true : obj.verify_passed === false ? false : null,
    rolled_back: obj.rolled_back === true,
    commit: readString(obj, "commit") ?? "",
    verify_report: readString(obj, "verify_report"),
    written: stringRows(obj, "written"),
    patched: stringRows(obj, "patched"),
    unmigrated: stringRows(obj, "unmigrated"),
    overwritten: stringRows(obj, "overwritten"),
    added: stringRows(obj, "added"),
    dropped_edits: stringRows(obj, "dropped_edits"),
  };
}

function parseRegeneration(value: unknown, fallbackName: string): RegenerationPlan {
  const obj = asObject(value);
  if (!obj) throw new Error("再生成响应不合法");
  const changed = readArray(obj, "changed").flatMap((item) => {
    const row = asObject(item);
    const path = row ? readString(row, "path") : null;
    if (!row || path === null) return [];
    return [
      {
        path,
        state: parseFileState(row.state),
        new_ref: readString(row, "new_ref") ?? `${path}.ftflow-new`,
      },
    ];
  });
  return {
    project: readString(obj, "project") ?? fallbackName,
    added: stringRows(obj, "added"),
    changed,
    unchanged: stringRows(obj, "unchanged"),
    adopted: stringRows(obj, "adopted"),
  };
}

/** 再生成暂存（POST /regenerate）：与 CLI 同口径，changed 写 .ftflow-new 不覆盖。 */
export async function postRegenerate(name: string, token: string): Promise<RegenerationPlan> {
  const body = await postJson(`/projects/${encodeURIComponent(name)}/regenerate`, token);
  return parseRegeneration(body, name);
}

/** 逐文件裁决（POST /regenerate/resolve）：accept_new 丢弃手改须 confirmed=true。 */
export async function resolveRegenerate(
  name: string,
  resolutions: Record<string, RegenerateResolution>,
  confirmed: boolean,
  token: string,
): Promise<RegenerationPlan> {
  const body = await postJson(
    `/projects/${encodeURIComponent(name)}/regenerate/resolve`,
    token,
    { resolutions, confirmed },
  );
  return parseRegeneration(body, name);
}

// ---------------------------------------------------------------- 新建工程 / 上传导入 / 评测 / Playground（ADR-0022）

export type CreateProjectMethod = "lora" | "qlora" | "full";

export type CreateProjectPayload = {
  name?: string | null;
  display_name?: string | null;
  goal?: string | null;
  base_model?: string | null;
  task?: "sft";
  method?: CreateProjectMethod | null;
};

export type CreateProjectResult = {
  project: ProjectDetail;
  replayed: boolean;
  cli: string;
};

/** Web 端新建工程（POST /api/projects）：与 `ftflow new` 走同一生成器。 */
export async function createProject(
  token: string,
  payload: CreateProjectPayload,
  idempotencyKey: string,
): Promise<CreateProjectResult> {
  const body = await postJson("/projects", token, payload, idempotencyKey);
  const obj = asObject(body);
  const project = obj ? parseDetail(obj.project) : null;
  if (!obj || !project) throw new Error("创建工程响应不合法");
  return {
    project,
    replayed: obj.replayed === true,
    cli: readString(obj, "cli") ?? "",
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
    `${BASE}/projects/${encodeURIComponent(name)}/data/upload`,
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
  const params = new URLSearchParams();
  if (sheet) params.set("sheet", sheet);
  const query = params.toString();
  const body = await getJson(
    `/projects/${encodeURIComponent(name)}/data/uploads/${encodeURIComponent(uploadId)}/preview${query ? `?${query}` : ""}`,
    token,
  );
  return parseUploadPreview(body, uploadId, 0);
}

export type { DataTemplateFormat };

const BLOB_REVOKE_DELAY_MS = 1000;

function isSafeDownloadFilename(name: string): boolean {
  if (!name || !name.trim() || /^[. ]+$/.test(name)) return false;
  if (
    name.includes("/") ||
    name.includes("\\") ||
    name.includes('"') ||
    name.includes("'") ||
    name.includes("..")
  ) {
    return false;
  }
  for (let i = 0; i < name.length; i += 1) {
    const code = name.charCodeAt(i);
    if (code < 0x20 || code === 0x7f) return false;
  }
  return true;
}

function parsePlainFilename(header: string): string | null {
  const match = header.match(/(?:^|;)[ \t]*filename[ \t]*=[ \t]*/i);
  if (!match || match.index === undefined) return null;
  const rest = header.slice(match.index + match[0].length);
  if (rest.startsWith('"')) {
    const quoted = rest.match(/^"([^"]*)"[ \t]*(?:;|$)/);
    if (!quoted) return null;
    return isSafeDownloadFilename(quoted[1]) ? quoted[1] : null;
  }
  const semi = rest.indexOf(";");
  const raw = (semi === -1 ? rest : rest.slice(0, semi)).replace(/[ \t]+$/, "");
  if (raw.includes('"') || raw.includes("'")) return null;
  return isSafeDownloadFilename(raw) ? raw : null;
}

function parseContentDispositionFilename(header: string | null, fallback: string): string {
  if (!header) return fallback;
  const utf8Match = header.match(/(?:^|;)[ \t]*filename\*[ \t]*=[ \t]*UTF-8''([^;]*)/i);
  if (utf8Match) {
    const encoded = utf8Match[1].replace(/[ \t]+$/, "");
    try {
      const decoded = decodeURIComponent(encoded);
      return isSafeDownloadFilename(decoded) ? decoded : fallback;
    } catch {
      return fallback;
    }
  }
  return parsePlainFilename(header) ?? fallback;
}

function triggerBlobDownload(blob: Blob, filename: string): void {
  const objectUrl = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = objectUrl;
  anchor.download = filename;
  anchor.rel = "noopener";
  try {
    document.body.appendChild(anchor);
    anchor.click();
  } finally {
    if (anchor.parentNode) anchor.remove();
    window.setTimeout(() => URL.revokeObjectURL(objectUrl), BLOB_REVOKE_DELAY_MS);
  }
}

/** 鉴权下载数据模板（GET /api/data/templates/{fmt}）：fetch → Blob URL → 触发下载 → 释放 URL。 */
export async function downloadDataTemplate(
  fmt: DataTemplateFormat,
  token: string,
): Promise<string> {
  const response = await fetch(`${BASE}/data/templates/${encodeURIComponent(fmt)}`, {
    headers: authHeaders(token),
  });
  if (!response.ok) {
    await throwFromResponse(response);
  }
  const blob = await response.blob();
  const filename = parseContentDispositionFilename(
    response.headers.get("content-disposition"),
    `ftflow-template.${fmt}`,
  );
  triggerBlobDownload(blob, filename);
  return filename;
}

export type ImportDataFormat = "jsonl" | "json" | "csv" | "xlsx";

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
): Promise<RunEvaluationResult> {
  const payload = adapter ? { adapter } : {};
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

// ---------------------------------------------------------------- 设置中心（REQ-ONB-003 / ADR-0025 决策 1）

export type SettingsSlotName = "chat_llm" | "distill_teacher" | "eval_judge";

export type LlmSlotView = {
  provider: string;
  base_url: string;
  model: string;
  has_api_key: boolean;
  api_key_preview: string;
};

export type HubSettingsView = {
  hf_mirror: string;
  modelscope_domain: string;
  has_hf_token: boolean;
  hf_token_preview: string;
  has_modelscope_token: boolean;
  modelscope_token_preview: string;
};

export type WorkspaceSettingsView = {
  chat_llm: LlmSlotView;
  distill_teacher: LlmSlotView;
  eval_judge: LlmSlotView;
  hub: HubSettingsView;
  cache_root: string;
  effective_cache_root: string;
  secrets_mode_warning: string | null;
};

export type LlmSlotPatch = {
  provider?: string | null;
  base_url?: string | null;
  model?: string | null;
  api_key?: string | null;
  clear_api_key?: boolean;
};

export type HubSettingsPatch = {
  hf_mirror?: string | null;
  modelscope_domain?: string | null;
  hf_token?: string | null;
  modelscope_token?: string | null;
  clear_hf_token?: boolean;
  clear_modelscope_token?: boolean;
};

export type SettingsUpdatePayload = {
  chat_llm?: LlmSlotPatch | null;
  distill_teacher?: LlmSlotPatch | null;
  eval_judge?: LlmSlotPatch | null;
  hub?: HubSettingsPatch | null;
  cache_root?: string | null;
  clear_chat_llm_api_key?: boolean;
  clear_distill_teacher_api_key?: boolean;
  clear_eval_judge_api_key?: boolean;
  clear_hf_token?: boolean;
  clear_modelscope_token?: boolean;
  clear_cache_root?: boolean;
};

export type SettingsTestPayload = {
  slot: SettingsSlotName;
  overrides?: LlmSlotPatch | null;
};

export type SettingsTestResult = {
  ok: boolean;
  latency_ms: number;
  detail: string;
};

function parseLlmSlotView(value: unknown): LlmSlotView {
  const obj = asObject(value);
  return {
    provider: obj ? (readString(obj, "provider") ?? "") : "",
    base_url: obj ? (readString(obj, "base_url") ?? "") : "",
    model: obj ? (readString(obj, "model") ?? "") : "",
    has_api_key: obj?.has_api_key === true,
    api_key_preview: obj ? (readString(obj, "api_key_preview") ?? "") : "",
  };
}

function parseWorkspaceSettingsView(value: unknown): WorkspaceSettingsView {
  const obj = asObject(value);
  if (!obj) throw new Error("设置响应不合法");
  const hub = asObject(obj.hub);
  return {
    chat_llm: parseLlmSlotView(obj.chat_llm),
    distill_teacher: parseLlmSlotView(obj.distill_teacher),
    eval_judge: parseLlmSlotView(obj.eval_judge),
    hub: {
      hf_mirror: hub ? (readString(hub, "hf_mirror") ?? "") : "",
      modelscope_domain: hub ? (readString(hub, "modelscope_domain") ?? "") : "",
      has_hf_token: hub?.has_hf_token === true,
      hf_token_preview: hub ? (readString(hub, "hf_token_preview") ?? "") : "",
      has_modelscope_token: hub?.has_modelscope_token === true,
      modelscope_token_preview: hub ? (readString(hub, "modelscope_token_preview") ?? "") : "",
    },
    cache_root: readString(obj, "cache_root") ?? "",
    effective_cache_root: readString(obj, "effective_cache_root") ?? "",
    secrets_mode_warning: readString(obj, "secrets_mode_warning"),
  };
}

/** 读取脱敏后的工作区设置视图（GET /api/settings，不含明文密钥）。 */
export async function getSettings(token: string): Promise<WorkspaceSettingsView> {
  const body = await getJson("/settings", token);
  return parseWorkspaceSettingsView(body);
}

/** 三态更新设置与 0600 机密库（PUT /api/settings）。 */
export async function putSettings(
  token: string,
  payload: SettingsUpdatePayload,
  idempotencyKey?: string,
): Promise<WorkspaceSettingsView> {
  const body = await putJson("/settings", token, payload, idempotencyKey);
  return parseWorkspaceSettingsView(body);
}

/** 探测指定 LLM 槽位连通性（POST /api/settings/test）。 */
export async function testSettings(
  token: string,
  payload: SettingsTestPayload,
  idempotencyKey?: string,
): Promise<SettingsTestResult> {
  const body = await postJson("/settings/test", token, payload, idempotencyKey);
  const obj = asObject(body);
  if (!obj) throw new Error("连通性探测响应不合法");
  return {
    ok: obj.ok === true,
    latency_ms: readNumber(obj, "latency_ms") ?? 0,
    detail: readString(obj, "detail") ?? "",
  };
}

// ---------------------------------------------------------------- 环境体检（REQ-ONB-004 / ADR-0025 决策 2）

export type DoctorSeverity = "error" | "warn" | "info";

export type DoctorCheck = {
  id: string;
  ok: boolean;
  severity: DoctorSeverity;
  detail: string;
  fix_cmd: string;
  auto_fixable: boolean;
};

export type DoctorFixPlanItem = {
  check_id: string;
  action: string;
  relative: string;
  target: string;
  command: string;
  description: string;
};

export type DoctorReport = {
  ok: boolean;
  target: string | null;
  checks: DoctorCheck[];
  plan: DoctorFixPlanItem[];
  running_jobs_count?: number;
};

export type DoctorFixPayload = {
  confirm: boolean;
  target?: string | null;
};

export type DoctorAuditEntry = {
  at: string;
  actor: string;
  approved_by: string;
  check_id: string;
  action: string;
  target: string;
  command: string;
  exit_code: number;
  error?: string;
};

export type DoctorFixResult = {
  ok: boolean;
  applied: DoctorAuditEntry[];
  audit_ref: string;
  before: DoctorCheck[];
  after: DoctorCheck[];
};

function parseDoctorSeverity(value: unknown): DoctorSeverity {
  return value === "error" || value === "warn" ? value : "info";
}

function parseDoctorChecks(value: unknown): DoctorCheck[] {
  if (!Array.isArray(value)) return [];
  return value.flatMap((item) => {
    const obj = asObject(item);
    const id = obj ? readString(obj, "id") : null;
    if (!obj || id === null) return [];
    return [
      {
        id,
        ok: obj.ok === true,
        severity: parseDoctorSeverity(obj.severity),
        detail: readString(obj, "detail") ?? "",
        fix_cmd: readString(obj, "fix_cmd") ?? "",
        auto_fixable: obj.auto_fixable === true,
      },
    ];
  });
}

function parseDoctorPlan(value: unknown): DoctorFixPlanItem[] {
  if (!Array.isArray(value)) return [];
  return value.flatMap((item) => {
    const obj = asObject(item);
    const checkId = obj ? readString(obj, "check_id") : null;
    if (!obj || checkId === null) return [];
    return [
      {
        check_id: checkId,
        action: readString(obj, "action") ?? "",
        relative: readString(obj, "relative") ?? "",
        target: readString(obj, "target") ?? "",
        command: readString(obj, "command") ?? "",
        description: readString(obj, "description") ?? "",
      },
    ];
  });
}

function parseDoctorAuditEntries(value: unknown): DoctorAuditEntry[] {
  if (!Array.isArray(value)) return [];
  return value.flatMap((item) => {
    const obj = asObject(item);
    if (!obj) return [];
    const error = readString(obj, "error");
    return [
      {
        at: readString(obj, "at") ?? "",
        actor: readString(obj, "actor") ?? "",
        approved_by: readString(obj, "approved_by") ?? "",
        check_id: readString(obj, "check_id") ?? "",
        action: readString(obj, "action") ?? "",
        target: readString(obj, "target") ?? "",
        command: readString(obj, "command") ?? "",
        exit_code: readNumber(obj, "exit_code") ?? 0,
        ...(error !== null ? { error } : {}),
      },
    ];
  });
}

/** 只读环境体检（GET /api/doctor，可选远端 target 别名）。 */
export async function getDoctor(token: string, target?: string): Promise<DoctorReport> {
  const cleanTarget = target?.trim() ?? "";
  const query = cleanTarget ? `?target=${encodeURIComponent(cleanTarget)}` : "";
  const body = await getJson(`/doctor${query}`, token);
  const obj = asObject(body);
  if (!obj) throw new Error("环境体检响应不合法");
  return {
    ok: obj.ok === true,
    target: readString(obj, "target"),
    checks: parseDoctorChecks(obj.checks),
    plan: parseDoctorPlan(obj.plan),
    running_jobs_count: readNumber(obj, "running_jobs_count") ?? 0,
  };
}

/** 受 R1/R4/R7 保护的白名单环境修复（POST /api/doctor/fix）。 */
export async function fixDoctor(
  token: string,
  payload: DoctorFixPayload,
  idempotencyKey?: string,
): Promise<DoctorFixResult> {
  const requestBody: { confirm: boolean; target?: string } = { confirm: payload.confirm };
  const cleanTarget = payload.target?.trim() ?? "";
  if (cleanTarget) requestBody.target = cleanTarget;
  const body = await postJson("/doctor/fix", token, requestBody, idempotencyKey);
  const obj = asObject(body);
  if (!obj) throw new Error("环境修复响应不合法");
  return {
    ok: obj.ok === true,
    applied: parseDoctorAuditEntries(obj.applied),
    audit_ref: readString(obj, "audit_ref") ?? "",
    before: parseDoctorChecks(obj.before),
    after: parseDoctorChecks(obj.after),
  };
}

// ---------------------------------------------------------------- 生命周期、回收站与教程示例（REQ-ONB-001/005）

export type RenameProjectResult = {
  name: string;
  display_name: string;
  audit_ref: string;
  project: ProjectDetail;
  replayed: boolean;
};

export type CloneProjectPayload = {
  name?: string | null;
  display_name?: string | null;
};

export type CloneProjectResult = {
  name: string;
  display_name: string | null;
  source: string;
  audit_ref: string;
  project: ProjectDetail;
  replayed: boolean;
};

export type CheckpointDiskItem = {
  path: string;
  bytes: number;
};

export type ProjectDiskUsage = {
  name: string;
  total_bytes: number;
  checkpoints_bytes: number;
  cleanable_checkpoint_bytes: number;
  categories: Record<string, number>;
  cleanable_checkpoints: CheckpointDiskItem[];
  protected_checkpoints: CheckpointDiskItem[];
};

export type CleanCheckpointsPayload = {
  confirm: boolean;
  keep_latest_resumable?: boolean;
};

export type CleanCheckpointsResult = {
  name: string;
  removed: CheckpointDiskItem[];
  removed_count: number;
  freed_bytes: number;
  protected: string[];
  audit_ref: string;
  replayed: boolean;
};

export type TrashProjectResult = {
  name: string;
  display_name: string | null;
  trash_id: string;
  archived_at: string;
  archived_jobs: number;
  archived_conversations: number;
  sidecars: string[];
  audit_ref: string;
  replayed: boolean;
};

export type TrashItem = {
  trash_id: string;
  name: string;
  display_name: string | null;
  archived_at: string | null;
  sidecars: string[];
  archived_jobs: number;
  archived_conversations: number;
};

export type RestoreTrashResult = {
  name: string;
  display_name: string | null;
  trash_id: string;
  audit_ref: string;
  replayed: boolean;
};

export type PurgeTrashResult = {
  name: string;
  trash_id: string;
  purged: boolean;
  cleared_idempotency: number;
  audit_ref: string;
  replayed: boolean;
};

export type TutorialSummary = {
  name: string;
  display_name: string;
  origin: string;
  profile_path: string;
  import: JsonObject;
};

export type CreateTutorialResult = {
  project: ProjectDetail;
  tutorial: TutorialSummary;
  origin: string;
  replayed: boolean;
};

function parseCheckpointItems(value: unknown): CheckpointDiskItem[] {
  if (!Array.isArray(value)) return [];
  return value.flatMap((item) => {
    const obj = asObject(item);
    const path = obj ? readString(obj, "path") : null;
    if (!obj || path === null) return [];
    return [{ path, bytes: readNumber(obj, "bytes") ?? 0 }];
  });
}

function parseTrashItem(value: unknown): TrashItem | null {
  const obj = asObject(value);
  const trashId = obj ? readString(obj, "trash_id") : null;
  const name = obj ? readString(obj, "name") : null;
  if (!obj || trashId === null || name === null) return null;
  return {
    trash_id: trashId,
    name,
    display_name: readString(obj, "display_name"),
    archived_at: readString(obj, "archived_at"),
    sidecars: stringRows(obj, "sidecars"),
    archived_jobs: readNumber(obj, "archived_jobs") ?? 0,
    archived_conversations: readNumber(obj, "archived_conversations") ?? 0,
  };
}

/** 重命名工程显示名（PATCH /api/projects/{name}，slug 不变）。 */
export async function renameProject(
  name: string,
  displayName: string,
  token: string,
  idempotencyKey?: string,
): Promise<RenameProjectResult> {
  const body = await patchJson(
    `/projects/${encodeURIComponent(name)}`,
    token,
    { display_name: displayName },
    idempotencyKey,
  );
  const obj = asObject(body);
  const project = obj ? parseDetail(obj.project) : null;
  if (!obj || !project) throw new Error("重命名响应不合法");
  return {
    name: readString(obj, "name") ?? name,
    display_name: readString(obj, "display_name") ?? displayName,
    audit_ref: readString(obj, "audit_ref") ?? "",
    project,
    replayed: obj.replayed === true,
  };
}

/** 克隆工程配置骨架（POST /api/projects/{name}/clone）。 */
export async function cloneProject(
  name: string,
  payload: CloneProjectPayload,
  token: string,
  idempotencyKey?: string,
): Promise<CloneProjectResult> {
  const body = await postJson(
    `/projects/${encodeURIComponent(name)}/clone`,
    token,
    payload,
    idempotencyKey,
  );
  const obj = asObject(body);
  const project = obj ? parseDetail(obj.project) : null;
  if (!obj || !project) throw new Error("克隆工程响应不合法");
  return {
    name: readString(obj, "name") ?? project.name,
    display_name: readString(obj, "display_name"),
    source: readString(obj, "source") ?? name,
    audit_ref: readString(obj, "audit_ref") ?? "",
    project,
    replayed: obj.replayed === true,
  };
}

/** 读取工程磁盘分布与可清理 checkpoint（GET /api/projects/{name}/disk）。 */
export async function getProjectDisk(
  name: string,
  token: string,
): Promise<ProjectDiskUsage> {
  const body = await getJson(`/projects/${encodeURIComponent(name)}/disk`, token);
  const obj = asObject(body);
  if (!obj) throw new Error("磁盘统计响应不合法");
  const rawCategories = readObject(obj, "categories");
  const categories: Record<string, number> = {};
  if (rawCategories) {
    for (const [key, value] of Object.entries(rawCategories)) {
      if (typeof value === "number") categories[key] = value;
    }
  }
  return {
    name: readString(obj, "name") ?? name,
    total_bytes: readNumber(obj, "total_bytes") ?? 0,
    checkpoints_bytes: readNumber(obj, "checkpoints_bytes") ?? 0,
    cleanable_checkpoint_bytes: readNumber(obj, "cleanable_checkpoint_bytes") ?? 0,
    categories,
    cleanable_checkpoints: parseCheckpointItems(obj.cleanable_checkpoints),
    protected_checkpoints: parseCheckpointItems(obj.protected_checkpoints),
  };
}

/** 清理真实非 symlink 的 checkpoint-<digits> 目录（POST /api/projects/{name}/checkpoints/clean）。 */
export async function cleanCheckpoints(
  name: string,
  payload: CleanCheckpointsPayload,
  token: string,
  idempotencyKey?: string,
): Promise<CleanCheckpointsResult> {
  const body = await postJson(
    `/projects/${encodeURIComponent(name)}/checkpoints/clean`,
    token,
    {
      confirm: payload.confirm,
      keep_latest_resumable: payload.keep_latest_resumable ?? true,
    },
    idempotencyKey,
  );
  const obj = asObject(body);
  if (!obj) throw new Error("清理 checkpoint 响应不合法");
  return {
    name: readString(obj, "name") ?? name,
    removed: parseCheckpointItems(obj.removed),
    removed_count: readNumber(obj, "removed_count") ?? 0,
    freed_bytes: readNumber(obj, "freed_bytes") ?? 0,
    protected: stringRows(obj, "protected"),
    audit_ref: readString(obj, "audit_ref") ?? "",
    replayed: obj.replayed === true,
  };
}

/** 将闲置工程移入回收站（DELETE /api/projects/{name}，须显式 confirm）。 */
export async function trashProject(
  name: string,
  confirm: boolean,
  token: string,
  idempotencyKey?: string,
): Promise<TrashProjectResult> {
  const body = await deleteJson(
    `/projects/${encodeURIComponent(name)}`,
    token,
    { confirm },
    idempotencyKey,
  );
  const obj = asObject(body);
  const trashId = obj ? readString(obj, "trash_id") : null;
  if (!obj || trashId === null) throw new Error("移入回收站响应不合法");
  return {
    name: readString(obj, "name") ?? name,
    display_name: readString(obj, "display_name"),
    trash_id: trashId,
    archived_at: readString(obj, "archived_at") ?? "",
    archived_jobs: readNumber(obj, "archived_jobs") ?? 0,
    archived_conversations: readNumber(obj, "archived_conversations") ?? 0,
    sidecars: stringRows(obj, "sidecars"),
    audit_ref: readString(obj, "audit_ref") ?? "",
    replayed: obj.replayed === true,
  };
}

/** 列出回收站条目（GET /api/trash）。 */
export async function listTrash(token: string): Promise<TrashItem[]> {
  const body = await getJson("/trash", token);
  const obj = asObject(body);
  if (!obj) return [];
  return readArray(obj, "items")
    .map(parseTrashItem)
    .filter((item): item is TrashItem => item !== null);
}

/** 从回收站恢复工程（POST /api/trash/{trash_id}/restore）。 */
export async function restoreTrash(
  trashId: string,
  token: string,
  idempotencyKey?: string,
): Promise<RestoreTrashResult> {
  const body = await postJson(
    `/trash/${encodeURIComponent(trashId)}/restore`,
    token,
    {},
    idempotencyKey,
  );
  const obj = asObject(body);
  if (!obj) throw new Error("恢复回收站响应不合法");
  return {
    name: readString(obj, "name") ?? "",
    display_name: readString(obj, "display_name"),
    trash_id: readString(obj, "trash_id") ?? trashId,
    audit_ref: readString(obj, "audit_ref") ?? "",
    replayed: obj.replayed === true,
  };
}

/** 彻底删除回收站工程（DELETE /api/trash/{trash_id}，保留只增审计与信号）。 */
export async function purgeTrash(
  trashId: string,
  confirm: boolean,
  token: string,
  idempotencyKey?: string,
): Promise<PurgeTrashResult> {
  const body = await deleteJson(
    `/trash/${encodeURIComponent(trashId)}`,
    token,
    { confirm },
    idempotencyKey,
  );
  const obj = asObject(body);
  if (!obj) throw new Error("彻底删除响应不合法");
  return {
    name: readString(obj, "name") ?? "",
    trash_id: readString(obj, "trash_id") ?? trashId,
    purged: obj.purged === true,
    cleared_idempotency: readNumber(obj, "cleared_idempotency") ?? 0,
    audit_ref: readString(obj, "audit_ref") ?? "",
    replayed: obj.replayed === true,
  };
}

/** 一键创建内置客服问答示例工程（POST /api/projects/tutorial）。 */
export async function createTutorialProject(
  token: string,
  idempotencyKey?: string,
): Promise<CreateTutorialResult> {
  const body = await postJson("/projects/tutorial", token, {}, idempotencyKey);
  const obj = asObject(body);
  const project = obj ? parseDetail(obj.project) : null;
  const tutorial = obj ? asObject(obj.tutorial) : null;
  if (!obj || !project || !tutorial) throw new Error("创建示例工程响应不合法");
  return {
    project,
    tutorial: {
      name: readString(tutorial, "name") ?? project.name,
      display_name: readString(tutorial, "display_name") ?? "",
      origin: readString(tutorial, "origin") ?? readString(obj, "origin") ?? "",
      profile_path: readString(tutorial, "profile_path") ?? "",
      import: readObject(tutorial, "import") ?? {},
    },
    origin: readString(obj, "origin") ?? "",
    replayed: obj.replayed === true,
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

function numberRows(source: JsonObject, key: string): number[] {
  return readArray(source, key).filter(
    (item): item is number => typeof item === "number" && Number.isFinite(item),
  );
}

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
  const query = new URLSearchParams();
  if (params.offset !== undefined) query.set("offset", String(params.offset));
  if (params.limit !== undefined) query.set("limit", String(params.limit));
  if (params.query !== undefined && params.query !== "") query.set("query", params.query);
  if (params.split !== undefined) query.set("split", params.split);
  const qs = query.toString();
  const body = await getJson(
    `/projects/${encodeURIComponent(name)}/data/samples${qs ? `?${qs}` : ""}`,
    token,
  );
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
  const query = new URLSearchParams();
  if (limit !== undefined) query.set("limit", String(limit));
  const qs = query.toString();
  const body = await getJson(
    `/projects/${encodeURIComponent(name)}/data/rejects${qs ? `?${qs}` : ""}`,
    token,
  );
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
  const query = new URLSearchParams();
  if (limit !== undefined) query.set("limit", String(limit));
  const qs = query.toString();
  const body = await getJson(
    `/projects/${encodeURIComponent(name)}/data/overlaps${qs ? `?${qs}` : ""}`,
    token,
  );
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

export type CatalogModelItem = {
  id: string;
  hf_id: string | null;
  series: string;
  family: string;
  params_b: number;
  tier: string;
  download_gb: number;
  chinese_score: number;
  summary: string;
  vram_lora_gb: number;
  vram_qlora_gb: number;
  vram_full_gb: number;
  feasible: boolean;
  recommended_method: string | null;
  liger_supported: boolean;
  cached: boolean;
};

export type ModelCatalogResponse = {
  models: CatalogModelItem[];
  series: string[];
  budget_gb: number | null;
  accelerator: string;
  target: string;
};

export type ModelCatalogQuery = {
  series?: string;
  tier?: string;
  q?: string;
  target?: string;
};

function parseCatalogModel(value: unknown): CatalogModelItem | null {
  const obj = asObject(value);
  const id = obj ? readString(obj, "id") : null;
  if (!obj || id === null) return null;
  return {
    id,
    hf_id: readString(obj, "hf_id"),
    series: readString(obj, "series") ?? "",
    family: readString(obj, "family") ?? "",
    params_b: readNumber(obj, "params_b") ?? 0,
    tier: readString(obj, "tier") ?? "",
    download_gb: readNumber(obj, "download_gb") ?? 0,
    chinese_score: readNumber(obj, "chinese_score") ?? 0,
    summary: readString(obj, "summary") ?? "",
    vram_lora_gb: readNumber(obj, "vram_lora_gb") ?? 0,
    vram_qlora_gb: readNumber(obj, "vram_qlora_gb") ?? 0,
    vram_full_gb: readNumber(obj, "vram_full_gb") ?? 0,
    feasible: obj.feasible === true,
    recommended_method: readString(obj, "recommended_method"),
    liger_supported: obj.liger_supported === true,
    cached: obj.cached === true,
  };
}

/** 读取五系列模型目录与当前硬件可行性/缓存状态（GET /api/models/catalog）。 */
export async function fetchModelCatalog(
  token: string,
  query: ModelCatalogQuery = {},
): Promise<ModelCatalogResponse> {
  const params = new URLSearchParams();
  if (query.series) params.set("series", query.series);
  if (query.tier) params.set("tier", query.tier);
  if (query.q) {
    if (query.q.length > 128) {
      throw new Error("搜索关键词不能超过 128 个字符");
    }
    params.set("q", query.q);
  }
  if (query.target) params.set("target", query.target);
  const qs = params.toString();
  const body = await getJson(`/models/catalog${qs ? `?${qs}` : ""}`, token);
  const obj = asObject(body);
  if (!obj) throw new Error("模型目录响应不合法");
  return {
    models: readArray(obj, "models")
      .map(parseCatalogModel)
      .filter((item): item is CatalogModelItem => item !== null),
    series: stringRows(obj, "series"),
    budget_gb: readNumber(obj, "budget_gb"),
    accelerator: readString(obj, "accelerator") ?? "cpu",
    target: readString(obj, "target") ?? (query.target ?? "local"),
  };
}

export type SchedulerKind =
  | "linear"
  | "cosine"
  | "cosine_with_restarts"
  | "polynomial"
  | "constant"
  | "constant_with_warmup";

export type EfficiencyPatch = {
  liger?: boolean | null;
  flash_attn?: boolean | null;
  packing?: boolean | null;
  offload_optimizer?: boolean | null;
};

export type ProjectConfigPatch = {
  epochs?: number | null;
  lr?: number | null;
  batch_size?: number | null;
  grad_accum?: number | null;
  cutoff_len?: number | null;
  lora_rank?: number | null;
  lora_alpha?: number | null;
  warmup_ratio?: number | null;
  scheduler?: SchedulerKind | null;
  efficiency?: EfficiencyPatch | null;
  method?: "full" | "lora" | "qlora" | null;
  precision?: "bf16" | "fp16" | null;
  model_id?: string | null;
  model_source?: "modelscope" | "hf" | "local" | "http" | null;
  force_overwrite?: boolean;
};

export type DriftAfterSummary = {
  has_drift: boolean;
  count: number;
  drifts: DriftEntry[];
};

export type ConfigDriftConflict = {
  detail: string;
  hint: string | null;
  hand_edited_files: string[];
  adopted_files: string[];
  drifts: DriftEntry[];
};

export type SaveProjectConfigResult = {
  ok: boolean;
  changes: SpecDiffChange[];
  warnings: string[];
  edit_id: string | null;
  overwritten: string[];
  drift_after: DriftAfterSummary;
  spec: JsonObject;
  replayed: boolean;
};

function parseDriftEntries(value: unknown): DriftEntry[] {
  if (!Array.isArray(value)) return [];
  return value.flatMap((entry) => {
    const obj = asObject(entry);
    const file = obj ? readString(obj, "file") : null;
    if (!obj || file === null) return [];
    return [
      {
        file,
        pointer: readString(obj, "pointer") ?? "",
        key: readString(obj, "key") ?? "",
        spec_value: obj.spec_value ?? null,
        code_value: obj.code_value ?? null,
      },
    ];
  });
}

/** 从 PUT /api/projects/{name}/config 的 409 ApiError 中提取结构化漂移冲突载荷。 */
export function parseDriftConflict(error: unknown): ConfigDriftConflict | null {
  if (!(error instanceof ApiError) || error.status !== 409 || !error.extra) return null;
  const hasConflictFields =
    "hand_edited_files" in error.extra ||
    "adopted_files" in error.extra ||
    "drifts" in error.extra;
  if (!hasConflictFields) return null;
  return {
    detail: error.detail,
    hint: error.hint,
    hand_edited_files: stringRows(error.extra, "hand_edited_files"),
    adopted_files: stringRows(error.extra, "adopted_files"),
    drifts: parseDriftEntries(error.extra.drifts),
  };
}

/** 漂移安全地写回可视化配置（PUT /api/projects/{name}/config）。 */
export async function saveProjectConfig(
  name: string,
  token: string,
  payload: ProjectConfigPatch,
  idempotencyKey?: string,
  target?: string,
): Promise<SaveProjectConfigResult> {
  const params = new URLSearchParams();
  if (target) params.set("target", target);
  const qs = params.toString();
  const body = await putJson(
    `/projects/${encodeURIComponent(name)}/config${qs ? `?${qs}` : ""}`,
    token,
    payload,
    idempotencyKey,
  );
  const obj = asObject(body);
  if (!obj) throw new Error("保存配置响应不合法");
  const changes: SpecDiffChange[] = readArray(obj, "changes").flatMap((item) => {
    const change = asObject(item);
    const loc = change ? readString(change, "loc") : null;
    if (!change || loc === null) return [];
    return [
      {
        loc,
        old: change.old ?? null,
        new: change.new ?? null,
        changed: change.changed === true,
      },
    ];
  });
  const driftAfterObj = readObject(obj, "drift_after");
  return {
    ok: obj.ok === true,
    changes,
    warnings: stringRows(obj, "warnings"),
    edit_id: readString(obj, "edit_id"),
    overwritten: stringRows(obj, "overwritten"),
    drift_after: {
      has_drift: driftAfterObj ? driftAfterObj.has_drift === true : false,
      count: driftAfterObj ? (readNumber(driftAfterObj, "count") ?? 0) : 0,
      drifts: driftAfterObj ? parseDriftEntries(driftAfterObj.drifts) : [],
    },
    spec: readObject(obj, "spec") ?? {},
    replayed: obj.replayed === true,
  };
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

export type StartPipelinePayload = {
  mode: "build" | "recommend";
  target: string;
};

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

function parseJobSignalFrame(frame: string): ParsedSignalFrame {
  let eventName = "";
  let idText = "";
  const dataLines: string[] = [];
  for (const line of frame.split("\n")) {
    if (line.startsWith(":")) continue;
    if (line.startsWith("event:")) eventName = line.slice(6).trim();
    else if (line.startsWith("id:")) idText = line.slice(3).trim();
    else if (line.startsWith("data:")) dataLines.push(line.slice(5).trimStart());
  }
  if (dataLines.length === 0) return { kind: "ignore" };
  let payload: JsonObject | null = null;
  try {
    payload = asObject(JSON.parse(dataLines.join("\n")) as unknown);
  } catch {
    return { kind: "ignore" };
  }
  if (!payload) return { kind: "ignore" };
  const frameId = parseNonNegativeInt(idText);
  if (!eventName && readString(payload, "type") === "error") {
    return { kind: "error", message: readString(payload, "message") ?? "事件流异常", id: frameId };
  }
  const resolvedEvent = eventName || readString(payload, "event") || "";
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
    const detail = problem?.detail || fallback;
    const apiError = new ApiError(
      response.status,
      detail,
      problem?.type ?? null,
      problem?.hint ?? null,
      problem?.code ?? null,
      asObject(raw),
    );
    return { message: errorText(apiError), apiError };
  } catch {
    // 忽略非 JSON 错误体，回退状态码文本。
    const apiError = new ApiError(response.status, fallback);
    return { message: `${response.status} ${fallback}`, apiError };
  }
}

type JobStreamState = {
  closed: boolean;
  failures: number;
  cursor: number;
  timer: ReturnType<typeof setTimeout> | null;
  controller: AbortController | null;
};

async function drainJobEventStream(
  response: Response,
  state: JobStreamState,
  onFrame: (frame: string) => boolean,
): Promise<boolean> {
  if (!response.body) return false;
  let reader: ReadableStreamDefaultReader<Uint8Array>;
  try {
    reader = response.body.getReader();
  } catch {
    return false;
  }
  const decoder = new TextDecoder();
  let buffer = "";
  let sawData = false;
  const drainBuffered = (): boolean => {
    let boundary = buffer.indexOf("\n\n");
    while (boundary >= 0) {
      if (onFrame(buffer.slice(0, boundary))) sawData = true;
      if (state.closed) return false;
      buffer = buffer.slice(boundary + 2);
      boundary = buffer.indexOf("\n\n");
    }
    return true;
  };
  try {
    for (;;) {
      let chunk: ReadableStreamReadResult<Uint8Array>;
      try {
        chunk = await reader.read();
      } catch {
        // 读取异常由外层按有界退避重连，避免吞掉业务回调同步抛错。
        return sawData;
      }
      if (state.closed) return sawData;
      if (chunk.done) {
        buffer = (buffer + decoder.decode()).replace(/\r\n/g, "\n");
        if (!drainBuffered()) return sawData;
        const tail = buffer.trim();
        if (tail.length > 0 && onFrame(tail)) sawData = true;
        break;
      }
      buffer = (buffer + decoder.decode(chunk.value, { stream: true })).replace(/\r\n/g, "\n");
      if (!drainBuffered()) return sawData;
    }
  } finally {
    if (state.closed) void reader.cancel().catch(() => {});
  }
  return sawData;
}

type JobEventContext = {
  url: (cursor: number) => string;
  token: string;
  handlers: JobEventHandlers;
  state: JobStreamState;
  close: () => void;
};

function scheduleJobEventReconnect(ctx: JobEventContext): void {
  const { state, handlers, close } = ctx;
  if (state.closed) return;
  if (state.failures >= JOB_EVENT_RECONNECT_DELAYS_MS.length) {
    close();
    handlers.onGiveup?.();
    return;
  }
  const delay = JOB_EVENT_RECONNECT_DELAYS_MS[state.failures];
  state.failures += 1;
  state.timer = setTimeout(() => {
    state.timer = null;
    if (!state.closed) void connectJobEventStream(ctx);
  }, delay);
}

function handleJobEventFrame(ctx: JobEventContext, rawFrame: string): boolean {
  const parsed = parseJobSignalFrame(rawFrame);
  if (parsed.kind === "ignore") return false;
  if (parsed.id !== null && parsed.id > ctx.state.cursor) ctx.state.cursor = parsed.id;
  if (parsed.kind === "error") {
    ctx.handlers.onError?.(parsed.message);
    return false;
  }
  ctx.handlers.onEvent(parsed.event);
  if (JOB_TERMINAL_EVENTS.has(parsed.event.event)) ctx.close();
  return true;
}

async function connectJobEventStream(ctx: JobEventContext): Promise<void> {
  const { state, handlers, close } = ctx;
  if (state.closed) return;
  const headers: Record<string, string> = authHeaders(ctx.token);
  if (state.cursor > 0) headers["Last-Event-ID"] = String(state.cursor);
  const controller = new AbortController();
  state.controller = controller;
  try {
    let response: Response;
    try {
      response = await fetch(ctx.url(state.cursor), { headers, signal: controller.signal });
    } catch {
      // 网络断开或异常走有界指数退避；主动 close() 后不会再重连。
      scheduleJobEventReconnect(ctx);
      return;
    }
    if (state.closed) return;
    if (!response.ok) {
      if (NON_RETRYABLE_SSE_STATUSES.has(response.status)) {
        const { message, apiError } = await readEventError(response);
        if (state.closed) return;
        handlers.onError?.(message, apiError);
        if (!state.closed) {
          close();
          handlers.onGiveup?.();
        }
        return;
      }
      scheduleJobEventReconnect(ctx);
      return;
    }
    const sawData = await drainJobEventStream(response, state, (raw) =>
      handleJobEventFrame(ctx, raw),
    );
    if (state.closed) return;
    if (sawData) state.failures = 0;
    scheduleJobEventReconnect(ctx);
  } finally {
    if (state.controller === controller) state.controller = null;
  }
}

/** 订阅任务命名 SSE 信号流（始终走 fetch，绝不用 EventSource，支持 Authorization 与 Last-Event-ID）。 */
export function streamJobEvents(
  name: string,
  jobId: string,
  token: string,
  handlers: JobEventHandlers,
  signal?: AbortSignal,
): { close: () => void } {
  const state: JobStreamState = {
    closed: false,
    failures: 0,
    cursor: 0,
    timer: null,
    controller: null,
  };
  const close = (): void => {
    if (state.closed) return;
    state.closed = true;
    if (state.timer !== null) {
      clearTimeout(state.timer);
      state.timer = null;
    }
    state.controller?.abort();
    state.controller = null;
    signal?.removeEventListener("abort", close);
  };
  const basePath = `${BASE}/projects/${encodeURIComponent(name)}/jobs/${encodeURIComponent(jobId)}/events`;
  const ctx: JobEventContext = {
    url: (cursor) => (cursor > 0 ? `${basePath}?last_event_id=${cursor}` : basePath),
    token,
    handlers,
    state,
    close,
  };
  if (signal?.aborted) {
    state.closed = true;
    return { close };
  }
  signal?.addEventListener("abort", close, { once: true });
  void connectJobEventStream(ctx);
  return { close };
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

function parseObjectList(source: JsonObject, key: string): JsonObject[] {
  return readArray(source, key).flatMap((item) => {
    const row = asObject(item);
    return row ? [row] : [];
  });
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
  const response = await fetch(
    `${BASE}/projects/${encodeURIComponent(name)}/jobs/${encodeURIComponent(jobId)}/logs/download`,
    { headers: authHeaders(token) },
  );
  if (!response.ok) {
    await throwFromResponse(response);
  }
  const blob = await response.blob();
  const filename = parseContentDispositionFilename(
    response.headers.get("content-disposition"),
    safeJobLogFallback(jobId),
  );
  triggerBlobDownload(blob, filename);
  return filename;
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


