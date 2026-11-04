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

export type ProjectDetail = {
  name: string;
  valid: boolean;
  errors: SpecError[];
  spec: Spec | null;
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
  return {
    name,
    valid: obj.valid === true,
    errors,
    spec: parseSpec(obj.spec),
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
  };
}

function authHeaders(token: string): HeadersInit {
  return token ? { Authorization: `Bearer ${token}` } : {};
}

async function getJson(path: string, token: string): Promise<unknown> {
  const response = await fetch(`${BASE}${path}`, { headers: authHeaders(token) });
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
