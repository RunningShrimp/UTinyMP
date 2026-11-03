const BASE = "/api";

export class ApiError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.status = status;
    this.name = "ApiError";
  }
}

export type Health = {
  ok: boolean;
  version: string;
  root: string;
};

export type SpecError = {
  loc: string;
  message: string;
};

export type PipelineStep = {
  id: string;
  type: string;
};

export type ProjectSpec = {
  apiVersion: string;
  kind: string;
  metadata: { name?: string; description?: string };
  model?: { id?: string };
  training?: {
    task?: string;
    method?: string;
    backend?: { strategy?: string; candidates?: string[] };
  };
  data?: {
    sources?: { id?: string; path?: string }[];
    pipeline?: PipelineStep[];
  };
};

export type ProjectEntry = {
  name: string;
  valid: boolean;
  errors: SpecError[];
  spec: ProjectSpec | null;
};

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

function authHeaders(token: string): HeadersInit {
  return token ? { Authorization: `Bearer ${token}` } : {};
}

async function getJson<T>(path: string, token: string): Promise<T> {
  const response = await fetch(`${BASE}${path}`, { headers: authHeaders(token) });
  if (!response.ok) {
    let detail = response.statusText;
    try {
      const body = (await response.json()) as { detail?: string };
      if (body.detail) detail = body.detail;
    } catch {
      // 非 JSON 错误体保留状态文本
    }
    throw new ApiError(response.status, `${response.status} ${detail}`);
  }
  return (await response.json()) as T;
}

export function fetchHealth(token: string): Promise<Health> {
  return getJson<Health>("/health", token);
}

export async function fetchProjects(token: string): Promise<ProjectEntry[]> {
  const body = await getJson<{ projects: ProjectEntry[] }>("/projects", token);
  return body.projects;
}

export async function fetchJobs(name: string, token: string): Promise<Job[]> {
  const body = await getJson<{ jobs: Job[] }>(`/projects/${encodeURIComponent(name)}/jobs`, token);
  return body.jobs;
}
