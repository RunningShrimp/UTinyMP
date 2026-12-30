import type { components } from "../api.generated";
import {
  asObject,
  deleteJson,
  downloadBlob,
  getJson,
  isSafeDownloadFilename,
  patchJson,
  postJson,
  readArray,
  readNumber,
  readObject,
  readString,
  stringRows,
  type JsonObject,
  type OptionalKeys,
} from "./client";

// ---------------------------------------------------------------- 工程规格与详情解析（共享给 projects.ts）

export type SpecError = {
  loc: string;
  message: string;
};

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

export function parseTaskBrief(value: unknown): TaskBrief | null {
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

export function parseDetail(value: unknown): ProjectDetail | null {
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

// ---------------------------------------------------------------- 生命周期、回收站与教程示例（REQ-ONB-001/005）

export type RenameProjectResult = {
  name: string;
  display_name: string;
  audit_ref: string;
  project: ProjectDetail;
  replayed: boolean;
};

export type CloneProjectPayload = components["schemas"]["CloneRequest"];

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

export type CleanCheckpointsPayload = OptionalKeys<
  components["schemas"]["CheckpointCleanRequest"],
  "keep_latest_resumable"
>;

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


export type VerifyIssue = {
  check: string;
  message: string;
};

export type VerifyProjectResult = {
  ok: boolean;
  standalone: boolean;
  checks: Record<string, string[]>;
  errors: VerifyIssue[];
  notes: VerifyIssue[];
  cli: string;
  trust_boundary: string;
};

function parseVerifyIssues(value: unknown): VerifyIssue[] {
  if (!Array.isArray(value)) return [];
  return value.flatMap((item): VerifyIssue[] => {
    const row = asObject(item);
    const check = row ? readString(row, "check") : null;
    if (!row || check === null) return [];
    return [{ check, message: readString(row, "message") ?? "" }];
  });
}

/** 触发工程契约验收（SPEC / G1–G6，POST /api/projects/{name}/verify）。 */
export async function verifyProject(
  name: string,
  token: string,
  standalone = false,
): Promise<VerifyProjectResult> {
  const body = await postJson(
    `/projects/${encodeURIComponent(name)}/verify`,
    token,
    { standalone },
  );
  const obj = asObject(body);
  if (!obj) throw new Error("工程验收响应不合法");
  const checksObj = readObject(obj, "checks") ?? {};
  const checks: Record<string, string[]> = {};
  for (const [key, list] of Object.entries(checksObj)) {
    if (Array.isArray(list)) {
      checks[key] = list.filter((item): item is string => typeof item === "string");
    }
  }
  return {
    ok: obj.ok === true,
    standalone: obj.standalone === true,
    checks,
    errors: parseVerifyIssues(obj.errors),
    notes: parseVerifyIssues(obj.notes),
    cli: readString(obj, "cli") ?? "",
    trust_boundary: readString(obj, "trust_boundary") ?? "",
  };
}

/** 鉴权下载工程代码骨架 ZIP（GET /api/projects/{name}/export/archive，不含数据/权重/密钥）。 */
export async function downloadProjectArchive(name: string, token: string): Promise<string> {
  const cleanedName = name.replace(/[^A-Za-z0-9._-]+/g, "_").replace(/^[._-]+|[._-]+$/g, "");
  const candidate = cleanedName ? `${cleanedName}-project.zip` : "project.zip";
  const fallback = isSafeDownloadFilename(candidate) ? candidate : "project.zip";
  return downloadBlob(`/projects/${encodeURIComponent(name)}/export/archive`, token, fallback);
}
