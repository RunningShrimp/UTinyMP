import type { components } from "../api.generated";
import {
  asObject,
  buildQuery,
  fetchAllPages,
  getJson,
  postJson,
  readArray,
  readNumber,
  readObject,
  readString,
  stringRows,
  type JsonObject,
  type OptionalKeys,
} from "./client";
import {
  parseDetail,
  type ProjectDetail,
} from "./projects_manage";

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

export function fetchHealth(token: string): Promise<Health | null> {
  return getJson("/health", token).then(parseHealth);
}

export function fetchProjects(token: string): Promise<ProjectSummary[]> {
  return fetchAllPages("/projects", token, { itemsKey: "projects", parseItem: parseSummary });
}

export function fetchProject(name: string, token: string): Promise<ProjectDetail | null> {
  return getJson(`/projects/${encodeURIComponent(name)}`, token).then(parseDetail);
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
  const query = buildQuery({ target });
  const body = await getJson(`/projects/${encodeURIComponent(name)}/recommend${query}`, token);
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
  const query = buildQuery({ target });
  const body = await postJson(
    `/projects/${encodeURIComponent(name)}/recommend/apply${query}`,
    token,
  );
  const parsed = parseRecommend(body, true);
  if (!parsed) throw new Error("推荐响应不合法");
  return parsed;
}


// ---------------------------------------------------------------- 新建工程 / 上传导入 / 评测 / Playground（ADR-0022）

export type CreateProjectMethod = NonNullable<components["schemas"]["CreateProjectRequest"]["method"]>;

export type CreateProjectPayload = OptionalKeys<components["schemas"]["CreateProjectRequest"], "task">;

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

export {
  cleanCheckpoints,
  cloneProject,
  createTutorialProject,
  downloadProjectArchive,
  getProjectDisk,
  listTrash,
  parseTaskBrief,
  purgeTrash,
  renameProject,
  restoreTrash,
  trashProject,
  verifyProject,
  type AcceptanceItem,
  type CheckpointDiskItem,
  type CleanCheckpointsPayload,
  type CleanCheckpointsResult,
  type CloneProjectPayload,
  type CloneProjectResult,
  type CreateTutorialResult,
  type LoraSpec,
  type PipelineStep,
  type ProjectAction,
  type ProjectDetail,
  type ProjectDiskUsage,
  type PurgeTrashResult,
  type RenameProjectResult,
  type RestoreTrashResult,
  type RuntimeSpec,
  type Spec,
  type SpecError,
  type TaskBrief,
  type TrainingSpec,
  type TrainingStep,
  type TrashItem,
  type TrashProjectResult,
  type TutorialSummary,
  type VerifyIssue,
  type VerifyProjectResult,
} from "./projects_manage";
