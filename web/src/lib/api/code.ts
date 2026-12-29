import type { components } from "../api.generated";
import {
  ApiError,
  asObject,
  buildQuery,
  getJson,
  postJson,
  putJson,
  readArray,
  readNumber,
  readObject,
  readString,
  stringRows,
  type JsonObject,
  type OptionalKeys,
} from "./client";
import type { SpecDiffChange } from "./projects";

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

export type RegenerateResolution = components["schemas"]["RegenerateResolveRequest"]["resolutions"][string];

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


export type SchedulerKind = NonNullable<components["schemas"]["ConfigUpdateRequest"]["scheduler"]>;

export type EfficiencyPatch = components["schemas"]["EfficiencyPatch"];

export type ProjectConfigPatch = OptionalKeys<
  Omit<components["schemas"]["ConfigUpdateRequest"], "efficiency">,
  "force_overwrite"
> & {
  efficiency?: EfficiencyPatch | null;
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
  const qs = buildQuery({ target });
  const body = await putJson(
    `/projects/${encodeURIComponent(name)}/config${qs}`,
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

