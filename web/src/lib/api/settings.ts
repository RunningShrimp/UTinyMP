import type { components } from "../api.generated";
import {
  asObject,
  getJson,
  postJson,
  putJson,
  readNumber,
  readString,
  type OptionalKeys,
} from "./client";

// ---------------------------------------------------------------- 设置中心（REQ-ONB-003 / ADR-0025 决策 1）

export type SettingsSlotName = components["schemas"]["SettingsTestRequest"]["slot"];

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

export type LlmSlotPatch = OptionalKeys<components["schemas"]["LlmSlotPatch"], "clear_api_key">;

export type HubSettingsPatch = OptionalKeys<
  components["schemas"]["HubPatch"],
  "clear_hf_token" | "clear_modelscope_token"
>;

export type SettingsUpdatePayload = OptionalKeys<
  Omit<components["schemas"]["SettingsPatch"], "chat_llm" | "distill_teacher" | "eval_judge" | "hub">,
  | "clear_chat_llm_api_key"
  | "clear_distill_teacher_api_key"
  | "clear_eval_judge_api_key"
  | "clear_hf_token"
  | "clear_modelscope_token"
  | "clear_cache_root"
> & {
  chat_llm?: LlmSlotPatch | null;
  distill_teacher?: LlmSlotPatch | null;
  eval_judge?: LlmSlotPatch | null;
  hub?: HubSettingsPatch | null;
};

export type SettingsTestPayload = Omit<components["schemas"]["SettingsTestRequest"], "overrides"> & {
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

export type DoctorFixPayload = components["schemas"]["DoctorFixRequest"];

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

