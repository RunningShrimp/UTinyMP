import {
  asObject,
  buildQuery,
  getJson,
  parseObjectList,
  postJson,
  postJsonWithoutIdempotency,
  readFinite,
  readOptionalBoolean,
  readString,
  stringRows,
  type JsonObject,
} from "./client";
import { encodeProject } from "./v2_ops_eval";

// ---------------------------------------------------------------- Safe-AutoResearch

export type AutoResearchCurrency = "CNY" | "USD";
export type AutoResearchMetricName = "eval_loss" | "char_f1" | "grpo_reward" | "judge_win_rate";
export type AutoResearchRoundStatus = "succeeded" | "failed" | "skipped";
export type AutoResearchSessionStatus =
  | "active"
  | "stopped_budget"
  | "stopped_converged"
  | "rolled_back";

export type AutoResearchGoal = {
  metric: AutoResearchMetricName;
  target_value: number;
  min_delta: number;
};

export type AutoResearchBudget = {
  max_budget: number;
  currency: AutoResearchCurrency;
  max_rounds: number;
  cost_per_round_estimate: number;
  max_consecutive_no_improve: number;
};

export type AutoResearchPlanRequest = {
  goal: AutoResearchGoal;
  budget: AutoResearchBudget;
  allow_failure_driven_synth: boolean;
  confirm: boolean;
  note: string;
};

export type AutoResearchFailureCluster = {
  cluster_id: string;
  count: number;
  avg_f1: number;
  sample_prompts: string[];
  suggested_synth_count: number;
};

export type AutoResearchScheduleItem = {
  round_index: number;
  estimated_cost: number;
  cumulative_cost_estimate: number;
};

export type AutoResearchLeakAudit = {
  ok: boolean;
  exit_code: number;
  missing_splits: string[];
  overlap_count: number;
  message: string;
};

export type AutoResearchPlanResponse = {
  project: string;
  goal: AutoResearchGoal;
  budget: AutoResearchBudget;
  allow_failure_driven_synth: boolean;
  effective_max_rounds: number;
  worst_case_cost: number;
  worst_case_cost_decimal: string;
  round_schedule: AutoResearchScheduleItem[];
  failure_clusters: AutoResearchFailureCluster[];
  leak_audit: AutoResearchLeakAudit;
  active_job_ids: string[];
  warnings: string[];
  requires_approval: boolean;
  dry_run: boolean;
};

export type AutoResearchRoundRecord = {
  round_index: number;
  status: AutoResearchRoundStatus;
  exp_id: string | null;
  dataset_version: string | null;
  mutation: JsonObject;
  metric_value: number | null;
  cost_spent: number;
  currency: AutoResearchCurrency;
  evidence_path: string | null;
  reason: string;
  improved: boolean;
  recorded_at: string;
};

export type AutoResearchNextMutation = {
  changes: JsonObject;
  requires_fresh_exp: boolean;
  touches_test_set: boolean;
  rationale: string;
};

export type AutoResearchSession = {
  run_id: string;
  project: string;
  status: AutoResearchSessionStatus;
  goal: AutoResearchGoal;
  budget: AutoResearchBudget;
  allow_failure_driven_synth: boolean;
  note: string;
  actor: string;
  baseline_spec_sha256: string;
  baseline_exp_id: string | null;
  total_cost: number;
  rounds: AutoResearchRoundRecord[];
  best_round: number | null;
  best_metric_value: number | null;
  consecutive_no_improve: number;
  stop_reason: string;
  failure_clusters: AutoResearchFailureCluster[];
  next_mutation: AutoResearchNextMutation | null;
  rolled_back_to_round: number | null;
  rolled_back_at: string | null;
  created_at: string;
  updated_at: string;
};

export type AutoResearchSessionResponse = {
  session: AutoResearchSession;
  replayed?: boolean;
};

export type AutoResearchListResponse = {
  sessions: AutoResearchSession[];
  count: number;
};

export type RoundOutcomeInput = {
  round_index: number;
  status: AutoResearchRoundStatus;
  exp_id?: string | null;
  dataset_version?: string | null;
  mutation?: JsonObject;
  metric_value?: number | null;
  cost_spent?: number;
  currency?: AutoResearchCurrency;
  evidence_path?: string | null;
  reason?: string;
};

export type AutoResearchRollbackRequest = {
  target_round?: number | null;
  confirm: boolean;
  note?: string;
};

const AR_METRICS = new Set<string>(["eval_loss", "char_f1", "grpo_reward", "judge_win_rate"]);
const AR_CURRENCIES = new Set<string>(["CNY", "USD"]);
const AR_ROUND_STATUSES = new Set<string>(["succeeded", "failed", "skipped"]);
const AR_SESSION_STATUSES = new Set<string>([
  "active",
  "stopped_budget",
  "stopped_converged",
  "rolled_back",
]);

function readArMetric(raw: string | null): AutoResearchMetricName {
  return raw !== null && AR_METRICS.has(raw) ? (raw as AutoResearchMetricName) : "char_f1";
}

function readArCurrency(raw: string | null): AutoResearchCurrency {
  return raw !== null && AR_CURRENCIES.has(raw) ? (raw as AutoResearchCurrency) : "CNY";
}

function readArRoundStatus(raw: string | null): AutoResearchRoundStatus {
  return raw !== null && AR_ROUND_STATUSES.has(raw) ? (raw as AutoResearchRoundStatus) : "failed";
}

function readArSessionStatus(raw: string | null): AutoResearchSessionStatus {
  return raw !== null && AR_SESSION_STATUSES.has(raw)
    ? (raw as AutoResearchSessionStatus)
    : "active";
}

function parseArGoal(raw: unknown): AutoResearchGoal {
  const obj = asObject(raw);
  if (!obj) throw new Error("AutoResearch goal 响应不合法");
  return {
    metric: readArMetric(readString(obj, "metric")),
    target_value: readFinite(obj, "target_value") ?? 0,
    min_delta: readFinite(obj, "min_delta") ?? 0,
  };
}

function parseArBudget(raw: unknown): AutoResearchBudget {
  const obj = asObject(raw);
  if (!obj) throw new Error("AutoResearch budget 响应不合法");
  return {
    max_budget: readFinite(obj, "max_budget") ?? 0,
    currency: readArCurrency(readString(obj, "currency")),
    max_rounds: readFinite(obj, "max_rounds") ?? 1,
    cost_per_round_estimate: readFinite(obj, "cost_per_round_estimate") ?? 0,
    max_consecutive_no_improve: readFinite(obj, "max_consecutive_no_improve") ?? 3,
  };
}

function parseFailureClusters(source: JsonObject): AutoResearchFailureCluster[] {
  return parseObjectList(source, "failure_clusters").map((item) => ({
    cluster_id: readString(item, "cluster_id") ?? "unknown",
    count: readFinite(item, "count") ?? 0,
    avg_f1: readFinite(item, "avg_f1") ?? 0,
    sample_prompts: stringRows(item, "sample_prompts"),
    suggested_synth_count: readFinite(item, "suggested_synth_count") ?? 0,
  }));
}

function parseArPlan(body: unknown): AutoResearchPlanResponse {
  const obj = asObject(body);
  if (!obj) throw new Error("AutoResearch 预演响应不合法");
  const leakObj = asObject(obj.leak_audit) ?? {};
  const worstNum = readFinite(obj, "worst_case_cost") ?? 0;
  return {
    project: readString(obj, "project") ?? "",
    goal: parseArGoal(obj.goal),
    budget: parseArBudget(obj.budget),
    allow_failure_driven_synth: obj.allow_failure_driven_synth === true,
    effective_max_rounds: readFinite(obj, "effective_max_rounds") ?? 0,
    worst_case_cost: worstNum,
    worst_case_cost_decimal: readString(obj, "worst_case_cost_decimal") ?? String(worstNum),
    round_schedule: parseObjectList(obj, "round_schedule").map((item) => ({
      round_index: readFinite(item, "round_index") ?? 0,
      estimated_cost: readFinite(item, "estimated_cost") ?? 0,
      cumulative_cost_estimate: readFinite(item, "cumulative_cost_estimate") ?? 0,
    })),
    failure_clusters: parseFailureClusters(obj),
    leak_audit: {
      ok: leakObj.ok === true,
      exit_code: readFinite(leakObj, "exit_code") ?? 0,
      missing_splits: stringRows(leakObj, "missing_splits"),
      overlap_count: readFinite(leakObj, "overlap_count") ?? 0,
      message: readString(leakObj, "message") ?? "",
    },
    active_job_ids: stringRows(obj, "active_job_ids"),
    warnings: stringRows(obj, "warnings"),
    requires_approval: obj.requires_approval !== false,
    dry_run: obj.dry_run !== false,
  };
}

function parseArRound(obj: JsonObject): AutoResearchRoundRecord {
  return {
    round_index: readFinite(obj, "round_index") ?? 0,
    status: readArRoundStatus(readString(obj, "status")),
    exp_id: readString(obj, "exp_id"),
    dataset_version: readString(obj, "dataset_version"),
    mutation: asObject(obj.mutation) ?? {},
    metric_value: readFinite(obj, "metric_value"),
    cost_spent: readFinite(obj, "cost_spent") ?? 0,
    currency: readArCurrency(readString(obj, "currency")),
    evidence_path: readString(obj, "evidence_path"),
    reason: readString(obj, "reason") ?? "",
    improved: obj.improved === true,
    recorded_at: readString(obj, "recorded_at") ?? "",
  };
}

function parseNextMutation(raw: unknown): AutoResearchNextMutation | null {
  const obj = asObject(raw);
  // 后端在会话停止或已回滚时返回空对象 {}。
  if (!obj || Object.keys(obj).length === 0) return null;
  return {
    changes: asObject(obj.changes) ?? {},
    requires_fresh_exp: obj.requires_fresh_exp === true,
    touches_test_set: obj.touches_test_set === true,
    rationale: readString(obj, "rationale") ?? "",
  };
}

function parseArSession(raw: unknown): AutoResearchSession {
  const obj = asObject(raw);
  const runId = obj ? readString(obj, "run_id") : null;
  if (!obj || !runId) throw new Error("AutoResearch 会话响应不合法");
  return {
    run_id: runId,
    project: readString(obj, "project") ?? "",
    status: readArSessionStatus(readString(obj, "status")),
    goal: parseArGoal(obj.goal),
    budget: parseArBudget(obj.budget),
    allow_failure_driven_synth: obj.allow_failure_driven_synth === true,
    note: readString(obj, "note") ?? "",
    actor: readString(obj, "actor") ?? "web",
    baseline_spec_sha256: readString(obj, "baseline_spec_sha256") ?? "",
    baseline_exp_id: readString(obj, "baseline_exp_id"),
    total_cost: readFinite(obj, "total_cost") ?? 0,
    rounds: parseObjectList(obj, "rounds").map(parseArRound),
    best_round: readFinite(obj, "best_round"),
    best_metric_value: readFinite(obj, "best_metric_value"),
    consecutive_no_improve: readFinite(obj, "consecutive_no_improve") ?? 0,
    stop_reason: readString(obj, "stop_reason") ?? "",
    failure_clusters: parseFailureClusters(obj),
    next_mutation: parseNextMutation(obj.next_mutation),
    rolled_back_to_round: readFinite(obj, "rolled_back_to_round"),
    rolled_back_at: readString(obj, "rolled_back_at"),
    created_at: readString(obj, "created_at") ?? "",
    updated_at: readString(obj, "updated_at") ?? "",
  };
}

function parseArSessionResponse(body: unknown): AutoResearchSessionResponse {
  const obj = asObject(body);
  if (!obj) throw new Error("AutoResearch 会话包裹响应不合法");
  return {
    session: parseArSession(obj.session),
    replayed: readOptionalBoolean(obj, "replayed"),
  };
}

/** 零副作用预演 Safe-AutoResearch 预算、R2 防泄露预检与失败聚类。 */
export async function planAutoResearch(
  project: string,
  payload: AutoResearchPlanRequest,
  token: string,
): Promise<AutoResearchPlanResponse> {
  const body = await postJsonWithoutIdempotency(
    `/projects/${encodeProject(project)}/autoresearch/plan`,
    token,
    payload,
  );
  return parseArPlan(body);
}

/** 按工程拉取 Safe-AutoResearch 会话列表。 */
export async function listAutoResearchSessions(
  project: string,
  token: string,
  limit = 20,
): Promise<AutoResearchListResponse> {
  const qs = buildQuery({ limit });
  const body = await getJson(`/projects/${encodeProject(project)}/autoresearch${qs}`, token);
  const obj = asObject(body);
  if (!obj) throw new Error("AutoResearch 列表响应不合法");
  const sessions = parseObjectList(obj, "sessions").map(parseArSession);
  return { sessions, count: readFinite(obj, "count") ?? sessions.length };
}

/** 创建 Safe-AutoResearch 会话（R4 写操作，强制带 Idempotency-Key）。 */
export async function createAutoResearchSession(
  project: string,
  payload: AutoResearchPlanRequest,
  token: string,
  idempotencyKey?: string,
): Promise<AutoResearchSessionResponse> {
  const body = await postJson(
    `/projects/${encodeProject(project)}/autoresearch`,
    token,
    payload,
    idempotencyKey,
  );
  return parseArSessionResponse(body);
}

/** 查询单个 Safe-AutoResearch 会话详情。 */
export async function getAutoResearchSession(
  project: string,
  runId: string,
  token: string,
): Promise<AutoResearchSessionResponse> {
  const body = await getJson(
    `/projects/${encodeProject(project)}/autoresearch/${encodeURIComponent(runId)}`,
    token,
  );
  return parseArSessionResponse(body);
}

/** 上报单轮实验结果并推进预算/收敛状态机（带 Idempotency-Key）。 */
export async function recordAutoResearchRound(
  project: string,
  runId: string,
  payload: RoundOutcomeInput,
  token: string,
  idempotencyKey?: string,
): Promise<AutoResearchSessionResponse> {
  const body = await postJson(
    `/projects/${encodeProject(project)}/autoresearch/${encodeURIComponent(runId)}/rounds`,
    token,
    payload,
    idempotencyKey,
  );
  return parseArSessionResponse(body);
}

/** 非破坏性回滚 Safe-AutoResearch 会话（R4 写操作，强制带 Idempotency-Key）。 */
export async function rollbackAutoResearch(
  project: string,
  runId: string,
  payload: AutoResearchRollbackRequest,
  token: string,
  idempotencyKey?: string,
): Promise<AutoResearchSessionResponse> {
  const body = await postJson(
    `/projects/${encodeProject(project)}/autoresearch/${encodeURIComponent(runId)}/rollback`,
    token,
    payload,
    idempotencyKey,
  );
  return parseArSessionResponse(body);
}

export {
  compareModelUpgrade,
  fetchRftGraderPresets,
  getUpgradeReport,
  listUpgradeReports,
  planModelUpgrade,
  testRftGrader,
  type EvalSnapshotInput,
  type RftBatchGraderReport,
  type RftGraderResult,
  type RftGraderRule,
  type RftGraderSample,
  type RftGraderSpec,
  type RftRuleKind,
  type RftRuleOutcome,
  type UpgradeCompareRequest,
  type UpgradeFrozenTest,
  type UpgradeMetricDelta,
  type UpgradeMigrationWarning,
  type UpgradeModelProfile,
  type UpgradeModelSource,
  type UpgradePairDelta,
  type UpgradePlanRequest,
  type UpgradePlanResponse,
  type UpgradePlanStep,
  type UpgradePrimaryMetric,
  type UpgradeReportListResponse,
  type UpgradeReportResponse,
  type UpgradeReportSummary,
  type UpgradeSampleComparison,
  type UpgradeVerdict,
  type UpgradeVramFit,
} from "./v2_ops_eval";
