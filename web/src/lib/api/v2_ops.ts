import {
  asObject,
  buildQuery,
  getJson,
  parseObjectList,
  postJson,
  postJsonWithoutIdempotency,
  readArray,
  readNumber,
  readNumberRecord,
  readOptionalBoolean,
  readString,
  stringRows,
  type JsonObject,
} from "./client";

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
const UPGRADE_VERDICTS = new Set<string>([
  "use_new_base_directly",
  "need_new_finetune",
  "upgrade_and_finetune",
  "keep_old",
  "inconclusive",
]);
const RFT_RULE_KINDS = new Set<string>([
  "exact_match",
  "regex",
  "json_schema",
  "python_sandbox",
  "rubric_judge",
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

function readUpgradeVerdict(raw: string | null): UpgradeVerdict {
  return raw !== null && UPGRADE_VERDICTS.has(raw) ? (raw as UpgradeVerdict) : "inconclusive";
}

function readRftRuleKind(raw: string | null): RftRuleKind {
  return raw !== null && RFT_RULE_KINDS.has(raw) ? (raw as RftRuleKind) : "exact_match";
}

function parseArGoal(raw: unknown): AutoResearchGoal {
  const obj = asObject(raw);
  if (!obj) throw new Error("AutoResearch goal 响应不合法");
  return {
    metric: readArMetric(readString(obj, "metric")),
    target_value: readNumber(obj, "target_value") ?? 0,
    min_delta: readNumber(obj, "min_delta") ?? 0,
  };
}

function parseArBudget(raw: unknown): AutoResearchBudget {
  const obj = asObject(raw);
  if (!obj) throw new Error("AutoResearch budget 响应不合法");
  return {
    max_budget: readNumber(obj, "max_budget") ?? 0,
    currency: readArCurrency(readString(obj, "currency")),
    max_rounds: readNumber(obj, "max_rounds") ?? 1,
    cost_per_round_estimate: readNumber(obj, "cost_per_round_estimate") ?? 0,
    max_consecutive_no_improve: readNumber(obj, "max_consecutive_no_improve") ?? 3,
  };
}

function parseFailureClusters(source: JsonObject): AutoResearchFailureCluster[] {
  return parseObjectList(source, "failure_clusters").map((item) => ({
    cluster_id: readString(item, "cluster_id") ?? "unknown",
    count: readNumber(item, "count") ?? 0,
    avg_f1: readNumber(item, "avg_f1") ?? 0,
    sample_prompts: stringRows(item, "sample_prompts"),
    suggested_synth_count: readNumber(item, "suggested_synth_count") ?? 0,
  }));
}

function parseArPlan(body: unknown): AutoResearchPlanResponse {
  const obj = asObject(body);
  if (!obj) throw new Error("AutoResearch 预演响应不合法");
  const leakObj = asObject(obj.leak_audit) ?? {};
  const worstNum = readNumber(obj, "worst_case_cost") ?? 0;
  return {
    project: readString(obj, "project") ?? "",
    goal: parseArGoal(obj.goal),
    budget: parseArBudget(obj.budget),
    allow_failure_driven_synth: obj.allow_failure_driven_synth === true,
    effective_max_rounds: readNumber(obj, "effective_max_rounds") ?? 0,
    worst_case_cost: worstNum,
    worst_case_cost_decimal: readString(obj, "worst_case_cost_decimal") ?? String(worstNum),
    round_schedule: parseObjectList(obj, "round_schedule").map((item) => ({
      round_index: readNumber(item, "round_index") ?? 0,
      estimated_cost: readNumber(item, "estimated_cost") ?? 0,
      cumulative_cost_estimate: readNumber(item, "cumulative_cost_estimate") ?? 0,
    })),
    failure_clusters: parseFailureClusters(obj),
    leak_audit: {
      ok: leakObj.ok === true,
      exit_code: readNumber(leakObj, "exit_code") ?? 0,
      missing_splits: stringRows(leakObj, "missing_splits"),
      overlap_count: readNumber(leakObj, "overlap_count") ?? 0,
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
    round_index: readNumber(obj, "round_index") ?? 0,
    status: readArRoundStatus(readString(obj, "status")),
    exp_id: readString(obj, "exp_id"),
    dataset_version: readString(obj, "dataset_version"),
    mutation: asObject(obj.mutation) ?? {},
    metric_value: readNumber(obj, "metric_value"),
    cost_spent: readNumber(obj, "cost_spent") ?? 0,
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
    total_cost: readNumber(obj, "total_cost") ?? 0,
    rounds: parseObjectList(obj, "rounds").map(parseArRound),
    best_round: readNumber(obj, "best_round"),
    best_metric_value: readNumber(obj, "best_metric_value"),
    consecutive_no_improve: readNumber(obj, "consecutive_no_improve") ?? 0,
    stop_reason: readString(obj, "stop_reason") ?? "",
    failure_clusters: parseFailureClusters(obj),
    next_mutation: parseNextMutation(obj.next_mutation),
    rolled_back_to_round: readNumber(obj, "rolled_back_to_round"),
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

function encodeProject(name: string): string {
  return encodeURIComponent(name);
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
  return { sessions, count: readNumber(obj, "count") ?? sessions.length };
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

// ---------------------------------------------------------------- 基座换代回归（Upgrade Regression）

export type UpgradeModelSource = "modelscope" | "hf" | "local";
export type UpgradePrimaryMetric = "char_f1" | "loss" | "ppl" | "pass_rate";
export type UpgradeVerdict =
  | "use_new_base_directly"
  | "need_new_finetune"
  | "upgrade_and_finetune"
  | "keep_old"
  | "inconclusive";

export type UpgradePlanRequest = {
  new_model_id: string;
  new_model_source: UpgradeModelSource;
  dataset_version?: string;
  target?: string;
};

export type UpgradeModelProfile = {
  id: string;
  source: string | null;
  family: string;
  series: string | null;
  generation: string | null;
  params_b: number | null;
  modality: string;
  supports_thinking: boolean;
  in_catalog: boolean;
};

export type UpgradeFrozenTest = {
  path: string;
  present: boolean;
  sha256: string | null;
  rows: number;
  bytes: number;
  dataset_version: string | null;
};

export type UpgradeVramFit = {
  target: string;
  hardware_known: boolean;
  accelerator: string | null;
  budget_gb: number | null;
  current_method: string;
  cutoff_len: number;
  task: string;
  params_b_used: number;
  estimated_gb: number;
  by_method: Record<string, number>;
  fits: boolean | null;
  recommended_method: string | null;
};

export type UpgradeMigrationWarning = {
  code: string;
  severity: string;
  message: string;
};

export type UpgradePlanStep = {
  step: number;
  id: string;
  title: string;
  model_id: string;
  output_dir: string;
  uses_frozen_test: boolean;
  mutates_project_yaml: boolean;
  condition: string | null;
};

export type UpgradePlanResponse = {
  project: string;
  read_only: boolean;
  target: string;
  current_model: UpgradeModelProfile;
  new_model: UpgradeModelProfile;
  frozen_test: UpgradeFrozenTest;
  vram_fit: UpgradeVramFit;
  migration_warnings: UpgradeMigrationWarning[];
  warnings: string[];
  workspace_isolated_dir: string;
  steps: UpgradePlanStep[];
};

export type EvalSnapshotInput = {
  label: string;
  model_id: string;
  exp_id?: string | null;
  metrics: Record<string, number>;
  samples?: JsonObject[];
};

export type UpgradeCompareRequest = {
  old_finetuned: EvalSnapshotInput;
  new_base: EvalSnapshotInput;
  new_finetuned?: EvalSnapshotInput | null;
  primary_metric?: UpgradePrimaryMetric;
  min_gain?: number;
  max_regression_rate?: number;
  save?: boolean;
  expected_test_sha256?: string;
};

export type UpgradePairDelta = {
  raw_delta: number;
  gain: number;
  improved: boolean | null;
};

export type UpgradeMetricDelta = {
  direction: "higher" | "lower";
  old_finetuned: number | null;
  new_base: number | null;
  new_finetuned: number | null;
  new_base_vs_old: UpgradePairDelta | null;
  new_finetuned_vs_old: UpgradePairDelta | null;
  new_finetuned_vs_new_base: UpgradePairDelta | null;
};

export type UpgradeSampleComparison = {
  compared_label: string;
  aligned_count: number;
  scored_count: number;
  unmatched_old: number;
  unmatched_candidate: number;
  improved: number;
  regressed: number;
  unchanged: number;
  regression_rate: number;
  top_regressions: JsonObject[];
  top_wins: JsonObject[];
};

export type UpgradeReportResponse = {
  report_id: string | null;
  saved: boolean;
  replayed?: boolean;
  project: string;
  actor: string;
  created_at: string;
  primary_metric: string;
  direction: "higher" | "lower";
  thresholds: { min_gain: number; max_regression_rate: number };
  verdict: UpgradeVerdict;
  verdict_reason: string;
  compared_against: string;
  base_vs_old_regression_rate: number;
  metric_deltas: Record<string, UpgradeMetricDelta>;
  sample_comparison: UpgradeSampleComparison;
  test_sha256_verified?: boolean | null;
  json_path: string | null;
  md_path: string | null;
  audit_ref: string | null;
};

export type UpgradeReportSummary = {
  report_id: string;
  created_at: string | null;
  verdict: UpgradeVerdict | null;
  verdict_reason: string | null;
  primary_metric: string | null;
  old_model_id: string | null;
  new_base_model_id: string | null;
  new_finetuned_model_id: string | null;
  regression_rate: number | null;
  scored_count: number | null;
  json_path: string;
  md_path: string;
};

export type UpgradeReportListResponse = {
  items: UpgradeReportSummary[];
  count: number;
};

function parseUpgradeModelProfile(raw: unknown): UpgradeModelProfile {
  const obj = asObject(raw) ?? {};
  return {
    id: readString(obj, "id") ?? "",
    source: readString(obj, "source"),
    family: readString(obj, "family") ?? "custom",
    series: readString(obj, "series"),
    generation: readString(obj, "generation"),
    params_b: readNumber(obj, "params_b"),
    modality: readString(obj, "modality") ?? "text",
    supports_thinking: obj.supports_thinking === true,
    in_catalog: obj.in_catalog === true,
  };
}

function parseUpgradePlan(body: unknown): UpgradePlanResponse {
  const obj = asObject(body);
  if (!obj) throw new Error("基座换代规划响应不合法");
  const testObj = asObject(obj.frozen_test) ?? {};
  const vramObj = asObject(obj.vram_fit) ?? {};
  return {
    project: readString(obj, "project") ?? "",
    read_only: obj.read_only !== false,
    target: readString(obj, "target") ?? "local",
    current_model: parseUpgradeModelProfile(obj.current_model),
    new_model: parseUpgradeModelProfile(obj.new_model),
    frozen_test: {
      path: readString(testObj, "path") ?? "datasets/validated/test.jsonl",
      present: testObj.present === true,
      sha256: readString(testObj, "sha256"),
      rows: readNumber(testObj, "rows") ?? 0,
      bytes: readNumber(testObj, "bytes") ?? 0,
      dataset_version: readString(testObj, "dataset_version"),
    },
    vram_fit: {
      target: readString(vramObj, "target") ?? "local",
      hardware_known: vramObj.hardware_known === true,
      accelerator: readString(vramObj, "accelerator"),
      budget_gb: readNumber(vramObj, "budget_gb"),
      current_method: readString(vramObj, "current_method") ?? "lora",
      cutoff_len: readNumber(vramObj, "cutoff_len") ?? 0,
      task: readString(vramObj, "task") ?? "",
      params_b_used: readNumber(vramObj, "params_b_used") ?? 0,
      estimated_gb: readNumber(vramObj, "estimated_gb") ?? 0,
      by_method: readNumberRecord(vramObj, "by_method") ?? {},
      fits: typeof vramObj.fits === "boolean" ? vramObj.fits : null,
      recommended_method: readString(vramObj, "recommended_method"),
    },
    migration_warnings: parseObjectList(obj, "migration_warnings").map((item) => ({
      code: readString(item, "code") ?? "",
      severity: readString(item, "severity") ?? "info",
      message: readString(item, "message") ?? "",
    })),
    warnings: stringRows(obj, "warnings"),
    workspace_isolated_dir: readString(obj, "workspace_isolated_dir") ?? "",
    steps: parseObjectList(obj, "steps").map((item) => ({
      step: readNumber(item, "step") ?? 0,
      id: readString(item, "id") ?? "",
      title: readString(item, "title") ?? "",
      model_id: readString(item, "model_id") ?? "",
      output_dir: readString(item, "output_dir") ?? "",
      uses_frozen_test: item.uses_frozen_test === true,
      mutates_project_yaml: item.mutates_project_yaml === true,
      condition: readString(item, "condition"),
    })),
  };
}

function parsePairDelta(raw: unknown): UpgradePairDelta | null {
  const obj = asObject(raw);
  if (!obj) return null;
  return {
    raw_delta: readNumber(obj, "raw_delta") ?? 0,
    gain: readNumber(obj, "gain") ?? 0,
    improved: typeof obj.improved === "boolean" ? obj.improved : null,
  };
}

function parseMetricDeltas(raw: unknown): Record<string, UpgradeMetricDelta> {
  const obj = asObject(raw);
  if (!obj) return {};
  const out: Record<string, UpgradeMetricDelta> = {};
  for (const [key, entry] of Object.entries(obj)) {
    const item = asObject(entry);
    if (!item) continue;
    out[key] = {
      direction: readString(item, "direction") === "lower" ? "lower" : "higher",
      old_finetuned: readNumber(item, "old_finetuned"),
      new_base: readNumber(item, "new_base"),
      new_finetuned: readNumber(item, "new_finetuned"),
      new_base_vs_old: parsePairDelta(item.new_base_vs_old),
      new_finetuned_vs_old: parsePairDelta(item.new_finetuned_vs_old),
      new_finetuned_vs_new_base: parsePairDelta(item.new_finetuned_vs_new_base),
    };
  }
  return out;
}

function parseUpgradeReport(body: unknown): UpgradeReportResponse {
  const obj = asObject(body);
  if (!obj) throw new Error("基座换代回归报告响应不合法");
  const thObj = asObject(obj.thresholds) ?? {};
  const scObj = asObject(obj.sample_comparison) ?? {};
  const verifiedRaw = obj.test_sha256_verified;
  return {
    report_id: readString(obj, "report_id"),
    saved: obj.saved === true,
    replayed: readOptionalBoolean(obj, "replayed"),
    project: readString(obj, "project") ?? "",
    actor: readString(obj, "actor") ?? "web",
    created_at: readString(obj, "created_at") ?? "",
    primary_metric: readString(obj, "primary_metric") ?? "",
    direction: readString(obj, "direction") === "lower" ? "lower" : "higher",
    thresholds: {
      min_gain: readNumber(thObj, "min_gain") ?? 0,
      max_regression_rate: readNumber(thObj, "max_regression_rate") ?? 0,
    },
    verdict: readUpgradeVerdict(readString(obj, "verdict")),
    verdict_reason: readString(obj, "verdict_reason") ?? "",
    compared_against: readString(obj, "compared_against") ?? "",
    base_vs_old_regression_rate: readNumber(obj, "base_vs_old_regression_rate") ?? 0,
    metric_deltas: parseMetricDeltas(obj.metric_deltas),
    sample_comparison: {
      compared_label: readString(scObj, "compared_label") ?? "",
      aligned_count: readNumber(scObj, "aligned_count") ?? 0,
      scored_count: readNumber(scObj, "scored_count") ?? 0,
      unmatched_old: readNumber(scObj, "unmatched_old") ?? 0,
      unmatched_candidate: readNumber(scObj, "unmatched_candidate") ?? 0,
      improved: readNumber(scObj, "improved") ?? 0,
      regressed: readNumber(scObj, "regressed") ?? 0,
      unchanged: readNumber(scObj, "unchanged") ?? 0,
      regression_rate: readNumber(scObj, "regression_rate") ?? 0,
      top_regressions: parseObjectList(scObj, "top_regressions"),
      top_wins: parseObjectList(scObj, "top_wins"),
    },
    test_sha256_verified:
      typeof verifiedRaw === "boolean" || verifiedRaw === null ? verifiedRaw : undefined,
    json_path: readString(obj, "json_path"),
    md_path: readString(obj, "md_path"),
    audit_ref: readString(obj, "audit_ref"),
  };
}

/** 只读干跑规划基座换代（不修改 project.yaml 与冻结测试集）。 */
export async function planModelUpgrade(
  project: string,
  payload: UpgradePlanRequest,
  token: string,
): Promise<UpgradePlanResponse> {
  const cleanPayload: UpgradePlanRequest = {
    new_model_id: payload.new_model_id,
    new_model_source: payload.new_model_source,
    ...(payload.dataset_version ? { dataset_version: payload.dataset_version } : {}),
    ...(payload.target ? { target: payload.target } : {}),
  };
  const body = await postJsonWithoutIdempotency(
    `/projects/${encodeProject(project)}/upgrade-regression/plan`,
    token,
    cleanPayload,
  );
  return parseUpgradePlan(body);
}

/** 执行三方回归对比；save=true 时携带 Idempotency-Key，支持可选 expected_test_sha256。 */
export async function compareModelUpgrade(
  project: string,
  payload: UpgradeCompareRequest,
  token: string,
  idempotencyKey?: string,
): Promise<UpgradeReportResponse> {
  const shouldSave = payload.save !== false;
  const trimmedHash = payload.expected_test_sha256?.trim();
  const wirePayload: UpgradeCompareRequest = {
    old_finetuned: payload.old_finetuned,
    new_base: payload.new_base,
    ...(payload.new_finetuned !== undefined ? { new_finetuned: payload.new_finetuned } : {}),
    ...(payload.primary_metric ? { primary_metric: payload.primary_metric } : {}),
    ...(payload.min_gain !== undefined ? { min_gain: payload.min_gain } : {}),
    ...(payload.max_regression_rate !== undefined
      ? { max_regression_rate: payload.max_regression_rate }
      : {}),
    save: shouldSave,
    ...(trimmedHash ? { expected_test_sha256: trimmedHash } : {}),
  };
  const path = `/projects/${encodeProject(project)}/upgrade-regression/compare`;
  const body = shouldSave
    ? await postJson(path, token, wirePayload, idempotencyKey)
    : await postJsonWithoutIdempotency(path, token, wirePayload);
  return parseUpgradeReport(body);
}

/** 读取工程下已落盘的基座换代回归报告摘要列表。 */
export async function listUpgradeReports(
  project: string,
  token: string,
  limit = 20,
): Promise<UpgradeReportListResponse> {
  const qs = buildQuery({ limit });
  const body = await getJson(`/projects/${encodeProject(project)}/upgrade-regression${qs}`, token);
  const obj = asObject(body);
  if (!obj) throw new Error("基座换代报告列表响应不合法");
  const items = parseObjectList(obj, "items")
    .map((item): UpgradeReportSummary | null => {
      const reportId = readString(item, "report_id");
      if (!reportId) return null;
      const verdictRaw = readString(item, "verdict");
      return {
        report_id: reportId,
        created_at: readString(item, "created_at"),
        verdict: verdictRaw !== null ? readUpgradeVerdict(verdictRaw) : null,
        verdict_reason: readString(item, "verdict_reason"),
        primary_metric: readString(item, "primary_metric"),
        old_model_id: readString(item, "old_model_id"),
        new_base_model_id: readString(item, "new_base_model_id"),
        new_finetuned_model_id: readString(item, "new_finetuned_model_id"),
        regression_rate: readNumber(item, "regression_rate"),
        scored_count: readNumber(item, "scored_count"),
        json_path: readString(item, "json_path") ?? "",
        md_path: readString(item, "md_path") ?? "",
      };
    })
    .filter((row): row is UpgradeReportSummary => row !== null);
  return { items, count: readNumber(obj, "count") ?? items.length };
}

/** 读取单份不可变基座换代回归报告详情。 */
export async function getUpgradeReport(
  project: string,
  reportId: string,
  token: string,
): Promise<UpgradeReportResponse> {
  const body = await getJson(
    `/projects/${encodeProject(project)}/upgrade-regression/${encodeURIComponent(reportId)}`,
    token,
  );
  return parseUpgradeReport(body);
}

// ---------------------------------------------------------------- RFT 声明式评分器

export type RftRuleKind =
  | "exact_match"
  | "regex"
  | "json_schema"
  | "python_sandbox"
  | "rubric_judge";

export type RftGraderRule = {
  id: string;
  kind: RftRuleKind;
  weight: number;
  description: string;
  params: JsonObject;
};

export type RftGraderSpec = {
  name: string;
  description: string;
  pass_threshold: number;
  rules: RftGraderRule[];
};

export type RftGraderSample = {
  prompt: string;
  response: string;
  expected?: string | null;
  metadata?: JsonObject;
};

export type RftRuleOutcome = {
  rule_id: string;
  kind: RftRuleKind;
  weight: number;
  score: number;
  passed: boolean;
  reason: string;
  dry_run: boolean;
  rendered_prompt: string | null;
  warnings: string[];
};

export type RftGraderResult = {
  grader_name: string;
  score: number;
  pass_threshold: number;
  passed: boolean;
  outcomes: RftRuleOutcome[];
  dry_run: boolean;
  warnings: string[];
};

export type RftBatchGraderReport = {
  grader_name: string;
  pass_threshold: number;
  total: number;
  passed_count: number;
  pass_rate: number;
  mean_score: number;
  dry_run: boolean;
  results: RftGraderResult[];
};

function parseRftRule(obj: JsonObject): RftGraderRule | null {
  const id = readString(obj, "id");
  if (!id) return null;
  return {
    id,
    kind: readRftRuleKind(readString(obj, "kind")),
    weight: readNumber(obj, "weight") ?? 1,
    description: readString(obj, "description") ?? "",
    params: asObject(obj.params) ?? {},
  };
}

function parseRftSpec(raw: unknown): RftGraderSpec | null {
  const obj = asObject(raw);
  const name = obj ? readString(obj, "name") : null;
  if (!obj || !name) return null;
  const rules = parseObjectList(obj, "rules")
    .map(parseRftRule)
    .filter((item): item is RftGraderRule => item !== null);
  return {
    name,
    description: readString(obj, "description") ?? "",
    pass_threshold: readNumber(obj, "pass_threshold") ?? 0.7,
    rules,
  };
}

function parseRftOutcome(obj: JsonObject): RftRuleOutcome {
  return {
    rule_id: readString(obj, "rule_id") ?? "",
    kind: readRftRuleKind(readString(obj, "kind")),
    weight: readNumber(obj, "weight") ?? 1,
    score: readNumber(obj, "score") ?? 0,
    passed: obj.passed === true,
    reason: readString(obj, "reason") ?? "",
    dry_run: obj.dry_run === true,
    rendered_prompt: readString(obj, "rendered_prompt"),
    warnings: stringRows(obj, "warnings"),
  };
}

function parseRftResult(obj: JsonObject): RftGraderResult {
  return {
    grader_name: readString(obj, "grader_name") ?? "",
    score: readNumber(obj, "score") ?? 0,
    pass_threshold: readNumber(obj, "pass_threshold") ?? 0,
    passed: obj.passed === true,
    outcomes: parseObjectList(obj, "outcomes").map(parseRftOutcome),
    dry_run: obj.dry_run === true,
    warnings: stringRows(obj, "warnings"),
  };
}

/** 读取内置 RFT 评分器预设列表（只读）。 */
export async function fetchRftGraderPresets(token: string): Promise<RftGraderSpec[]> {
  const body = await getJson("/rft/graders/presets", token);
  const obj = asObject(body);
  if (!obj) throw new Error("RFT 评分器预设响应不合法");
  return readArray(obj, "presets")
    .map(parseRftSpec)
    .filter((item): item is RftGraderSpec => item !== null);
}

/** HTTP 安全试算 RFT 评分器（硬编码 allow_python_sandbox: false，禁远程代码执行）。 */
export async function testRftGrader(
  payload: { spec: RftGraderSpec; samples: RftGraderSample[] },
  token: string,
): Promise<RftBatchGraderReport> {
  const body = await postJsonWithoutIdempotency("/rft/graders/test", token, {
    spec: payload.spec,
    samples: payload.samples,
    allow_python_sandbox: false,
  });
  const obj = asObject(body);
  if (!obj) throw new Error("RFT 评分器试算响应不合法");
  return {
    grader_name: readString(obj, "grader_name") ?? payload.spec.name,
    pass_threshold: readNumber(obj, "pass_threshold") ?? payload.spec.pass_threshold,
    total: readNumber(obj, "total") ?? 0,
    passed_count: readNumber(obj, "passed_count") ?? 0,
    pass_rate: readNumber(obj, "pass_rate") ?? 0,
    mean_score: readNumber(obj, "mean_score") ?? 0,
    dry_run: obj.dry_run === true,
    results: parseObjectList(obj, "results").map(parseRftResult),
  };
}
