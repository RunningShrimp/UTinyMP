import {
  asObject,
  buildQuery,
  getJson,
  parseObjectList,
  postJson,
  postJsonWithoutIdempotency,
  readArray,
  readFinite,
  readNumberRecord,
  readOptionalBoolean,
  readString,
  stringRows,
  type JsonObject,
} from "./client";

export function encodeProject(name: string): string {
  return encodeURIComponent(name);
}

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

function readUpgradeVerdict(raw: string | null): UpgradeVerdict {
  return raw !== null && UPGRADE_VERDICTS.has(raw) ? (raw as UpgradeVerdict) : "inconclusive";
}

function readRftRuleKind(raw: string | null): RftRuleKind {
  return raw !== null && RFT_RULE_KINDS.has(raw) ? (raw as RftRuleKind) : "exact_match";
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
    params_b: readFinite(obj, "params_b"),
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
      rows: readFinite(testObj, "rows") ?? 0,
      bytes: readFinite(testObj, "bytes") ?? 0,
      dataset_version: readString(testObj, "dataset_version"),
    },
    vram_fit: {
      target: readString(vramObj, "target") ?? "local",
      hardware_known: vramObj.hardware_known === true,
      accelerator: readString(vramObj, "accelerator"),
      budget_gb: readFinite(vramObj, "budget_gb"),
      current_method: readString(vramObj, "current_method") ?? "lora",
      cutoff_len: readFinite(vramObj, "cutoff_len") ?? 0,
      task: readString(vramObj, "task") ?? "",
      params_b_used: readFinite(vramObj, "params_b_used") ?? 0,
      estimated_gb: readFinite(vramObj, "estimated_gb") ?? 0,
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
      step: readFinite(item, "step") ?? 0,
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
    raw_delta: readFinite(obj, "raw_delta") ?? 0,
    gain: readFinite(obj, "gain") ?? 0,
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
      old_finetuned: readFinite(item, "old_finetuned"),
      new_base: readFinite(item, "new_base"),
      new_finetuned: readFinite(item, "new_finetuned"),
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
      min_gain: readFinite(thObj, "min_gain") ?? 0,
      max_regression_rate: readFinite(thObj, "max_regression_rate") ?? 0,
    },
    verdict: readUpgradeVerdict(readString(obj, "verdict")),
    verdict_reason: readString(obj, "verdict_reason") ?? "",
    compared_against: readString(obj, "compared_against") ?? "",
    base_vs_old_regression_rate: readFinite(obj, "base_vs_old_regression_rate") ?? 0,
    metric_deltas: parseMetricDeltas(obj.metric_deltas),
    sample_comparison: {
      compared_label: readString(scObj, "compared_label") ?? "",
      aligned_count: readFinite(scObj, "aligned_count") ?? 0,
      scored_count: readFinite(scObj, "scored_count") ?? 0,
      unmatched_old: readFinite(scObj, "unmatched_old") ?? 0,
      unmatched_candidate: readFinite(scObj, "unmatched_candidate") ?? 0,
      improved: readFinite(scObj, "improved") ?? 0,
      regressed: readFinite(scObj, "regressed") ?? 0,
      unchanged: readFinite(scObj, "unchanged") ?? 0,
      regression_rate: readFinite(scObj, "regression_rate") ?? 0,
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
        regression_rate: readFinite(item, "regression_rate"),
        scored_count: readFinite(item, "scored_count"),
        json_path: readString(item, "json_path") ?? "",
        md_path: readString(item, "md_path") ?? "",
      };
    })
    .filter((row): row is UpgradeReportSummary => row !== null);
  return { items, count: readFinite(obj, "count") ?? items.length };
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
    weight: readFinite(obj, "weight") ?? 1,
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
    pass_threshold: readFinite(obj, "pass_threshold") ?? 0.7,
    rules,
  };
}

function parseRftOutcome(obj: JsonObject): RftRuleOutcome {
  return {
    rule_id: readString(obj, "rule_id") ?? "",
    kind: readRftRuleKind(readString(obj, "kind")),
    weight: readFinite(obj, "weight") ?? 1,
    score: readFinite(obj, "score") ?? 0,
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
    score: readFinite(obj, "score") ?? 0,
    pass_threshold: readFinite(obj, "pass_threshold") ?? 0,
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
    pass_threshold: readFinite(obj, "pass_threshold") ?? payload.spec.pass_threshold,
    total: readFinite(obj, "total") ?? 0,
    passed_count: readFinite(obj, "passed_count") ?? 0,
    pass_rate: readFinite(obj, "pass_rate") ?? 0,
    mean_score: readFinite(obj, "mean_score") ?? 0,
    dry_run: obj.dry_run === true,
    results: parseObjectList(obj, "results").map(parseRftResult),
  };
}
