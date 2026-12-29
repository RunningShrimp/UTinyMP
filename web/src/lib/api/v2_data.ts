import {
  BASE,
  asObject,
  authHeaders,
  getJson,
  postJson,
  postJsonWithoutIdempotency,
  readArray,
  readFinite,
  readJson,
  readNumber,
  readNumberRecord,
  readObject,
  readString,
  resolveApiUrl,
  stringRows,
  type JsonObject,
} from "./client";

// ------------------------------------------------ v2.0 数据摄取 / Trace / Distill 2.0

export type DocEngineChoice = "auto" | "builtin" | "docling" | "mineru";

export type DocEnginesStatus = {
  builtin: boolean;
  docling: boolean;
  mineru: boolean;
  supported_extensions: string[];
};

export type DocParseOptions = {
  engine?: DocEngineChoice;
  maxChars?: number;
  overlapChars?: number;
};

export type DocChunkItem = {
  chunk_id: string | null;
  group_id: string | null;
  section_title: string;
  text: string;
  char_count: number | null;
  estimated_tokens: number | null;
};

export type DocParseResult = {
  filename: string;
  format: string;
  engine_used: string;
  sections_count: number;
  chunks_count: number;
  group_count: number;
  split_preview: Record<string, number>;
  preview_chunks: DocChunkItem[];
  warnings: string[];
};

export type DocToSeedsPayload = {
  chunks: Array<{
    chunk_id?: string | null;
    group_id?: string | null;
    section_title?: string;
    text: string;
    char_count?: number | null;
    estimated_tokens?: number | null;
  }>;
  instruction_prefix?: string;
};

export type DocToSeedsResult = {
  ok: boolean;
  written: number;
  seeds_path: string;
  backup_path: string | null;
  group_count: number;
  replayed: boolean;
};

export type TraceFormat = "auto" | "langfuse" | "phoenix" | "openai_jsonl" | "litellm";
export type TraceStripSystemMode = "none" | "repeated" | "all";
export type TracePiiMode = "detect" | "redact" | "reject";

export type TraceParsePayload = {
  content: string;
  format?: TraceFormat;
  strip_system_prompt?: TraceStripSystemMode;
  pii_mode?: TracePiiMode;
};

export type TraceMessage = {
  role: string;
  content: string;
};

export type TracePreviewRow = {
  messages: TraceMessage[];
};

export type TraceParseResult = {
  format_detected: string;
  total_lines: number;
  parsed_count: number;
  skipped_count: number;
  stripped_system_count: number;
  pii_counts: Record<string, number>;
  redacted_pii_count: number;
  rejected_pii_count: number;
  secret_detected: boolean;
  blocked_by_secret: boolean;
  warnings: string[];
  preview_rows: TracePreviewRow[];
};

export type TraceImportPayload = TraceParsePayload & {
  rebuild?: boolean;
};

export type TraceImportResult = {
  ok: boolean;
  format_detected: string;
  total_lines: number;
  parsed_count: number;
  skipped_count: number;
  stripped_system_count: number;
  pii_counts: Record<string, number>;
  redacted_pii_count: number;
  rejected_pii_count: number;
  secret_detected: boolean;
  blocked_by_secret: boolean;
  warnings: string[];
  imported_count: number;
  filtered_test_overlap_count: number;
  rows: number;
  snapshot: string | null;
  readiness: JsonObject | null;
  profile_warning: string | null;
  audit_ref: string | null;
  source_tag: string;
  rebuilt: boolean;
  rebuild_error: JsonObject | string | null;
  leakage: JsonObject | null;
  replayed: boolean;
};

export type KlDirection = "reverse_kl" | "forward_kl" | "jsd";

export type OpdPlanInput = {
  student_model_id: string;
  teacher_model_id: string;
  teacher_endpoint: string;
  sample_count: number;
  max_seq_len: number;
  kl_direction?: KlDirection;
  chunked_logits?: boolean;
  top_k_logprobs?: number;
  temperature?: number;
};

export type SdftPlanInput = {
  base_model_id: string;
  sample_count: number;
  replay_ratio?: number;
  ema_decay?: number;
  kl_weight?: number;
  max_seq_len?: number;
};

export type DistillV2PlanPayload =
  | { mode: "opd"; opd: OpdPlanInput }
  | { mode: "sdft"; sdft: SdftPlanInput };

export type DistillV2PlanResult = {
  mode: "opd" | "sdft";
  project_name: string | null;
  dry_run: boolean;
  requires_external_teacher: boolean;
  requires_prefix_full_vocab_logprobs?: boolean;
  teacher_endpoint?: string;
  student_params_b?: number;
  student_params_source?: string;
  teacher_params_b?: number;
  teacher_params_source?: string;
  base_params_b?: number;
  base_params_source?: string;
  vram_estimate: Record<string, number | boolean>;
  token_budget: Record<string, number>;
  warnings: string[];
  recipe: JsonObject;
};

export type RulerCandidateInput = {
  candidate_id: string;
  output: string;
};

export type RulerGroupPayload = {
  prompt: string;
  candidates: RulerCandidateInput[];
  rubric_criteria: string[];
  reference?: string | null;
  length_penalty?: number;
};

export type RulerCandidateScore = {
  candidate_id: string;
  rank: number;
  score: number;
  advantage: number;
  length_chars: number;
  length_penalty: number;
  rubric_score: number | null;
  reference_score: number | null;
  grader_score: number | null;
  grader_passed: boolean | null;
};

export type RulerGroupResult = {
  prompt_len: number;
  scoring_source: string;
  group_size: number;
  mean_score: number;
  std_score: number;
  winner_ids: string[];
  tie_detected: boolean;
  dry_run: boolean;
  warnings: string[];
  results: RulerCandidateScore[];
};

function requireObject(raw: unknown, label: string): JsonObject {
  const obj = asObject(raw);
  if (!obj) {
    throw new Error(`${label}响应格式异常：期望 JSON 对象`);
  }
  return obj;
}

function readBool(source: JsonObject, key: string, fallback = false): boolean {
  const value = source[key];
  return typeof value === "boolean" ? value : fallback;
}

function readScalarRecord(source: JsonObject, key: string): Record<string, number | boolean> {
  const obj = readObject(source, key);
  if (!obj) return {};
  const out: Record<string, number | boolean> = {};
  for (const [entryKey, entryVal] of Object.entries(obj)) {
    if ((typeof entryVal === "number" && Number.isFinite(entryVal)) || typeof entryVal === "boolean") {
      out[entryKey] = entryVal;
    }
  }
  return out;
}

function readRebuildError(source: JsonObject, key: string): JsonObject | string | null {
  const raw = source[key];
  if (typeof raw === "string") return raw;
  return asObject(raw);
}

function parseDocChunkItem(raw: unknown): DocChunkItem | null {
  const row = asObject(raw);
  if (!row) return null;
  const text = readString(row, "text");
  if (text === null) return null;
  return {
    chunk_id: readString(row, "chunk_id"),
    group_id: readString(row, "group_id"),
    section_title: readString(row, "section_title") ?? "",
    text,
    char_count: readFinite(row, "char_count"),
    estimated_tokens: readFinite(row, "estimated_tokens"),
  };
}

function parseTracePreviewRows(obj: JsonObject): TracePreviewRow[] {
  const rows: TracePreviewRow[] = [];
  for (const item of readArray(obj, "preview_rows")) {
    const row = asObject(item);
    if (!row) continue;
    const messages: TraceMessage[] = [];
    for (const msgRaw of readArray(row, "messages")) {
      const msg = asObject(msgRaw);
      if (!msg) continue;
      const role = readString(msg, "role");
      const content = readString(msg, "content");
      if (role !== null && content !== null) {
        messages.push({ role, content });
      }
    }
    rows.push({ messages });
  }
  return rows;
}

function parseTraceCommonCounts(obj: JsonObject) {
  return {
    format_detected: readString(obj, "format_detected") ?? "unknown",
    total_lines: readFinite(obj, "total_lines") ?? 0,
    parsed_count: readFinite(obj, "parsed_count") ?? 0,
    skipped_count: readFinite(obj, "skipped_count") ?? 0,
    stripped_system_count: readFinite(obj, "stripped_system_count") ?? 0,
    pii_counts: readNumberRecord(obj, "pii_counts") ?? {},
    redacted_pii_count: readFinite(obj, "redacted_pii_count") ?? 0,
    rejected_pii_count: readFinite(obj, "rejected_pii_count") ?? 0,
    secret_detected: readBool(obj, "secret_detected"),
    blocked_by_secret: readBool(obj, "blocked_by_secret"),
    warnings: stringRows(obj, "warnings"),
  };
}

function parseRulerCandidateScore(raw: unknown): RulerCandidateScore | null {
  const row = asObject(raw);
  if (!row) return null;
  const candidateId = readString(row, "candidate_id");
  const rank = readFinite(row, "rank");
  const score = readFinite(row, "score");
  const advantage = readFinite(row, "advantage");
  if (candidateId === null || rank === null || score === null || advantage === null) return null;
  const graderPassed = row.grader_passed;
  return {
    candidate_id: candidateId,
    rank,
    score,
    advantage,
    length_chars: readFinite(row, "length_chars") ?? 0,
    length_penalty: readFinite(row, "length_penalty") ?? 0,
    rubric_score: readFinite(row, "rubric_score"),
    reference_score: readFinite(row, "reference_score"),
    grader_score: readFinite(row, "grader_score"),
    grader_passed: typeof graderPassed === "boolean" ? graderPassed : null,
  };
}

function buildTraceRequestBody(payload: TraceParsePayload, rebuild?: boolean): JsonObject {
  const body: JsonObject = { content: payload.content };
  if (payload.format !== undefined) body.format = payload.format;
  if (payload.strip_system_prompt !== undefined) {
    body.strip_system_prompt = payload.strip_system_prompt;
  }
  if (payload.pii_mode !== undefined) body.pii_mode = payload.pii_mode;
  if (rebuild !== undefined) body.rebuild = rebuild;
  return body;
}

function buildPlanRequestBody(payload: DistillV2PlanPayload): JsonObject {
  // 后端严格要求 mode=opd 仅传 opd、mode=sdft 仅传 sdft，避免发送另一分支字段。
  if (payload.mode === "opd") {
    return { mode: "opd", opd: { ...payload.opd } };
  }
  return { mode: "sdft", sdft: { ...payload.sdft } };
}

/** 探测本机可用的文档解析引擎与支持的文档后缀。 */
export async function fetchDocEngines(token: string): Promise<DocEnginesStatus> {
  const obj = requireObject(await getJson("/data/doc-engines", token), "文档引擎探测");
  return {
    builtin: readBool(obj, "builtin"),
    docling: readBool(obj, "docling"),
    mineru: readBool(obj, "mineru"),
    supported_extensions: stringRows(obj, "supported_extensions"),
  };
}

/** 上传文档做防泄漏章节切块预览（不手设 Content-Type，交由浏览器生成 multipart boundary）。 */
export async function parseProjectDocument(
  token: string,
  name: string,
  file: File,
  opts?: DocParseOptions,
): Promise<DocParseResult> {
  const form = new FormData();
  form.append("file", file);
  if (opts?.engine) form.append("engine", opts.engine);
  if (opts?.maxChars !== undefined && Number.isFinite(opts.maxChars) && opts.maxChars >= 0) {
    form.append("max_chars", String(Math.trunc(opts.maxChars)));
  }
  if (
    opts?.overlapChars !== undefined &&
    Number.isFinite(opts.overlapChars) &&
    opts.overlapChars >= 0
  ) {
    form.append("overlap_chars", String(Math.trunc(opts.overlapChars)));
  }
  const response = await fetch(
    resolveApiUrl(`${BASE}/projects/${encodeURIComponent(name)}/data/documents/parse`),
    { method: "POST", headers: authHeaders(token), body: form },
  );
  const obj = requireObject(await readJson(response), "文档解析预览");
  const chunks: DocChunkItem[] = [];
  for (const item of readArray(obj, "preview_chunks")) {
    const parsed = parseDocChunkItem(item);
    if (parsed) chunks.push(parsed);
  }
  return {
    filename: readString(obj, "filename") ?? file.name,
    format: readString(obj, "format") ?? "",
    engine_used: readString(obj, "engine_used") ?? "",
    sections_count: readFinite(obj, "sections_count") ?? 0,
    chunks_count: readFinite(obj, "chunks_count") ?? 0,
    group_count: readFinite(obj, "group_count") ?? 0,
    split_preview: readNumberRecord(obj, "split_preview") ?? {},
    preview_chunks: chunks,
    warnings: stringRows(obj, "warnings"),
  };
}

/** 将文档切块原子写入项目 distill/tasks/seeds.jsonl（带 Idempotency-Key 防止重复覆盖）。 */
export async function saveDocumentChunksAsSeeds(
  token: string,
  name: string,
  payload: DocToSeedsPayload,
  idemKey?: string,
): Promise<DocToSeedsResult> {
  const body: JsonObject = {
    chunks: payload.chunks.map((chunk) => {
      const entry: JsonObject = { text: chunk.text };
      if (chunk.chunk_id !== undefined) entry.chunk_id = chunk.chunk_id;
      if (chunk.group_id !== undefined) entry.group_id = chunk.group_id;
      if (chunk.section_title !== undefined) entry.section_title = chunk.section_title;
      if (chunk.char_count !== undefined) entry.char_count = chunk.char_count;
      if (chunk.estimated_tokens !== undefined) entry.estimated_tokens = chunk.estimated_tokens;
      return entry;
    }),
  };
  if (payload.instruction_prefix !== undefined) {
    body.instruction_prefix = payload.instruction_prefix;
  }
  const raw = await postJson(
    `/projects/${encodeURIComponent(name)}/data/documents/to-seeds`,
    token,
    body,
    idemKey,
  );
  const obj = requireObject(raw, "写入蒸馏种子");
  return {
    ok: readBool(obj, "ok"),
    written: readFinite(obj, "written") ?? 0,
    seeds_path: readString(obj, "seeds_path") ?? "",
    backup_path: readString(obj, "backup_path"),
    group_count: readFinite(obj, "group_count") ?? 0,
    replayed: readBool(obj, "replayed"),
  };
}

/** 零写入预览解析外部生产 Trace（Langfuse / Phoenix / OpenAI JSONL / LiteLLM）。 */
export async function parseProjectTraces(
  token: string,
  name: string,
  payload: TraceParsePayload,
): Promise<TraceParseResult> {
  const raw = await postJsonWithoutIdempotency(
    `/projects/${encodeURIComponent(name)}/data/traces/parse`,
    token,
    buildTraceRequestBody(payload),
  );
  const obj = requireObject(raw, "Trace 解析预览");
  return {
    ...parseTraceCommonCounts(obj),
    preview_rows: parseTracePreviewRows(obj),
  };
}

/** 导入外部生产 Trace 到 raw.jsonl（带 Idempotency-Key，支持可选重建训练集）。 */
export async function importProjectTraces(
  token: string,
  name: string,
  payload: TraceImportPayload,
  idemKey?: string,
): Promise<TraceImportResult> {
  const raw = await postJson(
    `/projects/${encodeURIComponent(name)}/data/traces/import`,
    token,
    buildTraceRequestBody(payload, payload.rebuild ?? false),
    idemKey,
  );
  const obj = requireObject(raw, "Trace 导入");
  return {
    ok: readBool(obj, "ok"),
    ...parseTraceCommonCounts(obj),
    imported_count: readFinite(obj, "imported_count") ?? 0,
    filtered_test_overlap_count: readFinite(obj, "filtered_test_overlap_count") ?? 0,
    rows: readFinite(obj, "rows") ?? 0,
    snapshot: readString(obj, "snapshot"),
    readiness: readObject(obj, "readiness"),
    profile_warning: readString(obj, "profile_warning"),
    audit_ref: readString(obj, "audit_ref"),
    source_tag: readString(obj, "source_tag") ?? "trace",
    rebuilt: readBool(obj, "rebuilt"),
    rebuild_error: readRebuildError(obj, "rebuild_error"),
    leakage: readObject(obj, "leakage"),
    replayed: readBool(obj, "replayed"),
  };
}

/** Distill v2.0（OPD / SDFT）只读干跑规划：估算显存与 token 预算并生成可移植配方。 */
export async function planDistillV2(
  token: string,
  name: string,
  payload: DistillV2PlanPayload,
): Promise<DistillV2PlanResult> {
  const raw = await postJsonWithoutIdempotency(
    `/projects/${encodeURIComponent(name)}/distill/v2/plan`,
    token,
    buildPlanRequestBody(payload),
  );
  const obj = requireObject(raw, "Distill v2.0 干跑规划");
  const rawMode = readString(obj, "mode");
  if (rawMode !== "opd" && rawMode !== "sdft") {
    throw new Error(`Distill v2.0 干跑规划响应 mode 异常：${rawMode ?? "缺失"}`);
  }
  const mode: "opd" | "sdft" = rawMode;
  const result: DistillV2PlanResult = {
    mode,
    project_name: readString(obj, "project_name"),
    dry_run: readBool(obj, "dry_run", true),
    requires_external_teacher: readBool(obj, "requires_external_teacher"),
    vram_estimate: readScalarRecord(obj, "vram_estimate"),
    token_budget: readNumberRecord(obj, "token_budget") ?? {},
    warnings: stringRows(obj, "warnings"),
    recipe: readObject(obj, "recipe") ?? {},
  };
  if (typeof obj.requires_prefix_full_vocab_logprobs === "boolean") {
    result.requires_prefix_full_vocab_logprobs = obj.requires_prefix_full_vocab_logprobs;
  }
  const teacherEndpoint = readString(obj, "teacher_endpoint");
  if (teacherEndpoint !== null) result.teacher_endpoint = teacherEndpoint;
  const studentB = readNumber(obj, "student_params_b");
  if (studentB !== null && Number.isFinite(studentB)) result.student_params_b = studentB;
  const studentSrc = readString(obj, "student_params_source");
  if (studentSrc !== null) result.student_params_source = studentSrc;
  const teacherB = readNumber(obj, "teacher_params_b");
  if (teacherB !== null && Number.isFinite(teacherB)) result.teacher_params_b = teacherB;
  const teacherSrc = readString(obj, "teacher_params_source");
  if (teacherSrc !== null) result.teacher_params_source = teacherSrc;
  const baseB = readNumber(obj, "base_params_b");
  if (baseB !== null && Number.isFinite(baseB)) result.base_params_b = baseB;
  const baseSrc = readString(obj, "base_params_source");
  if (baseSrc !== null) result.base_params_source = baseSrc;
  return result;
}

/** RULER 组内相对评分（只读、零副作用，禁用 python_sandbox）。 */
export async function scoreRulerGroup(
  token: string,
  payload: RulerGroupPayload,
): Promise<RulerGroupResult> {
  const body: JsonObject = {
    prompt: payload.prompt,
    candidates: payload.candidates.map((cand) => ({
      candidate_id: cand.candidate_id,
      output: cand.output,
    })),
    rubric_criteria: [...payload.rubric_criteria],
  };
  if (payload.reference !== undefined && payload.reference !== null && payload.reference.trim()) {
    body.reference = payload.reference;
  }
  if (payload.length_penalty !== undefined) {
    body.length_penalty = payload.length_penalty;
  }
  const raw = await postJsonWithoutIdempotency("/distill/v2/ruler/score", token, body);
  const obj = requireObject(raw, "RULER 组内相对评分");
  const results: RulerCandidateScore[] = [];
  for (const item of readArray(obj, "results")) {
    const parsed = parseRulerCandidateScore(item);
    if (parsed) results.push(parsed);
  }
  return {
    prompt_len: readFinite(obj, "prompt_len") ?? 0,
    scoring_source: readString(obj, "scoring_source") ?? "deterministic",
    group_size: readFinite(obj, "group_size") ?? results.length,
    mean_score: readFinite(obj, "mean_score") ?? 0,
    std_score: readFinite(obj, "std_score") ?? 0,
    winner_ids: stringRows(obj, "winner_ids"),
    tie_detected: readBool(obj, "tie_detected"),
    dry_run: readBool(obj, "dry_run"),
    warnings: stringRows(obj, "warnings"),
    results,
  };
}
