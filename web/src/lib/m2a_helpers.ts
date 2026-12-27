/** M2-A 蒸馏合成与预算工作台纯逻辑助手：严格零 import、仅用 Node 22 可擦除 TS 语法。 */

export type SampleTone = "ok" | "warn" | "bad" | "muted";

export type SampleStatusBadge = {
  readonly label: string;
  readonly tone: SampleTone;
};

export type UnpricedWarningInput = {
  readonly unpriced?: boolean;
  readonly judgePriceUnverified?: boolean;
  readonly unpricedCurrencies?: readonly string[];
  readonly warnings?: readonly string[];
};

export type SeedDraftItem = {
  id?: string;
  input: string;
};

export type ParseSeedLinesResult = {
  seeds: SeedDraftItem[];
  errors: string[];
};

export type DistillProgress = {
  completed: number;
  total: number;
  done: number;
  failed: number;
  cached: number;
};

export type RunApprovalPlan = {
  readonly unpriced?: boolean;
  readonly judgePriceUnverified?: boolean;
  readonly hasBudget?: boolean;
};

const PROGRESS_PREFIX = "[distill-progress] ";
const SMALL_COST_THRESHOLD = 0.01;
const PROGRESS_FIELDS = ["completed", "total", "done", "failed", "cached"] as const;

const CURRENCY_LABELS: Readonly<Record<string, string>> = {
  USD: "美元 (USD)",
  CNY: "人民币 (CNY)",
  MIXED: "多币种（不混算）",
  UNPRICED: "未核价（仅按 token）",
};

function formatAmount(amount: number): string {
  const abs = Math.abs(amount);
  return abs > 0 && abs < SMALL_COST_THRESHOLD ? amount.toFixed(4) : amount.toFixed(2);
}

function collectCurrencyEntries(
  map: Record<string, number> | null | undefined,
): Array<[string, number]> {
  if (!map || typeof map !== "object" || Array.isArray(map)) return [];
  const merged = new Map<string, number>();
  for (const [rawKey, rawValue] of Object.entries(map)) {
    const key = rawKey.trim().toUpperCase();
    if (!key || typeof rawValue !== "number" || !Number.isFinite(rawValue)) continue;
    merged.set(key, (merged.get(key) ?? 0) + rawValue);
  }
  return Array.from(merged.entries()).sort(([a], [b]) => a.localeCompare(b));
}

export function formatCurrencyMap(map: Record<string, number> | null | undefined): string {
  const entries = collectCurrencyEntries(map);
  if (entries.length === 0) return "—";
  return entries.map(([currency, amount]) => `${currency} ${formatAmount(amount)}`).join(" · ");
}

export function formatDistillCost(
  amount: number | null | undefined,
  currency: string,
  costsByCurrency?: Record<string, number> | null,
): string {
  const normalizedCurrency = (currency ?? "").trim().toUpperCase();
  const entries = collectCurrencyEntries(costsByCurrency);
  if (entries.length > 1 || normalizedCurrency === "MIXED") {
    return entries.length > 0 ? formatCurrencyMap(costsByCurrency) : "多币种（详见分项）";
  }
  if (normalizedCurrency === "UNPRICED") {
    return entries.length > 0 ? formatCurrencyMap(costsByCurrency) : "未核价（仅按 token）";
  }
  if (amount === null || amount === undefined || !Number.isFinite(amount)) {
    return entries.length > 0 ? formatCurrencyMap(costsByCurrency) : "—";
  }
  return normalizedCurrency
    ? `${formatAmount(amount)} ${normalizedCurrency}`
    : formatAmount(amount);
}

export function budgetCurrencyLabel(currency: string | null | undefined): string {
  if (typeof currency !== "string") return "—";
  const key = currency.trim().toUpperCase();
  return CURRENCY_LABELS[key] ?? "—";
}

export function detectUnpricedWarning(plan: UnpricedWarningInput): string | null {
  const messages = new Set<string>();
  if (plan.unpriced === true) {
    messages.add("教师未配置单价，法币总价未知（仅按 token 统计）");
  }
  if (plan.judgePriceUnverified === true) {
    messages.add("评委单价未核验，评委费用未计入法币总额");
  }
  if (Array.isArray(plan.unpricedCurrencies)) {
    const clean = plan.unpricedCurrencies.map((item) => item.trim()).filter((item) => item.length > 0);
    if (clean.length > 0) {
      messages.add(`未核价来源：${clean.join("、")}`);
    }
  }
  if (Array.isArray(plan.warnings)) {
    for (const raw of plan.warnings) {
      if (typeof raw !== "string") continue;
      const text = raw.trim();
      if (text) messages.add(text);
    }
  }
  return messages.size > 0 ? Array.from(messages).join("；") : null;
}

export function distillSampleStatusLabel(
  status: string,
  verdict: string,
  traceSource: string,
): SampleStatusBadge {
  const normStatus = (status ?? "").trim().toLowerCase();
  const normVerdict = (verdict ?? "").trim().toLowerCase();
  const normSource = (traceSource ?? "").trim().toLowerCase();
  if (normStatus === "failed") return { label: "失败", tone: "bad" };
  if (normVerdict === "fail") return { label: "判定未通过", tone: "bad" };
  if (normStatus === "ok") {
    if (normVerdict === "pass") {
      return normSource === "none"
        ? { label: "通过（无思考链）", tone: "warn" }
        : { label: "通过", tone: "ok" };
    }
    if (normVerdict === "skip") {
      return normSource === "none"
        ? { label: "跳过（无思考链）", tone: "warn" }
        : { label: "已跳过", tone: "muted" };
    }
    return normSource === "none"
      ? { label: "成功（无思考链）", tone: "warn" }
      : { label: "已完成", tone: "ok" };
  }
  if (normVerdict === "pass") return { label: "通过", tone: "ok" };
  if (normVerdict === "skip") return { label: "已跳过", tone: "muted" };
  return { label: "待处理", tone: "muted" };
}

function parseJsonSeedLine(
  trimmed: string,
  lineNo: number,
  seenIds: Set<string>,
): { seed?: SeedDraftItem; error?: string } {
  let parsed: unknown;
  try {
    parsed = JSON.parse(trimmed);
  } catch {
    return { error: `第 ${lineNo} 行：JSON 格式无效` };
  }
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    return { error: `第 ${lineNo} 行：必须是 JSON 对象` };
  }
  const obj = parsed as Record<string, unknown>;
  const rawInput = obj.input;
  if (typeof rawInput !== "string" || !rawInput.trim() || rawInput.includes("\0")) {
    return { error: `第 ${lineNo} 行：input 必须是非空字符串且不含空字节` };
  }
  const rawId = obj.id;
  if (rawId !== undefined && rawId !== null) {
    if (typeof rawId !== "string" || rawId.includes("\0")) {
      return { error: `第 ${lineNo} 行：id 必须是字符串且不含空字节` };
    }
    const cleanId = rawId.trim();
    if (cleanId) {
      if (seenIds.has(cleanId)) {
        return { error: `第 ${lineNo} 行：id 重复（${cleanId}）` };
      }
      seenIds.add(cleanId);
      return { seed: { id: cleanId, input: rawInput.trim() } };
    }
  }
  return { seed: { input: rawInput.trim() } };
}

export function parseSeedLines(raw: string): ParseSeedLinesResult {
  const seeds: SeedDraftItem[] = [];
  const errors: string[] = [];
  const seenIds = new Set<string>();
  const lines = (raw ?? "").split(/\r?\n/);
  for (let i = 0; i < lines.length; i += 1) {
    const trimmed = lines[i].trim();
    if (!trimmed) continue;
    const lineNo = i + 1;
    if (trimmed.startsWith("{")) {
      const result = parseJsonSeedLine(trimmed, lineNo, seenIds);
      if (result.error) errors.push(result.error);
      else if (result.seed) seeds.push(result.seed);
      continue;
    }
    if (trimmed.includes("\0")) {
      errors.push(`第 ${lineNo} 行：文本不能包含空字节`);
      continue;
    }
    seeds.push({ input: trimmed });
  }
  return { seeds, errors };
}

function isNonNegativeInt(value: unknown): value is number {
  return typeof value === "number" && Number.isInteger(value) && value >= 0;
}

function parseProgressLine(line: string): DistillProgress | null {
  const idx = line.indexOf(PROGRESS_PREFIX);
  if (idx < 0) return null;
  const jsonPart = line.slice(idx + PROGRESS_PREFIX.length).trim();
  if (!jsonPart) return null;
  let parsed: unknown;
  try {
    parsed = JSON.parse(jsonPart);
  } catch {
    return null;
  }
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return null;
  const obj = parsed as Record<string, unknown>;
  for (const field of PROGRESS_FIELDS) {
    if (!isNonNegativeInt(obj[field])) return null;
  }
  return {
    completed: obj.completed as number,
    total: obj.total as number,
    done: obj.done as number,
    failed: obj.failed as number,
    cached: obj.cached as number,
  };
}

export function extractLatestProgress(logText: string): DistillProgress | null {
  if (!logText) return null;
  const lines = logText.split(/\r?\n/);
  for (let i = lines.length - 1; i >= 0; i -= 1) {
    const match = parseProgressLine(lines[i]);
    if (match) return match;
  }
  return null;
}

export function needsApprovalForRun(plan: RunApprovalPlan): boolean {
  return (
    plan.unpriced === true ||
    plan.judgePriceUnverified === true ||
    plan.hasBudget === false
  );
}

function canonicalizeValue(value: unknown, seen: WeakSet<object>): unknown {
  if (value === null || typeof value !== "object") return value;
  if (seen.has(value)) return "[Circular]";
  seen.add(value);
  try {
    if (Array.isArray(value)) {
      return value.map((item) => canonicalizeValue(item, seen));
    }
    const sorted: Record<string, unknown> = {};
    for (const key of Object.keys(value as Record<string, unknown>).sort()) {
      const next = (value as Record<string, unknown>)[key];
      if (next !== undefined) sorted[key] = canonicalizeValue(next, seen);
    }
    return sorted;
  } finally {
    seen.delete(value);
  }
}

export function buildPayloadKey(action: string, payload: unknown): string {
  const seen = new WeakSet<object>();
  return `${action}:${JSON.stringify(canonicalizeValue(payload, seen))}`;
}
