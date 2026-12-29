/** 两阶段 AI 合成数据与蒸馏工作台（M2-A / REQ-ECO-001 / ADR-0029）。 */

import { useCallback, useEffect, useId, useMemo, useRef, useState } from "react";
import {
  ApiError,
  asObject,
  deleteDistillSample,
  editDistillSample,
  errorText,
  fetchDistill,
  fetchDistillReport,
  fetchDistillSamples,
  fetchDistillSeeds,
  fetchJobs,
  generateDistillSeeds,
  newIdempotencyKey,
  packageDistillDataset,
  planDistill,
  readNumber,
  readString,
  saveDistillSeeds,
  startDistill,
  streamJobLogs,
  type DistillPlan,
  type DistillReportResponse,
  type DistillSample,
  type DistillSampleEditPatch,
  type DistillSamplesResponse,
  type DistillSeed,
  type DistillStatus,
  type Job,
  type JsonObject,
  type PackageDistillResponse,
  type SeedGeneratePlanResponse,
} from "../lib/api";
import {
  detectUnpricedWarning,
  distillSampleStatusLabel,
  needsApprovalForRun,
  type Tone,
} from "../lib/domain_ui";
import { formatCurrencyMap, formatDistillCost } from "../lib/format";
import {
  buildPayloadKey,
  extractLatestProgress,
  parseSeedLines,
  type DistillProgress,
} from "../lib/validation";
import {
  AlertTriangleIcon,
  CheckCircleIcon,
  InfoIcon,
  PencilIcon,
  PlayIcon,
  PlusIcon,
  RefreshIcon,
  SparklesIcon,
  TrashIcon,
} from "./Icons";

export interface SynthDataWizardProps {
  name: string;
  token: string;
  tick?: number;
  simpleMode?: boolean;
  onPackaged?: () => void;
  onOpenLog?: (jobId: string) => void;
  onAuthError?: (caught: unknown) => void;
}

type WizardStage = "stage1" | "stage2";

type MutatingAction =
  | "generateDistillSeeds"
  | "saveDistillSeeds"
  | "startDistill"
  | "editDistillSample"
  | "deleteDistillSample"
  | "packageDistillDataset";

type KeyEntry = { fingerprint: string; key: string };

type SeedRowDraft = {
  localKey: number;
  id: string;
  input: string;
  extra: Record<string, unknown>;
};

type SeedGenEstimateSnapshot = {
  goal: string;
  count: number;
  style: string;
  append: boolean;
};

type SampleFilters = {
  status: "" | "ok" | "failed";
  source: "" | "raw" | "summary" | "none";
  verdict: "" | "pass" | "fail" | "skip";
};

type SampleEditDraft = {
  sampleId: string;
  content: string;
  reasoningContent: string;
  verdict: "" | "pass" | "fail" | "skip";
};

type BannerNotice = {
  tone: "ok" | "warn" | "info";
  text: string;
};

type IdempotentActionOptions<T> = {
  action: MutatingAction;
  scope?: string;
  payload: unknown;
  errorPrefix: string;
  setBusy: (busy: boolean) => void;
  execute: (idempotencyKey: string) => Promise<T>;
  onSuccess: (result: T, epoch: number) => void;
};

type ReportSummary = {
  cost: number | null;
  currency: string;
  costsByCurrency: Record<string, number> | null;
  teacherCostsByCurrency: Record<string, number> | null;
  judgeCostsByCurrency: Record<string, number> | null;
  judgeTokensIn: number | null;
  judgeTokensOut: number | null;
  unpricedCurrencies: string[];
  warnings: string[];
  hasUnpriced: boolean | undefined;
  judgePriceUnverified: boolean | undefined;
  passRate: number | null;
  degraded: number | null;
  truncated: number | null;
};

const DEFAULT_SEED_GEN_COUNT = 10;
const MIN_SEED_GEN_COUNT = 1;
const MAX_SEED_GEN_COUNT = 100;
const GOAL_MAX_LENGTH = 2000;
const STYLE_MAX_LENGTH = 1000;
const DEFAULT_PLAN_TOKENS = 1000;
const DEFAULT_CONCURRENCY = 4;
const MIN_CONCURRENCY = 1;
const MAX_CONCURRENCY = 64;
const SAMPLES_PAGE_LIMIT = 20;
const MAX_PROGRESS_LOG_CHARS = 32_000;
const PROGRESS_PERCENT_MIN = 0;
const PROGRESS_PERCENT_MAX = 100;
const INPUT_PREVIEW_MAX_CHARS = 140;
const DISTILL_JOB_KIND = "distill.run";
const VERSION_PATTERN = /^(?:v)?[0-9]{1,6}$/;
const ACTIVE_JOB_STATUSES = new Set(["queued", "running"]);
const VERDICT_VALUES = new Set(["pass", "fail", "skip"]);

const EMPTY_FILTERS: SampleFilters = { status: "", source: "", verdict: "" };

const STATUS_FILTER_OPTIONS: readonly { value: SampleFilters["status"]; label: string }[] = [
  { value: "", label: "全部状态" },
  { value: "ok", label: "成功 (ok)" },
  { value: "failed", label: "失败 (failed)" },
];

const SOURCE_FILTER_OPTIONS: readonly { value: SampleFilters["source"]; label: string }[] = [
  { value: "", label: "全部来源" },
  { value: "raw", label: "raw" },
  { value: "summary", label: "summary" },
  { value: "none", label: "none（无思考链）" },
];

const VERDICT_FILTER_OPTIONS: readonly { value: SampleFilters["verdict"]; label: string }[] = [
  { value: "", label: "全部判定" },
  { value: "pass", label: "pass" },
  { value: "fail", label: "fail" },
  { value: "skip", label: "skip" },
];

function isAuthError(caught: unknown): boolean {
  return caught instanceof ApiError && caught.status === 401;
}

function sameFilters(a: SampleFilters, b: SampleFilters): boolean {
  return a.status === b.status && a.source === b.source && a.verdict === b.verdict;
}

function needsPlanApproval(plan: DistillPlan | null): boolean {
  if (!plan) return false;
  return needsApprovalForRun({
    unpriced: plan.unpriced,
    judgePriceUnverified: plan.judgePriceUnverified,
    hasBudget: plan.hasBudget,
  });
}

function nextIdempotencyKey(
  store: Map<string, KeyEntry>,
  scope: string,
  action: MutatingAction,
  payload: unknown,
): string {
  const fingerprint = buildPayloadKey(action, payload);
  const existing = store.get(scope);
  if (existing && existing.fingerprint === fingerprint) {
    return existing.key;
  }
  const key = newIdempotencyKey();
  store.set(scope, { fingerprint, key });
  return key;
}

function releaseIdempotencyKey(
  store: Map<string, KeyEntry>,
  scope: string,
  usedKey: string,
): void {
  if (store.get(scope)?.key === usedKey) {
    store.delete(scope);
  }
}

function parseBoundedInt(raw: string, min: number, max: number): number | null {
  const trimmed = raw.trim();
  if (!/^[0-9]+$/.test(trimmed)) return null;
  const value = Number(trimmed);
  if (!Number.isSafeInteger(value) || value < min || value > max) return null;
  return value;
}

function parsePositiveInt(raw: string): number | null {
  const trimmed = raw.trim();
  if (!/^[0-9]+$/.test(trimmed)) return null;
  const value = Number(trimmed);
  if (!Number.isSafeInteger(value) || value < 1) return null;
  return value;
}

function truncatePreview(text: string, maxLen = INPUT_PREVIEW_MAX_CHARS): string {
  const singleLine = text.replace(/\s+/g, " ").trim();
  if (singleLine.length <= maxLen) return singleLine;
  return `${singleLine.slice(0, maxLen)}…`;
}

function toSeedRowDrafts(seeds: DistillSeed[], seqRef: { current: number }): SeedRowDraft[] {
  return seeds.map((seed) => {
    const extra: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(seed)) {
      if (k !== "id" && k !== "input") extra[k] = v;
    }
    seqRef.current += 1;
    return {
      localKey: seqRef.current,
      id: typeof seed.id === "string" ? seed.id : "",
      input: seed.input,
      extra,
    };
  });
}

function buildSeedsPayload(rows: SeedRowDraft[]): { seeds: DistillSeed[]; errors: string[] } {
  const seeds: DistillSeed[] = [];
  const errors: string[] = [];
  const seenIds = new Set<string>();
  for (let i = 0; i < rows.length; i += 1) {
    const row = rows[i];
    const lineNo = i + 1;
    const cleanInput = row.input.trim();
    if (!cleanInput || row.input.includes("\0")) {
      errors.push(`第 ${lineNo} 条种子：input 不能为空且不能包含空字节`);
      continue;
    }
    const cleanId = row.id.trim();
    if (row.id.includes("\0")) {
      errors.push(`第 ${lineNo} 条种子：id 不能包含空字节`);
      continue;
    }
    if (cleanId) {
      if (seenIds.has(cleanId)) {
        errors.push(`第 ${lineNo} 条种子：id 重复（${cleanId}）`);
        continue;
      }
      seenIds.add(cleanId);
    }
    const item: DistillSeed = { ...row.extra, input: cleanInput };
    if (cleanId) item.id = cleanId;
    seeds.push(item);
  }
  return { seeds, errors };
}

function clampPercent(progress: DistillProgress): number {
  if (progress.total <= 0) return PROGRESS_PERCENT_MIN;
  const raw = Math.round((progress.completed / progress.total) * PROGRESS_PERCENT_MAX);
  return Math.min(PROGRESS_PERCENT_MAX, Math.max(PROGRESS_PERCENT_MIN, raw));
}

function findDistillJobs(list: Job[]): { running: Job | null; latest: Job | null } {
  const distillJobs = list
    .filter((job) => job.kind === DISTILL_JOB_KIND)
    .sort((a, b) => b.created_at.localeCompare(a.created_at));
  const running = distillJobs.find((job) => ACTIVE_JOB_STATUSES.has(job.status)) ?? null;
  return { running, latest: distillJobs[0] ?? null };
}

function formatBreakdownText(
  map: Record<string, number> | null | undefined,
  unpricedNote: boolean,
): string {
  const text = formatCurrencyMap(map);
  if (text !== "—") return text;
  return unpricedNote ? "未核价（仅按 token）" : "—";
}

function readNumMap(obj: JsonObject | null, key: string): Record<string, number> | null {
  if (!obj) return null;
  const raw = asObject(obj[key]);
  if (!raw) return null;
  const out: Record<string, number> = {};
  for (const [entryKey, entryVal] of Object.entries(raw)) {
    if (typeof entryVal === "number" && Number.isFinite(entryVal)) {
      out[entryKey] = entryVal;
    }
  }
  return Object.keys(out).length > 0 ? out : null;
}

function readStrList(obj: JsonObject | null, key: string): string[] {
  if (!obj || !Array.isArray(obj[key])) return [];
  return (obj[key] as unknown[]).filter(
    (item): item is string => typeof item === "string" && item.trim().length > 0,
  );
}

function readBoolean(obj: JsonObject | null, key: string): boolean | undefined {
  if (!obj) return undefined;
  const val = obj[key];
  return typeof val === "boolean" ? val : undefined;
}

function parseReportSummary(reportResp: DistillReportResponse | null): ReportSummary | null {
  const obj = reportResp?.present ? reportResp.report : null;
  if (!obj) return null;
  return {
    cost: readNumber(obj, "cost"),
    currency: readString(obj, "currency") ?? "",
    costsByCurrency: readNumMap(obj, "costs_by_currency"),
    teacherCostsByCurrency: readNumMap(obj, "teacher_costs_by_currency"),
    judgeCostsByCurrency: readNumMap(obj, "judge_costs_by_currency"),
    judgeTokensIn: readNumber(obj, "judge_tokens_in"),
    judgeTokensOut: readNumber(obj, "judge_tokens_out"),
    unpricedCurrencies: readStrList(obj, "unpriced_currencies"),
    warnings: readStrList(obj, "warnings"),
    hasUnpriced: readBoolean(obj, "has_unpriced"),
    judgePriceUnverified: readBoolean(obj, "judge_price_unverified"),
    passRate: readNumber(obj, "pass_rate"),
    degraded: readNumber(obj, "degraded"),
    truncated: readNumber(obj, "truncated"),
  };
}

function badgeClassName(tone: Tone): string {
  return `synth-status-badge is-${tone}`;
}

function toVerdictDraft(raw: string): SampleEditDraft["verdict"] {
  const norm = raw.trim().toLowerCase();
  if (norm === "pass" || norm === "fail" || norm === "skip") return norm;
  return "";
}

function NoticeBanner({ notice }: { notice: BannerNotice }) {
  if (notice.tone === "warn") {
    return (
      <div className="synth-warning-banner" role="status">
        <AlertTriangleIcon size={14} /> {notice.text}
      </div>
    );
  }
  return (
    <div className="banner" role="status">
      {notice.tone === "ok" ? <CheckCircleIcon size={14} /> : <InfoIcon size={14} />} {notice.text}
    </div>
  );
}

function isLocalProvider(provider: string | null | undefined): boolean {
  return ["ollama", "vllm"].includes((provider ?? "").trim().toLowerCase());
}

function formatSampleCost(
  cost: number | null,
  currency: string | null,
  unpriced: boolean,
): string {
  if (unpriced) return "未核价（仅按 token）";
  if (!currency) return "—";
  return formatDistillCost(cost, currency);
}

function SeedGenPlanCard(props: {
  plan: SeedGeneratePlanResponse;
  generating: boolean;
  onConfirm: () => void;
  onCancel: () => void;
}) {
  const { plan, generating, onConfirm, onCancel } = props;
  const localNoKey = isLocalProvider(plan.provider) && !plan.hasApiKey;
  const blocked = !plan.configured || (!plan.hasApiKey && !isLocalProvider(plan.provider));
  return (
    <div className="synth-confirm-card" role="region" aria-label="种子生成预估确认">
      <div className="synth-section-head">
        <strong>生成种子预估（尚未调用模型）</strong>
        <div className="synth-actions">
          <span className={plan.configured ? "synth-status-badge is-ok" : "synth-status-badge is-bad"}>
            {plan.configured ? "已配置" : "未配置"}
          </span>
          <span
            className={
              plan.hasApiKey
                ? "synth-status-badge is-ok"
                : localNoKey
                  ? "synth-status-badge is-muted"
                  : "synth-status-badge is-warn"
            }
          >
            {plan.hasApiKey ? "已检测到密钥" : localNoKey ? "本地免密钥" : "缺少 API Key"}
          </span>
        </div>
      </div>
      <div className="chips">
        <span className="chip">模型：{plan.provider || "—"} / {plan.model || "—"}</span>
        <span className="chip">条数：{plan.count}</span>
        <span className="chip">模式：{plan.append ? "追加到现有种子" : "替换现有种子"}</span>
        <span className="chip">
          预估 Token：入 {plan.estimatedTokensIn} / 出 {plan.estimatedTokensOut}
        </span>
      </div>
      {plan.warnings.length > 0 ? (
        <div className="synth-warning-banner" role="status">
          {plan.warnings.map((warning, idx) => (
            <div key={idx}>{warning}</div>
          ))}
        </div>
      ) : null}
      <p className="synth-muted-note">
        确认后将调用已配置的教师模型生成候选种子（需在系统设置中完成密钥与端点配置）。
      </p>
      <div className="synth-actions">
        <button
          type="button"
          className="primary-btn"
          disabled={generating || blocked}
          onClick={onConfirm}
        >
          <SparklesIcon size={14} /> {generating ? "正在生成种子…" : "确认生成种子"}
        </button>
        <button type="button" disabled={generating} onClick={onCancel}>
          取消
        </button>
      </div>
    </div>
  );
}

type Stage1SectionProps = {
  uid: string;
  simpleMode: boolean;
  goal: string;
  countText: string;
  styleHint: string;
  appendMode: boolean;
  seedGenPlan: SeedGeneratePlanResponse | null;
  estimatingSeeds: boolean;
  generatingSeeds: boolean;
  seedRows: SeedRowDraft[];
  snapshotsCount: number;
  loadingSeeds: boolean;
  savingSeeds: boolean;
  bulkText: string;
  bulkAppend: boolean;
  seedValidationErrors: string[];
  onGoalChange: (next: string) => void;
  onCountChange: (next: string) => void;
  onStyleChange: (next: string) => void;
  onAppendModeChange: (next: boolean) => void;
  onEstimateSeeds: () => void;
  onConfirmGenerateSeeds: () => void;
  onCancelGeneratePlan: () => void;
  onAddSeedRow: () => void;
  onUpdateSeedInput: (localKey: number, next: string) => void;
  onDeleteSeedRow: (localKey: number) => void;
  onBulkTextChange: (next: string) => void;
  onBulkAppendChange: (next: boolean) => void;
  onApplyBulk: () => void;
  onSaveSeeds: () => void;
  onReloadSeeds: () => void;
  onGoStage2: () => void;
};

function SeedBulkPasteBox(props: {
  uid: string;
  bulkText: string;
  bulkAppend: boolean;
  disabled: boolean;
  onBulkTextChange: (next: string) => void;
  onBulkAppendChange: (next: boolean) => void;
  onApplyBulk: () => void;
}) {
  const { uid, bulkText, bulkAppend, disabled, onBulkTextChange, onBulkAppendChange, onApplyBulk } =
    props;
  const preview = useMemo(
    () => (bulkText.trim() ? parseSeedLines(bulkText) : { seeds: [], errors: [] }),
    [bulkText],
  );
  const canApply = !disabled && preview.seeds.length > 0 && preview.errors.length === 0;
  return (
    <div className="synth-seed-bulk">
      <div className="synth-section-head">
        <label htmlFor={`synth-${uid}-bulk`}>批量粘贴种子（每行一条文本，或 JSONL 对象含 input）</label>
        <label className="synth-checkbox-row">
          <input
            type="checkbox"
            disabled={disabled}
            checked={bulkAppend}
            onChange={(event) => onBulkAppendChange(event.target.checked)}
          />
          <span>追加到当前列表（取消勾选则替换）</span>
        </label>
      </div>
      <textarea
        id={`synth-${uid}-bulk`}
        rows={4}
        disabled={disabled}
        value={bulkText}
        onChange={(event) => onBulkTextChange(event.target.value)}
        placeholder={'示例：请解释 LoRA 的低秩分解原理\n{"id": "seed-001", "input": "对比 SFT 与 DPO 的适用场景"}'}
      />
      {preview.errors.length > 0 ? (
        <div className="synth-error-banner" role="alert">
          {preview.errors.map((err, idx) => (
            <div key={idx}>{err}</div>
          ))}
        </div>
      ) : null}
      <div className="synth-actions">
        <button type="button" disabled={!canApply} onClick={onApplyBulk}>
          应用批量种子（{preview.seeds.length} 条）
        </button>
        {bulkText.trim() ? (
          <button type="button" disabled={disabled} onClick={() => onBulkTextChange("")}>
            清空粘贴区
          </button>
        ) : null}
      </div>
    </div>
  );
}

function Stage1Section(props: Stage1SectionProps) {
  const {
    uid,
    simpleMode,
    goal,
    countText,
    styleHint,
    appendMode,
    seedGenPlan,
    estimatingSeeds,
    generatingSeeds,
    seedRows,
    snapshotsCount,
    loadingSeeds,
    savingSeeds,
    bulkText,
    bulkAppend,
    seedValidationErrors,
    onGoalChange,
    onCountChange,
    onStyleChange,
    onAppendModeChange,
    onEstimateSeeds,
    onConfirmGenerateSeeds,
    onCancelGeneratePlan,
    onAddSeedRow,
    onUpdateSeedInput,
    onDeleteSeedRow,
    onBulkTextChange,
    onBulkAppendChange,
    onApplyBulk,
    onSaveSeeds,
    onReloadSeeds,
    onGoStage2,
  } = props;

  const seedGenBusy = estimatingSeeds || generatingSeeds;
  const seedsBusy = loadingSeeds || savingSeeds || generatingSeeds;

  return (
    <section className="synth-section" aria-label="阶段 1：想法到可编辑种子">
      <div className="synth-section-head">
        <h4>阶段 1：想法 → 可编辑种子</h4>
        <div className="synth-actions">
          <span className="synth-status-badge is-muted">当前 {seedRows.length} 条</span>
          <span className="synth-status-badge is-ok">历史快照 {snapshotsCount}</span>
          <button type="button" disabled={seedsBusy} onClick={onReloadSeeds}>
            <RefreshIcon size={13} /> 刷新种子
          </button>
        </div>
      </div>

      <div className="synth-grid">
        <div className="synth-field">
          <label htmlFor={`synth-${uid}-goal`}>目标描述（必填，最多 {GOAL_MAX_LENGTH} 字）</label>
          <textarea
            id={`synth-${uid}-goal`}
            rows={3}
            maxLength={GOAL_MAX_LENGTH}
            disabled={seedGenBusy}
            value={goal}
            onChange={(event) => onGoalChange(event.target.value)}
            placeholder="例如：生成面向售后客服的退款 policy 问答种子，覆盖拒收、超时与部分退款边界。"
          />
        </div>
        <div className="synth-field">
          <label htmlFor={`synth-${uid}-style`}>风格提示（可选）</label>
          <textarea
            id={`synth-${uid}-style`}
            rows={3}
            maxLength={STYLE_MAX_LENGTH}
            disabled={seedGenBusy}
            value={styleHint}
            onChange={(event) => onStyleChange(event.target.value)}
            placeholder="例如：口语化提问，夹杂少量错别字与多约束条件。"
          />
        </div>
      </div>

      <div className="synth-inline-controls">
        <div className="synth-field">
          <label htmlFor={`synth-${uid}-seed-count`}>生成条数（{MIN_SEED_GEN_COUNT}..{MAX_SEED_GEN_COUNT}）</label>
          <input
            id={`synth-${uid}-seed-count`}
            type="number"
            min={MIN_SEED_GEN_COUNT}
            max={MAX_SEED_GEN_COUNT}
            step={1}
            disabled={seedGenBusy}
            value={countText}
            onChange={(event) => onCountChange(event.target.value)}
          />
        </div>
        <label className="synth-checkbox-row">
          <input
            type="checkbox"
            disabled={seedGenBusy}
            checked={appendMode}
            onChange={(event) => onAppendModeChange(event.target.checked)}
          />
          <span>追加到现有种子列表</span>
        </label>
        <button
          type="button"
          className="primary-btn"
          disabled={seedGenBusy}
          onClick={onEstimateSeeds}
        >
          <SparklesIcon size={14} /> {estimatingSeeds ? "预估中…" : "预估种子生成"}
        </button>
      </div>

      {seedGenPlan ? (
        <SeedGenPlanCard
          plan={seedGenPlan}
          generating={generatingSeeds}
          onConfirm={onConfirmGenerateSeeds}
          onCancel={onCancelGeneratePlan}
        />
      ) : null}

      <div className="synth-section-head">
        <strong>可编辑种子列表</strong>
        <div className="synth-actions">
          <button type="button" disabled={seedsBusy} onClick={onAddSeedRow}>
            <PlusIcon size={13} /> 新增一行
          </button>
          <button
            type="button"
            className="primary-btn"
            disabled={seedsBusy}
            onClick={onSaveSeeds}
          >
            {savingSeeds ? "保存中…" : "保存种子版本"}
          </button>
          <button type="button" onClick={onGoStage2}>
            前往阶段 2
          </button>
        </div>
      </div>

      {seedValidationErrors.length > 0 ? (
        <div className="synth-error-banner" role="alert">
          {seedValidationErrors.map((err, idx) => (
            <div key={idx}>{err}</div>
          ))}
        </div>
      ) : null}

      {seedRows.length === 0 ? (
        <p className="synth-muted-note">暂无种子。可先用上方生成预估，或手动新增 / 批量粘贴。</p>
      ) : (
        <ul className="synth-seed-list">
          {seedRows.map((row, idx) => (
            <li key={row.localKey} className="synth-seed-row">
              <span className="synth-seed-id">{row.id || "自动编号"}</span>
              <input
                type="text"
                className="synth-seed-input"
                disabled={seedsBusy}
                aria-label={`种子 ${idx + 1} 输入`}
                value={row.input}
                onChange={(event) => onUpdateSeedInput(row.localKey, event.target.value)}
              />
              <button
                type="button"
                disabled={seedsBusy}
                aria-label={`删除种子 ${idx + 1}`}
                onClick={() => onDeleteSeedRow(row.localKey)}
              >
                <TrashIcon size={13} /> 删除
              </button>
            </li>
          ))}
        </ul>
      )}

      <SeedBulkPasteBox
        uid={uid}
        bulkText={bulkText}
        bulkAppend={bulkAppend}
        disabled={seedsBusy}
        onBulkTextChange={onBulkTextChange}
        onBulkAppendChange={onBulkAppendChange}
        onApplyBulk={onApplyBulk}
      />

      {!simpleMode ? (
        <p className="synth-muted-note">
          每次保存都会先创建历史快照（不覆盖旧快照）并写入项目审计日志。
        </p>
      ) : null}
    </section>
  );
}

function DistillPlanCard({ plan, simpleMode }: { plan: DistillPlan; simpleMode: boolean }) {
  const warningText = detectUnpricedWarning(plan);
  const teacherText = formatBreakdownText(plan.teacherCostsByCurrency, plan.unpriced === true);
  const judgeText = formatBreakdownText(
    plan.judgeCostsByCurrency,
    plan.judgePriceUnverified === true,
  );
  const totalText = formatDistillCost(plan.totalCost, plan.currency, plan.costsByCurrency);

  return (
    <div className="synth-plan-card" role="region" aria-label="蒸馏成本预估">
      <div className="synth-section-head">
        <strong>成本预估（{plan.samples} 条种子）</strong>
        <span className={plan.hasBudget === false ? "synth-status-badge is-warn" : "synth-status-badge is-muted"}>
          {plan.hasBudget === false ? "未配置预算上限" : "已按配置核算"}
        </span>
      </div>

      {warningText ? (
        <div className="synth-warning-banner" role="alert">
          <AlertTriangleIcon size={14} /> {warningText}
        </div>
      ) : null}

      <div className="synth-plan-costs">
        <div className="synth-cost-item">
          <span className="muted small">教师费用（分币种）</span>
          <strong className="mono">{teacherText}</strong>
          <span className="muted small">
            单条 token：入 {plan.tokensIn} / 出 {plan.tokensOut}
          </span>
        </div>
        <div className="synth-cost-item">
          <span className="muted small">评委费用（分币种）</span>
          <strong className="mono">{judgeText}</strong>
          <span className="muted small">
            单条 Judge token：入 {plan.judgeTokensInPerSample ?? 0} / 出{" "}
            {plan.judgeTokensOutPerSample ?? 0}
          </span>
        </div>
        <div className="synth-cost-item">
          <span className="muted small">合计口径（不混算多币种）</span>
          <strong className="mono">{totalText}</strong>
          <span className="muted small">
            单价来源：{plan.priceSource || "—"}
            {plan.priceVerifiedOn ? `（核对 ${plan.priceVerifiedOn}）` : ""}
          </span>
        </div>
      </div>

      {plan.assumptions.length > 0 ? (
        <div className="synth-muted-note">
          假设：{plan.assumptions.join("；")}
        </div>
      ) : null}

      {!simpleMode && plan.cli ? (
        <p className="synth-muted-note">
          等价 CLI：<code className="cli">{plan.cli}</code>
        </p>
      ) : null}
    </div>
  );
}

function DistillProgressBox(props: {
  job: Job | null;
  progress: DistillProgress | null;
  streamError: string | null;
  onOpenLog?: (jobId: string) => void;
}) {
  const { job, progress, streamError, onOpenLog } = props;
  if (!job) return null;
  const percent = progress ? clampPercent(progress) : PROGRESS_PERCENT_MIN;
  const active = ACTIVE_JOB_STATUSES.has(job.status);

  return (
    <div className="synth-progress-box" role="region" aria-label="合成任务进度">
      <div className="synth-section-head">
        <div className="synth-actions">
          <strong>任务 {job.id}</strong>
          <span className={active ? "synth-status-badge is-warn" : "synth-status-badge is-muted"}>
            {job.status}
          </span>
        </div>
        {onOpenLog ? (
          <button type="button" onClick={() => onOpenLog(job.id)}>
            查看日志
          </button>
        ) : null}
      </div>

      {progress ? (
        <>
          <div
            className="synth-progress-bar"
            role="progressbar"
            aria-label="合成任务进度"
            aria-valuenow={percent}
            aria-valuemin={PROGRESS_PERCENT_MIN}
            aria-valuemax={PROGRESS_PERCENT_MAX}
          >
            <div className="synth-progress-fill" style={{ width: `${percent}%` }} />
          </div>
          <div className="synth-progress-meta">
            <span>
              进度：{progress.completed} / {progress.total}（{percent}%）
            </span>
            <span>
              完成 {progress.done} · 失败 {progress.failed} · 缓存 {progress.cached}
            </span>
          </div>
        </>
      ) : active ? (
        <p className="synth-muted-note">任务运行中，等待日志输出进度…</p>
      ) : null}

      {streamError ? (
        <div className="synth-warning-banner" role="alert">
          {streamError}
        </div>
      ) : null}
    </div>
  );
}

function DistillReportCard({
  status,
  reportResp,
  simpleMode,
}: {
  status: DistillStatus | null;
  reportResp: DistillReportResponse | null;
  simpleMode: boolean;
}) {
  const summary = useMemo(() => parseReportSummary(reportResp), [reportResp]);
  const statusCostText = status
    ? formatDistillCost(status.spend, status.currency, status.costsByCurrency)
    : "—";
  const reportCostText = summary
    ? formatDistillCost(summary.cost, summary.currency, summary.costsByCurrency)
    : statusCostText;
  const judgeTokensIn = summary?.judgeTokensIn ?? status?.judgeTokensIn ?? 0;
  const judgeTokensOut = summary?.judgeTokensOut ?? status?.judgeTokensOut ?? 0;
  const hasUnpriced = status?.hasUnpriced ?? summary?.hasUnpriced;
  const judgePriceUnverified = status?.judgePriceUnverified ?? summary?.judgePriceUnverified;
  const warningText = detectUnpricedWarning({
    unpriced: hasUnpriced,
    judgePriceUnverified,
    unpricedCurrencies: summary?.unpricedCurrencies.length
      ? summary.unpricedCurrencies
      : status?.unpricedCurrencies,
    warnings: summary?.warnings.length ? summary.warnings : status?.warnings,
  });

  if (!status && !reportResp?.present) return null;

  return (
    <div className="synth-plan-card" role="region" aria-label="蒸馏报告摘要">
      <div className="synth-section-head">
        <strong>当前汇总与报告</strong>
        {status?.traceFile ? <span className="synth-seed-id">{status.traceFile}</span> : null}
      </div>

      {warningText ? (
        <div className="synth-warning-banner" role="status">
          <AlertTriangleIcon size={14} /> {warningText}
        </div>
      ) : null}

      <div className="chips">
        {status ? (
          <>
            <span className="chip">样本 {status.samples}</span>
            <span className="chip">完成 {status.done}</span>
            <span className="chip">失败 {status.failed}</span>
            <span className="chip">缓存 {status.cached}</span>
          </>
        ) : null}
        <span className="chip">花费：{reportCostText}</span>
        <span className="chip">Judge Token：入 {judgeTokensIn} / 出 {judgeTokensOut}</span>
        {summary?.passRate !== null && summary?.passRate !== undefined ? (
          <span className="chip">通过率：{summary.passRate}</span>
        ) : null}
      </div>

      {!simpleMode && summary ? (
        <div className="synth-muted-note">
          教师分项：{formatBreakdownText(summary.teacherCostsByCurrency, hasUnpriced === true)} ·
          评委分项：{formatBreakdownText(summary.judgeCostsByCurrency, judgePriceUnverified === true)}
          {summary.degraded !== null ? ` · 无思考链 ${summary.degraded}` : ""}
          {summary.truncated !== null ? ` · 截断 ${summary.truncated}` : ""}
        </div>
      ) : null}

      {reportResp?.present && reportResp.markdown ? (
        <details>
          <summary>查看报告全文（Markdown 原文）</summary>
          <pre className="synth-report-box">{reportResp.markdown}</pre>
        </details>
      ) : null}
    </div>
  );
}

type Stage2RunSectionProps = {
  uid: string;
  simpleMode: boolean;
  limitText: string;
  concurrencyText: string;
  tokensText: string;
  approve: boolean;
  plan: DistillPlan | null;
  status: DistillStatus | null;
  reportResp: DistillReportResponse | null;
  planning: boolean;
  starting: boolean;
  displayJob: Job | null;
  progress: DistillProgress | null;
  logStreamError: string | null;
  onLimitChange: (next: string) => void;
  onConcurrencyChange: (next: string) => void;
  onTokensChange: (next: string) => void;
  onApproveChange: (next: boolean) => void;
  onEstimateCost: () => void;
  onStartDistill: () => void;
  onOpenLog?: (jobId: string) => void;
};

function Stage2RunSection(props: Stage2RunSectionProps) {
  const {
    uid,
    simpleMode,
    limitText,
    concurrencyText,
    tokensText,
    approve,
    plan,
    status,
    reportResp,
    planning,
    starting,
    displayJob,
    progress,
    logStreamError,
    onLimitChange,
    onConcurrencyChange,
    onTokensChange,
    onApproveChange,
    onEstimateCost,
    onStartDistill,
    onOpenLog,
  } = props;

  const planNeedsApproval = needsPlanApproval(plan);
  const startBlockedByApproval = planNeedsApproval && !approve;
  const stage2Busy = planning || starting;

  return (
    <section className="synth-section" aria-label="阶段 2：合成执行与报告">
      <div className="synth-section-head">
        <h4>阶段 2：合成执行与报告</h4>
        <a href={`#step-2`}>前往模型与预算配置（第 2 步）</a>
      </div>

      <p className="synth-muted-note">
        教师模型、API 密钥与预算上限请在项目配置或上方第 2 步中维护；启动前建议先预估成本。
      </p>

      <div className="synth-inline-controls">
        <div className="synth-field">
          <label htmlFor={`synth-${uid}-limit`}>目标条数（留空跑全部）</label>
          <input
            id={`synth-${uid}-limit`}
            type="number"
            min={1}
            step={1}
            disabled={stage2Busy}
            value={limitText}
            onChange={(event) => onLimitChange(event.target.value)}
            placeholder="全部"
          />
        </div>
        <div className="synth-field">
          <label htmlFor={`synth-${uid}-concurrency`}>并发数（{MIN_CONCURRENCY}..{MAX_CONCURRENCY}）</label>
          <input
            id={`synth-${uid}-concurrency`}
            type="number"
            min={MIN_CONCURRENCY}
            max={MAX_CONCURRENCY}
            step={1}
            disabled={stage2Busy}
            value={concurrencyText}
            onChange={(event) => onConcurrencyChange(event.target.value)}
          />
        </div>
        {!simpleMode ? (
          <div className="synth-field">
            <label htmlFor={`synth-${uid}-tokens`}>预估单条 Token</label>
            <input
              id={`synth-${uid}-tokens`}
              type="number"
              min={1}
              step={1}
              disabled={stage2Busy}
              value={tokensText}
              onChange={(event) => onTokensChange(event.target.value)}
            />
          </div>
        ) : null}
        <button type="button" disabled={stage2Busy} onClick={onEstimateCost}>
          {planning ? "预估中…" : "预估成本"}
        </button>
        <button
          type="button"
          className="primary-btn"
          disabled={stage2Busy || startBlockedByApproval}
          onClick={onStartDistill}
        >
          <PlayIcon size={14} /> {starting ? "正在启动…" : "确认并开始合成"}
        </button>
      </div>

      {planNeedsApproval ? (
        <div className="synth-confirm-card" role="region" aria-label="R4 费用与预算显式确认">
          <label className="synth-checkbox-row">
            <input
              type="checkbox"
              disabled={stage2Busy}
              checked={approve}
              onChange={(event) => onApproveChange(event.target.checked)}
            />
            <span>
              <strong>R4 显式批准：</strong>
              当前存在未核价教师、未核价评委或未设置预算上限，我已了解费用风险并批准本次合成任务。
            </span>
          </label>
        </div>
      ) : (
        <label className="synth-checkbox-row">
          <input
            type="checkbox"
            disabled={stage2Busy}
            checked={approve}
            onChange={(event) => onApproveChange(event.target.checked)}
          />
          <span>显式批准本次合成调用（R4 审批选项）</span>
        </label>
      )}

      {plan ? <DistillPlanCard plan={plan} simpleMode={simpleMode} /> : null}

      <DistillProgressBox
        job={displayJob}
        progress={progress}
        streamError={logStreamError}
        onOpenLog={onOpenLog}
      />

      <DistillReportCard status={status} reportResp={reportResp} simpleMode={simpleMode} />
    </section>
  );
}

type SampleCardProps = {
  uid: string;
  sample: DistillSample;
  expanded: boolean;
  editing: boolean;
  editDraft: SampleEditDraft | null;
  confirmDelete: boolean;
  mutating: boolean;
  onToggleExpand: () => void;
  onStartEdit: () => void;
  onEditDraftChange: (patch: Partial<SampleEditDraft>) => void;
  onSaveEdit: () => void;
  onCancelEdit: () => void;
  onRequestDelete: () => void;
  onConfirmDelete: () => void;
  onCancelDelete: () => void;
};

function SampleCardDetails({ sample }: { sample: DistillSample }) {
  const teacherUnpriced =
    sample.status === "ok" && (sample.currency === null || sample.cost === null);
  const judgeUnpriced =
    sample.judge !== null &&
    (sample.judge["price_unverified"] === true || sample.judgeCurrency === null);
  const sampleCost = formatSampleCost(sample.cost, sample.currency, teacherUnpriced);
  const judgeCost =
    sample.judge === null
      ? "—"
      : formatSampleCost(sample.judgeCost, sample.judgeCurrency, judgeUnpriced);
  return (
    <>
      <div className="synth-field">
        <span className="muted small">输入</span>
        <pre className="synth-sample-body">{sample.input || "—"}</pre>
      </div>
      <div className="synth-field">
        <span className="muted small">输出内容 (content)</span>
        <pre className="synth-sample-body">{sample.content || "—"}</pre>
      </div>
      <div className="synth-field">
        <span className="muted small">思考链 (reasoningContent)</span>
        <pre className="synth-sample-body">{sample.reasoningContent || "（无思考链）"}</pre>
      </div>
      {sample.error ? (
        <div className="synth-error-banner" role="alert">
          错误：{sample.error}
        </div>
      ) : null}
      {sample.judge ? (
        <div className="synth-field">
          <span className="muted small">评委记录 (judge)</span>
          <pre className="synth-sample-body">{JSON.stringify(sample.judge, null, 2)}</pre>
        </div>
      ) : null}
      <div className="synth-sample-meta">
        <span>判定：{sample.verdict || "—"}</span>
        <span>来源：{sample.traceSource || "none"}</span>
        <span>Token：入 {sample.tokensIn} / 出 {sample.tokensOut}</span>
        <span>教师费用：{sampleCost}</span>
        <span>评委费用：{judgeCost}</span>
        {sample.teacherModel ? <span>模型：{sample.teacherModel}</span> : null}
        {sample.provider ? <span>提供方：{sample.provider}</span> : null}
        {sample.editedFrom ? <span>编辑自：{sample.editedFrom}</span> : null}
        {sample.auditRef ? <span>审计：{sample.auditRef}</span> : null}
      </div>
    </>
  );
}

function SampleCard(props: SampleCardProps) {
  const {
    uid,
    sample,
    expanded,
    editing,
    editDraft,
    confirmDelete,
    mutating,
    onToggleExpand,
    onStartEdit,
    onEditDraftChange,
    onSaveEdit,
    onCancelEdit,
    onRequestDelete,
    onConfirmDelete,
    onCancelDelete,
  } = props;
  const badge = distillSampleStatusLabel(sample.status, sample.verdict, sample.traceSource);
  const contentInputId = `synth-${uid}-edit-content-${sample.id}`;
  const reasoningInputId = `synth-${uid}-edit-reasoning-${sample.id}`;
  const verdictInputId = `synth-${uid}-edit-verdict-${sample.id}`;

  return (
    <article className="synth-sample-card">
      <div className="synth-sample-head">
        <div className="synth-actions">
          <strong className="mono">{sample.id}</strong>
          <span className={badgeClassName(badge.tone)}>{badge.label}</span>
          {sample.truncated ? <span className="synth-status-badge is-warn">截断</span> : null}
          {sample.cacheHit ? <span className="synth-status-badge is-muted">缓存</span> : null}
        </div>
        <div className="synth-actions">
          <button type="button" aria-expanded={expanded} onClick={onToggleExpand}>
            {expanded ? "收起详情" : "展开详情"}
          </button>
          <button type="button" disabled={mutating} onClick={onStartEdit}>
            <PencilIcon size={13} /> 编辑
          </button>
          <button type="button" disabled={mutating} onClick={onRequestDelete}>
            <TrashIcon size={13} /> 删除
          </button>
        </div>
      </div>

      <p className="synth-muted-note">{truncatePreview(sample.input) || "（空输入）"}</p>

      {expanded ? <SampleCardDetails sample={sample} /> : null}

      {editing && editDraft ? (
        <div className="synth-sample-editor" role="region" aria-label={`编辑样本 ${sample.id}`}>
          <p className="synth-muted-note">
            保存后将生成不可变的新版本 trace 文件（vNNN+1），不会覆盖历史版本。
          </p>
          <div className="synth-field">
            <label htmlFor={contentInputId}>输出内容 (content)</label>
            <textarea
              id={contentInputId}
              rows={4}
              disabled={mutating}
              value={editDraft.content}
              onChange={(event) => onEditDraftChange({ content: event.target.value })}
            />
          </div>
          <div className="synth-field">
            <label htmlFor={reasoningInputId}>思考链 (reasoningContent)</label>
            <textarea
              id={reasoningInputId}
              rows={3}
              disabled={mutating}
              value={editDraft.reasoningContent}
              onChange={(event) => onEditDraftChange({ reasoningContent: event.target.value })}
            />
          </div>
          <div className="synth-inline-controls">
            <div className="synth-field">
              <label htmlFor={verdictInputId}>判定 (verdict)</label>
              <select
                id={verdictInputId}
                disabled={mutating}
                value={editDraft.verdict}
                onChange={(event) => {
                  const val = event.target.value;
                  onEditDraftChange({ verdict: toVerdictDraft(val) });
                }}
              >
                <option value="">保持不变</option>
                <option value="pass">pass</option>
                <option value="fail">fail</option>
                <option value="skip">skip</option>
              </select>
            </div>
            <button type="button" className="primary-btn" disabled={mutating} onClick={onSaveEdit}>
              {mutating ? "保存中…" : "保存新版本"}
            </button>
            <button type="button" disabled={mutating} onClick={onCancelEdit}>
              取消编辑
            </button>
          </div>
        </div>
      ) : null}

      {confirmDelete ? (
        <div className="synth-confirm-card" role="region" aria-label={`确认删除样本 ${sample.id}`}>
          <p className="synth-muted-note">
            确认删除样本 <span className="mono">{sample.id}</span>？该操作将生成不可变的新版本 trace 文件（vNNN+1），旧版本仍保留。
          </p>
          <div className="synth-actions">
            <button
              type="button"
              className="primary-btn"
              disabled={mutating}
              onClick={onConfirmDelete}
            >
              {mutating ? "删除中…" : "确认删除"}
            </button>
            <button type="button" disabled={mutating} onClick={onCancelDelete}>
              取消
            </button>
          </div>
        </div>
      ) : null}
    </article>
  );
}

type SampleWorkbenchProps = {
  uid: string;
  filters: SampleFilters;
  page: DistillSamplesResponse | null;
  loading: boolean;
  mutating: boolean;
  expandedId: string | null;
  editDraft: SampleEditDraft | null;
  deleteTargetId: string | null;
  onFilterChange: (patch: Partial<SampleFilters>) => void;
  onRefresh: () => void;
  onPageChange: (nextOffset: number) => void;
  onToggleExpand: (sampleId: string) => void;
  onStartEdit: (sample: DistillSample) => void;
  onEditDraftChange: (patch: Partial<SampleEditDraft>) => void;
  onSaveEdit: () => void;
  onCancelEdit: () => void;
  onRequestDelete: (sampleId: string) => void;
  onConfirmDelete: (sampleId: string) => void;
  onCancelDelete: () => void;
};

function SampleWorkbenchSection(props: SampleWorkbenchProps) {
  const {
    uid,
    filters,
    page,
    loading,
    mutating,
    expandedId,
    editDraft,
    deleteTargetId,
    onFilterChange,
    onRefresh,
    onPageChange,
    onToggleExpand,
    onStartEdit,
    onEditDraftChange,
    onSaveEdit,
    onCancelEdit,
    onRequestDelete,
    onConfirmDelete,
    onCancelDelete,
  } = props;

  const samples = page?.samples ?? [];
  const total = page?.total ?? 0;
  const offset = page?.offset ?? 0;
  const limit = page?.limit ?? SAMPLES_PAGE_LIMIT;
  const canPrev = offset > 0;
  const canNext = offset + samples.length < total;

  return (
    <section className="synth-section" aria-label="样本精修工作台">
      <div className="synth-section-head">
        <h4>样本精修工作台</h4>
        <div className="synth-actions">
          {page?.traceFile ? <span className="synth-seed-id">{page.traceFile}</span> : null}
          <span className="synth-status-badge is-muted">共 {total} 条</span>
          <button type="button" disabled={loading || mutating} onClick={onRefresh}>
            <RefreshIcon size={13} /> 刷新样本
          </button>
        </div>
      </div>

      <div className="synth-filter-bar">
        <div className="synth-field">
          <label htmlFor={`synth-${uid}-filter-status`}>状态</label>
          <select
            id={`synth-${uid}-filter-status`}
            disabled={mutating}
            value={filters.status}
            onChange={(event) =>
              onFilterChange({ status: event.target.value as SampleFilters["status"] })
            }
          >
            {STATUS_FILTER_OPTIONS.map((opt) => (
              <option key={opt.value || "all"} value={opt.value}>
                {opt.label}
              </option>
            ))}
          </select>
        </div>
        <div className="synth-field">
          <label htmlFor={`synth-${uid}-filter-source`}>思考链来源</label>
          <select
            id={`synth-${uid}-filter-source`}
            disabled={mutating}
            value={filters.source}
            onChange={(event) =>
              onFilterChange({ source: event.target.value as SampleFilters["source"] })
            }
          >
            {SOURCE_FILTER_OPTIONS.map((opt) => (
              <option key={opt.value || "all"} value={opt.value}>
                {opt.label}
              </option>
            ))}
          </select>
        </div>
        <div className="synth-field">
          <label htmlFor={`synth-${uid}-filter-verdict`}>判定</label>
          <select
            id={`synth-${uid}-filter-verdict`}
            disabled={mutating}
            value={filters.verdict}
            onChange={(event) =>
              onFilterChange({ verdict: event.target.value as SampleFilters["verdict"] })
            }
          >
            {VERDICT_FILTER_OPTIONS.map((opt) => (
              <option key={opt.value || "all"} value={opt.value}>
                {opt.label}
              </option>
            ))}
          </select>
        </div>
      </div>

      {loading && !page ? (
        <p className="synth-muted-note">读取样本中…</p>
      ) : samples.length === 0 ? (
        <p className="synth-muted-note">当前筛选条件下没有样本。</p>
      ) : (
        <div className="synth-sample-list">
          {samples.map((sample) => (
            <SampleCard
              key={sample.id}
              uid={uid}
              sample={sample}
              expanded={expandedId === sample.id}
              editing={editDraft?.sampleId === sample.id}
              editDraft={editDraft?.sampleId === sample.id ? editDraft : null}
              confirmDelete={deleteTargetId === sample.id}
              mutating={mutating}
              onToggleExpand={() => onToggleExpand(sample.id)}
              onStartEdit={() => onStartEdit(sample)}
              onEditDraftChange={onEditDraftChange}
              onSaveEdit={onSaveEdit}
              onCancelEdit={onCancelEdit}
              onRequestDelete={() => onRequestDelete(sample.id)}
              onConfirmDelete={() => onConfirmDelete(sample.id)}
              onCancelDelete={onCancelDelete}
            />
          ))}
        </div>
      )}

      {total > 0 ? (
        <div className="synth-pagination">
          <span>
            显示 {offset + 1} - {offset + samples.length} / {total}
          </span>
          <div className="synth-actions">
            <button
              type="button"
              disabled={!canPrev || loading || mutating}
              onClick={() => onPageChange(Math.max(0, offset - limit))}
            >
              上一页
            </button>
            <button
              type="button"
              disabled={!canNext || loading || mutating}
              onClick={() => onPageChange(offset + limit)}
            >
              下一页
            </button>
          </div>
        </div>
      ) : null}
    </section>
  );
}

function PackageSection(props: {
  uid: string;
  confirmOpen: boolean;
  versionText: string;
  packaging: boolean;
  result: PackageDistillResponse | null;
  onOpenConfirm: () => void;
  onCloseConfirm: () => void;
  onVersionChange: (next: string) => void;
  onConfirmPackage: () => void;
}) {
  const {
    uid,
    confirmOpen,
    versionText,
    packaging,
    result,
    onOpenConfirm,
    onCloseConfirm,
    onVersionChange,
    onConfirmPackage,
  } = props;
  const trimmedVersion = versionText.trim();
  const versionInvalid = Boolean(trimmedVersion) && !VERSION_PATTERN.test(trimmedVersion);

  return (
    <section className="synth-section" aria-label="打包进入训练">
      <div className="synth-section-head">
        <h4>打包进入训练</h4>
        {!confirmOpen ? (
          <button type="button" className="primary-btn" onClick={onOpenConfirm}>
            打包进入训练（覆盖前自动备份）
          </button>
        ) : null}
      </div>

      {confirmOpen ? (
        <div className="synth-confirm-card" role="region" aria-label="打包入训确认">
          <p className="synth-muted-note">
            打包会写入新的 processed 数据版本并同步到训练目录（覆盖现有训练分片前自动备份，命中 R4 确认）。
          </p>
          <div className="synth-inline-controls">
            <div className="synth-field">
              <label htmlFor={`synth-${uid}-pkg-version`}>版本号（可选，留空自动递增 vNNN）</label>
              <input
                id={`synth-${uid}-pkg-version`}
                type="text"
                disabled={packaging}
                value={versionText}
                onChange={(event) => onVersionChange(event.target.value)}
                placeholder="例如 v001（留空自动）"
              />
            </div>
            <button
              type="button"
              className="primary-btn"
              disabled={packaging || versionInvalid}
              onClick={onConfirmPackage}
            >
              {packaging ? "打包中…" : "确认打包入训"}
            </button>
            <button type="button" disabled={packaging} onClick={onCloseConfirm}>
              取消
            </button>
          </div>
          {versionInvalid ? (
            <div className="synth-error-banner" role="alert">
              版本号格式须为 v001 或纯数字（1..6 位）。
            </div>
          ) : null}
        </div>
      ) : null}

      {result ? (
        <div className="synth-package-card" role="region" aria-label="打包结果">
          <div className="chips">
            <span className="chip">版本：{result.version}</span>
            <span className="chip">样本数：{result.rows}</span>
            <span className="chip">审计：{result.auditRef || "—"}</span>
            {result.training?.backup ? (
              <span className="chip">备份：{result.training.backup}</span>
            ) : null}
          </div>
          {result.warnings.length > 0 ? (
            <div className="synth-warning-banner" role="alert">
              <AlertTriangleIcon size={14} />{" "}
              {result.warnings.map((warning, idx) => (
                <div key={idx}>{warning}</div>
              ))}
            </div>
          ) : null}
        </div>
      ) : null}
    </section>
  );
}

function SynthDataWizardInner(props: SynthDataWizardProps) {
  const { name, token, tick = 0, simpleMode = false, onPackaged, onOpenLog, onAuthError } = props;
  const uid = useId().replace(/:/g, "");

  const onAuthErrorRef = useRef(onAuthError);
  const onPackagedRef = useRef(onPackaged);
  const sampleFiltersRef = useRef<SampleFilters>(EMPTY_FILTERS);
  const sampleOffsetRef = useRef(0);
  const projectEpochRef = useRef(0);
  const seedSeqRef = useRef(0);
  const seedEstimateReqRef = useRef(0);
  const seedsReqRef = useRef(0);
  const statusReqRef = useRef(0);
  const samplesReqRef = useRef(0);
  const logAbortRef = useRef<AbortController | null>(null);
  const keyStoreRef = useRef<Map<string, KeyEntry>>(new Map());

  const [stage, setStage] = useState<WizardStage>("stage1");
  const [notice, setNotice] = useState<BannerNotice | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [goal, setGoal] = useState("");
  const [countText, setCountText] = useState(String(DEFAULT_SEED_GEN_COUNT));
  const [styleHint, setStyleHint] = useState("");
  const [appendMode, setAppendMode] = useState(true);
  const [seedGenPlan, setSeedGenPlan] = useState<SeedGeneratePlanResponse | null>(null);
  const [seedGenSnapshot, setSeedGenSnapshot] = useState<SeedGenEstimateSnapshot | null>(null);
  const [estimatingSeeds, setEstimatingSeeds] = useState(false);
  const [generatingSeeds, setGeneratingSeeds] = useState(false);

  const [seedRows, setSeedRows] = useState<SeedRowDraft[]>([]);
  const [snapshotsCount, setSnapshotsCount] = useState(0);
  const [loadingSeeds, setLoadingSeeds] = useState(false);
  const [savingSeeds, setSavingSeeds] = useState(false);
  const [bulkText, setBulkText] = useState("");
  const [bulkAppend, setBulkAppend] = useState(true);
  const [seedValidationErrors, setSeedValidationErrors] = useState<string[]>([]);

  const [limitText, setLimitText] = useState("");
  const [concurrencyText, setConcurrencyText] = useState(String(DEFAULT_CONCURRENCY));
  const [tokensText, setTokensText] = useState(String(DEFAULT_PLAN_TOKENS));
  const [approve, setApprove] = useState(false);
  const [distillPlan, setDistillPlan] = useState<DistillPlan | null>(null);
  const [distillStatus, setDistillStatus] = useState<DistillStatus | null>(null);
  const [reportResp, setReportResp] = useState<DistillReportResponse | null>(null);
  const [planning, setPlanning] = useState(false);
  const [starting, setStarting] = useState(false);

  const [runningJob, setRunningJob] = useState<Job | null>(null);
  const [lastJob, setLastJob] = useState<Job | null>(null);
  const [progress, setProgress] = useState<DistillProgress | null>(null);
  const [logStreamError, setLogStreamError] = useState<string | null>(null);

  const [sampleFilters, setSampleFilters] = useState<SampleFilters>(EMPTY_FILTERS);
  const [sampleOffset, setSampleOffset] = useState(0);
  const [samplePage, setSamplePage] = useState<DistillSamplesResponse | null>(null);
  const [loadingSamples, setLoadingSamples] = useState(false);
  const [expandedId, setExpandedId] = useState<string | null>(null);
  const [editDraft, setEditDraft] = useState<SampleEditDraft | null>(null);
  const [deleteTargetId, setDeleteTargetId] = useState<string | null>(null);
  const [mutatingSample, setMutatingSample] = useState(false);

  const [packageConfirmOpen, setPackageConfirmOpen] = useState(false);
  const [packageVersionText, setPackageVersionText] = useState("");
  const [packaging, setPackaging] = useState(false);
  const [packageResult, setPackageResult] = useState<PackageDistillResponse | null>(null);

  useEffect(() => {
    onAuthErrorRef.current = onAuthError;
  }, [onAuthError]);

  useEffect(() => {
    onPackagedRef.current = onPackaged;
  }, [onPackaged]);

  useEffect(() => {
    sampleFiltersRef.current = sampleFilters;
    sampleOffsetRef.current = sampleOffset;
  }, [sampleFilters, sampleOffset]);

  // 卸载（含 key 变化导致的跨项目切换）时递增 epoch 与请求序号并中断 SSE，防止在途响应串台。
  useEffect(() => {
    const keyStore = keyStoreRef.current;
    return () => {
      projectEpochRef.current += 1;
      seedEstimateReqRef.current += 1;
      seedsReqRef.current += 1;
      statusReqRef.current += 1;
      samplesReqRef.current += 1;
      logAbortRef.current?.abort();
      logAbortRef.current = null;
      keyStore.clear();
    };
  }, []);

  const handleFailure = useCallback((caught: unknown, prefix: string): void => {
    if (isAuthError(caught)) {
      onAuthErrorRef.current?.(caught);
      return;
    }
    setErrorMsg(`${prefix}：${errorText(caught)}`);
  }, []);

  const loadSeeds = useCallback(
    async (epoch: number): Promise<void> => {
      if (!name) return;
      const reqId = (seedsReqRef.current += 1);
      setLoadingSeeds(true);
      try {
        const res = await fetchDistillSeeds(name, token);
        if (projectEpochRef.current !== epoch || seedsReqRef.current !== reqId) return;
        setSeedRows(toSeedRowDrafts(res.seeds, seedSeqRef));
        setSnapshotsCount(res.snapshots.length);
      } catch (caught) {
        if (projectEpochRef.current !== epoch || seedsReqRef.current !== reqId) return;
        handleFailure(caught, "读取种子列表失败");
      } finally {
        if (projectEpochRef.current === epoch && seedsReqRef.current === reqId) {
          setLoadingSeeds(false);
        }
      }
    },
    [name, token, handleFailure],
  );

  const loadStatusAndJobs = useCallback(
    async (epoch: number): Promise<void> => {
      if (!name) return;
      const reqId = (statusReqRef.current += 1);
      try {
        const [nextStatus, nextReport, jobsList] = await Promise.all([
          fetchDistill(name, token),
          fetchDistillReport(name, token),
          fetchJobs(name, token),
        ]);
        if (projectEpochRef.current !== epoch || statusReqRef.current !== reqId) return;
        setDistillStatus(nextStatus);
        setReportResp(nextReport);
        const found = findDistillJobs(jobsList);
        setRunningJob(found.running);
        setLastJob((prev) => found.running ?? found.latest ?? prev);
      } catch (caught) {
        if (projectEpochRef.current !== epoch || statusReqRef.current !== reqId) return;
        handleFailure(caught, "刷新合成状态失败");
      }
    },
    [name, token, handleFailure],
  );

  const loadSamples = useCallback(
    async (epoch: number, filters: SampleFilters, offset: number): Promise<void> => {
      if (!name) return;
      const reqId = (samplesReqRef.current += 1);
      setLoadingSamples(true);
      try {
        const res = await fetchDistillSamples(name, token, {
          status: filters.status,
          source: filters.source,
          verdict: filters.verdict,
          offset,
          limit: SAMPLES_PAGE_LIMIT,
        });
        if (projectEpochRef.current !== epoch || samplesReqRef.current !== reqId) return;
        setSamplePage(res);
      } catch (caught) {
        if (projectEpochRef.current !== epoch || samplesReqRef.current !== reqId) return;
        handleFailure(caught, "读取合成样本失败");
      } finally {
        if (projectEpochRef.current === epoch && samplesReqRef.current === reqId) {
          setLoadingSamples(false);
        }
      }
    },
    [name, token, handleFailure],
  );

  async function runIdempotentAction<T>(opts: IdempotentActionOptions<T>): Promise<void> {
    const scope = opts.scope ?? opts.action;
    const epoch = projectEpochRef.current;
    const idempotencyKey = nextIdempotencyKey(
      keyStoreRef.current,
      scope,
      opts.action,
      opts.payload,
    );
    opts.setBusy(true);
    setErrorMsg(null);
    setNotice(null);
    try {
      const result = await opts.execute(idempotencyKey);
      if (projectEpochRef.current !== epoch) return;
      releaseIdempotencyKey(keyStoreRef.current, scope, idempotencyKey);
      opts.onSuccess(result, epoch);
    } catch (caught) {
      if (projectEpochRef.current !== epoch) return;
      handleFailure(caught, opts.errorPrefix);
    } finally {
      if (projectEpochRef.current === epoch) opts.setBusy(false);
    }
  }

  useEffect(() => {
    void loadSeeds(projectEpochRef.current);
  }, [loadSeeds]);

  useEffect(() => {
    void loadStatusAndJobs(projectEpochRef.current);
  }, [loadStatusAndJobs, tick]);

  useEffect(() => {
    void loadSamples(projectEpochRef.current, sampleFilters, sampleOffset);
  }, [loadSamples, sampleFilters, sampleOffset, tick]);

  const runningJobId = runningJob?.id ?? null;

  useEffect(() => {
    if (!name || !runningJobId) return undefined;
    const epoch = projectEpochRef.current;
    const controller = new AbortController();
    logAbortRef.current?.abort();
    logAbortRef.current = controller;
    let tail = "";
    let sawDone = false;
    setLogStreamError(null);

    void (async () => {
      try {
        await streamJobLogs(
          name,
          runningJobId,
          token,
          {
            onText: (chunk) => {
              if (controller.signal.aborted || projectEpochRef.current !== epoch) return;
              tail = (tail + chunk).slice(-MAX_PROGRESS_LOG_CHARS);
              const parsed = extractLatestProgress(tail);
              if (parsed) setProgress(parsed);
            },
            onNote: () => {
              if (controller.signal.aborted || projectEpochRef.current !== epoch) return;
              tail = "";
            },
            onDone: () => {
              if (controller.signal.aborted || projectEpochRef.current !== epoch) return;
              sawDone = true;
              void loadStatusAndJobs(epoch);
              void loadSamples(epoch, sampleFiltersRef.current, sampleOffsetRef.current);
            },
            onError: (msg) => {
              if (controller.signal.aborted || projectEpochRef.current !== epoch) return;
              setLogStreamError(`进度日志流中断：${msg}`);
            },
          },
          controller.signal,
        );
        if (!sawDone && !controller.signal.aborted && projectEpochRef.current === epoch) {
          void loadStatusAndJobs(epoch);
        }
      } catch (caught) {
        if (controller.signal.aborted || projectEpochRef.current !== epoch) return;
        if (isAuthError(caught)) {
          onAuthErrorRef.current?.(caught);
        } else {
          setLogStreamError(`读取合成进度失败：${errorText(caught)}`);
        }
      }
    })();

    return () => {
      controller.abort();
      if (logAbortRef.current === controller) logAbortRef.current = null;
    };
  }, [name, token, runningJobId, loadStatusAndJobs, loadSamples]);

  function clearSeedGenEstimate(): void {
    seedEstimateReqRef.current += 1;
    setSeedGenPlan(null);
    setSeedGenSnapshot(null);
  }

  function clearDistillPlan(): void {
    setDistillPlan(null);
    setApprove(false);
  }

  async function handleEstimateSeeds(): Promise<void> {
    if (estimatingSeeds || generatingSeeds) return;
    const cleanGoal = goal.trim();
    if (!cleanGoal) {
      clearSeedGenEstimate();
      setErrorMsg("请先填写目标描述。");
      return;
    }
    const count = parseBoundedInt(countText, MIN_SEED_GEN_COUNT, MAX_SEED_GEN_COUNT);
    if (count === null) {
      clearSeedGenEstimate();
      setErrorMsg(`生成条数必须是 ${MIN_SEED_GEN_COUNT}..${MAX_SEED_GEN_COUNT} 的整数。`);
      return;
    }
    const snapshot: SeedGenEstimateSnapshot = {
      goal: cleanGoal,
      count,
      style: styleHint.trim(),
      append: appendMode,
    };
    clearSeedGenEstimate();
    const epoch = projectEpochRef.current;
    const reqId = (seedEstimateReqRef.current += 1);
    setEstimatingSeeds(true);
    setErrorMsg(null);
    setNotice(null);
    try {
      const plan = await generateDistillSeeds(name, token, { ...snapshot, dryRun: true });
      if (projectEpochRef.current !== epoch || seedEstimateReqRef.current !== reqId) return;
      setSeedGenPlan(plan);
      setSeedGenSnapshot(snapshot);
    } catch (caught) {
      if (projectEpochRef.current !== epoch || seedEstimateReqRef.current !== reqId) return;
      handleFailure(caught, "预估种子生成失败");
    } finally {
      if (projectEpochRef.current === epoch && seedEstimateReqRef.current === reqId) {
        setEstimatingSeeds(false);
      }
    }
  }

  async function handleConfirmGenerateSeeds(): Promise<void> {
    if (generatingSeeds || !seedGenPlan || !seedGenSnapshot) return;
    if (!seedGenPlan.configured || (!seedGenPlan.hasApiKey && !isLocalProvider(seedGenPlan.provider))) {
      setErrorMsg("当前尚未完成模型或 API 密钥配置，无法生成种子。");
      return;
    }
    const payload = { ...seedGenSnapshot, dryRun: false as const, confirm: true };
    await runIdempotentAction({
      action: "generateDistillSeeds",
      payload,
      errorPrefix: "生成种子失败",
      setBusy: setGeneratingSeeds,
      execute: (idempotencyKey) => generateDistillSeeds(name, token, payload, idempotencyKey),
      onSuccess: (result, epoch) => {
        clearSeedGenEstimate();
        setSeedRows(toSeedRowDrafts(result.seeds, seedSeqRef));
        setSeedValidationErrors([]);
        setNotice({
          tone: "ok",
          text: `已生成 ${result.generated} 条候选种子，当前共 ${result.count} 条${result.snapshot ? `（已保存快照）` : ""}。`,
        });
        void loadSeeds(epoch);
      },
    });
  }

  function handleAddSeedRow(): void {
    seedSeqRef.current += 1;
    setSeedRows((prev) => [
      ...prev,
      { localKey: seedSeqRef.current, id: "", input: "", extra: {} },
    ]);
    setSeedValidationErrors([]);
  }

  function handleUpdateSeedInput(localKey: number, nextInput: string): void {
    setSeedRows((prev) =>
      prev.map((row) => (row.localKey === localKey ? { ...row, input: nextInput } : row)),
    );
    setSeedValidationErrors([]);
  }

  function handleDeleteSeedRow(localKey: number): void {
    setSeedRows((prev) => prev.filter((row) => row.localKey !== localKey));
    setSeedValidationErrors([]);
  }

  function handleApplyBulk(): void {
    const parsed = parseSeedLines(bulkText);
    if (parsed.errors.length > 0 || parsed.seeds.length === 0) return;
    if (bulkAppend) {
      const existingIds = new Set(
        seedRows.map((row) => row.id.trim()).filter((id) => id.length > 0),
      );
      const duplicates = Array.from(
        new Set(
          parsed.seeds
            .map((item) => item.id?.trim() ?? "")
            .filter((id) => id.length > 0 && existingIds.has(id)),
        ),
      );
      if (duplicates.length > 0) {
        setSeedValidationErrors([
          `批量追加失败：以下种子 ID 与现有列表重复（${duplicates.join("、")}），请修改后重试。`,
        ]);
        setNotice(null);
        return;
      }
    }
    const incoming = toSeedRowDrafts(
      parsed.seeds.map((item) => ({
        input: item.input,
        ...(item.id ? { id: item.id } : {}),
      })),
      seedSeqRef,
    );
    setSeedRows((prev) => (bulkAppend ? [...prev, ...incoming] : incoming));
    setBulkText("");
    setSeedValidationErrors([]);
    setNotice({ tone: "info", text: `已载入 ${incoming.length} 条草稿种子，请点击「保存种子版本」持久化。` });
  }

  async function handleSaveSeeds(): Promise<void> {
    if (savingSeeds || loadingSeeds || generatingSeeds) return;
    const { seeds, errors } = buildSeedsPayload(seedRows);
    if (errors.length > 0) {
      setSeedValidationErrors(errors);
      return;
    }
    setSeedValidationErrors([]);
    await runIdempotentAction({
      action: "saveDistillSeeds",
      payload: { seeds },
      errorPrefix: "保存种子版本失败",
      setBusy: setSavingSeeds,
      execute: (idempotencyKey) => saveDistillSeeds(name, token, seeds, idempotencyKey),
      onSuccess: (result, epoch) => {
        setNotice({
          tone: "ok",
          text: `已保存 ${result.count} 条种子${result.snapshot ? `（快照：${result.snapshot}）` : ""}。`,
        });
        void loadSeeds(epoch);
      },
    });
  }

  async function handleEstimateCost(): Promise<void> {
    if (planning || starting) return;
    const tokensPerSample = parsePositiveInt(tokensText);
    clearDistillPlan();
    if (tokensPerSample === null) {
      setErrorMsg("预估单条 Token 必须是正整数。");
      return;
    }
    const epoch = projectEpochRef.current;
    setPlanning(true);
    setErrorMsg(null);
    setNotice(null);
    try {
      const nextPlan = await planDistill(name, token, tokensPerSample);
      if (projectEpochRef.current !== epoch) return;
      setDistillPlan(nextPlan);
      setApprove(false);
    } catch (caught) {
      if (projectEpochRef.current !== epoch) return;
      handleFailure(caught, "预估成本失败");
    } finally {
      if (projectEpochRef.current === epoch) setPlanning(false);
    }
  }

  async function handleStartDistill(): Promise<void> {
    if (starting) return;
    if (needsPlanApproval(distillPlan) && !approve) {
      setErrorMsg("当前预估存在费用或预算风险，请先勾选 R4 显式批准。");
      return;
    }
    const parsedLimit = limitText.trim() ? parsePositiveInt(limitText) : null;
    if (limitText.trim() && parsedLimit === null) {
      setErrorMsg("目标条数留空或填正整数。");
      return;
    }
    const concurrency = parseBoundedInt(concurrencyText, MIN_CONCURRENCY, MAX_CONCURRENCY);
    if (concurrency === null) {
      setErrorMsg(`并发数必须是 ${MIN_CONCURRENCY}..${MAX_CONCURRENCY} 的整数。`);
      return;
    }
    const payload = { limit: parsedLimit, concurrency, approve };
    await runIdempotentAction({
      action: "startDistill",
      payload,
      errorPrefix: "启动合成任务失败",
      setBusy: setStarting,
      execute: (idempotencyKey) =>
        startDistill(name, token, parsedLimit, { concurrency, approve, idempotencyKey }),
      onSuccess: (result, epoch) => {
        setApprove(false);
        setProgress(null);
        setLogStreamError(null);
        setLastJob(result.job);
        if (ACTIVE_JOB_STATUSES.has(result.job.status)) {
          setRunningJob(result.job);
        }
        setNotice({
          tone: "ok",
          text: `${result.replayed ? "已复用合成任务" : "已启动合成任务"} ${result.job.id}（${result.job.status}）。`,
        });
        void loadStatusAndJobs(epoch);
      },
    });
  }

  function handleStartEditSample(sample: DistillSample): void {
    setDeleteTargetId(null);
    setExpandedId(sample.id);
    setEditDraft({
      sampleId: sample.id,
      content: sample.content,
      reasoningContent: sample.reasoningContent,
      verdict: toVerdictDraft(sample.verdict),
    });
  }

  async function handleSaveSampleEdit(): Promise<void> {
    if (!editDraft || mutatingSample) return;
    const targetSampleId = editDraft.sampleId;
    const patch: DistillSampleEditPatch = {
      content: editDraft.content,
      reasoningContent: editDraft.reasoningContent,
    };
    if (editDraft.verdict && VERDICT_VALUES.has(editDraft.verdict)) {
      patch.verdict = editDraft.verdict;
    }
    await runIdempotentAction({
      action: "editDistillSample",
      scope: `editDistillSample:${targetSampleId}`,
      payload: { sampleId: targetSampleId, patch },
      errorPrefix: "保存样本修改失败",
      setBusy: setMutatingSample,
      execute: (idempotencyKey) =>
        editDistillSample(name, token, targetSampleId, patch, idempotencyKey),
      onSuccess: (result, epoch) => {
        setEditDraft((prev) => (prev?.sampleId === targetSampleId ? null : prev));
        setNotice({
          tone: "ok",
          text: `样本 ${result.sampleId} 已保存至新版本 ${result.traceFile}（原版本 ${result.editedFrom} 未覆盖）。`,
        });
        void loadSamples(epoch, sampleFiltersRef.current, sampleOffsetRef.current);
        void loadStatusAndJobs(epoch);
      },
    });
  }

  async function handleConfirmDeleteSample(sampleId: string): Promise<void> {
    if (mutatingSample) return;
    const deletedFilters = sampleFiltersRef.current;
    const deletedOffset = sampleOffsetRef.current;
    const deletedPageCount = samplePage?.samples.length ?? 0;
    const deletedPageLimit = samplePage?.limit ?? SAMPLES_PAGE_LIMIT;
    await runIdempotentAction({
      action: "deleteDistillSample",
      scope: `deleteDistillSample:${sampleId}`,
      payload: { sampleId },
      errorPrefix: "删除样本失败",
      setBusy: setMutatingSample,
      execute: (idempotencyKey) => deleteDistillSample(name, token, sampleId, idempotencyKey),
      onSuccess: (result, epoch) => {
        setDeleteTargetId((prev) => (prev === sampleId ? null : prev));
        setExpandedId((prev) => (prev === sampleId ? null : prev));
        setEditDraft((prev) => (prev?.sampleId === sampleId ? null : prev));
        const curFilters = sampleFiltersRef.current;
        const curOffset = sampleOffsetRef.current;
        const onDeletedPage =
          curOffset === deletedOffset && sameFilters(curFilters, deletedFilters);
        const nextOffset =
          onDeletedPage && deletedPageCount <= 1 && deletedOffset > 0
            ? Math.max(0, deletedOffset - deletedPageLimit)
            : curOffset;
        if (nextOffset !== curOffset) {
          sampleOffsetRef.current = nextOffset;
          setSampleOffset(nextOffset);
        }
        setNotice({
          tone: "ok",
          text: `已删除样本 ${result.sampleId} 并生成新版本 ${result.traceFile}（剩余 ${result.remaining} 条）。`,
        });
        void loadSamples(epoch, curFilters, nextOffset);
        void loadStatusAndJobs(epoch);
      },
    });
  }

  async function handleConfirmPackage(): Promise<void> {
    if (packaging) return;
    const trimmed = packageVersionText.trim();
    if (trimmed && !VERSION_PATTERN.test(trimmed)) {
      setErrorMsg("版本号格式须为 v001 或纯数字（1..6 位）。");
      return;
    }
    const requestPayload = {
      ...(trimmed ? { version: trimmed } : {}),
      toTraining: true,
      confirm: true,
    };
    await runIdempotentAction({
      action: "packageDistillDataset",
      payload: requestPayload,
      errorPrefix: "打包蒸馏数据失败",
      setBusy: setPackaging,
      execute: (idempotencyKey) =>
        packageDistillDataset(name, token, requestPayload, idempotencyKey),
      onSuccess: (result) => {
        setPackageConfirmOpen(false);
        setPackageVersionText("");
        setPackageResult(result);
        setNotice({
          tone: result.warnings.length > 0 ? "warn" : "ok",
          text: `已打包版本 ${result.version}（${result.rows} 条）并同步至训练目录。`,
        });
        onPackagedRef.current?.();
      },
    });
  }

  const displayJob = runningJob ?? lastJob;

  return (
    <div className="synth-wizard">
      <div className="synth-header">
        <div>
          <h3>两阶段 AI 合成数据向导</h3>
          <p className="synth-muted-note">
            先定稿可编辑种子，再预估成本、执行合成、逐条精修并安全打包入训。
          </p>
        </div>
        <div className="synth-stage-tabs" role="tablist" aria-label="合成数据阶段切换">
          <button
            type="button"
            role="tab"
            aria-selected={stage === "stage1"}
            className={stage === "stage1" ? "synth-stage-tab is-active" : "synth-stage-tab"}
            onClick={() => setStage("stage1")}
          >
            阶段 1 · 种子（{seedRows.length}）
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={stage === "stage2"}
            className={stage === "stage2" ? "synth-stage-tab is-active" : "synth-stage-tab"}
            onClick={() => setStage("stage2")}
          >
            阶段 2 · 合成精修与打包（{distillStatus?.done ?? 0}）
          </button>
        </div>
      </div>

      {errorMsg ? (
        <div className="synth-error-banner" role="alert">
          {errorMsg}
        </div>
      ) : null}

      {notice ? <NoticeBanner notice={notice} /> : null}

      {stage === "stage1" ? (
        <Stage1Section
          uid={uid}
          simpleMode={simpleMode}
          goal={goal}
          countText={countText}
          styleHint={styleHint}
          appendMode={appendMode}
          seedGenPlan={seedGenPlan}
          estimatingSeeds={estimatingSeeds}
          generatingSeeds={generatingSeeds}
          seedRows={seedRows}
          snapshotsCount={snapshotsCount}
          loadingSeeds={loadingSeeds}
          savingSeeds={savingSeeds}
          bulkText={bulkText}
          bulkAppend={bulkAppend}
          seedValidationErrors={seedValidationErrors}
          onGoalChange={(next) => {
            setGoal(next);
            clearSeedGenEstimate();
          }}
          onCountChange={(next) => {
            setCountText(next);
            clearSeedGenEstimate();
          }}
          onStyleChange={(next) => {
            setStyleHint(next);
            clearSeedGenEstimate();
          }}
          onAppendModeChange={(next) => {
            setAppendMode(next);
            clearSeedGenEstimate();
          }}
          onEstimateSeeds={() => void handleEstimateSeeds()}
          onConfirmGenerateSeeds={() => void handleConfirmGenerateSeeds()}
          onCancelGeneratePlan={clearSeedGenEstimate}
          onAddSeedRow={handleAddSeedRow}
          onUpdateSeedInput={handleUpdateSeedInput}
          onDeleteSeedRow={handleDeleteSeedRow}
          onBulkTextChange={setBulkText}
          onBulkAppendChange={setBulkAppend}
          onApplyBulk={handleApplyBulk}
          onSaveSeeds={() => void handleSaveSeeds()}
          onReloadSeeds={() => void loadSeeds(projectEpochRef.current)}
          onGoStage2={() => setStage("stage2")}
        />
      ) : (
        <>
          <Stage2RunSection
            uid={uid}
            simpleMode={simpleMode}
            limitText={limitText}
            concurrencyText={concurrencyText}
            tokensText={tokensText}
            approve={approve}
            plan={distillPlan}
            status={distillStatus}
            reportResp={reportResp}
            planning={planning}
            starting={starting}
            displayJob={displayJob}
            progress={progress}
            logStreamError={logStreamError}
            onLimitChange={setLimitText}
            onConcurrencyChange={setConcurrencyText}
            onTokensChange={(next) => {
              setTokensText(next);
              clearDistillPlan();
            }}
            onApproveChange={setApprove}
            onEstimateCost={() => void handleEstimateCost()}
            onStartDistill={() => void handleStartDistill()}
            onOpenLog={onOpenLog}
          />
          <SampleWorkbenchSection
            uid={uid}
            filters={sampleFilters}
            page={samplePage}
            loading={loadingSamples}
            mutating={mutatingSample}
            expandedId={expandedId}
            editDraft={editDraft}
            deleteTargetId={deleteTargetId}
            onFilterChange={(patch) => {
              const next = { ...sampleFiltersRef.current, ...patch };
              sampleFiltersRef.current = next;
              sampleOffsetRef.current = 0;
              setSampleFilters(next);
              setSampleOffset(0);
              setExpandedId(null);
              setEditDraft(null);
              setDeleteTargetId(null);
            }}
            onRefresh={() =>
              void loadSamples(
                projectEpochRef.current,
                sampleFiltersRef.current,
                sampleOffsetRef.current,
              )
            }
            onPageChange={(nextOffset) => {
              sampleOffsetRef.current = nextOffset;
              setSampleOffset(nextOffset);
              setExpandedId(null);
              setEditDraft(null);
              setDeleteTargetId(null);
            }}
            onToggleExpand={(sampleId) =>
              setExpandedId((prev) => (prev === sampleId ? null : sampleId))
            }
            onStartEdit={handleStartEditSample}
            onEditDraftChange={(patch) =>
              setEditDraft((prev) => (prev ? { ...prev, ...patch } : prev))
            }
            onSaveEdit={() => void handleSaveSampleEdit()}
            onCancelEdit={() => setEditDraft(null)}
            onRequestDelete={(sampleId) => {
              setEditDraft(null);
              setExpandedId(sampleId);
              setDeleteTargetId(sampleId);
            }}
            onConfirmDelete={(sampleId) => void handleConfirmDeleteSample(sampleId)}
            onCancelDelete={() => setDeleteTargetId(null)}
          />
          <PackageSection
            uid={uid}
            confirmOpen={packageConfirmOpen}
            versionText={packageVersionText}
            packaging={packaging}
            result={packageResult}
            onOpenConfirm={() => setPackageConfirmOpen(true)}
            onCloseConfirm={() => setPackageConfirmOpen(false)}
            onVersionChange={setPackageVersionText}
            onConfirmPackage={() => void handleConfirmPackage()}
          />
        </>
      )}
    </div>
  );
}

export function SynthDataWizard(props: SynthDataWizardProps) {
  return <SynthDataWizardInner key={props.name} {...props} />;
}
