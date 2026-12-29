import { useCallback, useEffect, useMemo, useRef, useState, type RefObject } from "react";
import {
  ApiError,
  getRecommend,
  newIdempotencyKey,
  parseDriftConflict,
  readString,
  saveProjectConfig,
  type ConfigDriftConflict,
  type HardwareProfile,
  type JsonObject,
  type ProjectConfigPatch,
  type ProjectDetail,
  type RecommendChoice,
  type RecommendNote,
  type RecommendPreset,
  type RecommendResult,
  type SaveProjectConfigResult,
  type SchedulerKind,
  type TrainingStep,
} from "../lib/api";
import { PRESET_NOTE, presetLabel, presetMeta } from "../lib/domain_ui";
import { formatEtaMinutes, formatHeadroom } from "../lib/format";
import {
  ALLOWED_METHODS,
  ALLOWED_MODEL_SOURCES,
  ALLOWED_PRECISIONS,
  ALLOWED_SCHEDULERS,
  validateConfigDraft,
} from "../lib/validation";
import { DriftConflictModal } from "./DriftConflictModal";
import { FriendlyErrorBanner } from "./FriendlyErrorBanner";
import { ModelCatalogModal, type ModelCatalogSelection } from "./ModelCatalogModal";
import { ModelPullCard } from "./ModelPullCard";
import { AlertTriangleIcon, CheckCircleIcon, CpuIcon, RefreshIcon, SlidersIcon } from "./Icons";

export type ModelConfigPanelProps = {
  name: string;
  token: string;
  refreshKey: number;
  projectSpec?: ProjectDetail["spec"];
  target?: string;
  simpleMode?: boolean;
  onConfigSaved?: () => void;
  onOpenLog?: (jobId: string) => void;
  onError?: (caught: unknown) => void;
};

type ModelSourceKind = "modelscope" | "hf" | "local" | "http";
type MethodKind = "full" | "lora" | "qlora";
type PrecisionKind = "bf16" | "fp16";
type EfficiencyDraft = { liger: boolean; flash_attn: boolean; packing: boolean; offload_optimizer: boolean };

type ConfigDraft = {
  model_id: string;
  model_source: ModelSourceKind;
  method: MethodKind;
  precision: PrecisionKind;
  epochs: string;
  lr: string;
  batch_size: string;
  grad_accum: string;
  cutoff_len: string;
  lora_rank: string;
  lora_alpha: string;
  warmup_ratio: string;
  scheduler: SchedulerKind;
  efficiency: EfficiencyDraft;
};

type PendingConflict = { payload: ProjectConfigPatch; conflict: ConfigDriftConflict; overwriteKey: string };
type SavedMeta = { method: MethodKind | null; modelSource: ModelSourceKind | null };
type MountedRefs = { mountedRef: RefObject<boolean>; onErrorRef: RefObject<((caught: unknown) => void) | undefined> };

const MPS_DISABLED_COPY = "Apple Silicon (MPS) 暂不支持 QLoRA / 全量微调，请使用 LoRA。";
const DEFAULT_EPOCHS = 3;
const DEFAULT_LR = 1e-4;
const DEFAULT_BATCH_SIZE = 1;
const DEFAULT_GRAD_ACCUM = 16;
const DEFAULT_CUTOFF_LEN = 1024;
const DEFAULT_LORA_RANK = 16;
const DEFAULT_LORA_ALPHA = 32;
const DEFAULT_WARMUP_RATIO = 0.03;
const EFFICIENCY_ITEMS: readonly { key: keyof EfficiencyDraft; label: string; hint: string }[] = [
  { key: "liger", label: "Liger Kernel", hint: "仅 Qwen2.5/Qwen3 支持" },
  { key: "flash_attn", label: "Flash Attention 2", hint: "需 CUDA 支持" },
  { key: "packing", label: "序列打包（Packing）", hint: "适合短样本提速" },
  { key: "offload_optimizer", label: "优化器卸载 / 8-bit", hint: "降低显存峰值" },
];

const asModelSource = (raw: string | null | undefined): ModelSourceKind | null =>
  ALLOWED_MODEL_SOURCES.some((item) => item === raw) ? (raw as ModelSourceKind) : null;
const asMethod = (raw: string | null | undefined): MethodKind | null =>
  ALLOWED_METHODS.some((item) => item === raw) ? (raw as MethodKind) : null;
const asPrecision = (raw: string | null | undefined): PrecisionKind | null =>
  ALLOWED_PRECISIONS.some((item) => item === raw) ? (raw as PrecisionKind) : null;
const asScheduler = (raw: string | null | undefined): SchedulerKind | null =>
  ALLOWED_SCHEDULERS.some((item) => item === raw) ? (raw as SchedulerKind) : null;
const readFiniteNum = (raw: unknown): number | null =>
  typeof raw === "number" && Number.isFinite(raw) ? raw : null;

function parseStrictNumber(raw: string): number {
  const trimmed = raw.trim();
  if (!trimmed) return Number.NaN;
  const parsed = Number(trimmed);
  return Number.isFinite(parsed) ? parsed : Number.NaN;
}

function asPlainRecord(value: unknown): JsonObject | null {
  return typeof value === "object" && value !== null && !Array.isArray(value)
    ? (value as JsonObject)
    : null;
}

function extractSavedMeta(spec: ProjectDetail["spec"] | undefined): SavedMeta {
  return {
    method: asMethod(spec?.training.steps[0]?.method),
    modelSource: asModelSource(spec?.model.source),
  };
}

function parseStepSnapshot(raw: unknown): TrainingStep | null {
  const obj = asPlainRecord(raw);
  const task = obj ? readString(obj, "task") : null;
  const method = obj ? readString(obj, "method") : null;
  const backend = obj ? readString(obj, "backend") : null;
  if (!obj || task === null || method === null || backend === null) return null;
  const loraObj = asPlainRecord(obj.lora);
  const rank = loraObj ? readFiniteNum(loraObj.rank) : null;
  const alpha = loraObj ? readFiniteNum(loraObj.alpha) : null;
  const targetModules = loraObj ? readString(loraObj, "target_modules") : null;
  const lora = rank !== null && alpha !== null && targetModules !== null ? { rank, alpha, target_modules: targetModules } : null;
  return { task, method, backend, precision: readString(obj, "precision"), lora };
}

function parseEffSnapshot(raw: unknown): Record<string, boolean | null> | null {
  const obj = asPlainRecord(raw);
  if (!obj) return null;
  const result: Record<string, boolean | null> = {};
  for (const [key, entry] of Object.entries(obj)) {
    if (typeof entry === "boolean" || entry === null) result[key] = entry;
  }
  return result;
}

function parseSpecSnapshot(raw: JsonObject): ProjectDetail["spec"] {
  const metadata = asPlainRecord(raw.metadata);
  const model = asPlainRecord(raw.model);
  const training = asPlainRecord(raw.training);
  const data = asPlainRecord(raw.data);
  if (!metadata || !model || !training || !data) return null;
  const steps = Array.isArray(training.steps)
    ? training.steps.map(parseStepSnapshot).filter((item): item is TrainingStep => item !== null)
    : [];
  const source = readString(model, "source");
  return {
    apiVersion: readString(raw, "apiVersion") ?? "",
    metadata: {
      name: readString(metadata, "name") ?? "",
      display_name: readString(metadata, "display_name"),
      version: readString(metadata, "version") ?? "",
      goal: readString(metadata, "goal"),
    },
    model: { id: readString(model, "id") ?? "", ...(source ? { source } : {}) },
    training: {
      steps,
      hyperparameters: asPlainRecord(training.hyperparameters),
      backend_options: asPlainRecord(training.backend_options),
      efficiency: parseEffSnapshot(training.efficiency),
      target: readString(training, "target"),
    },
    data: { pipeline: [] },
    evaluation: null,
    task: { brief: null },
    runtime: null,
  };
}

function buildInitialDraft(spec: ProjectDetail["spec"] | undefined, choice: RecommendChoice | null): ConfigDraft {
  const step = spec?.training.steps[0];
  const hyper = spec?.training.hyperparameters;
  const specEff = spec?.training.efficiency;
  const cHyper = choice?.hyperparams;
  const effFlag = (key: keyof EfficiencyDraft): boolean =>
    typeof specEff?.[key] === "boolean" ? Boolean(specEff[key]) : Boolean(cHyper?.efficiency[key]);
  const rawSched = typeof hyper?.scheduler === "string" ? hyper.scheduler : null;
  return {
    model_id: spec?.model.id || choice?.model || "",
    model_source: asModelSource(spec?.model.source) ?? "modelscope",
    method: asMethod(step?.method) ?? asMethod(choice?.method) ?? "lora",
    precision: asPrecision(step?.precision) ?? asPrecision(choice?.precision) ?? "bf16",
    epochs: String(readFiniteNum(hyper?.epochs) ?? cHyper?.epochs ?? DEFAULT_EPOCHS),
    lr: String(readFiniteNum(hyper?.lr) ?? cHyper?.lr ?? DEFAULT_LR),
    batch_size: String(readFiniteNum(hyper?.batch_size) ?? cHyper?.bs ?? DEFAULT_BATCH_SIZE),
    grad_accum: String(readFiniteNum(hyper?.grad_accum) ?? cHyper?.grad_accum ?? DEFAULT_GRAD_ACCUM),
    cutoff_len: String(readFiniteNum(spec?.training.backend_options?.cutoff_len) ?? cHyper?.cutoff_len ?? DEFAULT_CUTOFF_LEN),
    lora_rank: String(step?.lora?.rank ?? cHyper?.rank ?? DEFAULT_LORA_RANK),
    lora_alpha: String(step?.lora?.alpha ?? cHyper?.alpha ?? DEFAULT_LORA_ALPHA),
    warmup_ratio: String(readFiniteNum(hyper?.warmup_ratio) ?? cHyper?.warmup_ratio ?? DEFAULT_WARMUP_RATIO),
    scheduler: asScheduler(rawSched) ?? asScheduler(cHyper?.scheduler) ?? "cosine",
    efficiency: {
      liger: effFlag("liger"),
      flash_attn: effFlag("flash_attn"),
      packing: effFlag("packing"),
      offload_optimizer: effFlag("offload_optimizer"),
    },
  };
}

function buildConfigPatch(draft: ConfigDraft, savedMeta: SavedMeta): ProjectConfigPatch {
  const payload: ProjectConfigPatch = {
    model_id: draft.model_id.trim(),
    model_source: draft.model_source,
    precision: draft.precision,
    epochs: parseStrictNumber(draft.epochs),
    lr: parseStrictNumber(draft.lr),
    batch_size: parseStrictNumber(draft.batch_size),
    grad_accum: parseStrictNumber(draft.grad_accum),
    cutoff_len: parseStrictNumber(draft.cutoff_len),
    warmup_ratio: parseStrictNumber(draft.warmup_ratio),
    scheduler: draft.scheduler,
    efficiency: { ...draft.efficiency },
  };
  if (savedMeta.method === null || draft.method !== savedMeta.method) {
    payload.method = draft.method;
  }
  if (draft.method !== "full") {
    payload.lora_rank = parseStrictNumber(draft.lora_rank);
    payload.lora_alpha = parseStrictNumber(draft.lora_alpha);
  }
  return payload;
}

function applyPresetToDraft(prev: ConfigDraft, preset: RecommendPreset): ConfigDraft {
  const patch = preset.patch;
  const effObj = asPlainRecord(patch.efficiency);
  const pickEff = (k: keyof EfficiencyDraft) => typeof effObj?.[k] === "boolean" ? Boolean(effObj[k]) : prev.efficiency[k];
  const pickStr = (k: string, fallback: string) => readFiniteNum(patch[k]) !== null ? String(patch[k]) : fallback;
  return {
    ...prev,
    epochs: pickStr("epochs", prev.epochs),
    lr: pickStr("lr", prev.lr),
    batch_size: pickStr("batch_size", prev.batch_size),
    grad_accum: pickStr("grad_accum", prev.grad_accum),
    cutoff_len: pickStr("cutoff_len", prev.cutoff_len),
    lora_rank: pickStr("lora_rank", prev.lora_rank),
    lora_alpha: pickStr("lora_alpha", prev.lora_alpha),
    warmup_ratio: pickStr("warmup_ratio", prev.warmup_ratio),
    scheduler: asScheduler(typeof patch.scheduler === "string" ? patch.scheduler : null) ?? prev.scheduler,
    efficiency: {
      liger: pickEff("liger"),
      flash_attn: pickEff("flash_attn"),
      packing: pickEff("packing"),
      offload_optimizer: pickEff("offload_optimizer"),
    },
  };
}

function safeMethodOnAccel(raw: string | null | undefined, isMps: boolean, fallback: MethodKind): MethodKind {
  const parsed = asMethod(raw);
  if (!parsed) return fallback;
  return isMps && (parsed === "qlora" || parsed === "full") ? fallback : parsed;
}

function applyChoiceToDraft(prev: ConfigDraft, choice: RecommendChoice, isMps: boolean): ConfigDraft {
  const hyper = choice.hyperparams;
  return {
    ...prev,
    model_id: choice.model,
    model_source: "modelscope",
    method: safeMethodOnAccel(choice.method, isMps, prev.method),
    precision: asPrecision(choice.precision) ?? prev.precision,
    epochs: String(hyper.epochs),
    lr: String(hyper.lr),
    batch_size: String(hyper.bs),
    grad_accum: String(hyper.grad_accum),
    cutoff_len: String(hyper.cutoff_len),
    lora_rank: hyper.rank !== null ? String(hyper.rank) : prev.lora_rank,
    lora_alpha: hyper.alpha !== null ? String(hyper.alpha) : prev.lora_alpha,
    warmup_ratio: String(hyper.warmup_ratio),
    scheduler: asScheduler(hyper.scheduler) ?? prev.scheduler,
    efficiency: { ...hyper.efficiency },
  };
}

function formatHardwareSummary(hw: HardwareProfile | null | undefined): string {
  if (!hw) return "硬件画像暂不可用";
  const parts = [hw.accelerator.toUpperCase()];
  if (hw.gpu_name) parts.push(hw.gpu_name);
  if (hw.vram_total_mib) parts.push(`${(hw.vram_total_mib / 1024).toFixed(1)} GB 显存`);
  else if (hw.memory_gb) parts.push(`${hw.memory_gb} GB 统一内存`);
  parts.push(hw.bf16_supported ? "支持 BF16" : "不支持 BF16");
  return parts.join(" · ");
}

function forwardConfigError(caught: unknown, mounted: boolean, onError?: (err: unknown) => void): void {
  if (mounted || (caught instanceof ApiError && caught.status === 401)) onError?.(caught);
}

function useMountedAndErrorRef(onError?: (caught: unknown) => void): MountedRefs {
  const mountedRef = useRef(true);
  const onErrorRef = useRef(onError);
  useEffect(() => { onErrorRef.current = onError; }, [onError]);
  useEffect(() => {
    mountedRef.current = true;
    return () => { mountedRef.current = false; };
  }, []);
  return useMemo(() => ({ mountedRef, onErrorRef }), []);
}

function useRecommendLoader(params: { name: string; token: string; target?: string; refreshKey: number; refs: MountedRefs }) {
  const { name, token, target, refreshKey, refs } = params;
  const epochRef = useRef(0);
  const [recommend, setRecommend] = useState<RecommendResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [loadError, setLoadError] = useState<unknown>(null);

  const reload = useCallback(async () => {
    const epoch = (epochRef.current += 1);
    setLoading(true);
    setLoadError(null);
    try {
      const next = await getRecommend(token, name, target);
      if (!refs.mountedRef.current || epochRef.current !== epoch) return;
      setRecommend(next);
    } catch (caught) {
      if (refs.mountedRef.current && epochRef.current === epoch) setLoadError(caught);
      if (epochRef.current === epoch) forwardConfigError(caught, refs.mountedRef.current, refs.onErrorRef.current);
    } finally {
      if (refs.mountedRef.current && epochRef.current === epoch) setLoading(false);
    }
  }, [name, token, target, refs]);

  useEffect(() => { void reload(); }, [reload, refreshKey]);
  return { recommend, loading, loadError, reload };
}

function handleSaveFailure(
  caught: unknown,
  payload: ProjectConfigPatch,
  refs: MountedRefs,
  callbacks: {
    clearKey: () => void;
    setPending: (next: PendingConflict | null) => void;
    setError: (err: unknown) => void;
  },
): void {
  const conflict = parseDriftConflict(caught);
  if (conflict && refs.mountedRef.current) {
    callbacks.clearKey();
    callbacks.setPending({ payload, conflict, overwriteKey: newIdempotencyKey() });
    return;
  }
  if (refs.mountedRef.current) callbacks.setError(caught);
  forwardConfigError(caught, refs.mountedRef.current, refs.onErrorRef.current);
}

type SaveCallTarget = { name: string; token: string; target?: string };
type SaveCallState = {
  clearKey: () => void;
  setPending: (next: PendingConflict | null) => void;
  setError: (err: unknown) => void;
  setSaving: (busy: boolean) => void;
  finishOk: (res: SaveProjectConfigResult) => void;
};

async function runOverwriteRequest(
  pending: PendingConflict,
  dest: SaveCallTarget,
  refs: MountedRefs,
  state: SaveCallState,
): Promise<void> {
  state.setSaving(true); state.setError(null);
  try {
    const body: ProjectConfigPatch = { ...pending.payload, force_overwrite: true };
    const res = await saveProjectConfig(dest.name, dest.token, body, pending.overwriteKey, dest.target);
    if (refs.mountedRef.current) state.finishOk(res);
  } catch (caught) {
    if (refs.mountedRef.current) { state.setPending(null); state.setError(caught); }
    forwardConfigError(caught, refs.mountedRef.current, refs.onErrorRef.current);
  } finally {
    if (refs.mountedRef.current) state.setSaving(false);
  }
}

function useSaveExecutors(params: { name: string; token: string; target?: string; refs: MountedRefs; onSavedOk: (res: SaveProjectConfigResult) => void }) {
  const { name, token, target, refs, onSavedOk } = params;
  const saveKeyRef = useRef<{ sig: string; key: string } | null>(null);
  const busyRef = useRef(false);
  const [saving, setSaving] = useState(false);
  const [saveError, setSaveError] = useState<unknown>(null);
  const [validationError, setValidationError] = useState<string | null>(null);
  const [saveResult, setSaveResult] = useState<SaveProjectConfigResult | null>(null);
  const [pendingConflict, setPendingConflict] = useState<PendingConflict | null>(null);

  const finishOk = useCallback((res: SaveProjectConfigResult) => {
    saveKeyRef.current = null; setPendingConflict(null); setSaveResult(res); onSavedOk(res);
  }, [onSavedOk]);

  const submit = useCallback(async (payload: ProjectConfigPatch) => {
    if (busyRef.current) return;
    const sig = JSON.stringify({ name, target: target ?? "local", payload });
    if (!saveKeyRef.current || saveKeyRef.current.sig !== sig) saveKeyRef.current = { sig, key: newIdempotencyKey() };
    busyRef.current = true; setSaving(true); setSaveError(null); setValidationError(null);
    try {
      const res = await saveProjectConfig(name, token, payload, saveKeyRef.current.key, target);
      if (refs.mountedRef.current) finishOk(res);
    } catch (caught) {
      handleSaveFailure(caught, payload, refs, { clearKey: () => { saveKeyRef.current = null; }, setPending: setPendingConflict, setError: setSaveError });
    } finally {
      busyRef.current = false;
      if (refs.mountedRef.current) setSaving(false);
    }
  }, [name, token, target, refs, finishOk]);

  const confirmOverwrite = useCallback(async () => {
    if (!pendingConflict || busyRef.current) return;
    busyRef.current = true;
    try {
      await runOverwriteRequest(pendingConflict, { name, token, target }, refs, {
        clearKey: () => { saveKeyRef.current = null; }, setPending: setPendingConflict, setError: setSaveError, setSaving, finishOk,
      });
    } finally { busyRef.current = false; }
  }, [pendingConflict, name, token, target, refs, finishOk]);

  const resetKeys = useCallback(() => { saveKeyRef.current = null; setValidationError(null); setSaveError(null); }, []);
  return useMemo(
    () => ({ saving, saveError, validationError, saveResult, pendingConflict, setValidationError, setPendingConflict, resetKeys, submit, confirmOverwrite }),
    [saving, saveError, validationError, saveResult, pendingConflict, resetKeys, submit, confirmOverwrite],
  );
}

function RecommendChoiceBlock(props: {
  recommend: RecommendResult;
  choice: RecommendChoice;
  headroom: ReturnType<typeof formatHeadroom>;
  simpleMode: boolean;
  disabled: boolean;
  cachedSet: Set<string>;
  onApply: (choice: RecommendChoice) => void;
}) {
  const { recommend, choice, headroom, simpleMode, disabled, cachedSet } = props;
  const pct = Math.round(headroom.ratio * 100);
  return (
    <>
      <p className="config-explanation">{recommend.explanation || `推荐使用 ${choice.model}（${choice.method} / ${choice.precision}）。`}</p>
      <div className="vram-bar-wrap">
        <div className="vram-bar-meta">
          <span>{headroom.label}</span>
          {!simpleMode ? <span className="mono">rule {choice.rule_id}</span> : null}
        </div>
        <div className="vram-bar-track" role="progressbar" aria-valuenow={pct} aria-valuemin={0} aria-valuemax={100}>
          <div className={`vram-bar-fill ${headroom.tone}`} style={{ width: `${pct}%` }} />
        </div>
      </div>
      <div className="config-choice-bar">
        <span className="small muted">
          主推荐：<span className="mono">{choice.model}</span> · {choice.method} / {choice.precision}
          {cachedSet.has(choice.model) ? "（已缓存）" : ""}
        </span>
        <button type="button" disabled={disabled} onClick={() => props.onApply(choice)}>套用主推荐参数</button>
      </div>
    </>
  );
}

function AlternativesList(props: {
  alternatives: RecommendNote[];
  draftModelId: string;
  isMps: boolean;
  disabled: boolean;
  cachedSet: Set<string>;
  onPick: (note: RecommendNote) => void;
}) {
  const clickable = props.alternatives.filter((item) => Boolean(item.model));
  if (clickable.length === 0) return null;
  return (
    <div className="config-alt-list">
      <span className="small muted">可选备选方案（点击切换草稿）：</span>
      {clickable.map((note, idx) => (
        <button
          key={`${note.model}:${note.method}:${idx}`}
          type="button"
          disabled={props.disabled || (props.isMps && (note.method === "qlora" || note.method === "full"))}
          className={`config-alt-item ${props.draftModelId === note.model ? "active" : ""}`}
          onClick={() => props.onPick(note)}
        >
          <span>
            <strong className="mono">{note.model}</strong>
            {note.method ? ` · ${note.method}` : ""}
            {note.vram_est_gb !== null && note.vram_est_gb !== undefined ? ` · 约 ${note.vram_est_gb} GB` : ""}
            {note.model && props.cachedSet.has(note.model) ? " · 已缓存" : ""}
          </span>
          <span className="small muted">{note.message}</span>
        </button>
      ))}
    </div>
  );
}

function RecommendSummaryCard(props: {
  recommend: RecommendResult | null;
  loading: boolean;
  draftModelId: string;
  isMps: boolean;
  disabled: boolean;
  simpleMode: boolean;
  onApplyChoice: (choice: RecommendChoice) => void;
  onPickAlternative: (note: RecommendNote) => void;
}) {
  const { recommend, loading, draftModelId, isMps, disabled, simpleMode } = props;
  if (loading && !recommend) return <div className="datalab-empty">正在读取硬件画像与选型推荐…</div>;
  if (!recommend) return null;
  const choice = recommend.choices[0] ?? null;
  const activeAlt = recommend.alternatives.find((item) => item.model === draftModelId);
  const headroom = formatHeadroom(activeAlt?.vram_est_gb ?? choice?.vram_est_gb ?? null, recommend.budget_gb);
  const cachedSet = new Set(recommend.cached_models ?? []);
  const sampleText = recommend.sample_count !== null && recommend.sample_count !== undefined ? `${recommend.sample_count} 条` : "暂未统计";
  return (
    <div className="config-summary-card">
      <div className="config-hw-chips">
        <span className="chip"><CpuIcon size={13} /> {formatHardwareSummary(recommend.hardware)}</span>
        <span className="chip">预计耗时：{formatEtaMinutes(recommend.estimated_minutes)}</span>
        <span className="chip">样本量：{sampleText}</span>
        {cachedSet.size > 0 ? <span className="badge ok-soft">本机已缓存 {cachedSet.size} 个推荐模型</span> : null}
      </div>
      {choice ? (
        <RecommendChoiceBlock recommend={recommend} choice={choice} headroom={headroom} simpleMode={simpleMode} disabled={disabled} cachedSet={cachedSet} onApply={props.onApplyChoice} />
      ) : (
        <div className="datalab-notice warn" role="status">
          <strong>暂无满足显存预算的默认推荐</strong>
          <div className="muted small">
            {recommend.unsupported.map((n) => n.message).join("；") || "当前硬件预算不足以运行默认候选列表，可打开「浏览 5 大模型目录」选择更小模型或手动输入模型 ID。"}
          </div>
        </div>
      )}
      <AlternativesList alternatives={recommend.alternatives} draftModelId={draftModelId} isMps={isMps} disabled={disabled} cachedSet={cachedSet} onPick={props.onPickAlternative} />
      {recommend.warnings.length > 0 ? (
        <div className="config-warning-list">
          {recommend.warnings.map((note, idx) => (
            <div key={`${note.rule_id}:${idx}`} className="notice"><AlertTriangleIcon size={14} /> {note.message}</div>
          ))}
        </div>
      ) : null}
    </div>
  );
}

function PresetPillsRow(props: {
  presets: RecommendPreset[];
  activePreset: string | null;
  disabled: boolean;
  onApply: (preset: RecommendPreset) => void;
}) {
  if (props.presets.length === 0) return null;
  return (
    <div>
      <div className="preset-pills" role="group" aria-label="训练策略预设">
        {props.presets.map((preset) => {
          const meta = presetMeta(preset.id);
          const epochsVal = readFiniteNum(preset.patch.epochs);
          const cutoffVal = readFiniteNum(preset.patch.cutoff_len);
          const rankVal = readFiniteNum(preset.patch.lora_rank);
          return (
            <button
              key={preset.id}
              type="button"
              disabled={props.disabled}
              className={`preset-pill ${props.activePreset === preset.id ? "active" : ""}`}
              onClick={() => props.onApply(preset)}
            >
              <span className="preset-pill-title">{presetLabel(preset.id)}</span>
              <span className="preset-pill-meta">
                {formatEtaMinutes(preset.estimated_minutes)}
                {epochsVal !== null ? ` · ${epochsVal} 轮` : ""}
                {cutoffVal !== null ? ` · len ${cutoffVal}` : ""}
                {rankVal !== null ? ` · r${rankVal}` : ""}
              </span>
              <span className="small muted">{preset.description || meta.description}</span>
            </button>
          );
        })}
      </div>
      <p className="config-preset-note">{PRESET_NOTE}</p>
    </div>
  );
}

function ModelIdentityFields(props: {
  draft: ConfigDraft;
  disabled: boolean;
  onUpdate: (patch: Partial<ConfigDraft>) => void;
  onOpenCatalog: () => void;
}) {
  const { draft, disabled, onUpdate, onOpenCatalog } = props;
  return (
    <div className="config-model-row">
      <div className="form-field">
        <label htmlFor="cfg-model-source">模型来源</label>
        <select
          id="cfg-model-source"
          value={draft.model_source}
          disabled={disabled}
          onChange={(e) => { const next = asModelSource(e.target.value); if (next) onUpdate({ model_source: next }); }}
        >
          <option value="modelscope">ModelScope</option>
          <option value="hf">HuggingFace</option>
          <option value="local">本地路径（local）</option>
          <option value="http">HTTP 地址</option>
        </select>
      </div>
      <div className="form-field">
        <label htmlFor="cfg-model-id">基座模型 ID / 路径</label>
        <input
          id="cfg-model-id"
          type="text"
          maxLength={256}
          disabled={disabled}
          placeholder="例如：Qwen/Qwen2.5-0.5B-Instruct 或本地绝对路径"
          value={draft.model_id}
          onChange={(e) => onUpdate({ model_id: e.target.value })}
        />
      </div>
      <button type="button" disabled={disabled} onClick={onOpenCatalog}>浏览 5 大模型目录</button>
    </div>
  );
}

function MethodAndPrecisionFields(props: {
  draft: ConfigDraft;
  isMps: boolean;
  disabled: boolean;
  onUpdate: (patch: Partial<ConfigDraft>) => void;
}) {
  const { draft, isMps, disabled, onUpdate } = props;
  return (
    <>
      <div className="form-field">
        <label htmlFor="cfg-method">微调方式</label>
        <select
          id="cfg-method"
          value={draft.method}
          disabled={disabled}
          onChange={(e) => { const next = asMethod(e.target.value); if (next) onUpdate({ method: next }); }}
        >
          <option value="lora">LoRA（推荐）</option>
          <option value="qlora" disabled={isMps}>QLoRA（MPS 不支持）</option>
          <option value="full" disabled={isMps}>全参数微调 Full（MPS 不支持）</option>
        </select>
      </div>
      <div className="form-field">
        <label htmlFor="cfg-precision">训练精度</label>
        <select
          id="cfg-precision"
          value={draft.precision}
          disabled={disabled}
          onChange={(e) => { const next = asPrecision(e.target.value); if (next) onUpdate({ precision: next }); }}
        >
          <option value="bf16">bf16</option>
          <option value="fp16">fp16</option>
        </select>
      </div>
    </>
  );
}

function TrainingParamsGrid(props: {
  draft: ConfigDraft;
  isMps: boolean;
  savedMethod: MethodKind | null;
  disabled: boolean;
  onUpdate: (patch: Partial<ConfigDraft>) => void;
}) {
  const { draft, isMps, savedMethod, disabled, onUpdate } = props;
  const isFull = draft.method === "full";
  return (
    <>
      {isMps ? (
        <p className="config-field-note">
          {MPS_DISABLED_COPY}
          {savedMethod === "qlora" ? " 当前已保存配置仍为 qlora：未切换方式时仍可保存其他参数，后端将返回提醒横幅。" : ""}
        </p>
      ) : null}
      <div className="config-form-grid">
        <MethodAndPrecisionFields draft={draft} isMps={isMps} disabled={disabled} onUpdate={onUpdate} />
        <div className="form-field"><label htmlFor="cfg-epochs">训练轮数 epochs</label><input id="cfg-epochs" type="number" min={1} max={20} step={1} disabled={disabled} value={draft.epochs} onChange={(e) => onUpdate({ epochs: e.target.value })} /></div>
        <div className="form-field"><label htmlFor="cfg-lr">学习率 lr</label><input id="cfg-lr" type="text" inputMode="decimal" disabled={disabled} value={draft.lr} onChange={(e) => onUpdate({ lr: e.target.value })} /></div>
        <div className="form-field"><label htmlFor="cfg-bs">批大小 batch_size</label><input id="cfg-bs" type="number" min={1} max={64} step={1} disabled={disabled} value={draft.batch_size} onChange={(e) => onUpdate({ batch_size: e.target.value })} /></div>
        <div className="form-field"><label htmlFor="cfg-ga">梯度累积 grad_accum</label><input id="cfg-ga" type="number" min={1} max={128} step={1} disabled={disabled} value={draft.grad_accum} onChange={(e) => onUpdate({ grad_accum: e.target.value })} /></div>
        <div className="form-field"><label htmlFor="cfg-cutoff">最大长度 cutoff_len</label><input id="cfg-cutoff" type="number" min={128} max={32768} step={64} disabled={disabled} value={draft.cutoff_len} onChange={(e) => onUpdate({ cutoff_len: e.target.value })} /></div>
        <div className="form-field"><label htmlFor="cfg-warmup">预热比例 warmup_ratio</label><input id="cfg-warmup" type="text" inputMode="decimal" disabled={disabled} value={draft.warmup_ratio} onChange={(e) => onUpdate({ warmup_ratio: e.target.value })} /></div>
        <div className="form-field">
          <label htmlFor="cfg-scheduler">学习率调度器</label>
          <select id="cfg-scheduler" value={draft.scheduler} disabled={disabled} onChange={(e) => { const next = asScheduler(e.target.value); if (next) onUpdate({ scheduler: next }); }}>
            {ALLOWED_SCHEDULERS.map((sched) => <option key={sched} value={sched}>{sched}</option>)}
          </select>
        </div>
        <div className="form-field"><label htmlFor="cfg-rank">LoRA rank</label><input id="cfg-rank" type="number" min={1} max={256} step={1} disabled={disabled || isFull} value={draft.lora_rank} onChange={(e) => onUpdate({ lora_rank: e.target.value })} /></div>
        <div className="form-field"><label htmlFor="cfg-alpha">LoRA alpha</label><input id="cfg-alpha" type="number" min={1} max={512} step={1} disabled={disabled || isFull} value={draft.lora_alpha} onChange={(e) => onUpdate({ lora_alpha: e.target.value })} /></div>
      </div>
    </>
  );
}

function EfficiencySwitchGrid(props: {
  efficiency: EfficiencyDraft;
  disabled: boolean;
  onToggle: (key: keyof EfficiencyDraft, next: boolean) => void;
}) {
  return (
    <div className="config-switch-grid">
      {EFFICIENCY_ITEMS.map((item) => (
        <label key={item.key} className="config-switch-item">
          <input type="checkbox" checked={props.efficiency[item.key]} disabled={props.disabled} onChange={(e) => props.onToggle(item.key, e.target.checked)} />
          <span><strong>{item.label}</strong><span className="muted small"> · {item.hint}</span></span>
        </label>
      ))}
    </div>
  );
}

function SaveResultBanner(props: { result: SaveProjectConfigResult; simpleMode: boolean }) {
  const { result, simpleMode } = props;
  const hasWarn = result.warnings.length > 0;
  return (
    <div className={`datalab-notice ${hasWarn ? "warn" : "ok"}`} role={hasWarn ? "alert" : "status"}>
      <div className="datalab-head">
        <strong>
          {hasWarn ? <AlertTriangleIcon size={15} /> : <CheckCircleIcon size={15} />}{" "}
          配置已保存{result.replayed ? "（幂等重放）" : ""}
        </strong>
        {!simpleMode && result.edit_id ? <span className="mono small">edit_id: {result.edit_id}</span> : null}
      </div>
      <div className="config-save-meta">
        <span>变更字段：{result.changes.length} 项</span>
        {result.overwritten.length > 0 ? <span>已覆盖文件：{result.overwritten.join("、")}</span> : null}
      </div>
      {hasWarn ? <ul className="warn-list">{result.warnings.map((warn, idx) => <li key={`${idx}:${warn}`}>{warn}</li>)}</ul> : null}
      {result.changes.length > 0 ? (
        <details className="datalab-details">
          <summary>查看变更明细（{result.changes.length} 项）</summary>
          <ul>
            {result.changes.map((chg) => (
              <li key={chg.loc}><span className="mono">{chg.loc}</span>：{String(chg.old)} → {String(chg.new)}</li>
            ))}
          </ul>
        </details>
      ) : null}
    </div>
  );
}

function ConfigActionsBar(props: {
  dirty: boolean;
  saving: boolean;
  specReady: boolean;
  onRestore: () => void;
  onSave: () => void;
}) {
  const { dirty, saving, specReady, onRestore, onSave } = props;
  return (
    <div className="config-actions-bar">
      {!specReady ? <span className="small muted" role="status">正在加载当前工程配置…</span> : null}
      <button type="button" disabled={!dirty || saving || !specReady} onClick={onRestore}>恢复为当前已保存配置</button>
      <button type="button" className="primary-btn" disabled={saving || !specReady} onClick={onSave}>
        {saving ? "正在保存配置…" : "保存配置"}
      </button>
    </div>
  );
}

function useConfigDraftState(props: ModelConfigPanelProps, loader: ReturnType<typeof useRecommendLoader>, refs: MountedRefs) {
  const { name, token, projectSpec, target, onConfigSaved } = props;
  const [savedSpecOverride, setSavedSpecOverride] = useState<ProjectDetail["spec"]>(null);
  const specAtSaveRef = useRef<ProjectDetail["spec"]>(null);
  const projectSpecRef = useRef<ProjectDetail["spec"]>(projectSpec ?? null);
  const effectiveSpec = savedSpecOverride ?? projectSpec ?? null;
  const [draft, setDraft] = useState<ConfigDraft>(() => buildInitialDraft(effectiveSpec, null));
  const [dirty, setDirty] = useState(false);
  const dirtyRef = useRef(false);
  const [activePreset, setActivePreset] = useState<string | null>(null);
  const savedMeta = useMemo(() => extractSavedMeta(effectiveSpec), [effectiveSpec]);

  useEffect(() => { projectSpecRef.current = projectSpec ?? null; }, [projectSpec]);
  useEffect(() => {
    if (savedSpecOverride !== null && projectSpec !== null && projectSpec !== undefined && projectSpec !== specAtSaveRef.current) {
      setSavedSpecOverride(null);
      specAtSaveRef.current = null;
    }
  }, [projectSpec, savedSpecOverride]);
  useEffect(() => {
    if (dirtyRef.current) return;
    setDraft(buildInitialDraft(effectiveSpec, loader.recommend?.choices[0] ?? null));
    setActivePreset(null);
  }, [effectiveSpec, loader.recommend]);

  const handleSavedOk = useCallback((res: SaveProjectConfigResult) => {
    dirtyRef.current = false; setDirty(false); setActivePreset(null);
    const snapshot = parseSpecSnapshot(res.spec);
    if (snapshot) {
      specAtSaveRef.current = projectSpecRef.current;
      setSavedSpecOverride(snapshot);
    }
    onConfigSaved?.();
  }, [onConfigSaved]);

  const saveFlow = useSaveExecutors({ name, token, target, refs, onSavedOk: handleSavedOk });
  const { resetKeys } = saveFlow;
  const markDirty = useCallback(() => {
    if (effectiveSpec === null) return;
    dirtyRef.current = true; setDirty(true); resetKeys();
  }, [effectiveSpec, resetKeys]);
  const restoreSaved = useCallback(() => {
    dirtyRef.current = false; setDirty(false); setActivePreset(null); resetKeys();
    setDraft(buildInitialDraft(effectiveSpec, loader.recommend?.choices[0] ?? null));
  }, [effectiveSpec, loader.recommend, resetKeys]);

  return { draft, setDraft, dirty, activePreset, setActivePreset, savedMeta, effectiveSpec, saveFlow, markDirty, restoreSaved };
}

function buildDraftHandlers(
  state: ReturnType<typeof useConfigDraftState>,
  isMps: boolean,
  setCatalogOpen: (open: boolean) => void,
) {
  const canEdit = state.effectiveSpec !== null;
  const updateDraft = (patch: Partial<ConfigDraft>) => {
    if (!canEdit) return;
    state.markDirty(); state.setActivePreset(null); state.setDraft((p) => ({ ...p, ...patch }));
  };
  const handleSelectCatalog = (sel: ModelCatalogSelection) => {
    if (!canEdit) return;
    state.markDirty(); state.setDraft((p) => ({ ...p, model_id: sel.model_id, model_source: sel.model_source })); setCatalogOpen(false);
  };
  const handleApplyChoice = (choice: RecommendChoice) => {
    if (!canEdit) return;
    state.markDirty(); state.setActivePreset(null); state.setDraft((p) => applyChoiceToDraft(p, choice, isMps));
  };
  const handlePickAlternative = (note: RecommendNote) => {
    if (!canEdit || !note.model) return;
    state.markDirty(); state.setActivePreset(null);
    state.setDraft((p) => ({ ...p, model_id: note.model ?? p.model_id, model_source: "modelscope", method: safeMethodOnAccel(note.method, isMps, p.method) }));
  };
  const handleApplyPreset = (preset: RecommendPreset) => {
    if (!canEdit) return;
    state.markDirty(); state.setActivePreset(preset.id); state.setDraft((p) => applyPresetToDraft(p, preset));
  };
  const handleToggleEff = (key: keyof EfficiencyDraft, next: boolean) => {
    if (!canEdit) return;
    state.markDirty(); state.setActivePreset(null); state.setDraft((p) => ({ ...p, efficiency: { ...p.efficiency, [key]: next } }));
  };
  const handleOpenCatalog = () => {
    if (!canEdit) return;
    setCatalogOpen(true);
  };
  return { updateDraft, handleSelectCatalog, handleApplyChoice, handlePickAlternative, handleApplyPreset, handleToggleEff, handleOpenCatalog };
}

function ModelConfigPanelInner(props: ModelConfigPanelProps) {
  const { simpleMode = false, token, target, onError } = props;
  const refs = useMountedAndErrorRef(onError);
  const loader = useRecommendLoader({ name: props.name, token, target, refreshKey: props.refreshKey, refs });
  const state = useConfigDraftState(props, loader, refs);
  const [catalogOpen, setCatalogOpen] = useState(false);
  const isMps = loader.recommend?.hardware?.accelerator === "mps";
  const controlsDisabled = state.saveFlow.saving || state.effectiveSpec === null;
  const { setPendingConflict, confirmOverwrite } = state.saveFlow;

  const handleCloseCatalog = useCallback(() => setCatalogOpen(false), []);
  const handleCancelConflict = useCallback(() => setPendingConflict(null), [setPendingConflict]);
  const handleConfirmOverwrite = useCallback(() => { void confirmOverwrite(); }, [confirmOverwrite]);
  const reloadRecommend = loader.reload;
  const handleCachedChanged = useCallback(() => { void reloadRecommend(); }, [reloadRecommend]);
  const actions = buildDraftHandlers(state, isMps, setCatalogOpen);
  const handleSave = () => {
    if (state.effectiveSpec === null) return;
    const payload = buildConfigPatch(state.draft, state.savedMeta);
    const check = validateConfigDraft({ ...payload, model_id: state.draft.model_id, model_source: state.draft.model_source, method: state.draft.method });
    if (check !== null) { state.saveFlow.setValidationError(check); return; }
    void state.saveFlow.submit(payload);
  };

  return (
    <section className="model-config-panel" aria-label="可视化模型与训练配置">
      <div className="config-head">
        <h3><SlidersIcon size={16} /> 可视化选型与参数配置{state.dirty ? <span className="badge warn">未保存更改</span> : null}</h3>
        <button type="button" disabled={loader.loading || state.saveFlow.saving} onClick={() => void loader.reload()}><RefreshIcon size={14} /> 刷新推荐</button>
      </div>
      {loader.loadError ? <FriendlyErrorBanner error={loader.loadError} /> : null}
      <RecommendSummaryCard recommend={loader.recommend} loading={loader.loading} draftModelId={state.draft.model_id} isMps={isMps} disabled={controlsDisabled} simpleMode={simpleMode} onApplyChoice={actions.handleApplyChoice} onPickAlternative={actions.handlePickAlternative} />
      <PresetPillsRow presets={loader.recommend?.presets ?? []} activePreset={state.activePreset} disabled={controlsDisabled} onApply={actions.handleApplyPreset} />
      <ModelIdentityFields draft={state.draft} disabled={controlsDisabled} onUpdate={actions.updateDraft} onOpenCatalog={actions.handleOpenCatalog} />
      <ModelPullCard
        name={props.name}
        token={token}
        modelId={state.draft.model_id}
        modelSource={state.draft.model_source}
        onCachedChanged={handleCachedChanged}
        onOpenLog={props.onOpenLog}
        onError={onError}
      />
      <TrainingParamsGrid draft={state.draft} isMps={isMps} savedMethod={state.savedMeta.method} disabled={controlsDisabled} onUpdate={actions.updateDraft} />
      <EfficiencySwitchGrid efficiency={state.draft.efficiency} disabled={controlsDisabled} onToggle={actions.handleToggleEff} />
      {state.saveFlow.validationError ? <div className="banner" role="alert">{state.saveFlow.validationError}</div> : null}
      {state.saveFlow.saveError ? <FriendlyErrorBanner error={state.saveFlow.saveError} /> : null}
      {state.saveFlow.saveResult ? <SaveResultBanner result={state.saveFlow.saveResult} simpleMode={simpleMode} /> : null}
      <ConfigActionsBar dirty={state.dirty} saving={state.saveFlow.saving} specReady={state.effectiveSpec !== null} onRestore={state.restoreSaved} onSave={handleSave} />
      <ModelCatalogModal open={catalogOpen && state.effectiveSpec !== null} token={token} target={target} currentModelId={state.draft.model_id} currentSource={state.draft.model_source} onSelectModel={actions.handleSelectCatalog} onClose={handleCloseCatalog} onError={onError} />
      {state.saveFlow.pendingConflict ? <DriftConflictModal conflict={state.saveFlow.pendingConflict.conflict} busy={state.saveFlow.saving} onConfirmOverwrite={handleConfirmOverwrite} onCancel={handleCancelConflict} /> : null}
    </section>
  );
}

/** 可视化选型与训练配置面板（与只读 RecommendCard 并列共存，按工程与目标机隔离草稿状态）。 */
export function ModelConfigPanel(props: ModelConfigPanelProps) {
  return <ModelConfigPanelInner key={`${props.name}:${props.target ?? "local"}`} {...props} />;
}
