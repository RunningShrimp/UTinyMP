/** 阶段 1：想法到可编辑种子与提示横幅组件。 */

import { useMemo } from "react";
import type { SeedGeneratePlanResponse } from "../../lib/api";
import { parseSeedLines } from "../../lib/validation";
import {
  AlertTriangleIcon,
  CheckCircleIcon,
  InfoIcon,
  PlusIcon,
  RefreshIcon,
  SparklesIcon,
  TrashIcon,
} from "../Icons";
import {
  GOAL_MAX_LENGTH,
  MAX_SEED_GEN_COUNT,
  MIN_SEED_GEN_COUNT,
  STYLE_MAX_LENGTH,
  isLocalProvider,
  type BannerNotice,
  type SeedRowDraft,
} from "./synthShared";

export function NoticeBanner({ notice }: { notice: BannerNotice }) {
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

export function SeedGenPlanCard(props: {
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

export type Stage1SectionProps = {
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

export function SeedBulkPasteBox(props: {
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

export function Stage1Section(props: Stage1SectionProps) {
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
