/** 在线对比试聊（Playground）纯展示头部、状态栏、告警、输入与历史子组件（从 PlaygroundPanel.tsx 拆分）。 */

import type { FormEvent, KeyboardEvent } from "react";
import type {
  AdapterInfo,
  PlaygroundBlockingJob,
  PlaygroundStartConflict,
  PlaygroundStatus,
  Target,
} from "../lib/api";
import type { BlindVoteWinner } from "../lib/domain_ui";
import {
  AlertTriangleIcon,
  DownloadIcon,
  RefreshIcon,
  ShuffleIcon,
  SparklesIcon,
} from "./Icons";
import { PlaygroundSnippets } from "./PlaygroundSnippets";
import { PlaygroundTurnView, type PlaygroundTurnRecord } from "./PlaygroundTurnView";
import {
  DEFAULT_IDLE_TIMEOUT_S,
  canAdoptTurn,
  formatCountdown,
  phaseBadge,
  type PlaygroundPhase,
} from "./playgroundHelpers";

export type PlaygroundHeaderProps = {
  phase: PlaygroundPhase;
  targets: Target[];
  effectiveTarget: string;
  adapters: AdapterInfo[];
  selectedAdapter: string;
  busyAction: "start" | "stop" | "refresh" | null;
  onSelectTarget: (alias: string) => void;
  onSelectAdapter: (path: string) => void;
  onRefresh: () => void;
  onStart: () => void;
  onStop: () => void;
};

export function PlaygroundHeader(props: PlaygroundHeaderProps) {
  const { phase, targets, busyAction } = props;
  const badge = phaseBadge(phase);
  return (
    <div className="panel-head">
      <h3>在线对比试聊（Playground）</h3>
      <span className={`pill ${badge.cls}`}>{badge.label}</span>
      <span className="spacer" />
      <div className="row-actions">
        {targets.length > 0 ? (
          <label className="inline-param">
            <span className="muted small">运行算力</span>
            <select
              value={props.effectiveTarget}
              onChange={(event) => props.onSelectTarget(event.target.value)}
              disabled={busyAction !== null || phase === "running" || phase === "starting"}
            >
              <option value="">本机</option>
              {targets.map((target) => (
                <option key={target.alias} value={target.alias}>
                  {target.alias}
                </option>
              ))}
            </select>
          </label>
        ) : null}
        <label className="inline-param">
          <span className="muted small">权重版本</span>
          <select
            value={props.selectedAdapter}
            onChange={(event) => props.onSelectAdapter(event.target.value)}
            disabled={busyAction !== null}
          >
            <option value="">默认最新微调权重</option>
            {props.adapters.map((item) => (
              <option key={item.path} value={item.path}>
                {item.exp_id || item.name}
              </option>
            ))}
          </select>
        </label>
        <button type="button" onClick={props.onRefresh} disabled={busyAction !== null}>
          <RefreshIcon size={14} /> {busyAction === "refresh" ? "刷新中…" : "刷新状态"}
        </button>
        {phase === "running" || phase === "starting" ? (
          <button
            type="button"
            className="danger"
            onClick={props.onStop}
            disabled={busyAction !== null}
          >
            {busyAction === "stop" ? "停止中…" : "停止试聊释放显存"}
          </button>
        ) : (
          <button
            type="button"
            className="primary-btn"
            onClick={props.onStart}
            disabled={busyAction !== null || phase === "loading"}
          >
            {busyAction === "start" ? "启动中…" : "启动在线试聊"}
          </button>
        )}
      </div>
    </div>
  );
}

export type PlaygroundStatusBarProps = {
  phase: PlaygroundPhase;
  status: PlaygroundStatus | null;
  simpleMode: boolean;
  baseTurns: number;
  finetunedTurns: number;
  remainingIdleS: number | null;
};

export function PlaygroundStatusBar(props: PlaygroundStatusBarProps) {
  const { phase, status, simpleMode, baseTurns, finetunedTurns, remainingIdleS } = props;
  return (
    <div className="playground-status-bar">
      {phase === "running" && status ? (
        <div className="chips">
          <span className="chip">
            模型：<span className="mono">{status.model ?? "—"}</span>
          </span>
          <span className="chip">
            设备：<span className="mono">{status.device ?? "—"}</span>
          </span>
          {status.target ? (
            <span className="chip">
              远端代理：<span className="mono">{status.target}</span>
            </span>
          ) : null}
          <span className="chip">
            微调权重：
            {status.adapter
              ? `已加载（${status.adapter_path ?? "adapter"}）`
              : "未检测到（仅展示基座回答）"}
          </span>
          <span className="chip">
            多轮隔离上下文：基座 {baseTurns} 轮 / 微调 {finetunedTurns} 轮
          </span>
          {!simpleMode && status.port ? (
            <span className="chip mono">127.0.0.1:{status.port}</span>
          ) : null}
          {remainingIdleS !== null ? (
            <span className="chip">
              空闲自动回收：约 <span className="mono">{formatCountdown(remainingIdleS)}</span>{" "}
              后释放显存
            </span>
          ) : null}
        </div>
      ) : phase === "starting" ? (
        <p className="muted small">
          正在独立进程中加载基座模型与 LoRA 权重（单份权重双路对比，显存占用减半），完成后会自动就绪…
        </p>
      ) : (
        <p className="muted small">
          输入任意业务问题，左右流式对比「微调前（原始基座）」与「微调后（我的专属模型）」的真实回答。默认空闲{" "}
          {Math.round(DEFAULT_IDLE_TIMEOUT_S / 60)} 分钟自动退出并释放显存。
        </p>
      )}
    </div>
  );
}

export type PlaygroundAlertsProps = {
  mismatchConflict: PlaygroundStartConflict | null;
  selectedAdapter: string;
  busyAction: "start" | "stop" | "refresh" | null;
  error: string | null;
  blockingJob: PlaygroundBlockingJob | null;
  notice: string | null;
  onStopAndSwitch: () => void;
  onCancelMismatch: () => void;
  onOpenLog?: (jobId: string) => void;
};

export function PlaygroundAlerts(props: PlaygroundAlertsProps) {
  const { mismatchConflict, selectedAdapter, busyAction, error, blockingJob, notice } = props;
  return (
    <>
      {mismatchConflict ? (
        <div className="export-panel-warning" role="alert">
          <p>
            <AlertTriangleIcon size={14} /> 当前运行中的试聊权重（
            <span className="mono">{mismatchConflict.current_adapter ?? "默认"}</span>
            ）与所选目标版本（
            <span className="mono">{mismatchConflict.requested_adapter ?? selectedAdapter}</span>
            ）不一致：{mismatchConflict.detail}
          </p>
          <div className="export-panel-actions">
            <button
              type="button"
              className="primary-btn"
              disabled={busyAction !== null}
              onClick={props.onStopAndSwitch}
            >
              停止并切换到目标版本
            </button>
            <button
              type="button"
              disabled={busyAction !== null}
              onClick={props.onCancelMismatch}
            >
              取消
            </button>
          </div>
        </div>
      ) : null}

      {error ? (
        <div className="notice error playground-alert" role="alert">
          <div>{error}</div>
          {blockingJob ? (
            <div className="export-panel-actions">
              <span className="small">
                阻塞任务：工程 <span className="mono">{blockingJob.project}</span> · 类型{" "}
                <span className="mono">{blockingJob.kind}</span> · ID{" "}
                <span className="mono">{blockingJob.id}</span>
              </span>
              {props.onOpenLog ? (
                <button type="button" onClick={() => props.onOpenLog?.(blockingJob.id)}>
                  查看阻塞任务日志
                </button>
              ) : null}
            </div>
          ) : null}
        </div>
      ) : null}
      {notice ? <p className="banner ok-banner">{notice}</p> : null}
    </>
  );
}

export type PlaygroundComposerFormProps = {
  phase: PlaygroundPhase;
  comparing: boolean;
  sampling: boolean;
  systemPrompt: string;
  prompt: string;
  sampleGold: string | null;
  maxTokens: string;
  temperature: string;
  blindMode: boolean;
  turnCount: number;
  onSystemPromptChange: (next: string) => void;
  onPromptChange: (next: string) => void;
  onPromptKeyDown: (event: KeyboardEvent<HTMLTextAreaElement>) => void;
  onDrawTestSample: () => void;
  onMaxTokensChange: (next: string) => void;
  onTemperatureChange: (next: string) => void;
  onBlindModeChange: (next: boolean) => void;
  onExportVotes: () => void;
  onClearConversation: () => void;
  onStopCompare: () => void;
  onSubmit: (event: FormEvent) => void;
};

export function PlaygroundComposerForm(props: PlaygroundComposerFormProps) {
  const { phase, comparing, sampling, turnCount } = props;
  const inputsDisabled = phase !== "running" || comparing;
  return (
    <form className="playground-form" onSubmit={props.onSubmit}>
      <div className="form-field compact">
        <label htmlFor="ftflow-pg-system">系统设定（可选）</label>
        <input
          id="ftflow-pg-system"
          type="text"
          placeholder="例如：你是专业电商售后客服，请用简洁友好的中文回答用户问题。"
          value={props.systemPrompt}
          onChange={(event) => props.onSystemPromptChange(event.target.value)}
          disabled={inputsDisabled}
        />
      </div>
      <div className="form-field compact">
        <div className="eval-compare-header">
          <label htmlFor="ftflow-pg-prompt">输入业务问题（Ctrl / Cmd + Enter 发送）</label>
          <button type="button" disabled={sampling || comparing} onClick={props.onDrawTestSample}>
            <SparklesIcon size={13} /> {sampling ? "抽题中…" : "从测试集随机抽题"}
          </button>
        </div>
        <textarea
          id="ftflow-pg-prompt"
          className="playground-textarea"
          rows={3}
          placeholder={
            phase === "running"
              ? "输入一个你的真实业务问题，流式对比微调前后的回答效果…"
              : "请先点击右上角「启动在线试聊」启动服务。"
          }
          value={props.prompt}
          onChange={(event) => props.onPromptChange(event.target.value)}
          onKeyDown={props.onPromptKeyDown}
          disabled={inputsDisabled}
        />
        {props.sampleGold ? (
          <details className="small muted">
            <summary>查看测试题参考答案</summary>
            <pre className="playground-turn-body">{props.sampleGold}</pre>
          </details>
        ) : null}
      </div>
      <div className="playground-toolbar">
        <div className="playground-params">
          <label className="inline-param">
            <span className="muted small">最大长度</span>
            <input
              type="number"
              min={16}
              max={4096}
              step={16}
              value={props.maxTokens}
              onChange={(event) => props.onMaxTokensChange(event.target.value)}
              disabled={inputsDisabled}
            />
          </label>
          <label className="inline-param">
            <span className="muted small">温度</span>
            <input
              type="number"
              min={0}
              max={2}
              step={0.1}
              value={props.temperature}
              onChange={(event) => props.onTemperatureChange(event.target.value)}
              disabled={inputsDisabled}
            />
          </label>
          <label className="inline-param">
            <input
              type="checkbox"
              checked={props.blindMode}
              disabled={comparing}
              onChange={(event) => props.onBlindModeChange(event.target.checked)}
            />
            <span className="small">
              <ShuffleIcon size={13} /> 盲测 A/B 隐藏来源
            </span>
          </label>
        </div>
        <span className="spacer" />
        {turnCount > 0 ? (
          <>
            <button type="button" onClick={props.onExportVotes} disabled={comparing}>
              <DownloadIcon size={13} /> 导出记录/投票
            </button>
            <button type="button" onClick={props.onClearConversation} disabled={comparing}>
              新对话/清空（{turnCount}）
            </button>
          </>
        ) : null}
        {comparing ? (
          <button type="button" className="danger" onClick={props.onStopCompare}>
            停止生成
          </button>
        ) : (
          <button
            type="submit"
            className="primary-btn"
            disabled={phase !== "running" || !props.prompt.trim()}
          >
            发送并流式对比
          </button>
        )}
      </div>
    </form>
  );
}

export type PlaygroundVoteSummaryData = {
  total_turns: number;
  voted_turns: number;
  finetuned_wins: number;
  base_wins: number;
  ties: number;
  both_bad: number;
};

export type PlaygroundTurnHistoryProps = {
  phase: PlaygroundPhase;
  turns: PlaygroundTurnRecord[];
  blindMode: boolean;
  voteSummary: PlaygroundVoteSummaryData | null;
  adoptingTurnId: string | null;
  adoptedTurns: Record<string, string>;
  adoptErrors: Record<string, string>;
  onVote: (turnId: string, winner: BlindVoteWinner) => void;
  onReveal: (turnId: string) => void;
  onAdoptTurn: (turn: PlaygroundTurnRecord) => void;
};

export function PlaygroundTurnHistory(props: PlaygroundTurnHistoryProps) {
  const { phase, turns, blindMode, voteSummary, adoptingTurnId, adoptedTurns, adoptErrors } = props;
  return (
    <>
      {voteSummary && (blindMode || voteSummary.voted_turns > 0) ? (
        <div className="blind-vote-summary">
          <span>
            盲测统计：共 {voteSummary.total_turns} 轮，已投票 {voteSummary.voted_turns} 轮
          </span>
          <div className="judge-wins-row">
            <span className="badge ok">微调胜 {voteSummary.finetuned_wins}</span>
            <span className="badge">基座胜 {voteSummary.base_wins}</span>
            <span className="badge">平局 {voteSummary.ties}</span>
            <span className="badge">都不好 {voteSummary.both_bad}</span>
          </div>
        </div>
      ) : null}

      {turns.length === 0 ? (
        <div className="playground-empty muted small">
          {phase === "running"
            ? "还没有对比记录。在上方输入一条测试问题或随机抽题，即可左右同屏流式对比回答差异。"
            : "点击「启动在线试聊」后，即可开展多轮隔离上下文对话、盲测 A/B 投票与 OpenAI 接口联调。"}
        </div>
      ) : (
        <div className="playground-turn-list">
          {turns.map((turn) => {
            const adoptable = canAdoptTurn(turn, blindMode);
            const adoptedMsg = adoptedTurns[turn.id] ?? null;
            const adoptErr = adoptErrors[turn.id] ?? null;
            return (
              <div key={turn.id} className="playground-turn-wrap">
                <PlaygroundTurnView
                  turn={turn}
                  blindMode={blindMode}
                  onVote={props.onVote}
                  onReveal={props.onReveal}
                />
                {adoptable ? (
                  <div className="export-panel-actions">
                    <button
                      type="button"
                      disabled={adoptingTurnId !== null || Boolean(adoptedMsg)}
                      onClick={() => props.onAdoptTurn(turn)}
                    >
                      {adoptingTurnId === turn.id ? "采纳中…" : "采纳微调回答加入训练集"}
                    </button>
                    {adoptedMsg ? <span className="badge ok">{adoptedMsg}</span> : null}
                    {adoptErr ? (
                      <span className="badge bad" role="alert">
                        {adoptErr}
                      </span>
                    ) : null}
                  </div>
                ) : null}
              </div>
            );
          })}
        </div>
      )}
    </>
  );
}

export function PlaygroundSnippetsSlot({
  phase,
  status,
  simpleMode,
}: {
  phase: PlaygroundPhase;
  status: PlaygroundStatus | null;
  simpleMode: boolean;
}) {
  if (phase !== "running" || !status) return null;
  return (
    <PlaygroundSnippets
      endpointUrl={status.endpoint_url ?? null}
      curlSnippet={status.curl_snippet ?? null}
      pythonSnippet={status.python_snippet ?? null}
      simpleMode={simpleMode}
    />
  );
}
