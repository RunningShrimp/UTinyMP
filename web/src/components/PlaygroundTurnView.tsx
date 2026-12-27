import type { BlindSide, BlindVoteWinner } from "../lib/m1e_helpers";
import { AlertTriangleIcon, ShuffleIcon } from "./Icons";

export type PlaygroundTurnRecord = {
  id: string;
  index: number;
  createdAt: string;
  prompt: string;
  system: string | null;
  device: string | null;
  hasAdapter: boolean;
  baseText: string;
  finetunedText: string;
  baseDone: boolean;
  finetunedDone: boolean;
  baseLatencyMs: number | null;
  finetunedLatencyMs: number | null;
  baseError: string | null;
  finetunedError: string | null;
  order: [BlindSide, BlindSide];
  revealed: boolean;
  vote: BlindVoteWinner | null;
  note?: string;
  streaming: boolean;
};

export type PlaygroundTurnViewProps = {
  turn: PlaygroundTurnRecord;
  blindMode: boolean;
  onVote: (turnId: string, winner: BlindVoteWinner) => void;
  onReveal: (turnId: string) => void;
};

function formatLatency(ms: number): string {
  if (ms < 1000) return `${Math.round(ms)} ms`;
  return `${(ms / 1000).toFixed(2)} s`;
}

function voteSummaryLabel(vote: BlindVoteWinner | null): string {
  if (vote === "finetuned") return "已投票：微调后更好";
  if (vote === "base") return "已投票：基座更好";
  if (vote === "tie") return "已投票：平局";
  if (vote === "both_bad") return "已投票：都不好";
  return "尚未投票";
}

function resolveLaneHeader(
  side: BlindSide,
  slotLabel: "A" | "B",
  blindHidden: boolean,
  blindMode: boolean,
): string {
  if (blindHidden) return `回答 ${slotLabel}（已盲测隐藏来源）`;
  const roleLabel = side === "finetuned" ? "微调后（我的专属模型）" : "微调前（原始基座）";
  return blindMode ? `${slotLabel} · ${roleLabel}` : roleLabel;
}

function LaneCard(props: {
  side: BlindSide;
  slotLabel: "A" | "B";
  blindHidden: boolean;
  blindMode: boolean;
  turn: PlaygroundTurnRecord;
}) {
  const { side, slotLabel, blindHidden, blindMode, turn } = props;
  const isFinetuned = side === "finetuned";
  const text = isFinetuned ? turn.finetunedText : turn.baseText;
  const done = isFinetuned ? turn.finetunedDone : turn.baseDone;
  const latency = isFinetuned ? turn.finetunedLatencyMs : turn.baseLatencyMs;
  const laneError = isFinetuned ? turn.finetunedError : turn.baseError;
  const missingAdapter = isFinetuned && !turn.hasAdapter;

  const maskStreaming = blindHidden && turn.streaming;

  const classes = [
    "playground-turn-lane",
    !blindHidden && isFinetuned ? "is-finetuned" : "",
    !maskStreaming && laneError ? "is-error" : "",
  ]
    .filter(Boolean)
    .join(" ");

  return (
    <div className={classes}>
      <div className="playground-turn-lane-head">
        <span>{resolveLaneHeader(side, slotLabel, blindHidden, blindMode)}</span>
        {missingAdapter ? (
          <span className="badge">未微调</span>
        ) : maskStreaming ? (
          <span className="badge">生成中…</span>
        ) : laneError ? (
          <span className="badge bad">
            <AlertTriangleIcon size={12} /> 失败
          </span>
        ) : latency !== null ? (
          <span className={!blindHidden && isFinetuned ? "badge ok mono" : "badge mono"}>
            {formatLatency(latency)}
          </span>
        ) : turn.streaming && !done ? (
          <span className="badge">生成中…</span>
        ) : null}
      </div>
      {missingAdapter ? (
        <p className="muted small">
          当前工程还没有可用的微调权重（adapter），仅展示原始基座回答。
        </p>
      ) : maskStreaming ? (
        <div className="playground-turn-body muted">
          生成中…
          <span className="playground-turn-cursor" aria-hidden="true" />
        </div>
      ) : laneError ? (
        <p className="small playground-turn-body">
          {blindHidden ? "该回答生成失败，揭晓后可查看详情。" : laneError}
        </p>
      ) : (
        <div className="playground-turn-body">
          {text || (turn.streaming && !done ? "" : "（空回答）")}
          {turn.streaming && !done ? <span className="playground-turn-cursor" aria-hidden="true" /> : null}
        </div>
      )}
    </div>
  );
}

/** 单轮流式双路对比视图：支持盲测 A/B 随机顺序、揭晓前隐藏来源与人工投票。 */
export function PlaygroundTurnView({
  turn,
  blindMode,
  onVote,
  onReveal,
}: PlaygroundTurnViewProps) {
  const blindActive = blindMode && turn.hasAdapter;
  const blindHidden = blindActive && !turn.revealed;
  const displayOrder: [BlindSide, BlindSide] = blindActive ? turn.order : ["base", "finetuned"];
  const leftSide = displayOrder[0];
  const rightSide = displayOrder[1];

  return (
    <article className="playground-turn-card">
      <div className="playground-turn-header">
        <div className="judge-wins-row">
          <span className="badge ok">#{turn.index}</span>
          {blindActive ? (
            <span className="badge">
              <ShuffleIcon size={12} /> {blindHidden ? "盲测中" : "已揭晓"}
            </span>
          ) : null}
          {turn.vote ? <span className="badge ok">{voteSummaryLabel(turn.vote)}</span> : null}
        </div>
        <div className="judge-wins-row">
          {turn.device ? <span className="mono">{turn.device}</span> : null}
          <span className="mono">{turn.createdAt}</span>
        </div>
      </div>

      <div className="playground-turn-prompt">{turn.prompt}</div>
      {turn.system ? (
        <p className="muted small">系统设定：{turn.system}</p>
      ) : null}

      <div className="playground-turn-lanes">
        <LaneCard
          side={leftSide}
          slotLabel="A"
          blindHidden={blindHidden}
          blindMode={blindActive}
          turn={turn}
        />
        <LaneCard
          side={rightSide}
          slotLabel="B"
          blindHidden={blindHidden}
          blindMode={blindActive}
          turn={turn}
        />
      </div>

      {turn.hasAdapter ? (
        <div className="blind-vote-bar">
          <div className="blind-vote-buttons">
            <button
              type="button"
              className={turn.vote === leftSide ? "is-selected" : undefined}
              disabled={turn.streaming}
              onClick={() => onVote(turn.id, leftSide)}
            >
              {blindHidden ? "A 更好" : leftSide === "finetuned" ? "微调更好" : "基座更好"}
            </button>
            <button
              type="button"
              className={turn.vote === rightSide ? "is-selected" : undefined}
              disabled={turn.streaming}
              onClick={() => onVote(turn.id, rightSide)}
            >
              {blindHidden ? "B 更好" : rightSide === "finetuned" ? "微调更好" : "基座更好"}
            </button>
            <button
              type="button"
              className={turn.vote === "tie" ? "is-selected" : undefined}
              disabled={turn.streaming}
              onClick={() => onVote(turn.id, "tie")}
            >
              平局
            </button>
            <button
              type="button"
              className={turn.vote === "both_bad" ? "is-selected" : undefined}
              disabled={turn.streaming}
              onClick={() => onVote(turn.id, "both_bad")}
            >
              都不好
            </button>
          </div>
          {blindHidden ? (
            <button
              type="button"
              disabled={turn.streaming}
              onClick={() => onReveal(turn.id)}
            >
              揭晓
            </button>
          ) : (
            <span className="muted small">{voteSummaryLabel(turn.vote)}</span>
          )}
        </div>
      ) : null}
    </article>
  );
}
