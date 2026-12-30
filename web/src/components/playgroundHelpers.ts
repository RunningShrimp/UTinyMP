/** 在线对比试聊（Playground）纯逻辑常量、类型与无 React 辅助函数（从 PlaygroundPanel.tsx 拆分）。 */

import {
  ApiError,
  EXIT_CODE_CONCURRENT,
  errorText,
  type DataSampleMessage,
  type PlaygroundStreamEvent,
} from "../lib/api";
import type { PlaygroundTurnRecord } from "./PlaygroundTurnView";

export const DEFAULT_IDLE_TIMEOUT_S = 900;
export const START_POLL_INTERVAL_MS = 2000;
export const MAX_START_POLL_ATTEMPTS = 45;
export const DEFAULT_MAX_TOKENS = 256;
export const DEFAULT_TEMPERATURE = 0.2;
export const BLOB_REVOKE_DELAY_MS = 1000;

export type PlaygroundPhase = "loading" | "stopped" | "starting" | "running";

export type PlaygroundAction = "start" | "compare" | "stop" | "status";

export function canAdoptTurn(turn: PlaygroundTurnRecord, blindMode: boolean): boolean {
  if (blindMode && turn.hasAdapter && !turn.revealed) return false;
  return (
    !turn.streaming &&
    turn.finetunedDone &&
    !turn.finetunedError &&
    turn.prompt.trim().length > 0 &&
    turn.finetunedText.trim().length > 0
  );
}

export function buildAdoptMessages(turn: PlaygroundTurnRecord): DataSampleMessage[] {
  const messages: DataSampleMessage[] = [];
  if (turn.system && turn.system.trim()) {
    messages.push({ role: "system", content: turn.system.trim() });
  }
  messages.push(
    { role: "user", content: turn.prompt },
    { role: "assistant", content: turn.finetunedText },
  );
  return messages;
}

export function assertNever(value: never): never {
  throw new Error(`未处理的试聊状态：${String(value)}`);
}

export function phaseBadge(phase: PlaygroundPhase): { label: string; cls: string } {
  switch (phase) {
    case "loading":
      return { label: "查询状态中…", cls: "queued" };
    case "stopped":
      return { label: "未启动", cls: "cancelled" };
    case "starting":
      return { label: "模型加载中…", cls: "running" };
    case "running":
      return { label: "运行中", cls: "succeeded" };
    default:
      return assertNever(phase);
  }
}

export function formatCountdown(seconds: number): string {
  const clamped = Math.max(0, Math.floor(seconds));
  const mins = Math.floor(clamped / 60);
  const secs = clamped % 60;
  if (mins === 0) return `${secs}s`;
  return `${mins}m${secs.toString().padStart(2, "0")}s`;
}

export function formatPlaygroundError(caught: unknown, action: PlaygroundAction): string {
  if (caught instanceof ApiError) {
    if (action === "start" && caught.code === EXIT_CODE_CONCURRENT) {
      const hintPart = caught.hint ? `\n提示：${caught.hint}` : "";
      return `当前有训练或评测任务正在占用 GPU/工程锁（码 17），无法同时启动在线试聊：${caught.detail}${hintPart}\n请等待任务完成后再试聊，避免显存冲突。`;
    }
    if (action === "start" && caught.status === 409) {
      const hintPart = caught.hint ? `\n提示：${caught.hint}` : "";
      const codeLabel = typeof caught.code === "number" ? `（码 ${caught.code}）` : "";
      return `当前存在冲突${codeLabel}，无法启动在线试聊：${caught.detail}${hintPart}`;
    }
    const hintPart = caught.hint ? `\n提示：${caught.hint}` : "";
    return `${caught.status} ${caught.detail}${hintPart}`;
  }
  return errorText(caught);
}

export function makeSessionSeed(projectName: string): string {
  return `${projectName}-${Date.now()}-${Math.random().toString(16).slice(2, 10)}`;
}

export function isAbortError(caught: unknown): boolean {
  return caught instanceof Error && caught.name === "AbortError";
}

export function downloadJsonBlob(filename: string, data: unknown): void {
  const blob = new Blob([JSON.stringify(data, null, 2)], {
    type: "application/json;charset=utf-8",
  });
  const objectUrl = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = objectUrl;
  anchor.download = filename;
  anchor.rel = "noopener";
  try {
    document.body.appendChild(anchor);
    anchor.click();
  } finally {
    if (anchor.parentNode) anchor.remove();
    window.setTimeout(() => URL.revokeObjectURL(objectUrl), BLOB_REVOKE_DELAY_MS);
  }
}

export function reduceTurnStreamEvent(
  item: PlaygroundTurnRecord,
  event: PlaygroundStreamEvent,
): PlaygroundTurnRecord {
  if (event.type === "meta") {
    return { ...item, hasAdapter: event.has_adapter, device: event.device };
  }
  if (event.type === "delta") {
    return event.lane === "base"
      ? { ...item, baseText: item.baseText + event.text }
      : { ...item, finetunedText: item.finetunedText + event.text };
  }
  if (event.type === "lane_done") {
    return event.lane === "base"
      ? { ...item, baseDone: true, baseLatencyMs: event.latency_ms }
      : { ...item, finetunedDone: true, finetunedLatencyMs: event.latency_ms };
  }
  if (event.type === "lane_error") {
    return event.lane === "base"
      ? { ...item, baseDone: true, baseError: event.message }
      : { ...item, finetunedDone: true, finetunedError: event.message };
  }
  if (event.type === "done") {
    return { ...item, streaming: false, baseDone: true, finetunedDone: true };
  }
  return item;
}

export function parseCompareParams(
  maxTokens: string,
  temperature: string,
): { maxTokens: number; temperature: number } {
  const trimmedMaxTokens = maxTokens.trim();
  const trimmedTemp = temperature.trim();
  const parsedMaxTokens = Number(trimmedMaxTokens);
  const parsedTemp = Number(trimmedTemp);
  return {
    maxTokens:
      trimmedMaxTokens !== "" &&
      Number.isInteger(parsedMaxTokens) &&
      parsedMaxTokens >= 1 &&
      parsedMaxTokens <= 4096
        ? parsedMaxTokens
        : DEFAULT_MAX_TOKENS,
    temperature:
      trimmedTemp !== "" && Number.isFinite(parsedTemp) && parsedTemp >= 0 && parsedTemp <= 2
        ? parsedTemp
        : DEFAULT_TEMPERATURE,
  };
}
