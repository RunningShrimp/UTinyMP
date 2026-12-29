import { useCallback, useEffect, useRef, useState } from "react";
import type { FormEvent, KeyboardEvent } from "react";
import {
  ApiError,
  EXIT_CODE_CONCURRENT,
  appendDataSample,
  errorText,
  fetchAdapters,
  fetchPlaygroundTestSample,
  getPlaygroundStatus,
  newIdempotencyKey,
  parsePlaygroundStartConflict,
  startPlayground,
  stopPlayground,
  streamPlaygroundCompare,
  type AdapterInfo,
  type DataSampleMessage,
  type PlaygroundBlockingJob,
  type PlaygroundChatMessage,
  type PlaygroundStartConflict,
  type PlaygroundStatus,
  type PlaygroundStreamEvent,
  type Target,
} from "../lib/api";
import {
  parseBlindVoteExport,
  resolvePlaygroundPhase,
  shuffleBlindOrder,
  type BlindVoteTurnInput,
  type BlindVoteWinner,
} from "../lib/domain_ui";
import {
  AlertTriangleIcon,
  DownloadIcon,
  RefreshIcon,
  ShuffleIcon,
  SparklesIcon,
} from "./Icons";
import { PlaygroundSnippets } from "./PlaygroundSnippets";
import { PlaygroundTurnView, type PlaygroundTurnRecord } from "./PlaygroundTurnView";

const DEFAULT_IDLE_TIMEOUT_S = 900;
const START_POLL_INTERVAL_MS = 2000;
const MAX_START_POLL_ATTEMPTS = 45;
const DEFAULT_MAX_TOKENS = 256;
const DEFAULT_TEMPERATURE = 0.2;
const BLOB_REVOKE_DELAY_MS = 1000;

type PlaygroundPhase = "loading" | "stopped" | "starting" | "running";

export type PlaygroundPanelProps = {
  name: string;
  token: string;
  simpleMode?: boolean;
  /** 可选远端算力目标列表；空数组时不渲染算力选择器且不发额外请求。 */
  targets?: Target[];
  /** 试聊服务运行状态变化时回调父级（用于同步任务表与显存占用状态）。 */
  onStatusChange?: (running: boolean) => void;
  /** 阻塞任务日志快捷跳转（可选，用于 R6 409/17 冲突引导）。 */
  onOpenLog?: (jobId: string) => void;
  /** 401 鉴权失败时向上通知控制面更新令牌提示。 */
  onAuthError?: (error: unknown) => void;
};

function canAdoptTurn(turn: PlaygroundTurnRecord, blindMode: boolean): boolean {
  if (blindMode && turn.hasAdapter && !turn.revealed) return false;
  return (
    !turn.streaming &&
    turn.finetunedDone &&
    !turn.finetunedError &&
    turn.prompt.trim().length > 0 &&
    turn.finetunedText.trim().length > 0
  );
}

function buildAdoptMessages(turn: PlaygroundTurnRecord): DataSampleMessage[] {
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

function assertNever(value: never): never {
  throw new Error(`未处理的试聊状态：${String(value)}`);
}

function phaseBadge(phase: PlaygroundPhase): { label: string; cls: string } {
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

function formatCountdown(seconds: number): string {
  const clamped = Math.max(0, Math.floor(seconds));
  const mins = Math.floor(clamped / 60);
  const secs = clamped % 60;
  if (mins === 0) return `${secs}s`;
  return `${mins}m${secs.toString().padStart(2, "0")}s`;
}

function formatPlaygroundError(caught: unknown, action: "start" | "compare" | "stop" | "status"): string {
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

function makeSessionSeed(projectName: string): string {
  return `${projectName}-${Date.now()}-${Math.random().toString(16).slice(2, 10)}`;
}

function isAbortError(caught: unknown): boolean {
  return caught instanceof Error && caught.name === "AbortError";
}

function downloadJsonBlob(filename: string, data: unknown): void {
  const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json;charset=utf-8" });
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

export function PlaygroundPanel({
  name,
  token,
  simpleMode = true,
  targets = [],
  onStatusChange,
  onOpenLog,
  onAuthError,
}: PlaygroundPanelProps) {
  const [phase, setPhase] = useState<PlaygroundPhase>("loading");
  const [status, setStatus] = useState<PlaygroundStatus | null>(null);
  const [busyAction, setBusyAction] = useState<"start" | "stop" | "refresh" | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [lastActivityAt, setLastActivityAt] = useState<number | null>(null);
  const [nowMs, setNowMs] = useState(() => Date.now());

  const [adapters, setAdapters] = useState<AdapterInfo[]>([]);
  const [selectedAdapter, setSelectedAdapter] = useState("");
  const [selectedTarget, setSelectedTarget] = useState("");
  const [mismatchConflict, setMismatchConflict] = useState<PlaygroundStartConflict | null>(null);
  const [blockingJob, setBlockingJob] = useState<PlaygroundBlockingJob | null>(null);

  const [systemPrompt, setSystemPrompt] = useState("");
  const [prompt, setPrompt] = useState("");
  const [sampleGold, setSampleGold] = useState<string | null>(null);
  const [sampling, setSampling] = useState(false);
  const [maxTokens, setMaxTokens] = useState(String(DEFAULT_MAX_TOKENS));
  const [temperature, setTemperature] = useState(String(DEFAULT_TEMPERATURE));
  const [blindMode, setBlindMode] = useState(false);
  const [sessionSeed, setSessionSeed] = useState(() => makeSessionSeed(name));
  const [comparing, setComparing] = useState(false);
  const [turns, setTurns] = useState<PlaygroundTurnRecord[]>([]);
  const [baseMessages, setBaseMessages] = useState<PlaygroundChatMessage[]>([]);
  const [finetunedMessages, setFinetunedMessages] = useState<PlaygroundChatMessage[]>([]);
  const [adoptingTurnId, setAdoptingTurnId] = useState<string | null>(null);
  const [adoptedTurns, setAdoptedTurns] = useState<Record<string, string>>({});
  const [adoptErrors, setAdoptErrors] = useState<Record<string, string>>({});

  const effectiveTarget = targets.some((item) => item.alias === selectedTarget)
    ? selectedTarget
    : "";

  const pollTimerRef = useRef<number | null>(null);
  const streamAbortRef = useRef<AbortController | null>(null);
  const adoptIdempotencyKeysRef = useRef<Map<string, string>>(new Map());
  const epochRef = useRef(0);
  const pollEpochRef = useRef(0);
  const refreshEpochRef = useRef(0);
  const idleCheckInFlightRef = useRef(false);
  const phaseRef = useRef<PlaygroundPhase>("loading");
  phaseRef.current = phase;
  const onStatusChangeRef = useRef(onStatusChange);
  onStatusChangeRef.current = onStatusChange;
  const onAuthErrorRef = useRef(onAuthError);
  onAuthErrorRef.current = onAuthError;

  const clearPollTimer = useCallback(() => {
    pollEpochRef.current += 1;
    if (pollTimerRef.current !== null) {
      window.clearTimeout(pollTimerRef.current);
      pollTimerRef.current = null;
    }
  }, []);

  const failStartPoll = useCallback(
    (message: string) => {
      clearPollTimer();
      phaseRef.current = "stopped";
      setPhase("stopped");
      setLastActivityAt(null);
      setError(message);
      onStatusChangeRef.current?.(false);
    },
    [clearPollTimer],
  );

  const pollUntilReady = useCallback(
    (attempt: number, epoch: number) => {
      clearPollTimer();
      const pollEpoch = pollEpochRef.current;
      pollTimerRef.current = window.setTimeout(() => {
        if (epochRef.current !== epoch || pollEpochRef.current !== pollEpoch) return;
        void getPlaygroundStatus(name, token)
          .then((next) => {
            if (epochRef.current !== epoch || pollEpochRef.current !== pollEpoch) return;
            setStatus(next);
            if (next.running && next.ready) {
              clearPollTimer();
              phaseRef.current = "running";
              setPhase("running");
              setLastActivityAt(Date.now());
              setNotice("在线试聊服务已就绪，现在可以输入业务问题进行双栏对比。");
              onStatusChangeRef.current?.(true);
              return;
            }
            if (!next.running) {
              failStartPoll("试聊服务已退出，未能完成启动，请查看任务日志排查原因。");
              return;
            }
            if (attempt + 1 < MAX_START_POLL_ATTEMPTS) {
              pollUntilReady(attempt + 1, epoch);
            } else {
              failStartPoll("试聊服务加载超时（已等待 90 秒），请检查模型是否已下载或查看任务日志。");
            }
          })
          .catch((caught: unknown) => {
            if (epochRef.current !== epoch || pollEpochRef.current !== pollEpoch) return;
            if (caught instanceof ApiError && caught.status === 401) {
              onAuthErrorRef.current?.(caught);
            }
            failStartPoll(formatPlaygroundError(caught, "status"));
          });
      }, START_POLL_INTERVAL_MS);
    },
    [name, token, clearPollTimer, failStartPoll],
  );

  const refreshStatus = useCallback(
    async (silent = false): Promise<PlaygroundStatus | null> => {
      const epoch = epochRef.current;
      const refreshEpoch = (refreshEpochRef.current += 1);
      if (!silent) {
        setBusyAction("refresh");
        setError(null);
      }
      try {
        const next = await getPlaygroundStatus(name, token);
        if (epochRef.current !== epoch || refreshEpochRef.current !== refreshEpoch) return null;
        setStatus(next);
        const nextPhase = resolvePlaygroundPhase(phaseRef.current, next, silent);
        if (nextPhase !== "starting") clearPollTimer();
        phaseRef.current = nextPhase;
        setPhase(nextPhase);
        if (nextPhase === "running") {
          setLastActivityAt((prev) => prev ?? Date.now());
          onStatusChangeRef.current?.(true);
        } else if (nextPhase === "starting") {
          if (next.running) {
            onStatusChangeRef.current?.(true);
            if (pollTimerRef.current === null) pollUntilReady(0, epoch);
          }
        } else {
          setLastActivityAt(null);
          onStatusChangeRef.current?.(false);
        }
        return next;
      } catch (caught) {
        if (epochRef.current !== epoch || refreshEpochRef.current !== refreshEpoch) return null;
        clearPollTimer();
        if (caught instanceof ApiError && caught.status === 401) {
          onAuthErrorRef.current?.(caught);
        }
        if (!silent) setError(formatPlaygroundError(caught, "status"));
        phaseRef.current = "stopped";
        setPhase("stopped");
        setLastActivityAt(null);
        onStatusChangeRef.current?.(false);
        return null;
      } finally {
        if (epochRef.current === epoch && refreshEpochRef.current === refreshEpoch) {
          setBusyAction((prev) => (prev === "refresh" ? null : prev));
        }
      }
    },
    [name, token, clearPollTimer, pollUntilReady],
  );

  // 切换工程时清空历史与轮询并重新拉取状态。
  useEffect(() => {
    epochRef.current += 1;
    const epoch = epochRef.current;
    clearPollTimer();
    streamAbortRef.current?.abort();
    streamAbortRef.current = null;
    setTurns([]);
    setBaseMessages([]);
    setFinetunedMessages([]);
    adoptIdempotencyKeysRef.current.clear();
    setAdoptingTurnId(null);
    setAdoptedTurns({});
    setAdoptErrors({});
    setPrompt("");
    setSystemPrompt("");
    setSampleGold(null);
    setSampling(false);
    setBusyAction(null);
    setMismatchConflict(null);
    setBlockingJob(null);
    setAdapters([]);
    setSelectedAdapter("");
    setSelectedTarget("");
    setSessionSeed(makeSessionSeed(name));
    setComparing(false);
    setError(null);
    setNotice(null);
    setStatus(null);
    setPhase("loading");
    setLastActivityAt(null);

    void fetchAdapters(name, token)
      .then((res) => {
        if (epochRef.current !== epoch) return;
        setAdapters(res.adapters);
        setSelectedAdapter(res.newest || res.adapters[0]?.path || "");
      })
      .catch((caught: unknown) => {
        if (epochRef.current !== epoch) return;
        if (caught instanceof ApiError && caught.status === 401) {
          onAuthErrorRef.current?.(caught);
        }
      });

    void getPlaygroundStatus(name, token)
      .then((next) => {
        if (epochRef.current !== epoch) return;
        setStatus(next);
        if (next.running && next.ready) {
          setPhase("running");
          setLastActivityAt(Date.now());
          onStatusChangeRef.current?.(true);
        } else if (next.running) {
          setPhase("starting");
          onStatusChangeRef.current?.(true);
          pollUntilReady(0, epoch);
        } else {
          setPhase("stopped");
          setLastActivityAt(null);
          onStatusChangeRef.current?.(false);
        }
      })
      .catch((caught: unknown) => {
        if (epochRef.current !== epoch) return;
        if (caught instanceof ApiError && caught.status === 401) {
          onAuthErrorRef.current?.(caught);
        }
        setPhase("stopped");
        setError(formatPlaygroundError(caught, "status"));
      });
    return () => {
      epochRef.current += 1;
      clearPollTimer();
      streamAbortRef.current?.abort();
      streamAbortRef.current = null;
    };
  }, [name, token, clearPollTimer, pollUntilReady]);

  // 空闲回收倒计时：运行中且后端启用了 idle_timeout_s 时每秒刷新。
  const idleTimeoutS = status?.idle_timeout_s ?? 0;
  useEffect(() => {
    if (phase !== "running" || idleTimeoutS <= 0 || lastActivityAt === null) return;
    const epoch = epochRef.current;
    idleCheckInFlightRef.current = false;
    const timer = window.setInterval(() => {
      const current = Date.now();
      setNowMs(current);
      const elapsedS = Math.floor((current - lastActivityAt) / 1000);
      if (elapsedS >= idleTimeoutS + 2 && !idleCheckInFlightRef.current) {
        idleCheckInFlightRef.current = true;
        void getPlaygroundStatus(name, token)
          .then((next) => {
            if (epochRef.current !== epoch) return;
            setStatus(next);
            if (!next.running) {
              setPhase("stopped");
              setLastActivityAt(null);
              setNotice("试聊服务因长时间无请求已自动停止并释放显存。");
              onStatusChangeRef.current?.(false);
            }
          })
          .catch((caught: unknown) => {
            if (epochRef.current !== epoch) return;
            if (caught instanceof ApiError && caught.status === 401) {
              onAuthErrorRef.current?.(caught);
            }
            // 静默忽略后台检查偶发抖动
          })
          .finally(() => {
            if (epochRef.current === epoch) {
              idleCheckInFlightRef.current = false;
            }
          });
      }
    }, 1000);
    return () => {
      window.clearInterval(timer);
      idleCheckInFlightRef.current = false;
    };
  }, [phase, idleTimeoutS, lastActivityAt, name, token]);

  async function runStartRequest(adapterChoice: string, epoch: number): Promise<void> {
    const started = await startPlayground(name, token, newIdempotencyKey(), {
      adapter: adapterChoice || undefined,
      idle_timeout_s: DEFAULT_IDLE_TIMEOUT_S,
      target: effectiveTarget || undefined,
    });
    if (epochRef.current !== epoch) return;
    const cliPart = !simpleMode && started.cli ? ` · ${started.cli}` : "";
    if (started.running && started.ready) {
      const fresh = await getPlaygroundStatus(name, token);
      if (epochRef.current !== epoch) return;
      setStatus(fresh);
      const isReady = fresh.running && fresh.ready;
      setPhase(isReady ? "running" : "starting");
      if (isReady) setLastActivityAt(Date.now());
      setNotice(
        `${started.replayed ? "已复用在线试聊服务" : "在线试聊服务已启动"}（${started.job_id}）${cliPart}`,
      );
      onStatusChangeRef.current?.(true);
      if (!isReady) pollUntilReady(0, epoch);
      return;
    }
    setPhase("starting");
    setNotice(`正在加载模型与微调权重（${started.job_id}），请稍候…${cliPart}`);
    onStatusChangeRef.current?.(true);
    pollUntilReady(0, epoch);
  }

  function applyStartError(caught: unknown): void {
    if (caught instanceof ApiError && caught.status === 401) {
      onAuthErrorRef.current?.(caught);
    }
    const conflict = parsePlaygroundStartConflict(caught);
    if (conflict?.kind === "adapter_mismatch") {
      setMismatchConflict(conflict);
      setBlockingJob(null);
      setError(null);
      return;
    }
    if (conflict?.kind === "blocking_job" && conflict.blocking_job) {
      setBlockingJob(conflict.blocking_job);
      setMismatchConflict(null);
      setPhase("stopped");
      setError(formatPlaygroundError(caught, "start"));
      return;
    }
    setMismatchConflict(null);
    setBlockingJob(null);
    setPhase("stopped");
    setError(formatPlaygroundError(caught, "start"));
  }

  async function handleStart(): Promise<void> {
    clearPollTimer();
    refreshEpochRef.current += 1;
    const epoch = epochRef.current;
    setBusyAction("start");
    setError(null);
    setNotice(null);
    setMismatchConflict(null);
    setBlockingJob(null);
    try {
      await runStartRequest(selectedAdapter, epoch);
    } catch (caught) {
      if (epochRef.current !== epoch) return;
      applyStartError(caught);
    } finally {
      if (epochRef.current === epoch) setBusyAction(null);
    }
  }

  async function handleStopAndSwitch(): Promise<void> {
    const target = mismatchConflict?.requested_adapter ?? selectedAdapter;
    clearPollTimer();
    streamAbortRef.current?.abort();
    streamAbortRef.current = null;
    epochRef.current += 1;
    const epoch = epochRef.current;
    setBusyAction("start");
    setComparing(false);
    setError(null);
    setNotice(null);
    setMismatchConflict(null);
    setBlockingJob(null);
    let stoppedOk = false;
    try {
      await stopPlayground(name, token);
      if (epochRef.current !== epoch) return;
      stoppedOk = true;
      phaseRef.current = "stopped";
      setPhase("stopped");
      setStatus((prev) =>
        prev
          ? { ...prev, running: false, job_id: null, port: null }
          : null,
      );
      setLastActivityAt(null);
      setTurns([]);
      setBaseMessages([]);
      setFinetunedMessages([]);
      adoptIdempotencyKeysRef.current.clear();
      setAdoptingTurnId(null);
      setAdoptedTurns({});
      setAdoptErrors({});
      setSessionSeed(makeSessionSeed(name));
      onStatusChangeRef.current?.(false);
      await runStartRequest(target, epoch);
    } catch (caught) {
      if (epochRef.current !== epoch) return;
      if (!stoppedOk) {
        if (caught instanceof ApiError && caught.status === 401) {
          onAuthErrorRef.current?.(caught);
        }
        setError(formatPlaygroundError(caught, "stop"));
        return;
      }
      applyStartError(caught);
    } finally {
      if (epochRef.current === epoch) setBusyAction(null);
    }
  }

  async function handleStop(): Promise<void> {
    clearPollTimer();
    streamAbortRef.current?.abort();
    streamAbortRef.current = null;
    epochRef.current += 1;
    const epoch = epochRef.current;
    setBusyAction("stop");
    setComparing(false);
    setError(null);
    setNotice(null);
    setMismatchConflict(null);
    setBlockingJob(null);
    try {
      const stopped = await stopPlayground(name, token);
      if (epochRef.current !== epoch) return;
      setPhase("stopped");
      setStatus((prev) =>
        prev
          ? { ...prev, running: false, job_id: null, port: null }
          : null,
      );
      setLastActivityAt(null);
      const cliPart = !simpleMode && stopped.cli ? `（${stopped.cli}）` : "";
      setNotice(
        stopped.stopped
          ? `在线试聊服务已停止，显存已释放${cliPart}。`
          : "当前没有在运行的试聊服务。",
      );
      onStatusChangeRef.current?.(false);
    } catch (caught) {
      if (epochRef.current !== epoch) return;
      if (caught instanceof ApiError && caught.status === 401) {
        onAuthErrorRef.current?.(caught);
      }
      setError(formatPlaygroundError(caught, "stop"));
    } finally {
      if (epochRef.current === epoch) setBusyAction(null);
    }
  }

  async function handleDrawTestSample(): Promise<void> {
    if (sampling) return;
    const epoch = epochRef.current;
    setSampling(true);
    setError(null);
    try {
      const sample = await fetchPlaygroundTestSample(name, token);
      if (epochRef.current !== epoch) return;
      setPrompt(sample.prompt);
      setSampleGold(sample.gold || null);
      setNotice("已从测试集随机抽取一题并填入输入框。");
    } catch (caught) {
      if (epochRef.current !== epoch) return;
      if (caught instanceof ApiError && caught.status === 401) {
        onAuthErrorRef.current?.(caught);
      }
      setError(`随机抽题失败：${errorText(caught)}`);
    } finally {
      if (epochRef.current === epoch) setSampling(false);
    }
  }

  function applyStreamEventToTurn(
    turnId: string,
    event: PlaygroundStreamEvent,
  ): void {
    setTurns((prev) =>
      prev.map((item) => {
        if (item.id !== turnId) return item;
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
      }),
    );
  }

  async function submitCompare(): Promise<void> {
    const trimmedPrompt = prompt.trim();
    if (!trimmedPrompt || phase !== "running" || comparing) return;
    const parsedMaxTokens = Number(maxTokens);
    const parsedTemp = Number(temperature);
    const validMaxTokens =
      Number.isInteger(parsedMaxTokens) && parsedMaxTokens >= 1 && parsedMaxTokens <= 4096
        ? parsedMaxTokens
        : DEFAULT_MAX_TOKENS;
    const validTemp =
      Number.isFinite(parsedTemp) && parsedTemp >= 0 && parsedTemp <= 2
        ? parsedTemp
        : DEFAULT_TEMPERATURE;

    const epoch = epochRef.current;
    const trimmedSystem = systemPrompt.trim();
    const nextTurnIndex = turns.length;
    const orderResult = shuffleBlindOrder(sessionSeed, nextTurnIndex);
    const turnId = `${Date.now()}-${nextTurnIndex + 1}`;
    const initialHasAdapter = status?.adapter ?? true;
    const newTurn: PlaygroundTurnRecord = {
      id: turnId,
      index: nextTurnIndex + 1,
      createdAt: new Date().toLocaleTimeString("zh-CN", { hour12: false }),
      prompt: trimmedPrompt,
      system: trimmedSystem || null,
      device: status?.device ?? null,
      hasAdapter: initialHasAdapter,
      baseText: "",
      finetunedText: "",
      baseDone: false,
      finetunedDone: !initialHasAdapter,
      baseLatencyMs: null,
      finetunedLatencyMs: null,
      baseError: null,
      finetunedError: null,
      order: orderResult.order,
      revealed: !blindMode,
      vote: null,
      streaming: true,
    };

    const userMsg: PlaygroundChatMessage = { role: "user", content: trimmedPrompt };
    const reqBaseMessages: PlaygroundChatMessage[] = [...baseMessages, userMsg];
    const reqFinetunedMessages: PlaygroundChatMessage[] = [...finetunedMessages, userMsg];
    const controller = new AbortController();
    streamAbortRef.current?.abort();
    streamAbortRef.current = controller;

    let streamHasAdapter = initialHasAdapter;
    let baseTextAcc = "";
    let ftTextAcc = "";
    let baseCompleted = false;
    let ftCompleted = false;
    let baseErrored = false;
    let ftErrored = false;

    setComparing(true);
    setError(null);
    setTurns((prev) => [newTurn, ...prev]);
    setPrompt("");

    try {
      await streamPlaygroundCompare({
        name,
        token,
        signal: controller.signal,
        payload: {
          prompt: trimmedPrompt,
          system: trimmedSystem || undefined,
          base_messages: reqBaseMessages,
          finetuned_messages: reqFinetunedMessages,
          max_tokens: validMaxTokens,
          temperature: validTemp,
        },
        onEvent: (event) => {
          if (epochRef.current !== epoch || controller.signal.aborted) return;
          if (event.type === "meta") {
            streamHasAdapter = event.has_adapter;
          } else if (event.type === "delta") {
            if (event.lane === "base") baseTextAcc += event.text;
            else ftTextAcc += event.text;
          } else if (event.type === "lane_done") {
            if (event.lane === "base") baseCompleted = true;
            else ftCompleted = true;
          } else if (event.type === "lane_error") {
            if (event.lane === "base") baseErrored = true;
            else ftErrored = true;
          }
          applyStreamEventToTurn(turnId, event);
        },
      });
      if (epochRef.current !== epoch) return;
      setTurns((prev) =>
        prev.map((item) =>
          item.id === turnId
            ? { ...item, streaming: false, baseDone: true, finetunedDone: true }
            : item,
        ),
      );
      if (controller.signal.aborted) {
        setNotice("已停止本次流式生成。");
        return;
      }
      const completedAt = Date.now();
      setLastActivityAt(completedAt);
      setNowMs(completedAt);
      if (baseCompleted && !baseErrored) {
        setBaseMessages((prev) => [
          ...prev,
          userMsg,
          { role: "assistant", content: baseTextAcc },
        ]);
      }
      if (streamHasAdapter && ftCompleted && !ftErrored) {
        setFinetunedMessages((prev) => [
          ...prev,
          userMsg,
          { role: "assistant", content: ftTextAcc },
        ]);
      }
    } catch (caught) {
      if (epochRef.current !== epoch) return;
      setTurns((prev) =>
        prev.map((item) =>
          item.id === turnId
            ? { ...item, streaming: false, baseDone: true, finetunedDone: true }
            : item,
        ),
      );
      if (isAbortError(caught)) {
        setNotice("已停止本次流式生成。");
        return;
      }
      if (caught instanceof ApiError && caught.status === 401) {
        onAuthErrorRef.current?.(caught);
      }
      setError(formatPlaygroundError(caught, "compare"));
      if (
        caught instanceof ApiError &&
        (caught.status === 409 || caught.status === 502 || caught.status === 503)
      ) {
        void refreshStatus(true);
      }
    } finally {
      if (streamAbortRef.current === controller) {
        streamAbortRef.current = null;
      }
      if (epochRef.current === epoch) setComparing(false);
    }
  }

  function handleClearConversation(): void {
    streamAbortRef.current?.abort();
    streamAbortRef.current = null;
    setTurns([]);
    setBaseMessages([]);
    setFinetunedMessages([]);
    adoptIdempotencyKeysRef.current.clear();
    setAdoptingTurnId(null);
    setAdoptedTurns({});
    setAdoptErrors({});
    setSampleGold(null);
    setSessionSeed(makeSessionSeed(name));
    setNotice("已开启新对话并清空双路上下文。");
  }

  async function handleAdoptTurn(turn: PlaygroundTurnRecord): Promise<void> {
    if (adoptingTurnId !== null || adoptedTurns[turn.id]) return;
    const epoch = epochRef.current;
    let idempotencyKey = adoptIdempotencyKeysRef.current.get(turn.id);
    if (!idempotencyKey) {
      idempotencyKey = newIdempotencyKey();
      adoptIdempotencyKeysRef.current.set(turn.id, idempotencyKey);
    }
    setAdoptingTurnId(turn.id);
    setAdoptErrors((prev) => {
      const next = { ...prev };
      delete next[turn.id];
      return next;
    });
    try {
      const res = await appendDataSample(
        name,
        {
          messages: buildAdoptMessages(turn),
          rebuild: false,
          source_tag: "playground",
        },
        token,
        idempotencyKey,
      );
      if (epochRef.current !== epoch) return;
      adoptIdempotencyKeysRef.current.delete(turn.id);
      const snapshotPart = res.snapshot ? `（快照：${res.snapshot}）` : "";
      const feedback = `已加入训练集${snapshotPart}`;
      setAdoptedTurns((prev) => ({ ...prev, [turn.id]: feedback }));
      setNotice(`已采纳第 ${turn.index} 轮微调回答加入训练集${snapshotPart}。`);
    } catch (caught) {
      if (epochRef.current !== epoch) return;
      if (caught instanceof ApiError && caught.status === 401) {
        onAuthErrorRef.current?.(caught);
      }
      setAdoptErrors((prev) => ({ ...prev, [turn.id]: `采纳失败：${errorText(caught)}` }));
    } finally {
      if (epochRef.current === epoch) setAdoptingTurnId(null);
    }
  }

  function handleVote(turnId: string, winner: BlindVoteWinner): void {
    setTurns((prev) =>
      prev.map((item) =>
        item.id === turnId ? { ...item, vote: winner, revealed: true } : item,
      ),
    );
  }

  function handleReveal(turnId: string): void {
    setTurns((prev) =>
      prev.map((item) => (item.id === turnId ? { ...item, revealed: true } : item)),
    );
  }

  function handleExportVotes(): void {
    const orderedTurns = [...turns].reverse();
    const inputs: BlindVoteTurnInput[] = orderedTurns.map((item) => ({
      turn_index: item.index,
      prompt: item.prompt,
      base_answer: item.baseText,
      finetuned_answer: item.finetunedText,
      order: item.order,
      vote: item.vote,
      revealed: item.revealed,
      note: item.note,
    }));
    const payload = parseBlindVoteExport(inputs);
    const safeName = name.replace(/[^A-Za-z0-9._-]+/g, "_") || "playground";
    downloadJsonBlob(`${safeName}-playground-votes.json`, payload);
    setNotice(`已导出 ${payload.summary.total_turns} 轮对比记录与盲测投票 JSON。`);
  }

  function handleFormSubmit(event: FormEvent): void {
    event.preventDefault();
    void submitCompare();
  }

  function handlePromptKeyDown(event: KeyboardEvent<HTMLTextAreaElement>): void {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
      event.preventDefault();
      void submitCompare();
    }
  }

  const badge = phaseBadge(phase);
  const remainingIdleS =
    phase === "running" && idleTimeoutS > 0 && lastActivityAt !== null
      ? Math.max(0, idleTimeoutS - Math.floor((nowMs - lastActivityAt) / 1000))
      : null;

  const voteSummary =
    turns.length > 0
      ? parseBlindVoteExport(
          turns.map((item) => ({
            turn_index: item.index,
            prompt: item.prompt,
            order: item.order,
            vote: item.vote,
            revealed: item.revealed,
          })),
        ).summary
      : null;

  return (
    <section className="card playground-card" id="playground-section">
      <div className="panel-head">
        <h3>在线对比试聊（Playground）</h3>
        <span className={`pill ${badge.cls}`}>{badge.label}</span>
        <span className="spacer" />
        <div className="row-actions">
          {targets.length > 0 ? (
            <label className="inline-param">
              <span className="muted small">运行算力</span>
              <select
                value={effectiveTarget}
                onChange={(event) => setSelectedTarget(event.target.value)}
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
              value={selectedAdapter}
              onChange={(event) => {
                setSelectedAdapter(event.target.value);
                setMismatchConflict(null);
              }}
              disabled={busyAction !== null}
            >
              <option value="">默认最新微调权重</option>
              {adapters.map((item) => (
                <option key={item.path} value={item.path}>
                  {item.exp_id || item.name}
                </option>
              ))}
            </select>
          </label>
          <button
            type="button"
            onClick={() => void refreshStatus(false)}
            disabled={busyAction !== null}
          >
            <RefreshIcon size={14} /> {busyAction === "refresh" ? "刷新中…" : "刷新状态"}
          </button>
          {phase === "running" || phase === "starting" ? (
            <button
              type="button"
              className="danger"
              onClick={() => void handleStop()}
              disabled={busyAction !== null}
            >
              {busyAction === "stop" ? "停止中…" : "停止试聊释放显存"}
            </button>
          ) : (
            <button
              type="button"
              className="primary-btn"
              onClick={() => void handleStart()}
              disabled={busyAction !== null || phase === "loading"}
            >
              {busyAction === "start" ? "启动中…" : "启动在线试聊"}
            </button>
          )}
        </div>
      </div>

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
              多轮隔离上下文：基座 {Math.floor(baseMessages.length / 2)} 轮 / 微调{" "}
              {Math.floor(finetunedMessages.length / 2)} 轮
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
              onClick={() => void handleStopAndSwitch()}
            >
              停止并切换到目标版本
            </button>
            <button
              type="button"
              disabled={busyAction !== null}
              onClick={() => setMismatchConflict(null)}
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
              {onOpenLog ? (
                <button type="button" onClick={() => onOpenLog(blockingJob.id)}>
                  查看阻塞任务日志
                </button>
              ) : null}
            </div>
          ) : null}
        </div>
      ) : null}
      {notice ? <p className="banner ok-banner">{notice}</p> : null}

      {phase === "running" && status ? (
        <PlaygroundSnippets
          endpointUrl={status.endpoint_url ?? null}
          curlSnippet={status.curl_snippet ?? null}
          pythonSnippet={status.python_snippet ?? null}
          simpleMode={simpleMode}
        />
      ) : null}

      <form className="playground-form" onSubmit={handleFormSubmit}>
        <div className="form-field compact">
          <label htmlFor="ftflow-pg-system">系统设定（可选）</label>
          <input
            id="ftflow-pg-system"
            type="text"
            placeholder="例如：你是专业电商售后客服，请用简洁友好的中文回答用户问题。"
            value={systemPrompt}
            onChange={(event) => setSystemPrompt(event.target.value)}
            disabled={phase !== "running" || comparing}
          />
        </div>

        <div className="form-field compact">
          <div className="eval-compare-header">
            <label htmlFor="ftflow-pg-prompt">输入业务问题（Ctrl / Cmd + Enter 发送）</label>
            <button
              type="button"
              disabled={sampling || comparing}
              onClick={() => void handleDrawTestSample()}
            >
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
            value={prompt}
            onChange={(event) => setPrompt(event.target.value)}
            onKeyDown={handlePromptKeyDown}
            disabled={phase !== "running" || comparing}
          />
          {sampleGold ? (
            <details className="small muted">
              <summary>查看测试题参考答案</summary>
              <pre className="playground-turn-body">{sampleGold}</pre>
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
                value={maxTokens}
                onChange={(event) => setMaxTokens(event.target.value)}
                disabled={phase !== "running" || comparing}
              />
            </label>
            <label className="inline-param">
              <span className="muted small">温度</span>
              <input
                type="number"
                min={0}
                max={2}
                step={0.1}
                value={temperature}
                onChange={(event) => setTemperature(event.target.value)}
                disabled={phase !== "running" || comparing}
              />
            </label>
            <label className="inline-param">
              <input
                type="checkbox"
                checked={blindMode}
                disabled={comparing}
                onChange={(event) => setBlindMode(event.target.checked)}
              />
              <span className="small">
                <ShuffleIcon size={13} /> 盲测 A/B 隐藏来源
              </span>
            </label>
          </div>
          <span className="spacer" />
          {turns.length > 0 ? (
            <>
              <button type="button" onClick={handleExportVotes} disabled={comparing}>
                <DownloadIcon size={13} /> 导出记录/投票
              </button>
              <button
                type="button"
                onClick={handleClearConversation}
                disabled={comparing}
              >
                新对话/清空（{turns.length}）
              </button>
            </>
          ) : null}
          {comparing ? (
            <button
              type="button"
              className="danger"
              onClick={() => streamAbortRef.current?.abort()}
            >
              停止生成
            </button>
          ) : (
            <button
              type="submit"
              className="primary-btn"
              disabled={phase !== "running" || !prompt.trim()}
            >
              发送并流式对比
            </button>
          )}
        </div>
      </form>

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
                  onVote={handleVote}
                  onReveal={handleReveal}
                />
                {adoptable ? (
                  <div className="export-panel-actions">
                    <button
                      type="button"
                      disabled={adoptingTurnId !== null || Boolean(adoptedMsg)}
                      onClick={() => void handleAdoptTurn(turn)}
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
    </section>
  );
}
