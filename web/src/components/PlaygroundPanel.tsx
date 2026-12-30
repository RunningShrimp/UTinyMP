import { useCallback, useEffect, useRef, useState } from "react";
import type { FormEvent, KeyboardEvent } from "react";
import {
  ApiError,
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
import type { PlaygroundTurnRecord } from "./PlaygroundTurnView";
import {
  PlaygroundAlerts,
  PlaygroundComposerForm,
  PlaygroundHeader,
  PlaygroundSnippetsSlot,
  PlaygroundStatusBar,
  PlaygroundTurnHistory,
} from "./PlaygroundControls";
import {
  DEFAULT_IDLE_TIMEOUT_S,
  DEFAULT_MAX_TOKENS,
  DEFAULT_TEMPERATURE,
  MAX_START_POLL_ATTEMPTS,
  START_POLL_INTERVAL_MS,
  buildAdoptMessages,
  downloadJsonBlob,
  formatPlaygroundError,
  isAbortError,
  makeSessionSeed,
  parseCompareParams,
  reduceTurnStreamEvent,
  type PlaygroundPhase,
} from "./playgroundHelpers";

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

  const notifyAuthError = useCallback((caught: unknown) => {
    if (caught instanceof ApiError && caught.status === 401) {
      onAuthErrorRef.current?.(caught);
    }
  }, []);

  const clearPollTimer = useCallback(() => {
    pollEpochRef.current += 1;
    if (pollTimerRef.current !== null) {
      window.clearTimeout(pollTimerRef.current);
      pollTimerRef.current = null;
    }
  }, []);

  const abortStream = useCallback(() => {
    streamAbortRef.current?.abort();
    streamAbortRef.current = null;
  }, []);

  const clearAlerts = useCallback(() => {
    setError(null);
    setNotice(null);
    setMismatchConflict(null);
    setBlockingJob(null);
  }, []);

  const markServerStopped = useCallback(() => {
    phaseRef.current = "stopped";
    setPhase("stopped");
    setStatus((prev) => (prev ? { ...prev, running: false, job_id: null, port: null } : null));
    setLastActivityAt(null);
    onStatusChangeRef.current?.(false);
  }, []);

  const resetConversationHistory = useCallback(() => {
    setTurns([]);
    setBaseMessages([]);
    setFinetunedMessages([]);
    adoptIdempotencyKeysRef.current.clear();
    setAdoptingTurnId(null);
    setAdoptedTurns({});
    setAdoptErrors({});
    setSessionSeed(makeSessionSeed(name));
  }, [name]);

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
            notifyAuthError(caught);
            failStartPoll(formatPlaygroundError(caught, "status"));
          });
      }, START_POLL_INTERVAL_MS);
    },
    [name, token, clearPollTimer, failStartPoll, notifyAuthError],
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
        notifyAuthError(caught);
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
    [name, token, clearPollTimer, pollUntilReady, notifyAuthError],
  );

  // 切换工程时清空历史与轮询并重新拉取状态。
  useEffect(() => {
    epochRef.current += 1;
    const epoch = epochRef.current;
    clearPollTimer();
    abortStream();
    resetConversationHistory();
    setPrompt("");
    setSystemPrompt("");
    setSampleGold(null);
    setSampling(false);
    setBusyAction(null);
    setAdapters([]);
    setSelectedAdapter("");
    setSelectedTarget("");
    setComparing(false);
    clearAlerts();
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
        notifyAuthError(caught);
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
        notifyAuthError(caught);
        setPhase("stopped");
        setError(formatPlaygroundError(caught, "status"));
      });
    return () => {
      epochRef.current += 1;
      clearPollTimer();
      abortStream();
    };
  }, [name, token, clearPollTimer, abortStream, resetConversationHistory, clearAlerts, pollUntilReady, notifyAuthError]);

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
            notifyAuthError(caught);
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
  }, [phase, idleTimeoutS, lastActivityAt, name, token, notifyAuthError]);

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
    notifyAuthError(caught);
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
    clearAlerts();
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
    abortStream();
    epochRef.current += 1;
    const epoch = epochRef.current;
    setBusyAction("start");
    setComparing(false);
    clearAlerts();
    let stoppedOk = false;
    try {
      await stopPlayground(name, token);
      if (epochRef.current !== epoch) return;
      stoppedOk = true;
      markServerStopped();
      resetConversationHistory();
      await runStartRequest(target, epoch);
    } catch (caught) {
      if (epochRef.current !== epoch) return;
      if (!stoppedOk) {
        notifyAuthError(caught);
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
    abortStream();
    epochRef.current += 1;
    const epoch = epochRef.current;
    setBusyAction("stop");
    setComparing(false);
    clearAlerts();
    try {
      const stopped = await stopPlayground(name, token);
      if (epochRef.current !== epoch) return;
      markServerStopped();
      const cliPart = !simpleMode && stopped.cli ? `（${stopped.cli}）` : "";
      setNotice(
        stopped.stopped
          ? `在线试聊服务已停止，显存已释放${cliPart}。`
          : "当前没有在运行的试聊服务。",
      );
    } catch (caught) {
      if (epochRef.current !== epoch) return;
      notifyAuthError(caught);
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
      notifyAuthError(caught);
      setError(`随机抽题失败：${errorText(caught)}`);
    } finally {
      if (epochRef.current === epoch) setSampling(false);
    }
  }

  function applyStreamEventToTurn(turnId: string, event: PlaygroundStreamEvent): void {
    setTurns((prev) =>
      prev.map((item) => (item.id === turnId ? reduceTurnStreamEvent(item, event) : item)),
    );
  }

  async function submitCompare(): Promise<void> {
    const trimmedPrompt = prompt.trim();
    if (!trimmedPrompt || phase !== "running" || comparing) return;
    const { maxTokens: validMaxTokens, temperature: validTemp } = parseCompareParams(
      maxTokens,
      temperature,
    );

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
      applyStreamEventToTurn(turnId, { type: "done" });
      if (controller.signal.aborted) {
        setNotice("已停止本次流式生成。");
        return;
      }
      const completedAt = Date.now();
      setLastActivityAt(completedAt);
      setNowMs(completedAt);
      if (baseCompleted && !baseErrored) {
        setBaseMessages((prev) => [...prev, userMsg, { role: "assistant", content: baseTextAcc }]);
      }
      if (streamHasAdapter && ftCompleted && !ftErrored) {
        setFinetunedMessages((prev) => [...prev, userMsg, { role: "assistant", content: ftTextAcc }]);
      }
    } catch (caught) {
      if (epochRef.current !== epoch) return;
      applyStreamEventToTurn(turnId, { type: "done" });
      if (isAbortError(caught)) {
        setNotice("已停止本次流式生成。");
        return;
      }
      notifyAuthError(caught);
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
    abortStream();
    resetConversationHistory();
    setSampleGold(null);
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
      notifyAuthError(caught);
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
      <PlaygroundHeader
        phase={phase} targets={targets} effectiveTarget={effectiveTarget}
        adapters={adapters} selectedAdapter={selectedAdapter} busyAction={busyAction}
        onSelectTarget={setSelectedTarget}
        onSelectAdapter={(path) => { setSelectedAdapter(path); setMismatchConflict(null); }}
        onRefresh={() => void refreshStatus(false)}
        onStart={() => void handleStart()} onStop={() => void handleStop()}
      />
      <PlaygroundStatusBar
        phase={phase} status={status} simpleMode={simpleMode}
        baseTurns={Math.floor(baseMessages.length / 2)}
        finetunedTurns={Math.floor(finetunedMessages.length / 2)}
        remainingIdleS={remainingIdleS}
      />
      <PlaygroundAlerts
        mismatchConflict={mismatchConflict} selectedAdapter={selectedAdapter}
        busyAction={busyAction} error={error} blockingJob={blockingJob} notice={notice}
        onStopAndSwitch={() => void handleStopAndSwitch()}
        onCancelMismatch={() => setMismatchConflict(null)} onOpenLog={onOpenLog}
      />
      <PlaygroundSnippetsSlot phase={phase} status={status} simpleMode={simpleMode} />
      <PlaygroundComposerForm
        phase={phase} comparing={comparing} sampling={sampling}
        systemPrompt={systemPrompt} prompt={prompt} sampleGold={sampleGold}
        maxTokens={maxTokens} temperature={temperature} blindMode={blindMode} turnCount={turns.length}
        onSystemPromptChange={setSystemPrompt} onPromptChange={setPrompt}
        onPromptKeyDown={handlePromptKeyDown} onDrawTestSample={() => void handleDrawTestSample()}
        onMaxTokensChange={setMaxTokens} onTemperatureChange={setTemperature}
        onBlindModeChange={setBlindMode} onExportVotes={handleExportVotes}
        onClearConversation={handleClearConversation}
        onStopCompare={() => streamAbortRef.current?.abort()} onSubmit={handleFormSubmit}
      />
      <PlaygroundTurnHistory
        phase={phase} turns={turns} blindMode={blindMode} voteSummary={voteSummary}
        adoptingTurnId={adoptingTurnId} adoptedTurns={adoptedTurns} adoptErrors={adoptErrors}
        onVote={handleVote} onReveal={handleReveal} onAdoptTurn={(turn) => void handleAdoptTurn(turn)}
      />
    </section>
  );
}
