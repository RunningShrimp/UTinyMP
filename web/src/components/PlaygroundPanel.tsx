import { useCallback, useEffect, useRef, useState } from "react";
import type { FormEvent, KeyboardEvent } from "react";
import {
  ApiError,
  EXIT_CODE_CONCURRENT,
  comparePlayground,
  errorText,
  getPlaygroundStatus,
  newIdempotencyKey,
  startPlayground,
  stopPlayground,
  type PlaygroundCompareResult,
  type PlaygroundStatus,
} from "../lib/api";
import { resolvePlaygroundPhase } from "../lib/m1a_fixes";

const DEFAULT_IDLE_TIMEOUT_S = 900;
const START_POLL_INTERVAL_MS = 2000;
const MAX_START_POLL_ATTEMPTS = 45;
const DEFAULT_MAX_TOKENS = 256;
const DEFAULT_TEMPERATURE = 0.2;

type PlaygroundPhase = "loading" | "stopped" | "starting" | "running";

type CompareHistoryItem = {
  id: string;
  index: number;
  createdAt: string;
  system: string | null;
  result: PlaygroundCompareResult;
};

export type PlaygroundPanelProps = {
  name: string;
  token: string;
  simpleMode?: boolean;
  /** 试聊服务运行状态变化时回调父级（用于同步任务表与显存占用状态）。 */
  onStatusChange?: (running: boolean) => void;
};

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

function formatLatency(ms: number): string {
  if (ms < 1000) return `${Math.round(ms)} ms`;
  return `${(ms / 1000).toFixed(2)} s`;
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
    if (
      action === "start" &&
      (caught.code === EXIT_CODE_CONCURRENT || caught.status === 409)
    ) {
      const hintPart = caught.hint ? `\n提示：${caught.hint}` : "";
      return `当前有训练或评测任务正在占用 GPU/工程锁（码 17），无法同时启动在线试聊：${caught.detail}${hintPart}\n请等待任务完成后再试聊，避免显存冲突。`;
    }
    const hintPart = caught.hint ? `\n提示：${caught.hint}` : "";
    return `${caught.status} ${caught.detail}${hintPart}`;
  }
  return errorText(caught);
}

export function PlaygroundPanel({
  name,
  token,
  simpleMode = true,
  onStatusChange,
}: PlaygroundPanelProps) {
  const [phase, setPhase] = useState<PlaygroundPhase>("loading");
  const [status, setStatus] = useState<PlaygroundStatus | null>(null);
  const [busyAction, setBusyAction] = useState<"start" | "stop" | "refresh" | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [lastActivityAt, setLastActivityAt] = useState<number | null>(null);
  const [nowMs, setNowMs] = useState(() => Date.now());

  const [systemPrompt, setSystemPrompt] = useState("");
  const [prompt, setPrompt] = useState("");
  const [maxTokens, setMaxTokens] = useState(String(DEFAULT_MAX_TOKENS));
  const [temperature, setTemperature] = useState(String(DEFAULT_TEMPERATURE));
  const [comparing, setComparing] = useState(false);
  const [history, setHistory] = useState<CompareHistoryItem[]>([]);

  const pollTimerRef = useRef<number | null>(null);
  const epochRef = useRef(0);
  const pollEpochRef = useRef(0);
  const refreshEpochRef = useRef(0);
  const phaseRef = useRef<PlaygroundPhase>("loading");
  phaseRef.current = phase;
  const onStatusChangeRef = useRef(onStatusChange);
  onStatusChangeRef.current = onStatusChange;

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
        if (!silent) setError(formatPlaygroundError(caught, "status"));
        phaseRef.current = "stopped";
        setPhase("stopped");
        setLastActivityAt(null);
        onStatusChangeRef.current?.(false);
        return null;
      } finally {
        if (
          !silent &&
          epochRef.current === epoch &&
          refreshEpochRef.current === refreshEpoch
        ) {
          setBusyAction(null);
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
    setHistory([]);
    setComparing(false);
    setError(null);
    setNotice(null);
    setStatus(null);
    setPhase("loading");
    setLastActivityAt(null);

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
        setPhase("stopped");
        setError(formatPlaygroundError(caught, "status"));
      });
    return () => {
      epochRef.current += 1;
      clearPollTimer();
    };
  }, [name, token, clearPollTimer, pollUntilReady]);

  // 空闲回收倒计时：运行中且后端启用了 idle_timeout_s 时每秒刷新。
  const idleTimeoutS = status?.idle_timeout_s ?? 0;
  useEffect(() => {
    if (phase !== "running" || idleTimeoutS <= 0 || lastActivityAt === null) return;
    const epoch = epochRef.current;
    const timer = window.setInterval(() => {
      const current = Date.now();
      setNowMs(current);
      const elapsedS = Math.floor((current - lastActivityAt) / 1000);
      if (elapsedS >= idleTimeoutS + 2) {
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
          .catch(() => {
            // 静默忽略后台检查偶发抖动
          });
      }
    }, 1000);
    return () => window.clearInterval(timer);
  }, [phase, idleTimeoutS, lastActivityAt, name, token]);

  async function handleStart(): Promise<void> {
    clearPollTimer();
    refreshEpochRef.current += 1;
    const epoch = epochRef.current;
    setBusyAction("start");
    setError(null);
    setNotice(null);
    try {
      const started = await startPlayground(name, token, newIdempotencyKey(), {
        idle_timeout_s: DEFAULT_IDLE_TIMEOUT_S,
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
      } else {
        setPhase("starting");
        setNotice(`正在加载模型与微调权重（${started.job_id}），请稍候…${cliPart}`);
        onStatusChangeRef.current?.(true);
        pollUntilReady(0, epoch);
      }
    } catch (caught) {
      if (epochRef.current !== epoch) return;
      setPhase("stopped");
      setError(formatPlaygroundError(caught, "start"));
    } finally {
      if (epochRef.current === epoch) setBusyAction(null);
    }
  }

  async function handleStop(): Promise<void> {
    clearPollTimer();
    epochRef.current += 1;
    const epoch = epochRef.current;
    setBusyAction("stop");
    setError(null);
    setNotice(null);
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
      setError(formatPlaygroundError(caught, "stop"));
    } finally {
      if (epochRef.current === epoch) setBusyAction(null);
    }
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
    setComparing(true);
    setError(null);
    try {
      const trimmedSystem = systemPrompt.trim();
      const result = await comparePlayground(name, token, {
        prompt: trimmedPrompt,
        system: trimmedSystem || undefined,
        max_tokens: validMaxTokens,
        temperature: validTemp,
      });
      if (epochRef.current !== epoch) return;
      setLastActivityAt(Date.now());
      setNowMs(Date.now());
      setHistory((prev) => [
        {
          id: `${Date.now()}-${prev.length + 1}`,
          index: prev.length + 1,
          createdAt: new Date().toLocaleTimeString("zh-CN", { hour12: false }),
          system: trimmedSystem || null,
          result,
        },
        ...prev,
      ]);
      setPrompt("");
    } catch (caught) {
      if (epochRef.current !== epoch) return;
      setError(formatPlaygroundError(caught, "compare"));
      // 若服务尚未就绪或已空闲退出，自动同步一次状态。
      if (
        caught instanceof ApiError &&
        (caught.status === 409 || caught.status === 502 || caught.status === 503)
      ) {
        void refreshStatus(true);
      }
    } finally {
      if (epochRef.current === epoch) setComparing(false);
    }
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

  return (
    <section className="card playground-card" id="playground-section">
      <div className="panel-head">
        <h3>在线对比试聊（Playground）</h3>
        <span className={`pill ${badge.cls}`}>{badge.label}</span>
        <span className="spacer" />
        <div className="row-actions">
          <button
            type="button"
            onClick={() => void refreshStatus(false)}
            disabled={busyAction !== null}
          >
            {busyAction === "refresh" ? "刷新中…" : "刷新状态"}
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
            <span className="chip">
              微调权重：
              {status.adapter
                ? `已加载（${status.adapter_path ?? "adapter"}）`
                : "未检测到（仅展示基座回答）"}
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
            输入任意业务问题，左右同屏对比「微调前（原始基座）」与「微调后（我的专属模型）」的真实回答。默认空闲{" "}
            {Math.round(DEFAULT_IDLE_TIMEOUT_S / 60)} 分钟自动退出并释放显存。
          </p>
        )}
      </div>

      {error ? <div className="notice error playground-alert">{error}</div> : null}
      {notice ? <p className="banner ok-banner">{notice}</p> : null}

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
          <label htmlFor="ftflow-pg-prompt">输入业务问题（Ctrl / Cmd + Enter 发送）</label>
          <textarea
            id="ftflow-pg-prompt"
            className="playground-textarea"
            rows={3}
            placeholder={
              phase === "running"
                ? "输入一个你的真实业务问题，对比微调前后的回答效果…"
                : "请先点击右上角「启动在线试聊」启动服务。"
            }
            value={prompt}
            onChange={(event) => setPrompt(event.target.value)}
            onKeyDown={handlePromptKeyDown}
            disabled={phase !== "running" || comparing}
          />
        </div>

        <div className="playground-toolbar">
          <div className="playground-params">
            <label className="inline-param">
              <span className="muted small">最大长度</span>
              <input
                type="number"
                min={16}
                max={4096}
                step={32}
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
          </div>
          <span className="spacer" />
          {history.length > 0 ? (
            <button
              type="button"
              onClick={() => setHistory([])}
              disabled={comparing}
            >
              清空记录（{history.length}）
            </button>
          ) : null}
          <button
            type="submit"
            className="primary-btn"
            disabled={phase !== "running" || comparing || !prompt.trim()}
          >
            {comparing ? "双路推理对比中…" : "发送并对比"}
          </button>
        </div>
      </form>

      {comparing ? (
        <p className="banner">正在分别向基座模型与微调模型生成回答，请稍候…</p>
      ) : null}

      {history.length === 0 ? (
        <div className="playground-empty muted small">
          {phase === "running"
            ? "还没有对比记录。在上方输入一条测试问题，即可左右同屏看到微调前后的回答差异。"
            : "点击「启动在线试聊」后，即可连续测试多个业务问题并保留本会话对比记录。"}
        </div>
      ) : (
        <div className="playground-history">
          {history.map((item) => (
            <article key={item.id} className="playground-turn">
              <div className="playground-turn-head">
                <span className="badge ok">#{item.index}</span>
                <strong className="playground-question">{item.result.prompt}</strong>
                <span className="spacer" />
                {item.result.device ? (
                  <span className="muted mono">{item.result.device}</span>
                ) : null}
                <span className="muted mono">{item.createdAt}</span>
              </div>
              {item.system ? (
                <p className="muted small playground-system-note">系统设定：{item.system}</p>
              ) : null}
              <div className="playground-compare-grid">
                <div className="playground-col base">
                  <div className="playground-col-head">
                    <span>微调前（原始基座）</span>
                    <span className="badge mono">{formatLatency(item.result.base.latency_ms)}</span>
                  </div>
                  <div className="playground-answer">{item.result.base.answer || "（空回答）"}</div>
                </div>
                <div className="playground-col tuned">
                  <div className="playground-col-head">
                    <span>微调后（我的专属模型）</span>
                    {item.result.finetuned ? (
                      <span className="badge ok mono">
                        {formatLatency(item.result.finetuned.latency_ms)}
                      </span>
                    ) : (
                      <span className="badge">未微调</span>
                    )}
                  </div>
                  {item.result.finetuned ? (
                    <div className="playground-answer">
                      {item.result.finetuned.answer || "（空回答）"}
                    </div>
                  ) : (
                    <p className="muted small playground-no-adapter">
                      当前工程还没有可用的微调权重（adapter），仅展示原始基座回答。完成训练后再启动试聊即可查看专属模型对比效果。
                    </p>
                  )}
                </div>
              </div>
            </article>
          ))}
        </div>
      )}
    </section>
  );
}
