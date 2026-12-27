import { useCallback, useEffect, useRef, useState, type RefObject } from "react";
import {
  ApiError,
  fetchModelCache,
  newIdempotencyKey,
  readString,
  startModelPull,
  stopJob,
  streamJobEvents,
  type JobSignalEvent,
  type ModelCacheInfo,
} from "../lib/api";
import {
  clampProgressPercent,
  formatBytes,
  formatEta,
  formatSpeed,
  hubSourceLabel,
  isPullableSource,
  parseModelPullProgress,
  type ModelPullProgress,
} from "../lib/m2b_helpers";
import { FriendlyErrorBanner } from "./FriendlyErrorBanner";
import {
  AlertTriangleIcon,
  CheckCircleIcon,
  DownloadIcon,
  HardDriveIcon,
  InfoIcon,
  RefreshIcon,
  TerminalIcon,
} from "./Icons";

export type ModelPullCardProps = {
  name: string;
  token: string;
  modelId: string;
  modelSource: string;
  onCachedChanged?: () => void;
  onOpenLog?: (jobId: string) => void;
  onError?: (caught: unknown) => void;
};

type PullPhase = "idle" | "starting" | "running" | "finished" | "failed" | "lost";
type PullStreamHandle = { close: () => void };

type PullCardRefs = {
  mountedRef: RefObject<boolean>;
  onErrorRef: RefObject<((caught: unknown) => void) | undefined>;
  onCachedChangedRef: RefObject<(() => void) | undefined>;
  cacheEpochRef: RefObject<number>;
  pullEpochRef: RefObject<number>;
  streamRef: RefObject<PullStreamHandle | null>;
  keyRef: RefObject<string | null>;
};

const TERMINAL_JOB_STATUSES: ReadonlySet<string> = new Set([
  "succeeded",
  "failed",
  "cancelled",
  "lost",
]);
const FATAL_STREAM_STATUSES: ReadonlySet<number> = new Set([401, 403, 404]);

function forwardPullError(
  caught: unknown,
  mounted: boolean,
  onError?: (err: unknown) => void,
): void {
  if (mounted || (caught instanceof ApiError && caught.status === 401)) {
    onError?.(caught);
  }
}

function closeActiveStream(streamRef: RefObject<PullStreamHandle | null>): void {
  const active = streamRef.current;
  streamRef.current = null;
  active?.close();
}

function usePullCardRefs(props: ModelPullCardProps): PullCardRefs {
  const mountedRef = useRef(true);
  const onErrorRef = useRef(props.onError);
  const onCachedChangedRef = useRef(props.onCachedChanged);
  const cacheEpochRef = useRef(0);
  const pullEpochRef = useRef(0);
  const streamRef = useRef<PullStreamHandle | null>(null);
  const keyRef = useRef<string | null>(null);

  useEffect(() => { onErrorRef.current = props.onError; }, [props.onError]);
  useEffect(() => { onCachedChangedRef.current = props.onCachedChanged; }, [props.onCachedChanged]);
  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      closeActiveStream(streamRef);
    };
  }, []);

  const bundleRef = useRef<PullCardRefs | null>(null);
  if (!bundleRef.current) {
    bundleRef.current = {
      mountedRef,
      onErrorRef,
      onCachedChangedRef,
      cacheEpochRef,
      pullEpochRef,
      streamRef,
      keyRef,
    };
  }
  return bundleRef.current;
}

type PullStateSetters = {
  setPhase: (next: PullPhase) => void;
  setActiveJobId: (next: string | null) => void;
  setProgress: (next: ModelPullProgress | null) => void;
  setPullError: (next: unknown) => void;
  setStatusNote: (next: string | null) => void;
};

function handleTerminalSignal(
  ev: JobSignalEvent,
  refs: PullCardRefs,
  setters: PullStateSetters,
  refreshCache: () => Promise<void>,
): void {
  closeActiveStream(refs.streamRef);
  refs.keyRef.current = null;
  if (ev.event === "job.finished") {
    setters.setPhase("finished");
    setters.setPullError(null);
    setters.setStatusNote("模型拉取完成，正在刷新本地缓存状态。");
    void refreshCache();
    refs.onCachedChangedRef.current?.();
    return;
  }
  if (ev.event === "job.failed") {
    const detail =
      readString(ev.data, "error") ??
      readString(ev.data, "message") ??
      readString(ev.data, "reason");
    setters.setPhase("failed");
    setters.setStatusNote(null);
    setters.setPullError(detail ? `模型拉取失败：${detail}` : "模型拉取失败，请查看日志排查。");
    return;
  }
  const reason = readString(ev.data, "reason");
  setters.setPhase("lost");
  setters.setStatusNote(null);
  setters.setPullError(reason ? `后台拉取任务失联：${reason}` : "后台拉取任务失联，请检查任务状态。");
}

function attachPullStream(
  target: { name: string; jobId: string; token: string; epoch: number },
  refs: PullCardRefs,
  setters: PullStateSetters,
  refreshCache: () => Promise<void>,
): void {
  let sawFatalError = false;
  closeActiveStream(refs.streamRef);
  const handle = streamJobEvents(target.name, target.jobId, target.token, {
    onEvent: (ev) => {
      if (!refs.mountedRef.current || refs.pullEpochRef.current !== target.epoch) return;
      const parsed = parseModelPullProgress(ev.event, ev.data);
      if (parsed) setters.setProgress(parsed);
      if (ev.event === "job.finished" || ev.event === "job.failed" || ev.event === "job.lost") {
        handleTerminalSignal(ev, refs, setters, refreshCache);
      }
    },
    onError: (message, error) => {
      const isFatal = error instanceof ApiError && FATAL_STREAM_STATUSES.has(error.status);
      if (isFatal) sawFatalError = true;
      if (error instanceof ApiError && error.status === 401) {
        refs.onErrorRef.current?.(error);
      }
      if (!refs.mountedRef.current || refs.pullEpochRef.current !== target.epoch) return;
      if (isFatal) {
        closeActiveStream(refs.streamRef);
        setters.setPhase("failed");
      }
      setters.setPullError(error instanceof ApiError ? error : message);
    },
    onGiveup: () => {
      if (sawFatalError) return;
      if (!refs.mountedRef.current || refs.pullEpochRef.current !== target.epoch) return;
      setters.setPhase("idle");
      setters.setStatusNote("事件流连接已断开，拉取任务仍在后台运行，可点击「查看日志」或稍后刷新缓存。");
    },
  });
  refs.streamRef.current = handle;
}

const CACHE_AUTO_CHECK_DEBOUNCE_MS = 250;

function useCacheLoader(params: {
  name: string;
  token: string;
  modelId: string;
  modelSource: string;
  pullable: boolean;
  refs: PullCardRefs;
}) {
  const { name, token, modelId, modelSource, pullable, refs } = params;
  const [cache, setCache] = useState<ModelCacheInfo | null>(null);
  const [loading, setLoading] = useState(false);
  const [cacheError, setCacheError] = useState<unknown>(null);

  const reload = useCallback(async () => {
    if (!pullable || !modelId) return;
    const epoch = (refs.cacheEpochRef.current += 1);
    setLoading(true);
    setCacheError(null);
    try {
      const next = await fetchModelCache(name, token, { model_id: modelId, source: modelSource });
      if (!refs.mountedRef.current || refs.cacheEpochRef.current !== epoch) return;
      setCache(next);
    } catch (caught) {
      if (refs.mountedRef.current && refs.cacheEpochRef.current === epoch) setCacheError(caught);
      if (refs.cacheEpochRef.current === epoch) {
        forwardPullError(caught, refs.mountedRef.current, refs.onErrorRef.current);
      }
    } finally {
      if (refs.mountedRef.current && refs.cacheEpochRef.current === epoch) setLoading(false);
    }
  }, [name, token, modelId, modelSource, pullable, refs]);

  useEffect(() => {
    // 防抖避免在输入框逐字输入模型 ID 时对未完成 ID 连续请求缓存接口。
    const timer = setTimeout(() => { void reload(); }, CACHE_AUTO_CHECK_DEBOUNCE_MS);
    return () => { clearTimeout(timer); };
  }, [reload]);
  return { cache, loading, cacheError, reload };
}

function CacheMetaSummary(props: { cache: ModelCacheInfo | null; loading: boolean }) {
  const { cache, loading } = props;
  if (loading && !cache) return <span className="small muted">正在查询缓存状态…</span>;
  if (!cache) return <span className="small muted">尚未查询到缓存信息</span>;
  if (!cache.cached) return <span className="small muted">本机缓存未命中，拉取后可离线训练</span>;
  return (
    <div className="pull-meta">
      {cache.revision ? <span className="chip mono">revision: {cache.revision}</span> : null}
      <span className="chip">{cache.files} 个文件</span>
      <span className="chip">{formatBytes(cache.bytes)}</span>
      {!cache.has_config ? <span className="badge warn">缺少 config.json</span> : null}
    </div>
  );
}

function PullProgressBlock(props: { progress: ModelPullProgress | null; phase: PullPhase }) {
  const { progress, phase } = props;
  const pct =
    phase === "finished" ? 100 : clampProgressPercent(progress?.percent ?? null);
  const doneText = formatBytes(progress?.bytesDone ?? null);
  const totalText = formatBytes(progress?.bytesTotal ?? null);
  const filesText =
    progress?.filesTotal !== null && progress?.filesTotal !== undefined
      ? `${progress.filesDone ?? 0} / ${progress.filesTotal} 个文件`
      : progress?.filesDone !== null && progress?.filesDone !== undefined
        ? `${progress.filesDone} 个文件`
        : "-";
  return (
    <div className="pull-progress">
      <div
        className="pull-progress-track"
        role="progressbar"
        aria-valuenow={pct}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-label="模型拉取进度"
      >
        <div className="pull-progress-fill" style={{ width: `${pct}%` }} />
      </div>
      <div className="pull-progress-stats">
        <span>{pct.toFixed(1)}%</span>
        <span>{doneText} / {totalText}</span>
        <span>速度：{formatSpeed(progress?.speedBps ?? null)}</span>
        <span>剩余：{formatEta(progress?.etaS ?? null)}</span>
        <span>{filesText}</span>
      </div>
      {progress?.currentFile ? (
        <div className="pull-current-file mono small muted">当前文件：{progress.currentFile}</div>
      ) : null}
    </div>
  );
}

function usePullActions(params: {
  name: string;
  token: string;
  modelId: string;
  modelSource: "modelscope" | "hf";
  refs: PullCardRefs;
  setters: PullStateSetters;
  refreshCache: () => Promise<void>;
}) {
  const { name, token, modelId, modelSource, refs, setters, refreshCache } = params;
  const [stopping, setStopping] = useState(false);

  const startPull = useCallback(async () => {
    const epoch = (refs.pullEpochRef.current += 1);
    const idempotencyKey = refs.keyRef.current ?? newIdempotencyKey();
    refs.keyRef.current = idempotencyKey;
    closeActiveStream(refs.streamRef);
    setters.setPhase("starting");
    setters.setPullError(null);
    setters.setStatusNote(null);
    setters.setProgress(null);
    try {
      const res = await startModelPull(name, token, {
        model_id: modelId,
        source: modelSource,
        idempotencyKey,
      });
      if (!refs.mountedRef.current || refs.pullEpochRef.current !== epoch) return;
      setters.setActiveJobId(res.job_id);
      if (TERMINAL_JOB_STATUSES.has(res.status)) {
        refs.keyRef.current = null;
        if (res.status === "succeeded") {
          setters.setPhase("finished");
          setters.setStatusNote("命中已完成拉取记录，正在刷新缓存状态。");
          void refreshCache();
          refs.onCachedChangedRef.current?.();
          return;
        }
        setters.setPhase(res.status === "lost" ? "lost" : "failed");
        setters.setPullError(`最近一次拉取任务状态为 ${res.status}，请查看日志或重新发起。`);
        return;
      }
      setters.setPhase("running");
      attachPullStream({ name, jobId: res.job_id, token, epoch }, refs, setters, refreshCache);
    } catch (caught) {
      if (caught instanceof ApiError) refs.keyRef.current = null;
      if (refs.mountedRef.current && refs.pullEpochRef.current === epoch) {
        setters.setPhase("failed");
        setters.setPullError(caught);
      }
      if (refs.pullEpochRef.current === epoch) {
        forwardPullError(caught, refs.mountedRef.current, refs.onErrorRef.current);
      }
    }
  }, [name, token, modelId, modelSource, refs, setters, refreshCache]);

  const requestStop = useCallback(async (jobId: string) => {
    setStopping(true);
    setters.setPullError(null);
    try {
      await stopJob(name, jobId, token);
      if (refs.mountedRef.current) setters.setStatusNote("已发送停止请求，正在等待任务退出。");
    } catch (caught) {
      if (refs.mountedRef.current) setters.setPullError(caught);
      forwardPullError(caught, refs.mountedRef.current, refs.onErrorRef.current);
    } finally {
      if (refs.mountedRef.current) setStopping(false);
    }
  }, [name, token, refs, setters]);

  return { stopping, startPull, requestStop };
}

function PullStatusNotice(props: { phase: PullPhase; note: string | null }) {
  if (!props.note) return null;
  const isOk = props.phase === "finished";
  const isWarn = props.phase === "lost";
  const cls = isOk ? "ok" : isWarn ? "warn" : "";
  return (
    <div className={`datalab-notice pull-note ${cls}`} role="status">
      {isOk ? <CheckCircleIcon size={14} /> : isWarn ? <AlertTriangleIcon size={14} /> : <InfoIcon size={14} />}{" "}
      <span>{props.note}</span>
    </div>
  );
}

function NonPullableCard(props: { modelSource: string; modelId: string }) {
  const message = !props.modelId
    ? "请先输入基座模型 ID 或从目录选择"
    : props.modelSource === "local"
      ? "本地路径无需拉取"
      : "仅支持从 ModelScope 或 HuggingFace 拉取模型";
  return (
    <div className="pull-card" aria-label="模型缓存与拉取">
      <div className="pull-card-head">
        <div className="pull-title">
          <HardDriveIcon size={14} />
          <span>模型缓存与拉取</span>
          <span className="chip">{hubSourceLabel(props.modelSource)}</span>
        </div>
        <div className="pull-actions">
          <button type="button" disabled>
            <DownloadIcon size={14} /> 拉取到本地缓存
          </button>
        </div>
      </div>
      <div className="small muted">{message}</div>
    </div>
  );
}

function PullCardActions(props: {
  cached: boolean;
  busy: boolean;
  loadingCache: boolean;
  stopping: boolean;
  activeJobId: string | null;
  onRefresh: () => void;
  onPull: () => void;
  onStop: (jobId: string) => void;
  onOpenLog?: (jobId: string) => void;
}) {
  const { cached, busy, loadingCache, stopping, activeJobId } = props;
  const pullLabel = busy ? "正在拉取…" : cached ? "重新校验并拉取" : "拉取到本地缓存";
  return (
    <div className="pull-actions">
      <button type="button" disabled={loadingCache} onClick={props.onRefresh}>
        <RefreshIcon size={14} /> 刷新缓存状态
      </button>
      <button type="button" className="primary-btn" disabled={busy} onClick={props.onPull}>
        <DownloadIcon size={14} /> {pullLabel}
      </button>
      {busy && activeJobId ? (
        <button type="button" disabled={stopping} onClick={() => props.onStop(activeJobId)}>
          {stopping ? "停止中…" : "停止拉取"}
        </button>
      ) : null}
      {activeJobId && props.onOpenLog ? (
        <button type="button" onClick={() => props.onOpenLog?.(activeJobId)}>
          <TerminalIcon size={14} /> 查看日志
        </button>
      ) : null}
    </div>
  );
}

function ModelPullCardInner(props: ModelPullCardProps & { trimmedId: string; pullSource: "modelscope" | "hf" }) {
  const { name, token, trimmedId, pullSource, onOpenLog } = props;
  const refs = usePullCardRefs(props);
  const loader = useCacheLoader({
    name,
    token,
    modelId: trimmedId,
    modelSource: pullSource,
    pullable: true,
    refs,
  });
  const [phase, setPhase] = useState<PullPhase>("idle");
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [progress, setProgress] = useState<ModelPullProgress | null>(null);
  const [pullError, setPullError] = useState<unknown>(null);
  const [statusNote, setStatusNote] = useState<string | null>(null);
  const setters: PullStateSetters = { setPhase, setActiveJobId, setProgress, setPullError, setStatusNote };
  const actions = usePullActions({
    name,
    token,
    modelId: trimmedId,
    modelSource: pullSource,
    refs,
    setters,
    refreshCache: loader.reload,
  });
  const busy = phase === "starting" || phase === "running";
  const cached = loader.cache?.cached === true;
  const showProgress = busy || phase === "finished" || progress !== null;

  return (
    <div className="pull-card" aria-label="模型缓存与拉取">
      <div className="pull-card-head">
        <div className="pull-title">
          <HardDriveIcon size={14} />
          <span>模型缓存与拉取</span>
          <span className="chip">{hubSourceLabel(pullSource)}</span>
          <span className={`badge ${cached ? "ok-soft" : ""}`}>{cached ? "已缓存" : "未缓存"}</span>
        </div>
        <PullCardActions
          cached={cached}
          busy={busy}
          loadingCache={loader.loading}
          stopping={actions.stopping}
          activeJobId={activeJobId}
          onRefresh={() => void loader.reload()}
          onPull={() => void actions.startPull()}
          onStop={(jobId) => void actions.requestStop(jobId)}
          onOpenLog={onOpenLog}
        />
      </div>
      <CacheMetaSummary cache={loader.cache} loading={loader.loading} />
      {loader.cacheError ? <FriendlyErrorBanner error={loader.cacheError} /> : null}
      {showProgress ? <PullProgressBlock progress={progress} phase={phase} /> : null}
      <PullStatusNotice phase={phase} note={statusNote} />
      {pullError ? <FriendlyErrorBanner error={pullError} /> : null}
    </div>
  );
}

/** 双源模型本地缓存状态查询与后台流式拉取卡片（ModelScope / HuggingFace）。 */
export function ModelPullCard(props: ModelPullCardProps) {
  const trimmedId = props.modelId.trim();
  if (!trimmedId || !isPullableSource(props.modelSource)) {
    return <NonPullableCard modelSource={props.modelSource} modelId={trimmedId} />;
  }
  return (
    <ModelPullCardInner
      key={`${props.name}:${props.modelSource}:${trimmedId}`}
      {...props}
      trimmedId={trimmedId}
      pullSource={props.modelSource}
    />
  );
}
