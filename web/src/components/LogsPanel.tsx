import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ApiError, downloadJobLog, errorText, streamJobLogs } from "../lib/api";
import { filterLogLines, isErrorLogLine } from "../lib/m1d_helpers";
import { FriendlyErrorBanner } from "./FriendlyErrorBanner";
import { DownloadIcon, XIcon } from "./Icons";

/** 日志缓冲上限：训练日志能很大，浏览器里只留尾巴。 */
const MAX_LOG_CHARS = 200_000;
const AUTO_SCROLL_THRESHOLD_PX = 24;

export type LogsPanelProps = {
  projectName: string;
  jobId: string;
  token: string;
  /** 同一个任务再次点「看日志」时递增，显式重连日志流。 */
  streamEpoch: number;
  onDone: (jobId: string, status: string) => void;
  onError: (message: string) => void;
  onErrorObject?: (error: unknown) => void;
  onNote: (message: string) => void;
  onClose: () => void;
};

type LogCallbacks = Pick<LogsPanelProps, "onDone" | "onError" | "onErrorObject" | "onNote">;

function reportLogStreamError(
  caught: unknown,
  aborted: boolean,
  callbacks: LogCallbacks,
  onErrorObject?: (error: unknown) => void,
): void {
  const isUnauthorized = caught instanceof ApiError && caught.status === 401;
  if (isUnauthorized) onErrorObject?.(caught);
  if (aborted) return;
  if (!isUnauthorized || !onErrorObject) {
    callbacks.onError(errorText(caught));
  }
  if (!isUnauthorized) onErrorObject?.(caught);
}

function useJobLogStream(
  projectName: string,
  jobId: string,
  token: string,
  streamEpoch: number,
  callbacks: LogCallbacks,
) {
  const [logText, setLogText] = useState("");
  const [streaming, setStreaming] = useState(true);
  const callbacksRef = useRef(callbacks);
  const onErrorObjectRef = useRef(callbacks.onErrorObject);
  callbacksRef.current = callbacks;
  onErrorObjectRef.current = callbacks.onErrorObject;
  useEffect(() => {
    const controller = new AbortController();
    setLogText("");
    setStreaming(true);
    void (async () => {
      try {
        await streamJobLogs(projectName, jobId, token, {
          onText: (text) => {
            if (!controller.signal.aborted) setLogText((prev) => (prev + text).slice(-MAX_LOG_CHARS));
          },
          onDone: (status) => {
            if (controller.signal.aborted) return;
            setStreaming(false);
            callbacksRef.current.onDone(jobId, status);
          },
          onError: (msg) => {
            if (controller.signal.aborted) return;
            setStreaming(false);
            callbacksRef.current.onError(`日志流：${msg}`);
          },
          onNote: (msg) => {
            if (controller.signal.aborted) return;
            setLogText("");
            callbacksRef.current.onNote(msg);
          },
        }, controller.signal);
      } catch (caught) {
        reportLogStreamError(caught, controller.signal.aborted, callbacksRef.current, onErrorObjectRef.current);
      } finally {
        if (!controller.signal.aborted) setStreaming(false);
      }
    })();
    return () => { controller.abort(); };
  }, [projectName, jobId, token, streamEpoch]);
  return { logText, streaming };
}

type DownloadRefs = {
  mountedRef: { current: boolean };
  downloadReqRef: { current: number };
  downloadingRef: { current: boolean };
  onErrorRef: { current: (message: string) => void };
  onErrorObjectRef: { current: ((error: unknown) => void) | undefined };
};

async function runLogDownload(
  target: { projectName: string; jobId: string; token: string },
  refs: DownloadRefs,
  setters: { setDownloading: (v: boolean) => void; setDownloadError: (e: unknown) => void },
): Promise<void> {
  if (refs.downloadingRef.current) return;
  const reqId = refs.downloadReqRef.current + 1;
  refs.downloadReqRef.current = reqId;
  refs.downloadingRef.current = true;
  setters.setDownloading(true);
  setters.setDownloadError(null);
  try {
    await downloadJobLog(target.projectName, target.jobId, target.token);
  } catch (caught) {
    const isUnauthorized = caught instanceof ApiError && caught.status === 401;
    if (isUnauthorized) refs.onErrorObjectRef.current?.(caught);
    if (!refs.mountedRef.current || reqId !== refs.downloadReqRef.current) return;
    setters.setDownloadError(caught);
    if (!isUnauthorized || !refs.onErrorObjectRef.current) {
      refs.onErrorRef.current(errorText(caught));
    }
    if (!isUnauthorized) refs.onErrorObjectRef.current?.(caught);
  } finally {
    if (refs.mountedRef.current && reqId === refs.downloadReqRef.current) {
      refs.downloadingRef.current = false;
      setters.setDownloading(false);
    }
  }
}

function useLogDownload(
  projectName: string,
  jobId: string,
  token: string,
  onError: (message: string) => void,
  onErrorObject?: (error: unknown) => void,
) {
  const [downloading, setDownloading] = useState(false);
  const [downloadError, setDownloadError] = useState<unknown>(null);
  const mountedRef = useRef(true);
  const downloadReqRef = useRef(0);
  const downloadingRef = useRef(false);
  const onErrorRef = useRef(onError);
  const onErrorObjectRef = useRef(onErrorObject);
  onErrorRef.current = onError;
  onErrorObjectRef.current = onErrorObject;
  useEffect(() => {
    mountedRef.current = true;
    return () => { mountedRef.current = false; };
  }, []);
  useEffect(() => {
    downloadReqRef.current += 1;
    downloadingRef.current = false;
    setDownloading(false);
    setDownloadError(null);
    return () => { downloadReqRef.current += 1; };
  }, [projectName, jobId, token]);
  const clearError = useCallback(() => setDownloadError(null), []);
  const download = useCallback(
    () =>
      runLogDownload(
        { projectName, jobId, token },
        { mountedRef, downloadReqRef, downloadingRef, onErrorRef, onErrorObjectRef },
        { setDownloading, setDownloadError },
      ),
    [projectName, jobId, token],
  );
  return { downloading, downloadError, clearError, download };
}

type ToolbarProps = {
  keyword: string;
  matchCount: number;
  autoScroll: boolean;
  downloading: boolean;
  onKeywordChange: (value: string) => void;
  onToggleAutoScroll: () => void;
  onDownload: () => void;
};

function LogsToolbar({
  keyword,
  matchCount,
  autoScroll,
  downloading,
  onKeywordChange,
  onToggleAutoScroll,
  onDownload,
}: ToolbarProps) {
  const hasKeyword = keyword.trim().length > 0;
  return (
    <div className="log-toolbar">
      <div className="log-filter-wrap">
        <input
          type="search"
          className="log-filter-input"
          value={keyword}
          onChange={(event) => onKeywordChange(event.target.value)}
          placeholder="过滤关键字（如 loss / Error）"
          aria-label="过滤日志关键字"
        />
        {hasKeyword ? (
          <button
            type="button"
            className="icon-btn"
            aria-label="清空过滤关键字"
            onClick={() => onKeywordChange("")}
          >
            <XIcon size={14} />
          </button>
        ) : null}
      </div>
      {hasKeyword ? <span className="log-match-count">匹配 {matchCount} 行</span> : null}
      <span className="spacer" />
      <button
        type="button"
        aria-pressed={autoScroll}
        className={autoScroll ? "log-toggle-active" : undefined}
        onClick={onToggleAutoScroll}
      >
        {autoScroll ? "自动滚动：开" : "自动滚动：暂停"}
      </button>
      <button type="button" disabled={downloading} onClick={onDownload}>
        <DownloadIcon size={14} />
        <span>{downloading ? "下载中..." : "下载脱敏日志"}</span>
      </button>
    </div>
  );
}

function LogLinesView({ lines, hasKeyword }: { lines: string[]; hasKeyword: boolean }) {
  if (lines.length === 0) {
    return <>{hasKeyword ? "（无匹配日志行）" : "（暂无输出）"}</>;
  }
  return (
    <>
      {lines.map((line, index) => (
        <span
          key={index}
          className={isErrorLogLine(line) ? "log-line log-line-error" : "log-line"}
        >
          {line}
          {index < lines.length - 1 ? "\n" : ""}
        </span>
      ))}
    </>
  );
}

function useAutoScroll(resetKey: string, textLength: number, linesLength: number) {
  const [autoScroll, setAutoScroll] = useState(true);
  const preRef = useRef<HTMLPreElement | null>(null);
  useEffect(() => { setAutoScroll(true); }, [resetKey]);
  useEffect(() => {
    const el = preRef.current;
    if (el && autoScroll) el.scrollTop = el.scrollHeight;
  }, [textLength, linesLength, autoScroll]);
  function onScroll(): void {
    const el = preRef.current;
    if (!el) return;
    const distance = el.scrollHeight - el.scrollTop - el.clientHeight;
    if (autoScroll && distance > AUTO_SCROLL_THRESHOLD_PX) setAutoScroll(false);
    else if (!autoScroll && distance <= AUTO_SCROLL_THRESHOLD_PX) setAutoScroll(true);
  }
  function toggle(): void {
    setAutoScroll((prev) => !prev);
  }
  return { preRef, autoScroll, onScroll, toggle };
}

/**
 * 独立日志流面板（PERF-09 / M1-D）：
 * 隔离 0.5s SSE 文本刷新；支持自动滚动开关（上滚自动暂停、回底自动恢复）、关键字过滤、报错高亮与鉴权脱敏下载。
 */
export function LogsPanel(props: LogsPanelProps) {
  const { projectName, jobId, token, streamEpoch, onDone, onError, onErrorObject, onNote, onClose } = props;
  const { logText, streaming } = useJobLogStream(projectName, jobId, token, streamEpoch, {
    onDone,
    onError,
    onErrorObject,
    onNote,
  });
  const dl = useLogDownload(projectName, jobId, token, onError, onErrorObject);
  const { clearError } = dl;
  const [keyword, setKeyword] = useState("");
  useEffect(() => {
    setKeyword("");
    clearError();
  }, [projectName, jobId, clearError]);
  const filteredLines = useMemo(() => filterLogLines(logText, keyword), [logText, keyword]);
  const scroll = useAutoScroll(`${projectName}:${jobId}:${streamEpoch}`, logText.length, filteredLines.length);

  return (
    <section className="card">
      <div className="panel-head">
        <h3>日志 · {jobId}</h3>
        <span className={`badge ${streaming ? "ok" : ""}`}>{streaming ? "实时跟随中" : "已结束"}</span>
        <span className="spacer" />
        <button type="button" onClick={onClose}>关闭</button>
      </div>
      <LogsToolbar keyword={keyword} matchCount={filteredLines.length} autoScroll={scroll.autoScroll} downloading={dl.downloading} onKeywordChange={setKeyword} onToggleAutoScroll={scroll.toggle} onDownload={() => void dl.download()} />
      {dl.downloadError !== null ? (
        <FriendlyErrorBanner error={dl.downloadError} className="log-download-error" onDismiss={clearError} />
      ) : null}
      <pre ref={scroll.preRef} className="log" onScroll={scroll.onScroll}>
        <LogLinesView lines={filteredLines} hasKeyword={keyword.trim().length > 0} />
      </pre>
    </section>
  );
}
