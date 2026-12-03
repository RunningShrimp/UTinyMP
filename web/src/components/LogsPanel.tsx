import { useEffect, useRef, useState } from "react";
import { errorText, streamJobLogs } from "../lib/api";

/** 日志缓冲上限：训练日志能很大，浏览器里只留尾巴。 */
const MAX_LOG_CHARS = 200_000;

export type LogsPanelProps = {
  projectName: string;
  jobId: string;
  token: string;
  /** 同一个任务再次点「看日志」时递增，显式重连日志流。 */
  streamEpoch: number;
  onDone: (jobId: string, status: string) => void;
  onError: (message: string) => void;
  onNote: (message: string) => void;
  onClose: () => void;
};

/**
 * 独立日志流面板（PERF-09）：
 * 把 0.5s SSE 日志更新隔离在子组件内，避免每次收到文本块都触发 App.tsx 全树重渲染；
 * projectName/jobId/token 变更或组件卸载（切视图/关闭）时自动 abort 旧连接。
 */
export function LogsPanel({
  projectName,
  jobId,
  token,
  streamEpoch,
  onDone,
  onError,
  onNote,
  onClose,
}: LogsPanelProps) {
  const [logText, setLogText] = useState("");
  const [streaming, setStreaming] = useState(true);
  const callbacksRef = useRef({ onDone, onError, onNote });
  callbacksRef.current = { onDone, onError, onNote };

  useEffect(() => {
    const controller = new AbortController();
    setLogText("");
    setStreaming(true);

    void (async () => {
      try {
        await streamJobLogs(
          projectName,
          jobId,
          token,
          {
            onText: (text) => setLogText((prev) => (prev + text).slice(-MAX_LOG_CHARS)),
            onDone: (status) => {
              setStreaming(false);
              callbacksRef.current.onDone(jobId, status);
            },
            onError: (message) => {
              setStreaming(false);
              callbacksRef.current.onError(`日志流：${message}`);
            },
            onNote: (message) => {
              setLogText("");
              callbacksRef.current.onNote(message);
            },
          },
          controller.signal,
        );
      } catch (caught) {
        if (!controller.signal.aborted) {
          callbacksRef.current.onError(errorText(caught));
        }
      } finally {
        if (!controller.signal.aborted) {
          setStreaming(false);
        }
      }
    })();

    return () => {
      controller.abort();
    };
  }, [projectName, jobId, token, streamEpoch]);

  return (
    <section className="card">
      <div className="panel-head">
        <h3>日志 · {jobId}</h3>
        <span className={`badge ${streaming ? "ok" : ""}`}>
          {streaming ? "实时跟随中" : "已结束"}
        </span>
        <span className="spacer" />
        <button type="button" onClick={onClose}>
          关闭
        </button>
      </div>
      <pre className="log">{logText || "（暂无输出）"}</pre>
    </section>
  );
}
