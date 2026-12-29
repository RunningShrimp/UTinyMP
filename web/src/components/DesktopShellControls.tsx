import { useCallback, useEffect, useRef, useState } from "react";
import {
  fetchDesktopStatus,
  invokeDesktopOpenWorkspace,
  invokeDesktopSafeQuit,
  listenDesktopQuitRequest,
  type DesktopActiveJob,
  type DesktopBootstrap,
  type DesktopRuntimeStatus,
} from "../lib/desktopBridge";

export type DesktopShellControlsProps = {
  desktopInfo: DesktopBootstrap | null;
  token: string;
};

type QuitConfirmState =
  | { kind: "active_jobs"; status: DesktopRuntimeStatus }
  | { kind: "status_error"; errorMessage: string };

const DEFAULT_R1_NOTICE =
  "退出桌面窗口仅关闭本地 Web 控制面，后台正在运行的训练/评测任务不受影响（R1）。";

function ActiveJobsTable({ jobs }: { jobs: DesktopActiveJob[] }) {
  if (jobs.length === 0) return null;
  return (
    <div className="table-scroll">
      <table>
        <thead>
          <tr>
            <th>工程</th>
            <th>类型</th>
            <th>状态</th>
            <th>任务 ID</th>
          </tr>
        </thead>
        <tbody>
          {jobs.map((job) => (
            <tr key={job.id}>
              <td>{job.project}</td>
              <td className="mono small">{job.kind}</td>
              <td>
                <span className="badge warn">{job.status}</span>
              </td>
              <td className="mono small">{job.id}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function SafeQuitConfirmDialog(props: {
  state: QuitConfirmState;
  quitting: boolean;
  onCancel: () => void;
  onConfirm: () => void;
}) {
  const { state, quitting, onCancel, onConfirm } = props;
  const isError = state.kind === "status_error";
  const confirmLabel = isError
    ? "仍然安全退出（不中断训练）"
    : "确认安全退出（不中断训练）";

  return (
    <div
      className="modal-backdrop"
      role="presentation"
      onClick={(event) => {
        if (event.target === event.currentTarget && !quitting) onCancel();
      }}
    >
      <div
        className="modal-dialog"
        role="dialog"
        aria-modal="true"
        aria-label="确认安全退出桌面控制面"
      >
        <div className="modal-head">
          <h3>确认安全退出桌面控制面</h3>
          <button type="button" disabled={quitting} onClick={onCancel} aria-label="关闭确认弹窗">
            关闭
          </button>
        </div>
        <div className="modal-body">
          {state.kind === "active_jobs" ? (
            <>
              <p className="small">
                当前检测到 <strong>{state.status.active_jobs_count}</strong>{" "}
                个后台任务正在运行：
              </p>
              <ActiveJobsTable jobs={state.status.active_jobs} />
              {state.status.active_jobs_count > state.status.active_jobs.length ? (
                <p className="muted small">
                  仅展示前 {state.status.active_jobs.length} 个任务，其余任务同样保持运行。
                </p>
              ) : null}
              <div className="notice small">{state.status.r1_notice}</div>
            </>
          ) : (
            <>
              <div className="notice error small">
                无法核实在跑后台任务数量（{state.errorMessage}）。
              </div>
              <div className="notice small">{DEFAULT_R1_NOTICE}</div>
            </>
          )}
        </div>
        <div className="modal-foot">
          <button type="button" disabled={quitting} onClick={onCancel}>
            取消
          </button>
          <button
            type="button"
            className="datalab-btn-danger"
            disabled={quitting}
            onClick={onConfirm}
          >
            {quitting ? "正在退出…" : confirmLabel}
          </button>
        </div>
      </div>
    </div>
  );
}

/** M4-B 桌面壳状态条与 R1 安全退出交互确认弹窗（非桌面模式零渲染）。 */
export function DesktopShellControls({ desktopInfo, token }: DesktopShellControlsProps) {
  const [checking, setChecking] = useState(false);
  const [quitting, setQuitting] = useState(false);
  const [confirmState, setConfirmState] = useState<QuitConfirmState | null>(null);
  const inFlightRef = useRef(false);
  const confirmOpenRef = useRef(false);
  confirmOpenRef.current = confirmState !== null;

  const executeSafeQuit = useCallback(async () => {
    setQuitting(true);
    try {
      await invokeDesktopSafeQuit();
    } finally {
      setQuitting(false);
      setConfirmState(null);
      inFlightRef.current = false;
    }
  }, []);

  const handleRequestSafeQuit = useCallback(async () => {
    if (inFlightRef.current || confirmOpenRef.current) return;
    inFlightRef.current = true;
    setChecking(true);
    let status: DesktopRuntimeStatus;
    try {
      status = await fetchDesktopStatus(token);
    } catch (caught: unknown) {
      const errorMessage = caught instanceof Error ? caught.message : "未知错误";
      setChecking(false);
      inFlightRef.current = false;
      setConfirmState({ kind: "status_error", errorMessage });
      return;
    }
    setChecking(false);
    if (status.active_jobs_count > 0) {
      inFlightRef.current = false;
      setConfirmState({ kind: "active_jobs", status });
      return;
    }
    await executeSafeQuit();
  }, [token, executeSafeQuit]);

  const handleConfirmQuit = useCallback(() => {
    if (inFlightRef.current) return;
    inFlightRef.current = true;
    void executeSafeQuit();
  }, [executeSafeQuit]);

  const handleCancel = useCallback(() => {
    if (quitting) return;
    setConfirmState(null);
  }, [quitting]);

  useEffect(() => {
    if (!desktopInfo) return;
    return listenDesktopQuitRequest(() => {
      void handleRequestSafeQuit();
    });
  }, [desktopInfo, handleRequestSafeQuit]);

  useEffect(() => {
    if (!confirmState) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape" && !quitting) {
        setConfirmState(null);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [confirmState, quitting]);

  if (!desktopInfo) return null;

  return (
    <>
      <div className="banner" role="region" aria-label="桌面控制面状态">
        <div className="row-actions">
          <span className="badge ok">桌面版</span>
          <span className="small muted">{DEFAULT_R1_NOTICE}</span>
          <button type="button" onClick={() => void invokeDesktopOpenWorkspace()}>
            打开工作区
          </button>
          <button
            type="button"
            disabled={checking || quitting}
            onClick={() => void handleRequestSafeQuit()}
          >
            {checking ? "检查任务中…" : quitting ? "正在退出…" : "安全退出"}
          </button>
        </div>
      </div>
      {confirmState ? (
        <SafeQuitConfirmDialog
          state={confirmState}
          quitting={quitting}
          onCancel={handleCancel}
          onConfirm={handleConfirmQuit}
        />
      ) : null}
    </>
  );
}
