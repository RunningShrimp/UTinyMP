import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  DESKTOP_QUIT_REQUEST_EVENT,
  type DesktopBootstrap,
  type TauriInternals,
} from "../lib/desktopBridge";
import { DesktopShellControls } from "./DesktopShellControls";

type MutableDesktopWindow = Window & {
  __TAURI_INTERNALS__?: TauriInternals;
};

const SAMPLE_INFO: DesktopBootstrap = {
  version: "0.1.0",
  workspaceDir: "/tmp/desk-ws",
  token: "desk-tok-1",
  apiBase: "",
};

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json" },
  });
}

type InvokeSpyFn = (cmd: string, args?: Record<string, unknown>) => Promise<unknown>;

function attachInvokeSpy(spy: InvokeSpyFn): void {
  const invoke: TauriInternals["invoke"] = async <T,>(
    cmd: string,
    args?: Record<string, unknown>,
  ): Promise<T> => (await (args === undefined ? spy(cmd) : spy(cmd, args))) as T;
  (window as MutableDesktopWindow).__TAURI_INTERNALS__ = { invoke };
}

function installTauriInvoke() {
  const spy = vi.fn<InvokeSpyFn>(async () => undefined);
  attachInvokeSpy(spy);
  return spy;
}

afterEach(() => {
  delete (window as MutableDesktopWindow).__TAURI_INTERNALS__;
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("DesktopShellControls", () => {
  it("renders nothing when desktopInfo is null", () => {
    const { container } = render(<DesktopShellControls desktopInfo={null} token="" />);
    expect(container.firstChild).toBeNull();
  });

  it("opens workspace on click and quits directly when active_jobs_count is 0", async () => {
    const invoke = installTauriInvoke();
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        jsonResponse({
          ok: true,
          version: "0.1.0",
          active_jobs_count: 0,
          active_jobs: [],
          r1_safe_quit: true,
          r1_notice: "R1 safe",
        }),
      ),
    );

    render(<DesktopShellControls desktopInfo={SAMPLE_INFO} token="desk-tok-1" />);

    fireEvent.click(screen.getByRole("button", { name: "打开工作区" }));
    await waitFor(() => {
      expect(invoke).toHaveBeenCalledWith("desktop_open_workspace");
    });

    fireEvent.click(screen.getByRole("button", { name: "安全退出" }));
    await waitFor(() => {
      expect(invoke).toHaveBeenCalledWith("desktop_safe_quit");
    });
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("opens R1 confirmation modal when active jobs exist, cancels via button or Escape, and confirms quit", async () => {
    const invoke = installTauriInvoke();
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        jsonResponse({
          ok: true,
          version: "0.1.0",
          active_jobs_count: 2,
          active_jobs: [
            { id: "job-1", project: "alpha", kind: "train", status: "running" },
            { id: "job-2", project: "beta", kind: "eval", status: "lost" },
          ],
          r1_safe_quit: true,
          r1_notice: "后台训练任务将继续运行（R1）",
        }),
      ),
    );

    render(<DesktopShellControls desktopInfo={SAMPLE_INFO} token="desk-tok-1" />);

    fireEvent.click(screen.getByRole("button", { name: "安全退出" }));
    const dialog = await screen.findByRole("dialog", { name: "确认安全退出桌面控制面" });
    expect(dialog).toHaveAttribute("aria-modal", "true");
    expect(dialog).toHaveTextContent("2");
    expect(within(dialog).getByText("alpha")).toBeVisible();
    expect(within(dialog).getByText("train")).toBeVisible();
    expect(within(dialog).getByText("running")).toBeVisible();
    expect(within(dialog).getByText("job-1")).toBeVisible();
    expect(within(dialog).getByText("beta")).toBeVisible();
    expect(within(dialog).getByText("job-2")).toBeVisible();
    expect(within(dialog).getByText("后台训练任务将继续运行（R1）")).toBeVisible();
    expect(invoke).not.toHaveBeenCalled();

    // Cancel via button closes dialog without quitting.
    fireEvent.click(within(dialog).getByRole("button", { name: "取消" }));
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(invoke).not.toHaveBeenCalled();

    // Tray quit event opens the same dialog; Escape closes without quitting.
    window.dispatchEvent(new CustomEvent(DESKTOP_QUIT_REQUEST_EVENT));
    const dialog2 = await screen.findByRole("dialog", { name: "确认安全退出桌面控制面" });
    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(invoke).not.toHaveBeenCalled();
    expect(dialog2).not.toBeInTheDocument();

    // Confirm triggers desktop_safe_quit.
    window.dispatchEvent(new CustomEvent(DESKTOP_QUIT_REQUEST_EVENT));
    const dialog3 = await screen.findByRole("dialog", { name: "确认安全退出桌面控制面" });
    fireEvent.click(
      within(dialog3).getByRole("button", { name: "确认安全退出（不中断训练）" }),
    );
    await waitFor(() => {
      expect(invoke).toHaveBeenCalledWith("desktop_safe_quit");
    });
  });

  it("opens fail-safe warning modal when status fetch fails and allows cancel or forced safe quit", async () => {
    const invoke = installTauriInvoke();
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => jsonResponse({ detail: "unauthorized" }, 401)),
    );

    render(<DesktopShellControls desktopInfo={SAMPLE_INFO} token="expired-tok" />);
    fireEvent.click(screen.getByRole("button", { name: "安全退出" }));

    const dialog = await screen.findByRole("dialog", { name: "确认安全退出桌面控制面" });
    expect(dialog).toHaveTextContent("无法核实在跑后台任务数量");
    expect(dialog).toHaveTextContent("HTTP 401");
    expect(invoke).not.toHaveBeenCalled();

    fireEvent.click(within(dialog).getByRole("button", { name: "取消" }));
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(invoke).not.toHaveBeenCalled();

    fireEvent.click(screen.getByRole("button", { name: "安全退出" }));
    const dialog2 = await screen.findByRole("dialog", { name: "确认安全退出桌面控制面" });
    fireEvent.click(
      within(dialog2).getByRole("button", { name: "仍然安全退出（不中断训练）" }),
    );
    await waitFor(() => {
      expect(invoke).toHaveBeenCalledWith("desktop_safe_quit");
    });
  });

  it("closes modal on backdrop click and renders truncation summary when active_jobs_count exceeds list length", async () => {
    installTauriInvoke();
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        jsonResponse({
          ok: true,
          version: "0.1.0",
          active_jobs_count: 25,
          active_jobs: [{ id: "job-1", project: "alpha", kind: "train", status: "running" }],
          r1_safe_quit: true,
          r1_notice: "R1 keep running",
        }),
      ),
    );

    render(<DesktopShellControls desktopInfo={SAMPLE_INFO} token="desk-tok-1" />);
    fireEvent.click(screen.getByRole("button", { name: "安全退出" }));

    const dialog = await screen.findByRole("dialog", { name: "确认安全退出桌面控制面" });
    expect(within(dialog).getByRole("heading", { level: 2, name: "确认安全退出桌面控制面" })).toBeVisible();
    expect(dialog).toHaveTextContent("仅展示前 1 个任务，其余任务同样保持运行。");

    const backdrop = dialog.parentElement;
    expect(backdrop).not.toBeNull();
    fireEvent.click(backdrop!);
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("deduplicates concurrent safe-quit clicks and tray events into a single fetchDesktopStatus call", async () => {
    installTauriInvoke();
    let resolveStatus!: (res: Response) => void;
    const fetchSpy = vi.fn(
      () =>
        new Promise<Response>((resolve) => {
          resolveStatus = resolve;
        }),
    );
    vi.stubGlobal("fetch", fetchSpy);

    render(<DesktopShellControls desktopInfo={SAMPLE_INFO} token="desk-tok-1" />);
    const quitBtn = screen.getByRole("button", { name: "安全退出" });
    fireEvent.click(quitBtn);
    fireEvent.click(quitBtn);
    window.dispatchEvent(new CustomEvent(DESKTOP_QUIT_REQUEST_EVENT));

    expect(fetchSpy).toHaveBeenCalledTimes(1);
    resolveStatus(
      jsonResponse({
        ok: true,
        version: "0.1.0",
        active_jobs_count: 1,
        active_jobs: [{ id: "job-9", project: "gamma", kind: "train", status: "running" }],
        r1_safe_quit: true,
        r1_notice: "R1",
      }),
    );
    expect(await screen.findByRole("dialog", { name: "确认安全退出桌面控制面" })).toBeVisible();
  });

  it("keeps confirmation modal open with inline error when invokeDesktopSafeQuit returns false and supports retry or cancel", async () => {
    const invoke = vi
      .fn<InvokeSpyFn>()
      .mockRejectedValueOnce(new Error("ipc down"))
      .mockResolvedValueOnce(undefined);
    attachInvokeSpy(invoke);
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        jsonResponse({
          ok: true,
          version: "0.1.0",
          active_jobs_count: 1,
          active_jobs: [{ id: "job-x", project: "proj", kind: "train", status: "running" }],
          r1_safe_quit: true,
          r1_notice: "R1",
        }),
      ),
    );

    render(<DesktopShellControls desktopInfo={SAMPLE_INFO} token="desk-tok-1" />);
    fireEvent.click(screen.getByRole("button", { name: "安全退出" }));
    const dialog = await screen.findByRole("dialog", { name: "确认安全退出桌面控制面" });
    const confirmBtn = within(dialog).getByRole("button", { name: "确认安全退出（不中断训练）" });

    fireEvent.click(confirmBtn);
    expect(await within(dialog).findByRole("alert")).toHaveTextContent(
      "未能触发桌面壳安全退出，请重试或通过系统托盘退出。",
    );
    expect(within(dialog).getByRole("button", { name: "取消" })).toBeEnabled();

    fireEvent.click(confirmBtn);
    await waitFor(() => {
      expect(screen.queryByRole("dialog")).toBeNull();
    });
    expect(invoke).toHaveBeenCalledTimes(2);
  });

  it("opens fail-safe quit modal on tray event when isDesktopShell() is true even if desktopInfo is null", async () => {
    const invoke = installTauriInvoke();
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => jsonResponse({ detail: "missing token" }, 401)),
    );

    render(<DesktopShellControls desktopInfo={null} token="" />);
    expect(screen.queryByRole("region", { name: "桌面控制面状态" })).toBeNull();

    window.dispatchEvent(new CustomEvent(DESKTOP_QUIT_REQUEST_EVENT));
    const dialog = await screen.findByRole("dialog", { name: "确认安全退出桌面控制面" });
    expect(dialog).toHaveTextContent("无法核实在跑后台任务数量");

    fireEvent.click(within(dialog).getByRole("button", { name: "仍然安全退出（不中断训练）" }));
    await waitFor(() => {
      expect(invoke).toHaveBeenCalledWith("desktop_safe_quit");
    });
  });

  it("opens fail-safe confirmation modal with inline error when direct 0-job quit IPC rejects, and supports retry", async () => {
    const invoke = vi
      .fn<InvokeSpyFn>()
      .mockRejectedValueOnce(new Error("ipc down"))
      .mockResolvedValueOnce(undefined);
    attachInvokeSpy(invoke);
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        jsonResponse({
          ok: true,
          version: "0.1.0",
          active_jobs_count: 0,
          active_jobs: [],
          r1_safe_quit: true,
          r1_notice: "R1 safe",
        }),
      ),
    );

    render(<DesktopShellControls desktopInfo={SAMPLE_INFO} token="desk-tok-1" />);
    fireEvent.click(screen.getByRole("button", { name: "安全退出" }));

    const dialog = await screen.findByRole("dialog", { name: "确认安全退出桌面控制面" });
    expect(dialog).toHaveTextContent("当前检测到 0 个后台任务正在运行。");
    expect(await within(dialog).findByRole("alert")).toHaveTextContent(
      "未能触发桌面壳安全退出，请重试或通过系统托盘退出。",
    );
    expect(within(dialog).getByRole("button", { name: "取消" })).toBeEnabled();

    fireEvent.click(within(dialog).getByRole("button", { name: "确认安全退出（不中断训练）" }));
    await waitFor(() => {
      expect(screen.queryByRole("dialog")).toBeNull();
    });
    expect(invoke).toHaveBeenCalledTimes(2);
    expect(invoke).toHaveBeenCalledWith("desktop_safe_quit");
  });
});
