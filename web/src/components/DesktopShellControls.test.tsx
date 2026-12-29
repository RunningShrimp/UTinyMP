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

function installTauriInvoke() {
  const invoke = vi.fn(async () => undefined);
  (window as MutableDesktopWindow).__TAURI_INTERNALS__ = { invoke };
  return invoke;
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
});
