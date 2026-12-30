import { createElement, StrictMode } from "react";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import App from "../App";
import { TOKEN_KEY } from "../app/appHelpers";
import { uploadConversationData } from "./api/chat";
import { resolveApiUrl, setApiOrigin } from "./api/client";
import { uploadDataFile } from "./api/data";
import { parseProjectDocument } from "./api/v2_data";
import {
  consumeDesktopBootstrap,
  DEFAULT_R1_NOTICE,
  DESKTOP_QUIT_REQUEST_EVENT,
  fetchDesktopStatus,
  invokeDesktopOpenWorkspace,
  invokeDesktopSafeQuit,
  isDesktopShell,
  listenDesktopQuitRequest,
  type DesktopInitGlobal,
  type TauriInternals,
} from "./desktopBridge";
import { openSseStream } from "./sse";

type MutableDesktopWindow = Window & {
  __FTFLOW_DESKTOP__?: DesktopInitGlobal;
  __TAURI_INTERNALS__?: TauriInternals;
};

type InvokeSpyFn = (cmd: string, args?: Record<string, unknown>) => Promise<unknown>;

function attachInvokeSpy(spy: InvokeSpyFn): void {
  const invoke: TauriInternals["invoke"] = async <T,>(
    cmd: string,
    args?: Record<string, unknown>,
  ): Promise<T> => (await (args === undefined ? spy(cmd) : spy(cmd, args))) as T;
  (window as MutableDesktopWindow).__TAURI_INTERNALS__ = { invoke };
}

function clearDesktopGlobals(): void {
  const win = window as MutableDesktopWindow;
  delete win.__FTFLOW_DESKTOP__;
  delete win.__TAURI_INTERNALS__;
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json" },
  });
}

afterEach(() => {
  clearDesktopGlobals();
  setApiOrigin("");
  window.localStorage.clear();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("setApiOrigin / resolveApiUrl", () => {
  it("preserves relative paths when origin is empty and resolves loopback IPv4/localhost/IPv6", () => {
    setApiOrigin("");
    expect(resolveApiUrl("/api/health")).toBe("/api/health");

    setApiOrigin("http://127.0.0.1:18080");
    expect(resolveApiUrl("/api/health")).toBe("http://127.0.0.1:18080/api/health");
    expect(resolveApiUrl("//evil.example/api")).toBe("//evil.example/api");
    expect(resolveApiUrl("http://127.0.0.1:9999/api/x")).toBe("http://127.0.0.1:9999/api/x");

    setApiOrigin("http://localhost:8000/");
    expect(resolveApiUrl("/api/projects")).toBe("http://localhost:8000/api/projects");

    setApiOrigin("http://[::1]:19090");
    expect(resolveApiUrl("/api/desktop/status")).toBe("http://[::1]:19090/api/desktop/status");

    setApiOrigin("");
    expect(resolveApiUrl("/api/health")).toBe("/api/health");
  });

  it("rejects non-loopback, https, missing/invalid port, credentials, path, query, hash, and whitespace", () => {
    const invalidOrigins = [
      "https://127.0.0.1:18080",
      "http://0.0.0.0:18080",
      "http://evil.example:18080",
      "http://127.0.0.1.evil.example:18080",
      "http://127.0.0.1",
      "http://127.0.0.1:0",
      "http://127.0.0.1:080",
      "http://127.0.0.1:00080",
      "http://127.0.0.1:65536",
      "http://user:pass@127.0.0.1:18080",
      "http://127.0.0.1:18080/api",
      "http://127.0.0.1:18080?x=1",
      "http://127.0.0.1:18080#frag",
      " http://127.0.0.1:18080",
      "http://127.0.0.1:18080\n",
      "not-a-url",
    ];
    for (const bad of invalidOrigins) {
      expect(() => setApiOrigin(bad), `should reject ${JSON.stringify(bad)}`).toThrow();
    }
    expect(resolveApiUrl("/api/health")).toBe("/api/health");
  });

  it("resolves relative /api SSE stream URLs with active desktop origin", async () => {
    setApiOrigin("http://127.0.0.1:18123");
    const fetchSpy = vi.fn<(input: RequestInfo | URL, init?: RequestInit) => Promise<Response>>(
      async () => new Response("", { status: 200 }),
    );
    vi.stubGlobal("fetch", fetchSpy);

    const handle = openSseStream({
      url: "/api/projects/demo/jobs/j1/events",
      onFrame: () => {},
    });
    await handle.done;

    expect(fetchSpy).toHaveBeenCalledTimes(1);
    expect(fetchSpy.mock.calls[0]?.[0]).toBe(
      "http://127.0.0.1:18123/api/projects/demo/jobs/j1/events",
    );
  });

  it("applies desktop origin override to direct upload fetch calls in v2_data, chat, and data", async () => {
    setApiOrigin("http://127.0.0.1:18555");
    const calls: string[] = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL): Promise<Response> => {
        const url = typeof input === "string" ? input : input.toString();
        calls.push(url);
        if (url.endsWith("/data/documents/parse")) {
          return jsonResponse({
            filename: "doc.md",
            format: "md",
            engine_used: "builtin",
            sections_count: 1,
            chunks_count: 1,
            group_count: 1,
            split_preview: {},
            preview_chunks: [],
            warnings: [],
          });
        }
        if (url.endsWith("/uploads")) {
          return jsonResponse({
            upload_id: "u1",
            staging_path: "uploads/u1.csv",
            filename: "sample.csv",
            size_bytes: 5,
            columns: [],
            preview_rows: [],
          });
        }
        return jsonResponse({
          upload_id: "u2",
          filename: "train.csv",
          size_bytes: 5,
          format: "csv",
          columns: [],
          preview_rows: [],
          suggested_mapping: {},
          sample_count: 0,
          sheets: [],
          selected_sheet: null,
        });
      }),
    );

    const file = new File(["hello"], "doc.md", { type: "text/markdown" });
    await parseProjectDocument("tok-1", "demo", file);
    await uploadConversationData("cid-1", "tok-1", file);
    await uploadDataFile("demo", "tok-1", file);

    expect(calls).toEqual([
      "http://127.0.0.1:18555/api/projects/demo/data/documents/parse",
      "http://127.0.0.1:18555/api/conversations/cid-1/uploads",
      "http://127.0.0.1:18555/api/projects/demo/data/upload",
    ]);
  });
});

describe("desktopBridge", () => {
  it("detects browser mode cleanly and returns false for desktop IPC helpers", async () => {
    expect(isDesktopShell()).toBe(false);
    expect(await consumeDesktopBootstrap()).toBeNull();
    expect(await invokeDesktopOpenWorkspace()).toBe(false);
    expect(await invokeDesktopSafeQuit()).toBe(false);
  });

  it("consumes __FTFLOW_DESKTOP__ token once and drops non-loopback apiBase", async () => {
    let consumed = false;
    const win = window as MutableDesktopWindow;
    win.__FTFLOW_DESKTOP__ = {
      version: "0.1.0",
      workspaceDir: "/tmp/ws",
      apiBase: "https://evil.example:9999",
      consumeToken: () => {
        if (consumed) return null;
        consumed = true;
        return "one-shot-token";
      },
    };

    expect(isDesktopShell()).toBe(true);
    const first = await consumeDesktopBootstrap();
    expect(first).toEqual({
      version: "0.1.0",
      workspaceDir: "/tmp/ws",
      token: "one-shot-token",
      apiBase: "",
    });
    expect(await consumeDesktopBootstrap()).toBeNull();
    expect(window.localStorage.getItem(TOKEN_KEY)).toBeNull();
  });

  it("falls back to Tauri IPC desktop_bootstrap (snake_case) and supports open/quit commands", async () => {
    const invoke = vi.fn<InvokeSpyFn>(async (cmd: string) => {
      if (cmd === "desktop_bootstrap") {
        return {
          version: "0.1.0",
          workspace_dir: "/home/user/ftflow-ws",
          api_base: "http://127.0.0.1:18888",
          token: "ipc-token-1",
        };
      }
      if (cmd === "desktop_open_workspace") return undefined;
      if (cmd === "desktop_safe_quit") return { ok: true };
      throw new Error(`Unexpected command: ${cmd}`);
    });
    attachInvokeSpy(invoke);

    expect(isDesktopShell()).toBe(true);
    const info = await consumeDesktopBootstrap();
    expect(info).toEqual({
      version: "0.1.0",
      workspaceDir: "/home/user/ftflow-ws",
      apiBase: "http://127.0.0.1:18888",
      token: "ipc-token-1",
    });
    expect(await invokeDesktopOpenWorkspace()).toBe(true);
    expect(await invokeDesktopSafeQuit()).toBe(true);
    expect(invoke).toHaveBeenCalledWith("desktop_bootstrap");
    expect(invoke).toHaveBeenCalledWith("desktop_open_workspace");
    expect(invoke).toHaveBeenCalledWith("desktop_safe_quit");
  });

  it("fetchDesktopStatus uses resolveApiUrl, Bearer header, validates payload, and rejects invalid/non-2xx", async () => {
    setApiOrigin("http://127.0.0.1:18777");
    let capturedUrl = "";
    let capturedAuth: string | null = null;
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
        capturedUrl = typeof input === "string" ? input : input.toString();
        capturedAuth = new Headers(init?.headers).get("Authorization");
        return jsonResponse({
          ok: true,
          version: "0.1.0",
          active_jobs_count: 1,
          active_jobs: [
            { id: "job-a", project: "demo", kind: "train", status: "running" },
            { id: 123 },
          ],
          r1_safe_quit: true,
          r1_notice: "   ",
        });
      }),
    );

    const status = await fetchDesktopStatus("  tok-abc  ");
    expect(capturedUrl).toBe("http://127.0.0.1:18777/api/desktop/status");
    expect(capturedAuth).toBe("Bearer tok-abc");
    expect(status.active_jobs_count).toBe(1);
    expect(status.active_jobs).toEqual([
      { id: "job-a", project: "demo", kind: "train", status: "running" },
    ]);
    expect(status.r1_notice).toBe(DEFAULT_R1_NOTICE);
    expect(status.r1_notice).toContain("R1");
    expect(status.r1_safe_quit).toBe(true);

    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        jsonResponse({ ok: true, active_jobs_count: 0, r1_safe_quit: false }),
      ),
    );
    expect((await fetchDesktopStatus("tok")).r1_safe_quit).toBe(false);

    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        jsonResponse({ ok: true, active_jobs_count: 0, r1_safe_quit: "false" }),
      ),
    );
    expect((await fetchDesktopStatus("tok")).r1_safe_quit).toBe(true);

    vi.stubGlobal(
      "fetch",
      vi.fn(async () => jsonResponse({ detail: "forbidden" }, 403)),
    );
    await expect(fetchDesktopStatus("tok")).rejects.toThrow("HTTP 403");

    vi.stubGlobal(
      "fetch",
      vi.fn(async () => jsonResponse({ ok: true, active_jobs_count: -1 })),
    );
    await expect(fetchDesktopStatus("tok")).rejects.toThrow("active_jobs_count");

    vi.stubGlobal(
      "fetch",
      vi.fn(async () => jsonResponse({ nope: true })),
    );
    await expect(fetchDesktopStatus("tok")).rejects.toThrow("响应不合法");

    expect(window.localStorage.getItem(TOKEN_KEY)).toBeNull();
  });

  it("listenDesktopQuitRequest dispatches event and stops firing after unsubscribe", () => {
    const handler = vi.fn();
    const unsubscribe = listenDesktopQuitRequest(handler);

    window.dispatchEvent(new CustomEvent(DESKTOP_QUIT_REQUEST_EVENT));
    expect(handler).toHaveBeenCalledTimes(1);

    unsubscribe();
    window.dispatchEvent(new CustomEvent(DESKTOP_QUIT_REQUEST_EVENT));
    expect(handler).toHaveBeenCalledTimes(1);
  });
});

describe("App desktop bootstrap integration", () => {
  it("hydrates desktop token in React state without persisting to localStorage and wires desktop actions", async () => {
    window.localStorage.setItem(TOKEN_KEY, "stale-browser-token");
    const recorded: Array<{ url: string; auth: string | null }> = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
        const url = typeof input === "string" ? input : input.toString();
        const headers = new Headers(init?.headers);
        recorded.push({ url, auth: headers.get("Authorization") });
        if (url.endsWith("/api/health")) {
          return jsonResponse({ ok: true, auth_required: true, version: "0.1.0" });
        }
        if (url.endsWith("/api/projects")) {
          return jsonResponse({ projects: [] });
        }
        if (url.endsWith("/api/targets")) {
          return jsonResponse({ targets: [] });
        }
        if (url.endsWith("/api/desktop/status")) {
          return jsonResponse({
            ok: true,
            version: "0.1.0",
            active_jobs_count: 0,
            active_jobs: [],
            r1_safe_quit: true,
            r1_notice: "R1 safe",
          });
        }
        return jsonResponse({});
      }),
    );

    const invoke = vi.fn<InvokeSpyFn>(async (cmd: string) => {
      if (cmd === "desktop_open_workspace" || cmd === "desktop_safe_quit") return undefined;
      return null;
    });
    let used = false;
    const win = window as MutableDesktopWindow;
    win.__FTFLOW_DESKTOP__ = {
      version: "0.1.0",
      workspaceDir: "/tmp/desk-ws",
      apiBase: "http://127.0.0.1:18999",
      consumeToken: () => {
        if (used) return null;
        used = true;
        return "desktop-session-secret";
      },
    };
    attachInvokeSpy(invoke);

    render(createElement(StrictMode, null, createElement(App)));

    const region = await screen.findByRole("region", { name: "桌面控制面状态" });
    expect(region).toHaveTextContent("桌面版");
    expect(region).toHaveTextContent("R1");

    await waitFor(() => {
      expect(recorded.length).toBeGreaterThanOrEqual(3);
    });
    for (const req of recorded) {
      expect(req.url.startsWith("http://127.0.0.1:18999/api/")).toBe(true);
      expect(req.auth).toBe("Bearer desktop-session-secret");
    }
    // 桌面引导令牌不得写入 localStorage（原有浏览器键也未被替换）。
    expect(window.localStorage.getItem(TOKEN_KEY)).toBe("stale-browser-token");

    // 桌面模式下手动修改会话令牌同样不得写入 localStorage。
    fireEvent.click(screen.getByRole("button", { name: "设置中心" }));
    const tokenInput = await screen.findByLabelText("当前会话访问令牌");
    fireEvent.change(tokenInput, { target: { value: "manual-desktop-token" } });
    fireEvent.click(screen.getByRole("button", { name: "应用令牌" }));
    await waitFor(() => {
      expect(recorded.some((req) => req.auth === "Bearer manual-desktop-token")).toBe(true);
    });
    expect(window.localStorage.getItem(TOKEN_KEY)).toBe("stale-browser-token");

    fireEvent.click(screen.getByRole("button", { name: "打开工作区" }));
    fireEvent.click(screen.getByRole("button", { name: "安全退出" }));
    expect(invoke).toHaveBeenCalledWith("desktop_open_workspace");
    await waitFor(() => {
      expect(invoke).toHaveBeenCalledWith("desktop_safe_quit");
    });
  });

  it("renders no desktop bar in standard browser mode", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL): Promise<Response> => {
        const url = typeof input === "string" ? input : input.toString();
        if (url.endsWith("/api/health")) {
          return jsonResponse({ ok: true, auth_required: false, version: "0.1.0" });
        }
        if (url.endsWith("/api/projects")) {
          return jsonResponse({ projects: [] });
        }
        if (url.endsWith("/api/targets")) {
          return jsonResponse({ targets: [] });
        }
        return jsonResponse({});
      }),
    );

    render(createElement(App));
    await waitFor(() => expect(globalThis.fetch).toHaveBeenCalled());
    expect(screen.queryByRole("region", { name: "桌面控制面状态" })).toBeNull();
  });
});
