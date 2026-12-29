import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, type LlamaCppStatus } from "../lib/api";
import { LlamaCppConfirmModal } from "./LlamaCppConfirmModal";

function makeStatus(overrides?: Partial<LlamaCppStatus>): LlamaCppStatus {
  return {
    installed: false,
    convert_script: null,
    quantize_binary: null,
    gguf_python_available: true,
    platform_key: "linux-x86_64",
    pinned_tag: "b13801",
    manifest_verified: true,
    download_available: true,
    env_var: "FTFLOW_LLAMA_CPP_DIR",
    offline_hint: "",
    cache_dir: "/home/user/.cache/ftflow/llama.cpp/b13801",
    ...overrides,
  };
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json" },
  });
}

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("LlamaCppConfirmModal", () => {
  it("gates verified b13801 install behind checkbox, posts confirm with Idempotency-Key, and invokes onInstalled", async () => {
    const installedStatus = makeStatus({ installed: true });
    let capturedUrl = "";
    let capturedMethod = "";
    let capturedBody = "";
    let capturedIdemKey = "";
    let capturedAuth = "";

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
        capturedUrl = typeof input === "string" ? input : input.toString();
        capturedMethod = (init?.method ?? "GET").toUpperCase();
        capturedBody = typeof init?.body === "string" ? init.body : "";
        const headers = new Headers(init?.headers);
        capturedIdemKey = headers.get("Idempotency-Key") ?? "";
        capturedAuth = headers.get("Authorization") ?? "";
        return jsonResponse({ ok: true, installed: true, status: installedStatus });
      }),
    );

    const onClose = vi.fn();
    const onInstalled = vi.fn();
    render(
      <LlamaCppConfirmModal
        status={makeStatus()}
        token="tok-llama"
        onClose={onClose}
        onInstalled={onInstalled}
      />,
    );

    const dialog = screen.getByRole("dialog", { name: "llama.cpp 转换工具状态与配置" });
    expect(within(dialog).getByText("b13801")).toBeVisible();
    expect(within(dialog).getByText("已核验")).toBeVisible();

    const installBtn = within(dialog).getByRole("button", { name: "确认下载并安装" });
    expect(installBtn).toBeDisabled();

    const checkbox = within(dialog).getByRole("checkbox");
    fireEvent.click(checkbox);
    expect(installBtn).toBeEnabled();

    fireEvent.click(installBtn);
    await waitFor(() => {
      expect(onInstalled).toHaveBeenCalledWith(installedStatus);
    });
    expect(capturedMethod).toBe("POST");
    expect(capturedUrl).toBe("/api/llama-cpp/install");
    expect(capturedAuth).toBe("Bearer tok-llama");
    expect(capturedIdemKey.length).toBeGreaterThan(0);
    expect(JSON.parse(capturedBody)).toEqual({ confirm: true });
    expect(onClose).not.toHaveBeenCalled();
  });

  it("displays error banner and calls onAuthError when install returns 401", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => jsonResponse({ detail: "未授权" }, 401)),
    );

    const onAuthError = vi.fn();
    const onInstalled = vi.fn();
    render(
      <LlamaCppConfirmModal
        status={makeStatus()}
        token="bad-tok"
        onClose={vi.fn()}
        onInstalled={onInstalled}
        onAuthError={onAuthError}
      />,
    );

    fireEvent.click(screen.getByRole("checkbox"));
    fireEvent.click(screen.getByRole("button", { name: "确认下载并安装" }));

    await waitFor(() => {
      expect(screen.getByText(/安装 llama\.cpp 失败：401 未授权/)).toBeVisible();
    });
    expect(onInstalled).not.toHaveBeenCalled();
    expect(onAuthError).toHaveBeenCalledTimes(1);
    expect(onAuthError.mock.calls[0]?.[0]).toBeInstanceOf(ApiError);
    expect((onAuthError.mock.calls[0]?.[0] as ApiError).status).toBe(401);
  });

  it("disables online install and shows FTFLOW_LLAMA_CPP_DIR guidance with copy command when unverified", async () => {
    const writeText = vi.fn(async () => undefined);
    Object.defineProperty(navigator, "clipboard", {
      value: { writeText },
      configurable: true,
    });

    const onClose = vi.fn();
    render(
      <LlamaCppConfirmModal
        status={makeStatus({
          manifest_verified: false,
          download_available: false,
        })}
        token="tok-llama"
        onClose={onClose}
        onInstalled={vi.fn()}
      />,
    );

    const alert = screen.getByRole("alert");
    expect(alert).toHaveTextContent("FTFLOW_LLAMA_CPP_DIR");
    expect(alert).toHaveTextContent("SHA-256");

    const disabledBtn = screen.getByRole("button", {
      name: "在线安装暂不可用（清单未核验）",
    });
    expect(disabledBtn).toBeDisabled();
    expect(screen.queryByRole("checkbox")).toBeNull();

    fireEvent.click(screen.getByRole("button", { name: "复制示例命令" }));
    await waitFor(() => {
      expect(writeText).toHaveBeenCalledWith(
        expect.stringContaining("export FTFLOW_LLAMA_CPP_DIR="),
      );
    });
    expect(await screen.findByText("已复制离线环境变量示例命令。")).toBeVisible();

    fireEvent.keyDown(window, { key: "Escape" });
    expect(onClose).toHaveBeenCalledTimes(1);
  });
});
