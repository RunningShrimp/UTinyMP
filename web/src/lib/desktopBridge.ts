import { asObject, normalizeLoopbackOrigin, readString } from "./api/client";

export type DesktopInitGlobal = {
  version: string;
  workspaceDir: string;
  apiBase?: string;
  consumeToken: () => string | null;
};

export type TauriInternals = {
  invoke: <T>(cmd: string, args?: Record<string, unknown>) => Promise<T>;
};

export type DesktopBootstrap = {
  version: string;
  workspaceDir: string;
  token: string;
  apiBase: string;
};

type DesktopWindow = Window & {
  __FTFLOW_DESKTOP__?: DesktopInitGlobal;
  __TAURI_INTERNALS__?: TauriInternals;
};

function getDesktopWindow(): DesktopWindow | null {
  if (typeof window === "undefined") return null;
  return window as DesktopWindow;
}

function sanitizeApiBase(raw: string | null | undefined): string {
  if (!raw) return "";
  try {
    return normalizeLoopbackOrigin(raw);
  } catch {
    // 非法或非回环 origin 一律丢弃，回退同源相对路径，避免请求外泄。
    return "";
  }
}

/** 检测当前页面是否运行于 M4-B 桌面壳环境中。 */
export function isDesktopShell(): boolean {
  const win = getDesktopWindow();
  if (!win) return false;
  return Boolean(win.__FTFLOW_DESKTOP__ || win.__TAURI_INTERNALS__);
}

function readGlobalBootstrap(win: DesktopWindow): DesktopBootstrap | null {
  const bridge = win.__FTFLOW_DESKTOP__;
  if (!bridge || typeof bridge.consumeToken !== "function") return null;
  const rawToken = bridge.consumeToken();
  const token = typeof rawToken === "string" ? rawToken.trim() : "";
  if (!token) return null;
  return {
    version: typeof bridge.version === "string" ? bridge.version : "",
    workspaceDir: typeof bridge.workspaceDir === "string" ? bridge.workspaceDir : "",
    token,
    apiBase: sanitizeApiBase(bridge.apiBase),
  };
}

async function readTauriBootstrap(win: DesktopWindow): Promise<DesktopBootstrap | null> {
  const invoke = win.__TAURI_INTERNALS__?.invoke;
  if (typeof invoke !== "function") return null;
  let payload: unknown;
  try {
    payload = await invoke<unknown>("desktop_bootstrap");
  } catch {
    return null;
  }
  const obj = asObject(payload);
  if (!obj) return null;
  const token = (readString(obj, "token") ?? "").trim();
  if (!token) return null;
  const workspaceDir =
    readString(obj, "workspaceDir") ?? readString(obj, "workspace_dir") ?? "";
  const apiBaseRaw = readString(obj, "apiBase") ?? readString(obj, "api_base") ?? "";
  return {
    version: readString(obj, "version") ?? "",
    workspaceDir,
    token,
    apiBase: sanitizeApiBase(apiBaseRaw),
  };
}

/** 一次性消费桌面壳引导令牌；仅返回内存对象，不写入任何浏览器存储。 */
export async function consumeDesktopBootstrap(): Promise<DesktopBootstrap | null> {
  const win = getDesktopWindow();
  if (!win) return null;
  const fromGlobal = readGlobalBootstrap(win);
  if (fromGlobal) return fromGlobal;
  return readTauriBootstrap(win);
}

/** 请求桌面壳打开当前工作区目录；浏览器模式或缺少 IPC 时安全返回 false。 */
export async function invokeDesktopOpenWorkspace(): Promise<boolean> {
  const invoke = getDesktopWindow()?.__TAURI_INTERNALS__?.invoke;
  if (typeof invoke !== "function") return false;
  try {
    await invoke<void>("desktop_open_workspace");
    return true;
  } catch {
    return false;
  }
}

/** 请求桌面壳安全退出（R1：仅停止控制面窗口，不影响后台训练/评测任务）。 */
export async function invokeDesktopSafeQuit(): Promise<boolean> {
  const invoke = getDesktopWindow()?.__TAURI_INTERNALS__?.invoke;
  if (typeof invoke !== "function") return false;
  try {
    await invoke<unknown>("desktop_safe_quit");
    return true;
  } catch {
    return false;
  }
}
