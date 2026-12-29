import {
  asObject,
  authHeaders,
  normalizeLoopbackOrigin,
  readFinite,
  readString,
  resolveApiUrl,
} from "./api/client";

export const DESKTOP_QUIT_REQUEST_EVENT = "ftflow:desktop-quit-request";
export const DEFAULT_R1_NOTICE =
  "退出桌面窗口仅关闭本地 Web 控制面，后台正在运行的训练/评测任务不受影响（R1）。";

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

export type DesktopActiveJob = {
  id: string;
  project: string;
  kind: string;
  status: string;
};

export type DesktopRuntimeStatus = {
  ok: boolean;
  version: string;
  active_jobs_count: number;
  active_jobs: DesktopActiveJob[];
  r1_safe_quit: boolean;
  r1_notice: string;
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

function parseDesktopActiveJob(raw: unknown): DesktopActiveJob | null {
  const obj = asObject(raw);
  if (!obj) return null;
  const id = readString(obj, "id");
  const project = readString(obj, "project");
  const kind = readString(obj, "kind");
  const status = readString(obj, "status");
  if (!id || !project || !kind || !status) return null;
  return { id, project, kind, status };
}

/** 读取桌面控制面实时状态（GET /api/desktop/status），严格校验载荷结构。 */
export async function fetchDesktopStatus(token: string): Promise<DesktopRuntimeStatus> {
  const trimmedToken = token.trim();
  const response = await fetch(resolveApiUrl("/api/desktop/status"), {
    method: "GET",
    headers: authHeaders(trimmedToken),
  });
  if (!response.ok) {
    throw new Error(`查询桌面控制面状态失败（HTTP ${response.status}）`);
  }
  const raw: unknown = await response.json();
  const obj = asObject(raw);
  if (!obj || typeof obj.ok !== "boolean") {
    throw new Error("桌面控制面状态响应不合法");
  }
  const count = readFinite(obj, "active_jobs_count");
  if (count === null || !Number.isInteger(count) || count < 0) {
    throw new Error("桌面控制面 active_jobs_count 不合法");
  }
  if (obj.active_jobs !== undefined && !Array.isArray(obj.active_jobs)) {
    throw new Error("桌面控制面 active_jobs 字段不合法");
  }
  const activeJobs = (obj.active_jobs ?? [])
    .map(parseDesktopActiveJob)
    .filter((item): item is DesktopActiveJob => item !== null);
  const notice = (readString(obj, "r1_notice") ?? "").trim() || DEFAULT_R1_NOTICE;
  return {
    ok: obj.ok,
    version: readString(obj, "version") ?? "",
    active_jobs_count: count,
    active_jobs: activeJobs,
    r1_safe_quit: typeof obj.r1_safe_quit === "boolean" ? obj.r1_safe_quit : true,
    r1_notice: notice,
  };
}

/** 订阅托盘发起的 R1 安全退出请求事件，返回取消订阅清理函数。 */
export function listenDesktopQuitRequest(onRequest: () => void): () => void {
  if (typeof window === "undefined") return () => {};
  const handler = () => {
    onRequest();
  };
  window.addEventListener(DESKTOP_QUIT_REQUEST_EVENT, handler);
  return () => {
    window.removeEventListener(DESKTOP_QUIT_REQUEST_EVENT, handler);
  };
}
