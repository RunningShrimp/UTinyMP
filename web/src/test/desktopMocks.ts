import type { TauriInternals } from "../lib/desktopBridge";

export type InvokeSpyFn = (cmd: string, args?: Record<string, unknown>) => Promise<unknown>;

type MutableDesktopWindow = Window & {
  __TAURI_INTERNALS__?: TauriInternals;
};

/** 将严格类型化的 mock spy 挂载到 window.__TAURI_INTERNALS__.invoke，并在无参数时省略尾随 undefined。 */
export function attachInvokeSpy(spy: InvokeSpyFn): void {
  const invoke: TauriInternals["invoke"] = async <T,>(
    cmd: string,
    args?: Record<string, unknown>,
  ): Promise<T> => (await (args === undefined ? spy(cmd) : spy(cmd, args))) as T;
  (window as MutableDesktopWindow).__TAURI_INTERNALS__ = { invoke };
}
