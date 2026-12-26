/** M1a 前端修复的纯逻辑 helper：零依赖，方便 Node 直接跑自检脚本。 */

/** 将弹窗微调方式选项转为创建工程接口载荷；"auto" 映射为 null 交由后端自动探测。 */
export function toApiProjectMethod(
  method: "auto" | "lora" | "qlora" | "full",
): "lora" | "qlora" | "full" | null {
  return method === "auto" ? null : method;
}

/** 创建会话后若已落入终态，则需补拉详情以取回首轮服务端错误/结束消息。 */
export function shouldReloadCreatedConversation(
  state: string,
  terminalStates: ReadonlySet<string>,
): boolean {
  return terminalStates.has(state);
}

/**
 * 计算在线试聊刷新后的目标阶段：
 * - 后端运行且就绪 → running
 * - 后端运行未就绪 → starting
 * - 后端未运行：仅在静默刷新且当前处于 starting 时保持 starting（避免启动初期闪烁），
 *   手动刷新（silent=false）必须忠实落回 stopped。
 */
export function resolvePlaygroundPhase(
  current: "loading" | "stopped" | "starting" | "running",
  status: { running: boolean; ready: boolean },
  silent: boolean,
): "stopped" | "starting" | "running" {
  if (status.running && status.ready) return "running";
  if (status.running) return "starting";
  if (silent && current === "starting") return "starting";
  return "stopped";
}
