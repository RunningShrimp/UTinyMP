/** M3-B 动态运行时方案纯逻辑助手：严格零 import、仅用 Node 22 可擦除 TS 语法。 */

export type ExecutionMode = "container" | "managed_venv" | "host";

export type RuntimeEngine = "podman" | "docker";

export type RuntimeBadgeTone = "ok" | "warn" | "muted";

export type CudaWheelLike = {
  cuda_tag?: string | null;
  torch_version?: string | null;
  torch_index_url?: string | null;
  install_flash_attn?: boolean | null;
  attention_backend?: string | null;
};

export type ExecutionPlanLike = {
  mode: ExecutionMode;
  engine?: RuntimeEngine | null;
  image?: string | null;
  cuda_wheel?: CudaWheelLike | null;
  python_executable?: string | null;
  needs_venv_bootstrap?: boolean | null;
  fallback_used?: boolean | null;
  reasons?: string[] | null;
};

function trimmedText(value: string | null | undefined): string {
  return typeof value === "string" ? value.trim() : "";
}

/** 将执行模式与容器引擎映射为紧凑徽章文案。 */
export function formatExecutionModeBadge(plan: ExecutionPlanLike): string {
  if (plan.mode === "container") {
    if (plan.engine === "docker") return "Docker";
    if (plan.engine === "podman") return "Podman";
    return "容器模式";
  }
  if (plan.mode === "managed_venv") return "托管隔离 venv";
  return "本机宿主";
}

/** 格式化 CUDA wheel 与注意力后端摘要，无 CUDA 标签时返回占位文案。 */
export function formatCudaWheelSummary(wheel: CudaWheelLike | null | undefined): string {
  const cudaTag = trimmedText(wheel?.cuda_tag);
  if (!cudaTag) return "无 CUDA 需求";
  const parts: string[] = [`CUDA ${cudaTag}`];
  const torchVersion = trimmedText(wheel?.torch_version);
  if (torchVersion) parts.push(`PyTorch ${torchVersion}`);
  const attentionBackend = trimmedText(wheel?.attention_backend);
  if (attentionBackend) parts.push(attentionBackend);
  return parts.join(" · ");
}

/** 仅当使用受管 venv 且尚未完成引导时提示首次安装耗时。 */
export function shouldShowBootstrapNotice(plan: ExecutionPlanLike): boolean {
  return plan.mode === "managed_venv" && plan.needs_venv_bootstrap === true;
}

/** 去除规划理由列表中的首尾空白与空项。 */
export function formatPlanReasons(reasons: ReadonlyArray<string> | null | undefined): string[] {
  if (!reasons) return [];
  const cleaned: string[] = [];
  for (const item of reasons) {
    if (typeof item !== "string") continue;
    const text = item.trim();
    if (text) cleaned.push(text);
  }
  return cleaned;
}

/** 根据执行模式、回退与首次引导标志计算徽章语义色调。 */
export function planBadgeTone(plan: ExecutionPlanLike): RuntimeBadgeTone {
  if (plan.fallback_used === true || plan.needs_venv_bootstrap === true) {
    return "warn";
  }
  if (plan.mode === "container" || plan.mode === "managed_venv") {
    return "ok";
  }
  return "muted";
}
