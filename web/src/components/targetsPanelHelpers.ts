/** 算力与云卡面板纯逻辑类型、常量与无 React 辅助函数（从 TargetsPanel.tsx 拆分）。 */

import type {
  DeployResult,
  RuntimePlanResponse,
  Target,
  TargetStatus,
  TargetsOverview,
} from "../lib/api";
import { planBadgeTone } from "../lib/domain_ui";
import { validateAlias, validatePort } from "../lib/validation";

export type TargetFormState = {
  alias: string;
  host: string;
  user: string;
  port: string;
  key: string;
};

export type FailureSource = "test" | "bootstrap" | "status" | "deploy" | "runtime-plan";

export type HostKeyAlertState = {
  alias: string;
  kind: "host_key_unconfirmed" | "host_key_mismatch";
  detail: string;
  hint: string | null;
  source: FailureSource;
};

export type DeployConfirmState = {
  alias: string;
  runningJobs: number | null;
  detail: string;
  hint: string | null;
};

export type BannerState = {
  kind: "ok" | "error" | "info";
  text: string;
};

export type AuthMode = "password" | "key";

export type BootstrapState = {
  alias: string | null;
  authMode: AuthMode;
  password: string;
  showPassword: boolean;
  acceptNewChecked: boolean;
};

export type RuntimeAliasSelection = {
  targets: readonly Target[];
  selectedRuntimeAlias: string | null;
  probeAlias: string | null;
  selectedStatusAlias: string | null;
};

export const EMPTY_OVERVIEW: TargetsOverview = { targets: [], count: 0, localBuild: null };

export function emptyTargetForm(): TargetFormState {
  return { alias: "", host: "", user: "root", port: "22", key: "" };
}

export function emptyBootstrap(alias: string | null = null): BootstrapState {
  return {
    alias,
    authMode: "password",
    password: "",
    showPassword: false,
    acceptNewChecked: false,
  };
}

export function suggestAliasFromHost(host: string): string {
  const firstLabel = host.trim().split(".")[0] ?? "";
  const cleaned = firstLabel.replace(/[^A-Za-z0-9._-]+/g, "-").replace(/^[._-]+/, "");
  const candidate = cleaned.slice(0, 32);
  return validateAlias(candidate) ?? "gpu-node";
}

export function omitAliasKey<T>(map: Record<string, T>, alias: string): Record<string, T> {
  if (!Object.prototype.hasOwnProperty.call(map, alias)) return map;
  const next = { ...map };
  delete next[alias];
  return next;
}

export function buildAddPayload(
  form: TargetFormState,
): { alias: string; host: string; user: string; port: number; key?: string } | { error: string } {
  const alias = validateAlias(form.alias);
  if (!alias) return { error: "别名仅支持字母或数字开头，长度 1-32，可含 ._-。" };
  const host = form.host.trim();
  if (!host) return { error: "请填写主机地址或 IP。" };
  const user = form.user.trim();
  if (!user) return { error: "请填写 SSH 用户名。" };
  const port = validatePort(form.port);
  if (port === null) return { error: "端口必须是 1 到 65535 之间的整数。" };
  const trimmedKey = form.key.trim();
  return trimmedKey ? { alias, host, user, port, key: trimmedKey } : { alias, host, user, port };
}

export function formatDeployMessage(alias: string, result: DeployResult): string {
  const extras = [
    result.pid ? `pid=${result.pid}` : "",
    result.port ? `port=${result.port}` : "",
    result.unit ? `unit=${result.unit}` : "",
  ].filter(Boolean);
  const suffix = extras.length > 0 ? ` · ${extras.join(" · ")}` : "";
  return `${alias}：${result.status}（${result.action}）${suffix}`;
}

export function formatStatusLine(status: TargetStatus): string {
  if (status.running) {
    return `运行中 · pid=${status.pid} · port=${status.port} · v${status.version ?? "?"}`;
  }
  return status.installed ? "已安装但未运行" : "尚未安装 agent";
}

export function formatRuntimeEnvSummary(response: RuntimePlanResponse): string {
  const { environment } = response;
  const parts: string[] = [environment.os_name || "未知", environment.arch];
  if (environment.cuda_max_version) parts.push(`CUDA ${environment.cuda_max_version}`);
  if (environment.gpu_name) parts.push(environment.gpu_name);
  return parts.join(" · ");
}

export function runtimeBadgeClass(plan: RuntimePlanResponse["plan"]): string {
  const tone = planBadgeTone(plan);
  if (tone === "ok") return "cloud-m3b-badge cloud-m3b-badge-ok";
  if (tone === "warn") return "cloud-m3b-badge cloud-m3b-badge-warn";
  return "cloud-m3b-badge cloud-m3b-badge-muted";
}

export function resolveActiveRuntimeAlias(input: RuntimeAliasSelection): string | null {
  const { targets, selectedRuntimeAlias, probeAlias, selectedStatusAlias } = input;
  if (selectedRuntimeAlias && targets.some((item) => item.alias === selectedRuntimeAlias)) {
    return selectedRuntimeAlias;
  }
  if (probeAlias && targets.some((item) => item.alias === probeAlias)) {
    return probeAlias;
  }
  if (selectedStatusAlias && targets.some((item) => item.alias === selectedStatusAlias)) {
    return selectedStatusAlias;
  }
  return targets[0]?.alias ?? null;
}
