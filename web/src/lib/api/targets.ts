import type {
  CudaWheelLike,
  ExecutionMode,
  ExecutionPlanLike,
  RuntimeEngine,
  TargetHardwareLike,
} from "../format";
import {
  asObject,
  deleteJson,
  getJson,
  parseStringRecord,
  postJson,
  readArray,
  readNumber,
  readString,
  type JsonObject,
} from "./client";

// ---------------------------------------------------------------- 远程目标（M7 远程页 / M3-A 云卡向导）

export type ParsedSshCommand = {
  host: string;
  user: string;
  port: number;
  key: string | null;
};

export type TargetContainers = {
  podman: boolean;
  docker: boolean;
};

export type TargetHardwareSummary = TargetHardwareLike & {
  [key: string]: unknown;
};

export type TargetBootstrapResult = {
  alias: string;
  bootstrapped: boolean;
  fingerprint: string | null;
  cli: string | null;
};

export type TargetDeployOptions = {
  python: string | null;
  unit: string;
  force: boolean;
  confirmWithRunningJobs?: boolean;
};

export type Target = {
  alias: string;
  host: string;
  user: string;
  port: number;
  key: string | null;
  addedAt: string | null;
  version: string | null;
  unit: string | null;
  agentPort: number | null;
  hasKey?: boolean;
  hardware?: TargetHardwareSummary | null;
  drift?: boolean;
  localBuild?: string | null;
  build?: string | null;
};

export type TargetsOverview = {
  targets: Target[];
  count: number;
  localBuild: string | null;
};

export type TargetProbe = {
  alias: string;
  host: string;
  system: string;
  python: string;
  gpu: string | null;
  agentDirExists: boolean;
  checkedAt: string;
  containers?: TargetContainers;
  diskFreeGb?: number | null;
  hardware?: TargetHardwareSummary | null;
};

export type TargetStatus = {
  alias: string;
  running: boolean;
  installed: boolean;
  pid: number;
  port: number;
  version: string | null;
  unit: string | null;
  state: string | null;
  localBuild?: string | null;
  drift?: boolean;
  runningJobs?: number;
};

function parseTargetContainers(value: unknown): TargetContainers | undefined {
  const obj = asObject(value);
  if (!obj) return undefined;
  return {
    podman: obj.podman === true,
    docker: obj.docker === true,
  };
}

function parseTargetHardware(value: unknown): TargetHardwareSummary | null {
  const obj = asObject(value);
  if (!obj) return null;
  const ramTotalGb = readNumber(obj, "ram_total_gb") ?? readNumber(obj, "memory_gb");
  return {
    ...obj,
    accelerator: readString(obj, "accelerator"),
    gpu_name: readString(obj, "gpu_name"),
    vram_total_mib: readNumber(obj, "vram_total_mib"),
    cuda_version: readString(obj, "cuda_version"),
    arch: readString(obj, "arch"),
    stale: typeof obj.stale === "boolean" ? obj.stale : null,
    cpu_count: readNumber(obj, "cpu_count"),
    ram_total_gb: ramTotalGb,
  };
}

function parseTarget(value: unknown, overviewLocalBuild: string | null = null): Target | null {
  const obj = asObject(value);
  if (!obj) return null;
  const alias = readString(obj, "alias");
  const host = readString(obj, "host");
  if (!alias || !host) return null;
  return {
    alias,
    host,
    user: readString(obj, "user") ?? "",
    port: readNumber(obj, "port") ?? 22,
    key: readString(obj, "key"),
    addedAt: readString(obj, "added_at"),
    version: readString(obj, "version"),
    unit: readString(obj, "unit"),
    agentPort: readNumber(obj, "agent_port"),
    hasKey: obj.has_key === true || Boolean(readString(obj, "key")),
    hardware: parseTargetHardware(obj.hardware),
    drift: obj.drift === true,
    localBuild: readString(obj, "local_build") ?? overviewLocalBuild,
    build: readString(obj, "build"),
  };
}

export async function fetchTargetsOverview(token: string): Promise<TargetsOverview> {
  const body = await getJson("/targets", token);
  const obj = asObject(body);
  if (!obj) return { targets: [], count: 0, localBuild: null };
  const localBuild = readString(obj, "local_build");
  const targets = readArray(obj, "targets").flatMap((item) => {
    const target = parseTarget(item, localBuild);
    return target ? [target] : [];
  });
  return {
    targets,
    count: readNumber(obj, "count") ?? targets.length,
    localBuild,
  };
}

export async function fetchTargets(token: string): Promise<Target[]> {
  const overview = await fetchTargetsOverview(token);
  return overview.targets;
}

export async function addTarget(
  token: string,
  payload: { alias: string; host: string; user: string; port: number; key?: string | null },
): Promise<Target> {
  const body = await postJson("/targets", token, payload);
  const target = parseTarget(body);
  if (!target) throw new Error("登记响应不合法");
  return target;
}

export async function parseTargetSshCommand(
  token: string,
  command: string,
): Promise<ParsedSshCommand> {
  const body = await postJson("/targets/parse", token, { command });
  const obj = asObject(body);
  const host = obj ? readString(obj, "host") : null;
  if (!obj || !host) throw new Error("SSH 解析响应不合法");
  return {
    host,
    user: readString(obj, "user") ?? "",
    port: readNumber(obj, "port") ?? 22,
    key: readString(obj, "key"),
  };
}

export async function bootstrapTargetKey(
  token: string,
  alias: string,
  payload: { password: string; accept_new_host_key?: boolean },
): Promise<TargetBootstrapResult> {
  const body = await postJson(
    `/targets/${encodeURIComponent(alias)}/bootstrap-key`,
    token,
    {
      password: payload.password,
      accept_new_host_key: payload.accept_new_host_key === true,
    },
  );
  const obj = asObject(body);
  if (!obj) throw new Error("公钥引导响应不合法");
  return {
    alias: readString(obj, "alias") ?? alias,
    bootstrapped: obj.bootstrapped === true,
    fingerprint: readString(obj, "fingerprint"),
    cli: readString(obj, "cli"),
  };
}

export async function removeTarget(token: string, alias: string): Promise<void> {
  await deleteJson(`/targets/${encodeURIComponent(alias)}`, token);
}

export async function testTarget(
  token: string,
  alias: string,
  acceptNewHostKey = false,
): Promise<TargetProbe> {
  const body = await postJson(`/targets/${encodeURIComponent(alias)}/test`, token, {
    accept_new_host_key: acceptNewHostKey,
  });
  const obj = asObject(body);
  if (!obj) throw new Error("探测响应不合法");
  return {
    alias: readString(obj, "alias") ?? alias,
    host: readString(obj, "host") ?? "",
    system: readString(obj, "system") ?? "",
    python: readString(obj, "python") ?? "",
    gpu: readString(obj, "gpu"),
    agentDirExists: obj.agent_dir_exists === true,
    checkedAt: readString(obj, "checked_at") ?? "",
    containers: parseTargetContainers(obj.containers),
    diskFreeGb: readNumber(obj, "disk_free_gb"),
    hardware: parseTargetHardware(obj.hardware),
  };
}

export async function fetchTargetStatus(token: string, alias: string): Promise<TargetStatus> {
  const body = await getJson(`/targets/${encodeURIComponent(alias)}/status`, token);
  const obj = asObject(body);
  if (!obj) throw new Error("状态响应不合法");
  return {
    alias: readString(obj, "alias") ?? alias,
    running: obj.running === true,
    installed: obj.installed !== false,
    pid: readNumber(obj, "pid") ?? 0,
    port: readNumber(obj, "port") ?? 0,
    version: readString(obj, "version"),
    unit: readString(obj, "unit"),
    state: readString(obj, "state"),
    localBuild: readString(obj, "local_build"),
    drift: obj.drift === true,
    runningJobs: readNumber(obj, "running_jobs") ?? 0,
  };
}

export type DeployResult = {
  alias: string;
  status: string;
  action: string;
  pid: number | null;
  port: number | null;
  unit: string | null;
};

export async function deployTarget(
  token: string,
  alias: string,
  options: TargetDeployOptions,
): Promise<DeployResult> {
  const payload: JsonObject = {
    python: options.python,
    unit: options.unit,
    force: options.force,
  };
  if (options.confirmWithRunningJobs === true) {
    payload.confirm_with_running_jobs = true;
  }
  const body = await postJson(`/targets/${encodeURIComponent(alias)}/deploy`, token, payload);
  const obj = asObject(body);
  if (!obj) throw new Error("部署响应不合法");
  return {
    alias: readString(obj, "alias") ?? alias,
    status: readString(obj, "status") ?? "",
    action: readString(obj, "action") ?? "",
    pid: readNumber(obj, "pid"),
    port: readNumber(obj, "port"),
    unit: readString(obj, "unit"),
  };
}

// ---------------------------------------------------------------- 动态运行方案（M3-B，ADR-0033）

export type TargetEnvironment = {
  os_name: string;
  arch: string;
  accelerator: "cuda" | "mps" | "cpu";
  driver_version: string | null;
  cuda_max_version: string | null;
  gpu_name: string | null;
  gpu_count: number;
  compute_capability: number | null;
  uid_gid: string | null;
  podman_available: boolean;
  podman_working: boolean;
  docker_available: boolean;
  docker_working: boolean;
  in_container_instance: boolean;
  python_executable: string | null;
  python_version: string | null;
  torch_version: string | null;
  torch_cuda_version: string | null;
  engine_cli_present: boolean;
  managed_venv_exists: boolean;
  managed_venv_python: string | null;
  disk_free_gb: number | null;
  source: "local" | "remote";
};

export type CudaWheelSpec = CudaWheelLike & {
  cuda_tag: string;
  torch_version: string;
  torch_index_url: string;
  install_flash_attn: boolean;
  attention_backend: "sdpa" | "flash_attn";
};

export type ExecutionPlan = ExecutionPlanLike & {
  mode: ExecutionMode;
  engine: RuntimeEngine | null;
  image: string | null;
  build_args: Record<string, string>;
  cuda_wheel: CudaWheelSpec | null;
  python_executable: string | null;
  needs_venv_bootstrap: boolean;
  fallback_used: boolean;
  reasons: string[];
};

export type RuntimePlanResponse = {
  environment: TargetEnvironment;
  plan: ExecutionPlan;
};

function parseExecutionMode(value: unknown): ExecutionMode | null {
  if (value === "container" || value === "managed_venv" || value === "host") return value;
  return null;
}

function parseRuntimeEngine(value: unknown): RuntimeEngine | null {
  if (value === "podman" || value === "docker") return value;
  return null;
}

function parseAccelerator(value: unknown): "cuda" | "mps" | "cpu" {
  if (value === "cuda" || value === "mps") return value;
  return "cpu";
}


function parseCudaWheelSpec(value: unknown): CudaWheelSpec | null {
  const obj = asObject(value);
  if (!obj) return null;
  const cudaTag = readString(obj, "cuda_tag");
  const torchVersion = readString(obj, "torch_version");
  const attentionBackend = obj.attention_backend;
  if (
    !cudaTag ||
    !torchVersion ||
    (attentionBackend !== "sdpa" && attentionBackend !== "flash_attn")
  ) {
    return null;
  }
  return {
    cuda_tag: cudaTag,
    torch_version: torchVersion,
    torch_index_url: readString(obj, "torch_index_url") ?? "",
    install_flash_attn: obj.install_flash_attn === true,
    attention_backend: attentionBackend,
  };
}

function parseTargetEnvironment(value: unknown): TargetEnvironment | null {
  const obj = asObject(value);
  if (!obj) return null;
  return {
    os_name: readString(obj, "os_name") ?? "",
    arch: readString(obj, "arch") ?? "unknown",
    accelerator: parseAccelerator(obj.accelerator),
    driver_version: readString(obj, "driver_version"),
    cuda_max_version: readString(obj, "cuda_max_version"),
    gpu_name: readString(obj, "gpu_name"),
    gpu_count: readNumber(obj, "gpu_count") ?? 0,
    compute_capability: readNumber(obj, "compute_capability"),
    uid_gid: readString(obj, "uid_gid"),
    podman_available: obj.podman_available === true,
    podman_working: obj.podman_working === true,
    docker_available: obj.docker_available === true,
    docker_working: obj.docker_working === true,
    in_container_instance: obj.in_container_instance === true,
    python_executable: readString(obj, "python_executable"),
    python_version: readString(obj, "python_version"),
    torch_version: readString(obj, "torch_version"),
    torch_cuda_version: readString(obj, "torch_cuda_version"),
    engine_cli_present: obj.engine_cli_present === true,
    managed_venv_exists: obj.managed_venv_exists === true,
    managed_venv_python: readString(obj, "managed_venv_python"),
    disk_free_gb: readNumber(obj, "disk_free_gb"),
    source: obj.source === "remote" ? "remote" : "local",
  };
}

function parseExecutionPlan(value: unknown): ExecutionPlan | null {
  const obj = asObject(value);
  if (!obj) return null;
  const mode = parseExecutionMode(obj.mode);
  if (!mode) return null;
  let cudaWheel: CudaWheelSpec | null = null;
  if (obj.cuda_wheel !== null && obj.cuda_wheel !== undefined) {
    cudaWheel = parseCudaWheelSpec(obj.cuda_wheel);
    if (!cudaWheel) return null;
  }
  const reasons = readArray(obj, "reasons").filter((item): item is string => typeof item === "string");
  return {
    mode,
    engine: parseRuntimeEngine(obj.engine),
    image: readString(obj, "image"),
    build_args: parseStringRecord(obj.build_args),
    cuda_wheel: cudaWheel,
    python_executable: readString(obj, "python_executable"),
    needs_venv_bootstrap: obj.needs_venv_bootstrap === true,
    fallback_used: obj.fallback_used === true,
    reasons,
  };
}

function parseRuntimePlanResponse(value: unknown): RuntimePlanResponse {
  const obj = asObject(value);
  const environment = obj ? parseTargetEnvironment(obj.environment) : null;
  const plan = obj ? parseExecutionPlan(obj.plan) : null;
  if (!environment || !plan) {
    throw new Error("运行方案响应不合法");
  }
  return { environment, plan };
}

function runtimePlanQuery(project?: string | null): string {
  const trimmed = typeof project === "string" ? project.trim() : "";
  return trimmed ? `?project=${encodeURIComponent(trimmed)}` : "";
}

export async function fetchTargetRuntimePlan(
  token: string,
  alias: string,
  project?: string | null,
): Promise<RuntimePlanResponse> {
  const path = `/targets/${encodeURIComponent(alias)}/runtime-plan${runtimePlanQuery(project)}`;
  const body = await getJson(path, token);
  return parseRuntimePlanResponse(body);
}

export async function fetchLocalRuntimePlan(
  token: string,
  project?: string | null,
): Promise<RuntimePlanResponse> {
  const path = `/runtime/plan${runtimePlanQuery(project)}`;
  const body = await getJson(path, token);
  return parseRuntimePlanResponse(body);
}

