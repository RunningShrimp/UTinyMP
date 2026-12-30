import { describe, expect, it } from "vitest";
import type { RuntimePlanResponse, Target, TargetStatus } from "../lib/api";
import {
  buildAddPayload,
  emptyBootstrap,
  emptyTargetForm,
  formatDeployMessage,
  formatRuntimeEnvSummary,
  formatStatusLine,
  omitAliasKey,
  resolveActiveRuntimeAlias,
  runtimeBadgeClass,
  suggestAliasFromHost,
} from "./targetsPanelHelpers";

const makeTarget = (alias: string): Target => ({
  alias,
  host: `${alias}.example.com`,
  user: "root",
  port: 22,
  key: null,
  addedAt: null,
  version: null,
  unit: null,
  agentPort: null,
});

const makeStatus = (overrides: Partial<TargetStatus> = {}): TargetStatus => ({
  alias: "gpu-01",
  running: false,
  installed: false,
  pid: 0,
  port: 0,
  version: null,
  unit: null,
  state: null,
  ...overrides,
});

const makeRuntimeResponse = (
  envOverrides: Partial<RuntimePlanResponse["environment"]> = {},
  planOverrides: Partial<RuntimePlanResponse["plan"]> = {},
): RuntimePlanResponse => ({
  environment: {
    os_name: "Linux",
    arch: "x86_64",
    accelerator: "cuda",
    driver_version: "550.54",
    cuda_max_version: "12.4",
    gpu_name: "RTX 4090",
    gpu_count: 1,
    compute_capability: 8.9,
    uid_gid: "1000:1000",
    podman_available: true,
    podman_working: true,
    docker_available: false,
    docker_working: false,
    in_container_instance: false,
    python_executable: "/usr/bin/python3",
    python_version: "3.12.0",
    torch_version: null,
    torch_cuda_version: null,
    engine_cli_present: false,
    managed_venv_exists: false,
    managed_venv_python: null,
    disk_free_gb: 100,
    source: "remote",
    ...envOverrides,
  },
  plan: {
    mode: "container",
    engine: "podman",
    image: "ftflow-train-gpu:0.1",
    build_args: {},
    cuda_wheel: null,
    python_executable: null,
    needs_venv_bootstrap: false,
    fallback_used: false,
    reasons: [],
    ...planOverrides,
  },
});

describe("targetsPanelHelpers", () => {
  it("emptyTargetForm and emptyBootstrap return clean defaults", () => {
    expect(emptyTargetForm()).toEqual({
      alias: "",
      host: "",
      user: "root",
      port: "22",
      key: "",
    });
    expect(emptyBootstrap()).toEqual({
      alias: null,
      authMode: "password",
      password: "",
      showPassword: false,
      acceptNewChecked: false,
    });
    expect(emptyBootstrap("gpu-01").alias).toBe("gpu-01");
  });

  it("suggestAliasFromHost sanitizes labels, truncates to 32 chars, and falls back", () => {
    expect(suggestAliasFromHost("connect.westb.seetacloud.com")).toBe("connect");
    expect(suggestAliasFromHost("-weird@host.local")).toBe("weird-host");
    expect(suggestAliasFromHost("...weird@host.local")).toBe("gpu-node");
    expect(suggestAliasFromHost("...")).toBe("gpu-node");
    const longHost = `${"a".repeat(45)}.example.com`;
    expect(suggestAliasFromHost(longHost)).toBe("a".repeat(32));
  });

  it("omitAliasKey removes existing key immutably and preserves reference if absent", () => {
    const src: Record<string, number> = { a: 1, b: 2 };
    expect(omitAliasKey(src, "missing")).toBe(src);
    const next = omitAliasKey(src, "a");
    expect(next).toEqual({ b: 2 });
    expect(src).toEqual({ a: 1, b: 2 });
  });

  it("buildAddPayload validates required fields and optional key trimming", () => {
    expect(buildAddPayload({ ...emptyTargetForm(), alias: "-bad" })).toHaveProperty("error");
    expect(buildAddPayload({ ...emptyTargetForm(), alias: "g1", host: "  " })).toHaveProperty(
      "error",
    );
    expect(
      buildAddPayload({ ...emptyTargetForm(), alias: "g1", host: "h", user: " " }),
    ).toHaveProperty("error");
    expect(
      buildAddPayload({ ...emptyTargetForm(), alias: "g1", host: "h", port: "70000" }),
    ).toHaveProperty("error");
    expect(
      buildAddPayload({ alias: "g1", host: " 10.0.0.1 ", user: " root ", port: "2222", key: "  " }),
    ).toEqual({ alias: "g1", host: "10.0.0.1", user: "root", port: 2222 });
    expect(
      buildAddPayload({
        alias: "g1",
        host: "10.0.0.1",
        user: "root",
        port: "22",
        key: " ~/.ssh/id_ed25519 ",
      }),
    ).toEqual({
      alias: "g1",
      host: "10.0.0.1",
      user: "root",
      port: 22,
      key: "~/.ssh/id_ed25519",
    });
  });

  it("formatDeployMessage and formatStatusLine format agent details clearly", () => {
    expect(
      formatDeployMessage("gpu-01", {
        alias: "gpu-01",
        status: "running",
        action: "installed",
        pid: 123,
        port: 8765,
        unit: "systemd",
      }),
    ).toBe("gpu-01：running（installed） · pid=123 · port=8765 · unit=systemd");
    expect(
      formatDeployMessage("gpu-01", {
        alias: "gpu-01",
        status: "skipped",
        action: "noop",
        pid: null,
        port: null,
        unit: null,
      }),
    ).toBe("gpu-01：skipped（noop）");

    expect(
      formatStatusLine(makeStatus({ running: true, pid: 99, port: 9000, version: "0.1.0" })),
    ).toBe("运行中 · pid=99 · port=9000 · v0.1.0");
    expect(formatStatusLine(makeStatus({ running: true, pid: 99, port: 9000 }))).toBe(
      "运行中 · pid=99 · port=9000 · v?",
    );
    expect(formatStatusLine(makeStatus({ installed: true }))).toBe("已安装但未运行");
    expect(formatStatusLine(makeStatus())).toBe("尚未安装 agent");
  });

  it("formatRuntimeEnvSummary and runtimeBadgeClass reflect environment and tone", () => {
    expect(formatRuntimeEnvSummary(makeRuntimeResponse())).toBe(
      "Linux · x86_64 · CUDA 12.4 · RTX 4090",
    );
    expect(
      formatRuntimeEnvSummary(
        makeRuntimeResponse({ os_name: "", cuda_max_version: null, gpu_name: null }),
      ),
    ).toBe("未知 · x86_64");

    expect(runtimeBadgeClass(makeRuntimeResponse({}, { mode: "container" }).plan)).toBe(
      "cloud-m3b-badge cloud-m3b-badge-ok",
    );
    expect(
      runtimeBadgeClass(
        makeRuntimeResponse({}, { mode: "managed_venv", fallback_used: true }).plan,
      ),
    ).toBe("cloud-m3b-badge cloud-m3b-badge-warn");
    expect(runtimeBadgeClass(makeRuntimeResponse({}, { mode: "host" }).plan)).toBe(
      "cloud-m3b-badge cloud-m3b-badge-muted",
    );
  });

  it("resolveActiveRuntimeAlias honors priority order and ignores stale aliases", () => {
    const targets = [makeTarget("a"), makeTarget("b"), makeTarget("c")];
    expect(
      resolveActiveRuntimeAlias({
        targets,
        selectedRuntimeAlias: "c",
        probeAlias: "b",
        selectedStatusAlias: "a",
      }),
    ).toBe("c");
    expect(
      resolveActiveRuntimeAlias({
        targets,
        selectedRuntimeAlias: "gone",
        probeAlias: "b",
        selectedStatusAlias: "a",
      }),
    ).toBe("b");
    expect(
      resolveActiveRuntimeAlias({
        targets,
        selectedRuntimeAlias: null,
        probeAlias: "gone",
        selectedStatusAlias: "c",
      }),
    ).toBe("c");
    expect(
      resolveActiveRuntimeAlias({
        targets,
        selectedRuntimeAlias: null,
        probeAlias: null,
        selectedStatusAlias: null,
      }),
    ).toBe("a");
    expect(
      resolveActiveRuntimeAlias({
        targets: [],
        selectedRuntimeAlias: "a",
        probeAlias: "a",
        selectedStatusAlias: "a",
      }),
    ).toBeNull();
  });
});
