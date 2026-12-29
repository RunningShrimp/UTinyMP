import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError } from "../lib/api/client";
import {
  fetchCloudOffers,
  planCloudProvision,
  provisionCloudInstance,
  stopCloudInstance,
} from "../lib/api/v2_cloud";
import { CloudFinopsPanel } from "./CloudFinopsPanel";

type RecordedRequest = {
  method: string;
  url: string;
  headers: Headers;
  body: string | null;
};

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json" },
  });
}

function requestUrl(input: RequestInfo | URL): string {
  if (typeof input === "string") return input;
  if (input instanceof URL) return input.pathname + input.search;
  return input.url;
}

function installFetchRouter(
  handler: (req: RecordedRequest) => Response | Promise<Response>,
): RecordedRequest[] {
  const recorded: RecordedRequest[] = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
      const req: RecordedRequest = {
        method: (init?.method ?? "GET").toUpperCase(),
        url: requestUrl(input),
        headers: new Headers(init?.headers),
        body: typeof init?.body === "string" ? init.body : null,
      };
      recorded.push(req);
      return handler(req);
    }),
  );
  return recorded;
}

function sampleOffer(overrides?: Record<string, unknown>): Record<string, unknown> {
  return {
    provider: "runpod",
    offer_id: "gpu-4090",
    gpu_name: "RTX 4090",
    gpu_count: 1,
    vram_gb: 24,
    price_per_hour: "0.69",
    currency: "USD",
    region: "US-CA",
    reliability: 0.995,
    interruptible: false,
    disk_gb: 80,
    ...overrides,
  };
}

function samplePlan(overrides?: Record<string, unknown>): Record<string, unknown> {
  return {
    provider: "runpod",
    offer_id: "gpu-4090",
    gpu_name: "RTX 4090",
    max_runtime_minutes: 120,
    estimated_hours: "2.0000",
    estimated_cost: "1.3800",
    estimated_storage_monthly_usd: "4.50",
    currency: "USD",
    stop_at_iso: "2026-12-29T12:00:00Z",
    remote_shutdown_policy: {
      post_job_action: "shutdown_after_idle",
      idle_grace_minutes: 15,
      max_runtime_minutes: 120,
      restarts: false,
      stop_at: "2026-12-29T12:00:00Z",
    },
    network_volume_id: null,
    requires_approval: true,
    warnings: ["请确认训练镜像包含 SSH 服务"],
    ...overrides,
  };
}

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("v2_cloud API client", () => {
  it("calls offers, plan, provision, and stop with exact paths, headers, and bodies", async () => {
    const recorded = installFetchRouter((req) => {
      if (req.method === "GET" && req.url.startsWith("/api/cloud/providers/runpod/offers")) {
        return jsonResponse({ provider: "runpod", offers: [sampleOffer()] });
      }
      if (req.method === "POST" && req.url === "/api/cloud/providers/autodl/plan") {
        return jsonResponse(
          samplePlan({
            provider: "autodl",
            currency: "CNY",
            estimated_storage_monthly_usd: null,
            warnings: ["AutoDL start_command 退出不会自动关机"],
          }),
        );
      }
      if (req.method === "POST" && req.url === "/api/cloud/providers/runpod/provision") {
        return jsonResponse(
          {
            ok: true,
            replayed: false,
            instance: {
              provider: "runpod",
              instance_id: "pod-101",
              status: "RUNNING",
              ssh_host: "203.0.113.10",
              ssh_port: 2222,
              ssh_user: "root",
              stop_at: "2026-12-29T12:00:00Z",
              currency: "USD",
              price_per_hour: "0.69",
            },
            audit_ref: "agent/audit/_cloud/events.jsonl",
          },
          201,
        );
      }
      if (
        req.method === "POST" &&
        req.url === "/api/cloud/providers/runpod/instances/pod%2F101/stop"
      ) {
        return jsonResponse({
          ok: true,
          replayed: true,
          instance: {
            provider: "runpod",
            instance_id: "pod/101",
            status: "EXITED",
            currency: "USD",
          },
          audit_ref: "agent/audit/_cloud/events.jsonl",
        });
      }
      throw new Error(`Unexpected request: ${req.method} ${req.url}`);
    });

    const offers = await fetchCloudOffers("tok-1", "runpod", {
      min_vram_gb: 24,
      min_reliability: 0.99,
      max_price_per_hour: "1.50",
    });
    expect(offers.offers).toHaveLength(1);
    expect(offers.offers[0]?.price_per_hour).toBe("0.69");
    expect(recorded[0]?.url).toBe(
      "/api/cloud/providers/runpod/offers?min_vram_gb=24&min_reliability=0.99&max_price_per_hour=1.50",
    );
    expect(recorded[0]?.headers.get("Authorization")).toBe("Bearer tok-1");

    const plan = await planCloudProvision("tok-1", "autodl", {
      offer_id: "dl-1",
      price_per_hour: "2.50",
      currency: "CNY",
      max_runtime_minutes: 60,
      idle_grace_minutes: 10,
      disk_gb: 50,
      network_volume_gb: 0,
    });
    expect(plan.currency).toBe("CNY");
    expect(recorded[1]?.headers.get("Idempotency-Key")).toBeNull();
    expect(JSON.parse(recorded[1]?.body ?? "{}")).toEqual({
      offer_id: "dl-1",
      price_per_hour: "2.50",
      currency: "CNY",
      max_runtime_minutes: 60,
      idle_grace_minutes: 10,
      disk_gb: 50,
      network_volume_gb: 0,
    });

    const provisioned = await provisionCloudInstance(
      "tok-1",
      "runpod",
      {
        offer_id: "gpu-4090",
        gpu_name: "RTX 4090",
        price_per_hour: "0.69",
        currency: "USD",
        max_runtime_minutes: 120,
        confirm: true,
      },
      "idem-prov-1",
    );
    expect(provisioned.instance.instance_id).toBe("pod-101");
    expect(recorded[2]?.headers.get("Idempotency-Key")).toBe("idem-prov-1");
    expect(JSON.parse(recorded[2]?.body ?? "{}").confirm).toBe(true);

    const stopped = await stopCloudInstance(
      "tok-1",
      "runpod",
      "pod/101",
      { confirm: true },
      "idem-stop-1",
    );
    expect(stopped.replayed).toBe(true);
    expect(recorded[3]?.headers.get("Idempotency-Key")).toBe("idem-stop-1");
    expect(JSON.parse(recorded[3]?.body ?? "{}")).toEqual({ confirm: true });
  });

  it("throws on malformed cloud API payloads", async () => {
    installFetchRouter(() => jsonResponse({ provider: "runpod", offer_id: "x" }));
    await expect(
      planCloudProvision("tok-1", "runpod", {
        offer_id: "x",
        price_per_hour: "1",
        currency: "USD",
      }),
    ).rejects.toThrow("开机预估响应不合法");
  });
});

describe("CloudFinopsPanel", () => {
  it("does not fetch automatically on mount", () => {
    const recorded = installFetchRouter(() => {
      throw new Error("Should not fetch on mount");
    });
    render(<CloudFinopsPanel token="tok-1" />);
    expect(recorded).toHaveLength(0);
    expect(screen.getByText(/点击「加载报价」/)).toBeInTheDocument();
  });

  it("queries offers, selects offer, previews dry-run plan with budget warning, and resets stale state on edit", async () => {
    const recorded = installFetchRouter((req) => {
      if (req.method === "GET" && req.url.startsWith("/api/cloud/providers/runpod/offers")) {
        return jsonResponse({
          provider: "runpod",
          offers: [sampleOffer({ interruptible: true }), sampleOffer({ offer_id: "gpu-a100", gpu_name: "A100 80GB", vram_gb: 80, price_per_hour: "1.89", reliability: null })],
        });
      }
      if (req.method === "POST" && req.url === "/api/cloud/providers/runpod/plan") {
        return jsonResponse(samplePlan());
      }
      throw new Error(`Unexpected request: ${req.method} ${req.url}`);
    });

    render(<CloudFinopsPanel token="tok-1" />);
    fireEvent.change(screen.getByLabelText("最低显存 (GB)"), { target: { value: "24" } });
    fireEvent.change(screen.getByLabelText("最高单价"), { target: { value: "2.0" } });
    fireEvent.change(screen.getByLabelText("最低可靠性"), { target: { value: "0.99" } });
    fireEvent.click(screen.getByRole("button", { name: "加载报价" }));

    await waitFor(() => {
      expect(screen.getByText("RTX 4090")).toBeInTheDocument();
    });
    expect(screen.getByText("可抢占")).toBeInTheDocument();
    expect(screen.getByText("未提供")).toBeInTheDocument();
    expect(recorded[0]?.url).toBe(
      "/api/cloud/providers/runpod/offers?min_vram_gb=24&min_reliability=0.99&max_price_per_hour=2.0",
    );

    const selectButtons = screen.getAllByRole("button", { name: "选择报价" });
    fireEvent.click(selectButtons[0]!);
    expect((screen.getByLabelText("报价 ID") as HTMLInputElement).value).toBe("gpu-4090");
    expect((screen.getByLabelText("每小时单价") as HTMLInputElement).value).toBe("0.69");
    expect((screen.getByLabelText("系统盘 (GB)") as HTMLInputElement).value).toBe("80");

    fireEvent.change(screen.getByLabelText("网络卷 (GB)"), { target: { value: "50" } });
    fireEvent.change(screen.getByLabelText("本地预算上限"), { target: { value: "1.00" } });
    fireEvent.click(screen.getByRole("button", { name: "生成预估单（干跑）" }));

    const preview = await screen.findByRole("region", { name: "开机费用与自动关机预估" });
    expect(within(preview).getByText("1.3800 USD")).toBeInTheDocument();
    expect(within(preview).getByText("4.50 USD / 月")).toBeInTheDocument();
    expect(within(preview).getByText("2026-12-29T12:00:00Z")).toBeInTheDocument();
    expect(within(preview).getByText(/restarts=false/)).toBeInTheDocument();
    expect(within(preview).getByText("请确认训练镜像包含 SSH 服务")).toBeInTheDocument();
    expect(within(preview).getByText("超出本地预算上限 1.00 USD")).toBeInTheDocument();

    const planBody = JSON.parse(recorded[1]?.body ?? "{}") as Record<string, unknown>;
    expect(planBody).not.toHaveProperty("budget_cap");
    expect(planBody).not.toHaveProperty("confirm");
    expect(planBody.network_volume_gb).toBe(50);

    // 切换供应商应清空旧报价与预估，并将币种切到 CNY。
    fireEvent.change(screen.getByLabelText("云供应商"), { target: { value: "autodl" } });
    expect(screen.queryByRole("region", { name: "开机费用与自动关机预估" })).not.toBeInTheDocument();
    expect(screen.getByText(/AutoDL · CNY/)).toBeInTheDocument();
  });

  it("gates provision and stop with R4 checkboxes, sends stable Idempotency-Key on retry, and blocks invalid IDs", async () => {
    const confirmSpy = vi.spyOn(window, "confirm");
    const alertSpy = vi.spyOn(window, "alert");
    const promptSpy = vi.spyOn(window, "prompt");
    let failProvisionOnce = true;

    const recorded = installFetchRouter((req) => {
      if (req.method === "POST" && req.url === "/api/cloud/providers/runpod/plan") {
        return jsonResponse(samplePlan());
      }
      if (req.method === "POST" && req.url === "/api/cloud/providers/runpod/provision") {
        if (failProvisionOnce) {
          failProvisionOnce = false;
          return jsonResponse({ detail: "上游暂时超时", hint: "可直接重试" }, 503);
        }
        return jsonResponse(
          {
            ok: true,
            replayed: false,
            instance: {
              provider: "runpod",
              instance_id: "pod-777",
              status: "RUNNING",
              ssh_host: "198.51.100.7",
              ssh_port: 22,
              ssh_user: "root",
              stop_at: "2026-12-29T12:00:00Z",
              currency: "USD",
              price_per_hour: "0.69",
            },
            audit_ref: "agent/audit/_cloud/events.jsonl",
          },
          201,
        );
      }
      if (
        req.method === "POST" &&
        req.url === "/api/cloud/providers/runpod/instances/pod-777/stop"
      ) {
        return jsonResponse({
          ok: true,
          replayed: true,
          instance: {
            provider: "runpod",
            instance_id: "pod-777",
            status: "EXITED",
            currency: "USD",
          },
          audit_ref: "agent/audit/_cloud/events.jsonl",
        });
      }
      throw new Error(`Unexpected request: ${req.method} ${req.url}`);
    });

    render(<CloudFinopsPanel token="tok-1" />);
    fireEvent.change(screen.getByLabelText("报价 ID"), { target: { value: "gpu-4090" } });
    fireEvent.change(screen.getByLabelText("每小时单价"), { target: { value: "0.69" } });
    fireEvent.click(screen.getByRole("button", { name: "生成预估单（干跑）" }));

    const preview = await screen.findByRole("region", { name: "开机费用与自动关机预估" });
    const provisionBtn = within(preview).getByRole("button", { name: "确认开机（计费）" });
    expect(provisionBtn).toBeDisabled();

    const provisionCheckbox = within(preview).getByRole("checkbox") as HTMLInputElement;
    fireEvent.click(provisionCheckbox);
    expect(provisionBtn).toBeEnabled();

    // 首次失败，再重试应复用同一 Idempotency-Key。
    fireEvent.click(provisionBtn);
    const errBanner = await screen.findByRole("alert");
    expect(errBanner).toHaveTextContent("上游暂时超时");
    expect(errBanner).toHaveTextContent("可直接重试");

    fireEvent.click(provisionBtn);
    await waitFor(() => {
      expect(screen.getByRole("status")).toHaveTextContent("pod-777 · RUNNING");
    });

    const provCalls = recorded.filter((req) => req.url.endsWith("/provision"));
    expect(provCalls).toHaveLength(2);
    const firstKey = provCalls[0]?.headers.get("Idempotency-Key");
    expect(firstKey).toBeTruthy();
    expect(provCalls[1]?.headers.get("Idempotency-Key")).toBe(firstKey);
    expect(JSON.parse(provCalls[1]?.body ?? "{}").confirm).toBe(true);
    expect(provisionCheckbox.checked).toBe(false);
    expect((screen.getByLabelText("实例 ID") as HTMLInputElement).value).toBe("pod-777");

    // 停机 R4 勾选门控 + 非法 ID 拦截。
    const stopBtn = screen.getByRole("button", { name: "确认停止实例" });
    expect(stopBtn).toBeDisabled();

    const checkboxes = screen.getAllByRole("checkbox");
    const stopCheckbox = checkboxes[checkboxes.length - 1] as HTMLInputElement;
    fireEvent.change(screen.getByLabelText("实例 ID"), { target: { value: "bad..id" } });
    fireEvent.click(stopCheckbox);
    fireEvent.click(stopBtn);
    expect(await screen.findByRole("alert")).toHaveTextContent("不能包含 ..");
    expect(recorded.filter((req) => req.url.endsWith("/stop"))).toHaveLength(0);

    fireEvent.change(screen.getByLabelText("实例 ID"), { target: { value: "pod-777" } });
    fireEvent.click(stopCheckbox);
    fireEvent.click(stopBtn);
    await waitFor(() => {
      expect(screen.getByRole("status")).toHaveTextContent("幂等重放");
    });
    const stopCalls = recorded.filter((req) => req.url.endsWith("/stop"));
    expect(stopCalls).toHaveLength(1);
    expect(stopCalls[0]?.headers.get("Idempotency-Key")).toBeTruthy();
    expect(JSON.parse(stopCalls[0]?.body ?? "{}")).toEqual({ confirm: true });

    expect(confirmSpy).not.toHaveBeenCalled();
    expect(alertSpy).not.toHaveBeenCalled();
    expect(promptSpy).not.toHaveBeenCalled();
  });

  it("forwards 401 errors to onAuthError and displays alert banner", async () => {
    installFetchRouter(() => jsonResponse({ detail: "令牌无效或已过期" }, 401));
    const onAuthError = vi.fn();

    render(<CloudFinopsPanel token="bad-tok" onAuthError={onAuthError} />);
    fireEvent.click(screen.getByRole("button", { name: "加载报价" }));

    const banner = await screen.findByRole("alert");
    expect(banner).toHaveTextContent("令牌无效或已过期");
    expect(onAuthError).toHaveBeenCalledTimes(1);
    const forwarded = onAuthError.mock.calls[0]?.[0];
    expect(forwarded).toBeInstanceOf(ApiError);
    expect((forwarded as ApiError).status).toBe(401);
  });

  it("renders duplicate plan warnings cleanly without duplicate-key console errors", async () => {
    const consoleErrorSpy = vi.spyOn(console, "error").mockImplementation(() => {});
    installFetchRouter((req) => {
      if (req.method === "POST" && req.url === "/api/cloud/providers/runpod/plan") {
        return jsonResponse(
          samplePlan({
            warnings: ["请确认训练镜像包含 SSH 服务", "请确认训练镜像包含 SSH 服务"],
          }),
        );
      }
      throw new Error(`Unexpected request: ${req.method} ${req.url}`);
    });

    render(<CloudFinopsPanel token="tok-1" />);
    fireEvent.change(screen.getByLabelText("报价 ID"), { target: { value: "gpu-4090" } });
    fireEvent.change(screen.getByLabelText("每小时单价"), { target: { value: "0.69" } });
    fireEvent.click(screen.getByRole("button", { name: "生成预估单（干跑）" }));

    const preview = await screen.findByRole("region", { name: "开机费用与自动关机预估" });
    expect(within(preview).getAllByText("请确认训练镜像包含 SSH 服务")).toHaveLength(2);
    expect(consoleErrorSpy).not.toHaveBeenCalled();
  });

  it("unchecks approvedProvision and resets Idempotency-Key when budget_cap crosses from safe to exceeded", async () => {
    let failOnce = true;
    const recorded = installFetchRouter((req) => {
      if (req.method === "POST" && req.url === "/api/cloud/providers/runpod/plan") {
        return jsonResponse(samplePlan({ estimated_cost: "1.3800" }));
      }
      if (req.method === "POST" && req.url === "/api/cloud/providers/runpod/provision") {
        if (failOnce) {
          failOnce = false;
          return jsonResponse({ detail: "上游暂时超时" }, 503);
        }
        return jsonResponse(
          {
            ok: true,
            replayed: false,
            instance: {
              provider: "runpod",
              instance_id: "pod-888",
              status: "RUNNING",
              currency: "USD",
              price_per_hour: "0.69",
            },
            audit_ref: "agent/audit/_cloud/events.jsonl",
          },
          201,
        );
      }
      throw new Error(`Unexpected request: ${req.method} ${req.url}`);
    });

    render(<CloudFinopsPanel token="tok-1" />);
    fireEvent.change(screen.getByLabelText("报价 ID"), { target: { value: "gpu-4090" } });
    fireEvent.change(screen.getByLabelText("每小时单价"), { target: { value: "0.69" } });
    fireEvent.change(screen.getByLabelText("本地预算上限"), { target: { value: "2.00" } });
    fireEvent.click(screen.getByRole("button", { name: "生成预估单（干跑）" }));

    const preview = await screen.findByRole("region", { name: "开机费用与自动关机预估" });
    const provisionCheckbox = within(preview).getByRole("checkbox") as HTMLInputElement;
    const provisionBtn = within(preview).getByRole("button", { name: "确认开机（计费）" });

    fireEvent.click(provisionCheckbox);
    expect(provisionCheckbox.checked).toBe(true);
    fireEvent.click(provisionBtn);
    await screen.findByRole("alert");
    expect(provisionCheckbox.checked).toBe(true);

    // 预算上限从安全（2.00 >= 1.38）变为超限（1.00 < 1.38）：撤销勾选并清空幂等键。
    fireEvent.change(screen.getByLabelText("本地预算上限"), { target: { value: "1.00" } });
    expect(within(preview).getByText("超出本地预算上限 1.00 USD")).toBeInTheDocument();
    expect(provisionCheckbox.checked).toBe(false);
    expect(provisionBtn).toBeDisabled();

    // 重新勾选后，继续调低上限（仍处于超限状态）不重复撤销。
    fireEvent.click(provisionCheckbox);
    fireEvent.change(screen.getByLabelText("本地预算上限"), { target: { value: "0.50" } });
    expect(provisionCheckbox.checked).toBe(true);

    fireEvent.click(provisionBtn);
    await waitFor(() => {
      expect(screen.getByRole("status")).toHaveTextContent("pod-888 · RUNNING");
    });

    const provCalls = recorded.filter((req) => req.url.endsWith("/provision"));
    expect(provCalls).toHaveLength(2);
    const firstKey = provCalls[0]?.headers.get("Idempotency-Key");
    const secondKey = provCalls[1]?.headers.get("Idempotency-Key");
    expect(firstKey).toBeTruthy();
    expect(secondKey).toBeTruthy();
    expect(secondKey).not.toBe(firstKey);
  });
});
