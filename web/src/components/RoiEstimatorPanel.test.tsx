import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError } from "../lib/api/client";
import { RoiEstimatorPanel } from "./RoiEstimatorPanel";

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

function sampleRoiResponse(overrides?: Record<string, unknown>): Record<string, unknown> {
  return {
    currency: "CNY",
    recommendation: "recommend_finetune",
    monthly_api_cost: "680.00",
    monthly_self_hosted_cost: "150.00",
    monthly_savings: "530.00",
    one_time_train_cost: "48.00",
    payback_days: "2.7",
    annual_net_savings: "6312.00",
    reasons: [
      "小模型蒸馏场景适合将高频固定能力内化为权重，显著降低调用成本与延迟。",
      "小模型蒸馏场景适合将高频固定能力内化为权重，显著降低调用成本与延迟。",
    ],
    suggested_baseline: "先用系统提示词与 3–5 条示例在验证集测出基线分数，再决定是否启动微调。",
    ...overrides,
  };
}

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("RoiEstimatorPanel", () => {
  it("renders default form fields without calling fetch on mount", () => {
    const recorded = installFetchRouter(() => {
      throw new Error("Should not fetch on mount");
    });

    render(<RoiEstimatorPanel token="tok-roi" />);

    expect(screen.getByRole("heading", { name: "微调 ROI 测算器" })).toBeVisible();
    expect((screen.getByLabelText("月请求数") as HTMLInputElement).value).toBe("50000");
    expect((screen.getByLabelText("平均输入 Token") as HTMLInputElement).value).toBe("800");
    expect((screen.getByLabelText("平均输出 Token") as HTMLInputElement).value).toBe("300");
    expect((screen.getByLabelText("计价币种") as HTMLSelectElement).value).toBe("CNY");
    expect((screen.getByLabelText("API 定价档位") as HTMLSelectElement).value).toBe("default");
    expect((screen.getByLabelText("部署模式") as HTMLSelectElement).value).toBe("local_ollama");
    expect((screen.getByLabelText("任务类型") as HTMLSelectElement).value).toBe(
      "distill_small_model",
    );
    expect(recorded).toHaveLength(0);
  });

  it("submits valid defaults without blank optional fields and renders recommendation, metrics, reasons, and baseline", async () => {
    const consoleErrorSpy = vi.spyOn(console, "error").mockImplementation(() => {});
    const recorded = installFetchRouter((req) => {
      if (req.method === "POST" && req.url === "/api/roi/estimate") {
        return jsonResponse(sampleRoiResponse());
      }
      throw new Error(`Unexpected request: ${req.method} ${req.url}`);
    });

    render(<RoiEstimatorPanel token="tok-roi" />);
    fireEvent.click(screen.getByRole("button", { name: "开始测算 ROI" }));

    const resultRegion = await screen.findByRole("region", { name: "ROI 测算结果" });
    expect(within(resultRegion).getByText("建议微调")).toBeVisible();
    expect(within(resultRegion).getByText("¥680.00 CNY")).toBeVisible();
    expect(within(resultRegion).getByText("¥150.00 CNY")).toBeVisible();
    expect(within(resultRegion).getByText("¥530.00 CNY")).toBeVisible();
    expect(within(resultRegion).getByText("¥48.00 CNY")).toBeVisible();
    expect(within(resultRegion).getByText("2.7 天")).toBeVisible();
    expect(within(resultRegion).getByText("¥6312.00 CNY")).toBeVisible();
    expect(
      within(resultRegion).getAllByText(
        "小模型蒸馏场景适合将高频固定能力内化为权重，显著降低调用成本与延迟。",
      ),
    ).toHaveLength(2);
    expect(within(resultRegion).getByText(/先用系统提示词与 3–5 条示例/)).toBeVisible();
    expect(consoleErrorSpy).not.toHaveBeenCalled();

    expect(recorded).toHaveLength(1);
    expect(recorded[0]?.headers.get("Authorization")).toBe("Bearer tok-roi");
    expect(recorded[0]?.headers.get("Idempotency-Key")).toBeNull();
    expect(JSON.parse(recorded[0]?.body ?? "{}")).toEqual({
      monthly_requests: 50000,
      avg_input_tokens: 800,
      avg_output_tokens: 300,
      currency: "CNY",
      api_preset: "default",
      deploy_mode: "local_ollama",
      task_type: "distill_small_model",
    });
  });

  it("handles optional overrides, USD currency, null payback_days, and non-finetune recommendation badges", async () => {
    let callCount = 0;
    const recorded = installFetchRouter((req) => {
      callCount += 1;
      if (req.method === "POST" && req.url === "/api/roi/estimate") {
        if (callCount === 1) {
          return jsonResponse(
            sampleRoiResponse({
              currency: "USD",
              recommendation: "try_prompt_rag_first",
              monthly_api_cost: "120.00",
              monthly_self_hosted_cost: "260.00",
              monthly_savings: "-140.00",
              one_time_train_cost: "15.50",
              payback_days: null,
              annual_net_savings: "-1695.50",
              reasons: ["动态知识问答的知识更新频繁。"],
              suggested_baseline: "先搭检索增强 (RAG) 基线。",
            }),
          );
        }
        return jsonResponse(
          sampleRoiResponse({
            currency: "USD",
            recommendation: "marginal_roi",
            payback_days: null,
            reasons: ["回本周期较长。"],
          }),
        );
      }
      throw new Error(`Unexpected request: ${req.method} ${req.url}`);
    });

    render(<RoiEstimatorPanel token="tok-usd" />);
    fireEvent.change(screen.getByLabelText("计价币种"), { target: { value: "USD" } });
    fireEvent.change(screen.getByLabelText("API 定价档位"), { target: { value: "frontier" } });
    fireEvent.change(screen.getByLabelText("部署模式"), { target: { value: "cloud_gpu" } });
    fireEvent.change(screen.getByLabelText("任务类型"), {
      target: { value: "dynamic_knowledge_qa" },
    });
    fireEvent.change(screen.getByLabelText("月度自建成本（可选，USD）"), {
      target: { value: "260.00" },
    });
    fireEvent.change(screen.getByLabelText("一次性训练成本（可选，USD）"), {
      target: { value: "15.50" },
    });
    fireEvent.change(screen.getByLabelText("自定义输入单价 / 1M Token（可选）"), {
      target: { value: "2.5" },
    });
    fireEvent.change(screen.getByLabelText("自定义输出单价 / 1M Token（可选）"), {
      target: { value: "10" },
    });

    fireEvent.click(screen.getByRole("button", { name: "开始测算 ROI" }));
    const firstRegion = await screen.findByRole("region", { name: "ROI 测算结果" });
    expect(within(firstRegion).getByText("建议先做 Prompt+RAG")).toBeVisible();
    expect(within(firstRegion).getByText("$120.00 USD")).toBeVisible();
    expect(within(firstRegion).getByText("暂不可回本")).toBeVisible();
    expect(within(firstRegion).getByText("先搭检索增强 (RAG) 基线。")).toBeVisible();

    expect(JSON.parse(recorded[0]?.body ?? "{}")).toEqual({
      monthly_requests: 50000,
      avg_input_tokens: 800,
      avg_output_tokens: 300,
      currency: "USD",
      api_preset: "frontier",
      deploy_mode: "cloud_gpu",
      task_type: "dynamic_knowledge_qa",
      monthly_infra_cost: "260.00",
      one_time_train_cost: "15.50",
      api_input_per_1m: "2.5",
      api_output_per_1m: "10",
    });

    fireEvent.click(screen.getByRole("button", { name: "开始测算 ROI" }));
    expect(await within(firstRegion).findByText("收益临界")).toBeVisible();
  });

  it("blocks invalid, zero, negative, decimal-integer, and non-finite inputs client-side", async () => {
    const recorded = installFetchRouter(() => {
      throw new Error("Should not call fetch on invalid input");
    });

    render(<RoiEstimatorPanel token="tok-roi" />);
    const submitBtn = screen.getByRole("button", { name: "开始测算 ROI" });

    fireEvent.change(screen.getByLabelText("月请求数"), { target: { value: "0" } });
    fireEvent.click(submitBtn);
    expect(await screen.findByRole("alert")).toHaveTextContent("月请求数必须在 1 到 1000000000 之间");

    fireEvent.change(screen.getByLabelText("月请求数"), { target: { value: "10.5" } });
    fireEvent.click(submitBtn);
    expect(await screen.findByRole("alert")).toHaveTextContent("月请求数必须是正整数");

    fireEvent.change(screen.getByLabelText("月请求数"), { target: { value: "50000" } });
    fireEvent.change(screen.getByLabelText("月度自建成本（可选，CNY）"), {
      target: { value: "NaN" },
    });
    fireEvent.click(submitBtn);
    expect(await screen.findByRole("alert")).toHaveTextContent("必须是非负有限数字");

    fireEvent.change(screen.getByLabelText("月度自建成本（可选，CNY）"), {
      target: { value: "Infinity" },
    });
    fireEvent.click(submitBtn);
    expect(await screen.findByRole("alert")).toHaveTextContent("必须是非负有限数字");

    fireEvent.change(screen.getByLabelText("月度自建成本（可选，CNY）"), {
      target: { value: "-10" },
    });
    fireEvent.click(submitBtn);
    expect(await screen.findByRole("alert")).toHaveTextContent("必须是非负有限数字");

    expect(recorded).toHaveLength(0);
  });

  it("ignores stale out-of-order responses using reqGenRef", async () => {
    let resolveFirst!: (res: Response) => void;
    let resolveSecond!: (res: Response) => void;
    let callIdx = 0;

    installFetchRouter(() => {
      callIdx += 1;
      if (callIdx === 1) {
        return new Promise<Response>((resolve) => {
          resolveFirst = resolve;
        });
      }
      return new Promise<Response>((resolve) => {
        resolveSecond = resolve;
      });
    });

    render(<RoiEstimatorPanel token="tok-roi" />);
    const submitBtn = screen.getByRole("button", { name: "开始测算 ROI" });

    fireEvent.click(submitBtn);
    await waitFor(() => expect(callIdx).toBe(1));

    // Form submit triggers a second request while the first is still pending.
    const formEl = submitBtn.closest("form");
    expect(formEl).not.toBeNull();
    fireEvent.submit(formEl!);
    await waitFor(() => expect(callIdx).toBe(2));

    resolveSecond(
      jsonResponse(
        sampleRoiResponse({
          monthly_api_cost: "999.00",
          recommendation: "recommend_finetune",
          reasons: ["最新响应"],
        }),
      ),
    );
    const region = await screen.findByRole("region", { name: "ROI 测算结果" });
    expect(within(region).getByText("¥999.00 CNY")).toBeVisible();
    expect(within(region).getByText("最新响应")).toBeVisible();

    resolveFirst(
      jsonResponse(
        sampleRoiResponse({
          monthly_api_cost: "111.00",
          recommendation: "try_prompt_rag_first",
          reasons: ["过期响应"],
        }),
      ),
    );
    await Promise.resolve();
    await Promise.resolve();

    expect(within(region).getByText("¥999.00 CNY")).toBeVisible();
    expect(within(region).queryByText("¥111.00 CNY")).toBeNull();
    expect(within(region).queryByText("过期响应")).toBeNull();
  });

  it("forwards 401 and 403 errors to onAuthError and does not forward 500", async () => {
    let statusToReturn = 401;
    installFetchRouter(() => jsonResponse({ detail: `err-${statusToReturn}` }, statusToReturn));
    const onAuthError = vi.fn();

    render(<RoiEstimatorPanel token="bad-tok" onAuthError={onAuthError} />);
    const submitBtn = screen.getByRole("button", { name: "开始测算 ROI" });

    fireEvent.click(submitBtn);
    expect(await screen.findByRole("alert")).toHaveTextContent("err-401");
    expect(onAuthError).toHaveBeenCalledTimes(1);
    expect(onAuthError.mock.calls[0]?.[0]).toBeInstanceOf(ApiError);
    expect((onAuthError.mock.calls[0]?.[0] as ApiError).status).toBe(401);

    statusToReturn = 403;
    fireEvent.click(submitBtn);
    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent("err-403");
    });
    expect(onAuthError).toHaveBeenCalledTimes(2);
    expect((onAuthError.mock.calls[1]?.[0] as ApiError).status).toBe(403);

    statusToReturn = 500;
    fireEvent.click(submitBtn);
    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent("err-500");
    });
    expect(onAuthError).toHaveBeenCalledTimes(2);
  });
});
