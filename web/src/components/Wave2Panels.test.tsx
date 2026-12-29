import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  ApiError,
  cleanupRemoteExport,
  estimateRoi,
  parsePlaygroundStartConflict,
  runEvalJudge,
  startModelExport,
  type EvaluationJudgeReport,
  type Target,
} from "../lib/api";
import { EvalComparePanel } from "./EvalComparePanel";
import { ExportDeployPanel } from "./ExportDeployPanel";
import { PlaygroundPanel } from "./PlaygroundPanel";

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

function sseResponse(events: Array<Record<string, unknown>>): Response {
  const payload = events.map((ev) => `data: ${JSON.stringify(ev)}\n\n`).join("");
  return new Response(payload, {
    status: 200,
    headers: { "content-type": "text/event-stream" },
  });
}

function requestUrl(input: RequestInfo | URL): string {
  if (typeof input === "string") return input;
  if (input instanceof URL) return input.pathname + input.search;
  return input.url;
}

function requestBody(init?: RequestInit): string | null {
  return typeof init?.body === "string" ? init.body : null;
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
        body: requestBody(init),
      };
      recorded.push(req);
      return handler(req);
    }),
  );
  return recorded;
}

function makeTarget(alias: string): Target {
  return {
    alias,
    host: "10.0.0.8",
    user: "root",
    port: 22,
    key: null,
    addedAt: "2026-12-29T00:00:00Z",
    version: "0.1.0",
    unit: null,
    agentPort: 8765,
  };
}

function buildAdaptersPayload(): Record<string, unknown> {
  return {
    adapters: [
      {
        name: "exp-001",
        exp_id: "exp-001",
        path: "artifacts/adapters/exp-001",
        has_config: true,
        created_at: "2026-12-20T00:00:00Z",
      },
    ],
    newest: "artifacts/adapters/exp-001",
  };
}

function buildLlamaStatus(): Record<string, unknown> {
  return {
    installed: true,
    convert_script: "/opt/llama.cpp/convert_hf_to_gguf.py",
    quantize_binary: "/opt/llama.cpp/llama-quantize",
    gguf_python_available: true,
    platform_key: "linux-x86_64",
    pinned_tag: "b5000",
    manifest_verified: true,
    download_available: false,
    env_var: "FTFLOW_LLAMA_CPP_DIR",
    offline_hint: "",
    cache_dir: "/tmp/llama",
  };
}

function buildJudgeReport(overrides?: Partial<EvaluationJudgeReport>): EvaluationJudgeReport {
  return {
    version: 1,
    status: "succeeded",
    provider: "openai",
    base_url: "https://api.example.com/v1",
    model: "gpt-4o-mini",
    blind: true,
    dual_order: true,
    seed: 42,
    requested_samples: 10,
    judged_count: 10,
    failed_count: 0,
    wins: { base: 2, finetuned: 7, tie: 1 },
    position_consistency_rate: 0.85,
    inconsistent_count: 1,
    self_preference_warning: "检测到裁判与被测模型同族，可能存在自偏好偏见。",
    stopped_reason: null,
    created_at: "2026-12-29T00:00:00Z",
    results: [],
    ...overrides,
  };
}

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("EvalComparePanel dual_order judge", () => {
  it("sends dual_order: true on plan/run and displays consistency rate and warning banner", async () => {
    const judgeCalls: Array<{ headers: Headers; body: Record<string, unknown> }> = [];
    installFetchRouter((req) => {
      if (req.method === "GET" && req.url === "/api/projects/demo/adapters") {
        return jsonResponse(buildAdaptersPayload());
      }
      if (req.method === "POST" && req.url === "/api/projects/demo/eval/judge") {
        const parsed = JSON.parse(req.body ?? "{}") as Record<string, unknown>;
        judgeCalls.push({ headers: req.headers, body: parsed });
        if (parsed.dry_run === true) {
          return jsonResponse({
            requires_confirm: true,
            configured: true,
            has_api_key: true,
            provider: "openai",
            base_url: "https://api.example.com/v1",
            model: "gpt-4o-mini",
            total_available_samples: 20,
            sample_count: 20,
            max_samples: 20,
            blind: true,
            dual_order: true,
            estimated_calls: 40,
            estimated_input_tokens: 4000,
            estimated_output_tokens: 1000,
            estimated_total_tokens: 5000,
            report_path: "reports/evaluation_judge.json",
          });
        }
        return jsonResponse({
          ref: "judge-1",
          status: "succeeded",
          provider: "openai",
          model: "gpt-4o-mini",
          blind: true,
          dual_order: true,
          seed: 42,
          judged_count: 10,
          failed_count: 0,
          wins: { base: 2, finetuned: 7, tie: 1 },
          position_consistency_rate: 0.85,
          inconsistent_count: 1,
          self_preference_warning: "检测到裁判与被测模型同族，可能存在自偏好偏见。",
          stopped_reason: null,
          audit_ref: "aud-1",
          replayed: false,
          report: buildJudgeReport(),
        });
      }
      throw new Error(`Unexpected request: ${req.method} ${req.url}`);
    });

    render(<EvalComparePanel name="demo" token="tok-1" />);

    const dualCheckbox = screen.getByLabelText("双向换序防位置偏见（2× 费用）") as HTMLInputElement;
    expect(dualCheckbox.checked).toBe(false);
    fireEvent.click(dualCheckbox);
    expect(dualCheckbox.checked).toBe(true);

    fireEvent.click(screen.getByRole("button", { name: "预估裁判费用" }));
    const planRegion = await screen.findByRole("region", { name: "LLM Judge 费用预估确认" });
    expect(within(planRegion).getByText("双向换序：开启")).toBeInTheDocument();
    expect(within(planRegion).getByText("40")).toBeInTheDocument();

    fireEvent.click(within(planRegion).getByRole("button", { name: "确认调用付费裁判" }));
    await waitFor(() => {
      expect(screen.getByText("85%")).toBeInTheDocument();
    });
    expect(screen.getByText(/位置一致率：/)).toBeInTheDocument();
    expect(screen.getByRole("alert")).toHaveTextContent(
      "检测到裁判与被测模型同族，可能存在自偏好偏见。",
    );

    expect(judgeCalls).toHaveLength(2);
    expect(judgeCalls[0].body.dry_run).toBe(true);
    expect(judgeCalls[0].body.dual_order).toBe(true);
    expect(judgeCalls[1].body.dry_run).toBe(false);
    expect(judgeCalls[1].body.confirm).toBe(true);
    expect(judgeCalls[1].body.dual_order).toBe(true);
    expect(judgeCalls[1].headers.get("Idempotency-Key")).toBeTruthy();
  });
});

describe("ExportDeployPanel remote target and cleanup", () => {
  it("omits target selector when targets is empty", async () => {
    installFetchRouter((req) => {
      if (req.method === "GET" && req.url === "/api/projects/demo/adapters") {
        return jsonResponse(buildAdaptersPayload());
      }
      if (req.method === "GET" && req.url === "/api/llama-cpp/status") {
        return jsonResponse(buildLlamaStatus());
      }
      if (req.method === "GET" && req.url === "/api/projects/demo/model/exports") {
        return jsonResponse({ exports: [] });
      }
      throw new Error(`Unexpected request: ${req.method} ${req.url}`);
    });

    render(<ExportDeployPanel name="demo" token="tok-1" />);
    await waitFor(() => {
      expect(screen.getByText("模型导出与本地部署")).toBeInTheDocument();
    });
    expect(screen.queryByLabelText("执行位置")).not.toBeInTheDocument();
  });

  it("sends selected remote target and runs inline two-step remote cleanup confirmation", async () => {
    const confirmSpy = vi.spyOn(window, "confirm");
    const recorded = installFetchRouter((req) => {
      if (req.method === "GET" && req.url === "/api/projects/demo/adapters") {
        return jsonResponse(buildAdaptersPayload());
      }
      if (req.method === "GET" && req.url === "/api/llama-cpp/status") {
        return jsonResponse(buildLlamaStatus());
      }
      if (req.method === "GET" && req.url === "/api/projects/demo/model/exports") {
        return jsonResponse({
          exports: [
            {
              export_id: "exp-remote-1",
              base_model: "Qwen/Qwen2.5-0.5B",
              adapter: "artifacts/adapters/exp-001",
              format: "gguf",
              quant: "q4_k_m",
              template: "qwen",
              template_warning: null,
              cleaned_intermediate: [],
              git_ignored: true,
              git_commit: null,
              created_at: "2026-12-29T01:00:00Z",
              local_path: "artifacts/exports/exp-remote-1",
              ollama_command: null,
              files: [],
              remote_target: "gpu-a",
              remote_job_id: "rj-1",
              remote_cleaned: false,
            },
          ],
        });
      }
      if (req.method === "POST" && req.url === "/api/projects/demo/model/exports") {
        const parsed = JSON.parse(req.body ?? "{}") as Record<string, unknown>;
        if (parsed.dry_run === true) {
          return jsonResponse({
            ok: true,
            dry_run: true,
            project: "demo",
            export_id: "exp-remote-2",
            format: "gguf",
            quant: "q4_k_m",
            adapter: "artifacts/adapters/exp-001",
            template: "qwen",
            template_warning: null,
            output_dir: "artifacts/exports/exp-remote-2",
            target: "gpu-a",
            commands: ["echo export"],
            manifest_path: "artifacts/exports/exp-remote-2/manifest.json",
            cli: "ftflow export --target gpu-a",
          });
        }
        return jsonResponse({
          job: {
            id: "job-exp-2",
            kind: "export",
            status: "queued",
            project: "demo",
            command: "ftflow export --target gpu-a",
            created_at: "2026-12-29T01:05:00Z",
            exit_code: null,
            metrics: null,
          },
          target: "gpu-a",
          replayed: false,
        });
      }
      if (
        req.method === "POST" &&
        req.url === "/api/projects/demo/model/exports/exp-remote-1/remote-cleanup"
      ) {
        return jsonResponse({
          ok: true,
          export_id: "exp-remote-1",
          target: "gpu-a",
          remote_job_id: "rj-1",
          cleaned: true,
          removed_paths: ["artifacts/exports/exp-remote-1/merged"],
          freed_bytes: 1024,
          audit_ref: "aud-clean-1",
        });
      }
      throw new Error(`Unexpected request: ${req.method} ${req.url}`);
    });

    render(
      <ExportDeployPanel name="demo" token="tok-1" targets={[makeTarget("gpu-a")]} />,
    );

    await waitFor(() => {
      expect(screen.getByText("exp-remote-1")).toBeInTheDocument();
    });

    const targetSelect = screen.getByLabelText("执行位置") as HTMLSelectElement;
    fireEvent.change(targetSelect, { target: { value: "gpu-a" } });

    fireEvent.click(screen.getByRole("button", { name: "预检导出" }));
    const previewRegion = await screen.findByRole("region", { name: "导出预检结果" });
    expect(within(previewRegion).getByText("远端：gpu-a")).toBeInTheDocument();
    expect(within(previewRegion).getByText("artifacts/exports/exp-remote-2")).toBeInTheDocument();
    expect(within(previewRegion).queryByText("未被 Git 忽略")).not.toBeInTheDocument();
    fireEvent.click(within(previewRegion).getByRole("button", { name: "开始后台导出" }));
    await waitFor(() => {
      expect(screen.getByText(/已启动后台导出任务 job-exp-2/)).toBeInTheDocument();
    });

    const exportCalls = recorded.filter(
      (req) => req.method === "POST" && req.url === "/api/projects/demo/model/exports",
    );
    expect(exportCalls).toHaveLength(2);
    expect(JSON.parse(exportCalls[0].body ?? "{}").target).toBe("gpu-a");
    expect(JSON.parse(exportCalls[1].body ?? "{}").target).toBe("gpu-a");

    fireEvent.click(screen.getByRole("button", { name: "清理云端临时产物" }));
    const dialog = screen.getByRole("alertdialog", {
      name: "确认清理远端导出 exp-remote-1 临时产物",
    });
    fireEvent.click(within(dialog).getByRole("button", { name: "取消" }));
    expect(screen.queryByRole("alertdialog")).not.toBeInTheDocument();
    expect(
      recorded.filter((req) => req.url.endsWith("/remote-cleanup")),
    ).toHaveLength(0);

    fireEvent.click(screen.getByRole("button", { name: "清理云端临时产物" }));
    const reopened = screen.getByRole("alertdialog", {
      name: "确认清理远端导出 exp-remote-1 临时产物",
    });
    fireEvent.click(within(reopened).getByRole("button", { name: "确认清理" }));

    await waitFor(() => {
      expect(screen.getByText("云端临时产物已清理")).toBeInTheDocument();
    });
    expect(screen.queryByRole("button", { name: "清理云端临时产物" })).not.toBeInTheDocument();

    const cleanupCalls = recorded.filter(
      (req) =>
        req.method === "POST" &&
        req.url === "/api/projects/demo/model/exports/exp-remote-1/remote-cleanup",
    );
    expect(cleanupCalls).toHaveLength(1);
    expect(JSON.parse(cleanupCalls[0].body ?? "{}")).toEqual({ confirm: true });
    expect(cleanupCalls[0].headers.get("Idempotency-Key")).toBeTruthy();
    expect(confirmSpy).not.toHaveBeenCalled();
  });
});

describe("PlaygroundPanel remote target and adopt turn", () => {
  it("starts playground on remote target, displays remote badge, and adopts finetuned answer with stable retry key", async () => {
    let running = false;
    let failAdoptOnce = true;
    const recorded = installFetchRouter((req) => {
      if (req.method === "GET" && req.url === "/api/projects/demo/adapters") {
        return jsonResponse(buildAdaptersPayload());
      }
      if (req.method === "GET" && req.url === "/api/projects/demo/playground/status") {
        return jsonResponse(
          running
            ? {
                running: true,
                ready: true,
                job_id: "pg-remote-1",
                port: 8091,
                model: "Qwen/Qwen2.5-0.5B",
                adapter: true,
                adapter_path: "artifacts/adapters/exp-001",
                device: "cuda",
                idle_timeout_s: 900,
                target: "gpu-a",
                remote_job_id: "rj-pg-1",
              }
            : {
                running: false,
                ready: false,
                job_id: null,
                port: null,
                model: null,
                adapter: false,
                adapter_path: null,
                device: null,
                idle_timeout_s: 0,
              },
        );
      }
      if (req.method === "POST" && req.url === "/api/projects/demo/playground/start") {
        running = true;
        return jsonResponse({
          running: true,
          ready: true,
          job_id: "pg-remote-1",
          port: 8091,
          adapter_path: "artifacts/adapters/exp-001",
          idle_timeout_s: 900,
          replayed: false,
          cli: "ftflow playground start --target gpu-a",
          target: "gpu-a",
          remote_job_id: "rj-pg-1",
        });
      }
      if (req.method === "POST" && req.url === "/api/projects/demo/playground/compare/stream") {
        return sseResponse([
          { type: "meta", prompt: "如何申请退货？", has_adapter: true, device: "cuda" },
          { type: "delta", lane: "base", text: "请联系人工。" },
          { type: "lane_done", lane: "base", mode: "base", latency_ms: 120 },
          { type: "delta", lane: "finetuned", text: "您可以在订单页点击申请退货。" },
          { type: "lane_done", lane: "finetuned", mode: "finetuned", latency_ms: 95 },
          { type: "done" },
        ]);
      }
      if (req.method === "POST" && req.url === "/api/projects/demo/data/samples") {
        if (failAdoptOnce) {
          failAdoptOnce = false;
          return jsonResponse({ status: 500, detail: "临时写入失败" }, 500);
        }
        return jsonResponse({
          ok: true,
          snapshot: "snap-001",
          rows: 11,
          readiness: null,
          profile_warning: null,
          rebuilt: false,
          rebuild_error: null,
          leakage: null,
          audit_ref: "aud-sample-1",
          replayed: false,
          row_index: 10,
          source_tag: "playground",
        });
      }
      throw new Error(`Unexpected request: ${req.method} ${req.url}`);
    });

    render(
      <PlaygroundPanel name="demo" token="tok-1" targets={[makeTarget("gpu-a")]} />,
    );
    await waitFor(() => {
      expect(screen.getByText("未启动")).toBeInTheDocument();
    });

    const targetSelect = screen.getByLabelText("运行算力") as HTMLSelectElement;
    fireEvent.change(targetSelect, { target: { value: "gpu-a" } });
    fireEvent.click(screen.getByRole("button", { name: "启动在线试聊" }));

    await waitFor(() => {
      expect(screen.getByText("运行中")).toBeInTheDocument();
    });
    expect(screen.getByText(/远端代理：/)).toBeInTheDocument();
    expect(screen.getAllByText("gpu-a").length).toBeGreaterThanOrEqual(1);

    const startCall = recorded.find(
      (req) => req.method === "POST" && req.url === "/api/projects/demo/playground/start",
    );
    expect(JSON.parse(startCall?.body ?? "{}").target).toBe("gpu-a");

    const promptInput = screen.getByLabelText(/输入业务问题/);
    fireEvent.change(promptInput, {
      target: { value: "如何申请退货？" },
    });
    fireEvent.click(screen.getByRole("button", { name: "发送并流式对比" }));

    const adoptBtn = await screen.findByRole("button", { name: "采纳微调回答加入训练集" });
    fireEvent.click(adoptBtn);

    const adoptAlert = await screen.findByRole("alert");
    expect(adoptAlert).toHaveTextContent("临时写入失败");

    fireEvent.click(adoptBtn);
    await waitFor(() => {
      expect(screen.getByText(/已加入训练集（快照：snap-001）/)).toBeInTheDocument();
    });

    const sampleCalls = recorded.filter(
      (req) => req.method === "POST" && req.url === "/api/projects/demo/data/samples",
    );
    expect(sampleCalls).toHaveLength(2);
    const firstKey = sampleCalls[0]?.headers.get("Idempotency-Key");
    const secondKey = sampleCalls[1]?.headers.get("Idempotency-Key");
    expect(firstKey).toBeTruthy();
    expect(secondKey).toBe(firstKey);
    expect(JSON.parse(sampleCalls[1]?.body ?? "{}")).toEqual({
      messages: [
        { role: "user", content: "如何申请退货？" },
        { role: "assistant", content: "您可以在订单页点击申请退货。" },
      ],
      rebuild: false,
      source_tag: "playground",
    });
  });
});

describe("estimateRoi API client", () => {
  it("posts RoiInput payload and parses RoiReport decimal fields", async () => {
    const recorded = installFetchRouter((req) => {
      if (req.method === "POST" && req.url === "/api/roi/estimate") {
        return jsonResponse({
          currency: "CNY",
          recommendation: "recommend_finetune",
          monthly_api_cost: "1200.00",
          monthly_self_hosted_cost: "150.00",
          monthly_savings: "1050.00",
          one_time_train_cost: "48.00",
          payback_days: "1.4",
          annual_net_savings: "12552.00",
          reasons: ["成本显著下降"],
          suggested_baseline: "先做小规模 LoRA",
        });
      }
      throw new Error(`Unexpected request: ${req.method} ${req.url}`);
    });

    const report = await estimateRoi(
      {
        monthly_requests: 100000,
        avg_input_tokens: 500,
        avg_output_tokens: 300,
        currency: "CNY",
        one_time_train_cost: 48,
      },
      "tok-1",
    );

    expect(report.recommendation).toBe("recommend_finetune");
    expect(report.payback_days).toBe("1.4");
    expect(report.annual_net_savings).toBe("12552.00");
    expect(recorded).toHaveLength(1);
    expect(JSON.parse(recorded[0].body ?? "{}")).toEqual({
      monthly_requests: 100000,
      avg_input_tokens: 500,
      avg_output_tokens: 300,
      currency: "CNY",
      one_time_train_cost: 48,
    });
  });
});

describe("Wave 2 API response parsers", () => {
  it("maps cleanup_remote_export, startModelExport target, runEvalJudge compact fields, and target_mismatch", async () => {
    installFetchRouter((req) => {
      if (
        req.method === "POST" &&
        req.url === "/api/projects/demo/model/exports/exp-1/remote-cleanup"
      ) {
        return jsonResponse({
          ok: true,
          export_id: "exp-1",
          target: "gpu-a",
          remote_job_id: "rj-1",
          cleaned: true,
          removed_paths: ["merged/a.safetensors"],
          freed_bytes: 4096,
          audit_ref: "aud-9",
        });
      }
      if (req.method === "POST" && req.url === "/api/projects/demo/model/exports") {
        return jsonResponse({
          job: {
            id: "j-1",
            kind: "export",
            status: "queued",
            project: "demo",
            command: "ftflow export --target gpu-a",
            created_at: "2026-12-29T00:00:00Z",
            exit_code: null,
            metrics: null,
          },
          target: "gpu-a",
          replayed: false,
        });
      }
      if (req.method === "POST" && req.url === "/api/projects/demo/eval/judge") {
        return jsonResponse({
          ref: "judge-2",
          status: "succeeded",
          provider: "openai",
          model: "gpt-4o-mini",
          blind: true,
          dual_order: true,
          seed: 7,
          judged_count: 2,
          failed_count: 0,
          wins: { base: 0, finetuned: 2, tie: 0 },
          position_consistency_rate: 1,
          inconsistent_count: 0,
          self_preference_warning: "warn-self",
          stopped_reason: null,
          audit_ref: "aud-2",
          replayed: false,
        });
      }
      throw new Error(`Unexpected request: ${req.method} ${req.url}`);
    });

    const cleanup = await cleanupRemoteExport("demo", "exp-1", true, "tok-1");
    expect(cleanup).toEqual({
      ok: true,
      export_id: "exp-1",
      remote_target: "gpu-a",
      remote_job_id: "rj-1",
      remote_cleaned: true,
      removed_paths: ["merged/a.safetensors"],
      freed_bytes: 4096,
      audit_ref: "aud-9",
    });

    const started = await startModelExport("demo", "tok-1", { format: "gguf", target: "gpu-a" });
    expect(started.target).toBe("gpu-a");

    const judgeRes = await runEvalJudge("demo", "tok-1", { dualOrder: true });
    expect(judgeRes.dual_order).toBe(true);
    expect(judgeRes.position_consistency_rate).toBe(1);
    expect(judgeRes.inconsistent_count).toBe(0);
    expect(judgeRes.self_preference_warning).toBe("warn-self");

    const err = new ApiError(409, "目标不一致", null, "先停止", 17, {
      code: 17,
      current_target: null,
      requested_target: "gpu-a",
      job_id: "pg-1",
    });
    expect(parsePlaygroundStartConflict(err)).toEqual({
      kind: "target_mismatch",
      detail: "目标不一致",
      hint: "先停止",
      code: 17,
      blocking_job: null,
      current_adapter: null,
      requested_adapter: null,
      current_target: null,
      requested_target: "gpu-a",
      job_id: "pg-1",
    });
  });
});

describe("Wave 2 error banners role=alert", () => {
  it("renders EvalComparePanel judge error with role=alert", async () => {
    installFetchRouter((req) => {
      if (req.method === "GET" && req.url === "/api/projects/demo/adapters") {
        return jsonResponse(buildAdaptersPayload());
      }
      if (req.method === "POST" && req.url === "/api/projects/demo/eval/judge") {
        return jsonResponse({ detail: "裁判服务暂不可用" }, 500);
      }
      throw new Error(`Unexpected request: ${req.method} ${req.url}`);
    });

    render(<EvalComparePanel name="demo" token="tok-1" />);
    fireEvent.click(screen.getByRole("button", { name: "预估裁判费用" }));
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("裁判服务暂不可用");
  });

  it("renders ExportDeployPanel error with role=alert", async () => {
    installFetchRouter((req) => {
      if (req.method === "GET" && req.url === "/api/projects/demo/adapters") {
        return jsonResponse(buildAdaptersPayload());
      }
      if (req.method === "GET" && req.url === "/api/llama-cpp/status") {
        return jsonResponse(buildLlamaStatus());
      }
      if (req.method === "GET" && req.url === "/api/projects/demo/model/exports") {
        return jsonResponse({ exports: [] });
      }
      if (req.method === "POST" && req.url === "/api/projects/demo/model/exports") {
        return jsonResponse({ detail: "导出预检失败" }, 500);
      }
      throw new Error(`Unexpected request: ${req.method} ${req.url}`);
    });

    render(<ExportDeployPanel name="demo" token="tok-1" />);
    await waitFor(() => {
      expect(screen.getByText("模型导出与本地部署")).toBeInTheDocument();
    });
    fireEvent.click(screen.getByRole("button", { name: "预检导出" }));
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("导出预检失败");
  });

  it("renders PlaygroundPanel error with role=alert", async () => {
    installFetchRouter((req) => {
      if (req.method === "GET" && req.url === "/api/projects/demo/adapters") {
        return jsonResponse(buildAdaptersPayload());
      }
      if (req.method === "GET" && req.url === "/api/projects/demo/playground/status") {
        return jsonResponse({
          running: false,
          ready: false,
          job_id: null,
          port: null,
          model: null,
          adapter: false,
          adapter_path: null,
          device: null,
          idle_timeout_s: 0,
        });
      }
      if (req.method === "POST" && req.url === "/api/projects/demo/playground/start") {
        return jsonResponse({ detail: "试聊启动失败" }, 500);
      }
      throw new Error(`Unexpected request: ${req.method} ${req.url}`);
    });

    render(<PlaygroundPanel name="demo" token="tok-1" />);
    await waitFor(() => {
      expect(screen.getByText("未启动")).toBeInTheDocument();
    });
    fireEvent.click(screen.getByRole("button", { name: "启动在线试聊" }));
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("试聊启动失败");
  });
});

