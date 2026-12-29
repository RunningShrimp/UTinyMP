import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError } from "../lib/api";
import { SynthDataWizard } from "./SynthDataWizard";

type RecordedRequest = {
  method: string;
  url: string;
  headers: Headers;
  body: unknown;
};

type FetchHandler = (req: RecordedRequest) => Response | Promise<Response>;

function jsonResponse(data: unknown, status = 200): Response {
  return new Response(JSON.stringify(data), {
    status,
    headers: { "content-type": "application/json" },
  });
}

function sseResponse(frames: readonly string[]): Response {
  const payload = frames.join("");
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      controller.enqueue(new TextEncoder().encode(payload));
      controller.close();
    },
  });
  return new Response(stream, {
    status: 200,
    headers: { "content-type": "text/event-stream" },
  });
}

function makeRawJob(overrides?: Partial<Record<string, unknown>>): Record<string, unknown> {
  return {
    id: "job-d1",
    project: "demo-app",
    kind: "distill.run",
    status: "queued",
    command: "ftflow distill run demo-app",
    log_path: "logs/job-d1.log",
    created_at: "2026-12-28T10:00:00Z",
    started_at: null,
    finished_at: null,
    exit_code: null,
    metrics: null,
    ...overrides,
  };
}

function makeRawSample(overrides?: Partial<Record<string, unknown>>): Record<string, unknown> {
  return {
    id: "sample-1",
    input: "如何申请退货？",
    content: "请在订单页提交申请。",
    reasoning_content: "先确认订单状态。",
    verdict: "pass",
    judge: null,
    error: null,
    status: "ok",
    trace_source: "raw",
    cost: 0.05,
    currency: "USD",
    tokens_in: 120,
    tokens_out: 240,
    truncated: false,
    cache_hit: false,
    teacher_model: "teacher-v1",
    provider: "openai",
    duration_ms: 850,
    evidence: null,
    judge_cost: null,
    judge_currency: null,
    edited_from: null,
    edited_at: null,
    audit_ref: null,
    ...overrides,
  };
}

function parseBody(raw: BodyInit | null | undefined): unknown {
  if (typeof raw !== "string") return undefined;
  return JSON.parse(raw) as unknown;
}

function stubApiFetch(handler: FetchHandler): RecordedRequest[] {
  const recorded: RecordedRequest[] = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      const req: RecordedRequest = {
        method: init?.method ?? "GET",
        url,
        headers: new Headers(init?.headers),
        body: parseBody(init?.body),
      };
      recorded.push(req);
      return handler(req);
    }),
  );
  return recorded;
}

function makeDefaultApi(overrides?: Partial<Record<string, FetchHandler>>): FetchHandler {
  return (req) => {
    const pathname = req.url.split("?")[0];
    const key = `${req.method} ${pathname}`;
    const custom = overrides?.[key];
    if (custom) return custom(req);
    if (req.method === "GET" && pathname === "/api/projects/demo-app/distill/seeds") {
      return jsonResponse({
        seeds: [
          { id: "s-1", input: "退款政策是什么？", domain: "after-sales" },
          { id: "s-2", input: "多久到账？" },
        ],
        count: 2,
        path: "distill/seeds.jsonl",
        snapshots: ["snap-001.jsonl"],
      });
    }
    if (req.method === "GET" && pathname === "/api/projects/demo-app/distill") {
      return jsonResponse({
        samples: 4,
        done: 3,
        failed: 1,
        cached: 1,
        spend: 0.25,
        currency: "USD",
        tokens_in: 500,
        tokens_out: 900,
        degraded: 0,
        truncated: 0,
        trace_file: "traces/v001.jsonl",
        cli: "ftflow distill status demo-app",
      });
    }
    if (req.method === "GET" && pathname === "/api/projects/demo-app/distill/report") {
      return jsonResponse({
        present: true,
        report: {
          cost: 0.25,
          currency: "USD",
          pass_rate: 0.75,
        },
        markdown: "# 蒸馏报告\n\n通过率 75%",
      });
    }
    if (req.method === "GET" && pathname === "/api/projects/demo-app/jobs") {
      return jsonResponse({ jobs: [] });
    }
    if (req.method === "GET" && pathname === "/api/projects/demo-app/distill/samples") {
      return jsonResponse({
        trace_file: "traces/v001.jsonl",
        trace_files: ["traces/v001.jsonl"],
        total: 1,
        offset: 0,
        limit: 20,
        samples: [makeRawSample()],
      });
    }
    return jsonResponse({ detail: `Unhandled mock request: ${key}` }, 404);
  };
}

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("SynthDataWizard", () => {
  it("loads seeds, distill status, report, and samples on mount", async () => {
    const calls = stubApiFetch(makeDefaultApi());

    render(<SynthDataWizard name="demo-app" token="tok-1" />);

    await waitFor(() => {
      expect(screen.getByLabelText("种子 1 输入")).toHaveValue("退款政策是什么？");
    });
    expect(screen.getByLabelText("种子 2 输入")).toHaveValue("多久到账？");
    expect(screen.getByRole("tab", { name: "阶段 1 · 种子（2）" })).toHaveAttribute("aria-selected", "true");
    expect(screen.getByRole("tab", { name: "阶段 2 · 合成精修与打包（3）" })).toBeInTheDocument();
    expect(screen.getByText("历史快照 1")).toBeInTheDocument();

    const seedsCall = calls.find((c) => c.url.endsWith("/distill/seeds"));
    expect(seedsCall?.headers.get("Authorization")).toBe("Bearer tok-1");
    expect(calls.some((c) => c.url.endsWith("/distill/samples?offset=0&limit=20"))).toBe(true);

    fireEvent.click(screen.getByRole("tab", { name: "阶段 2 · 合成精修与打包（3）" }));

    const reportRegion = screen.getByRole("region", { name: "蒸馏报告摘要" });
    expect(within(reportRegion).getByText("样本 4")).toBeInTheDocument();
    expect(within(reportRegion).getByText("完成 3")).toBeInTheDocument();
    expect(within(reportRegion).getByText("失败 1")).toBeInTheDocument();
    expect(within(reportRegion).getByText("花费：0.25 USD")).toBeInTheDocument();
    expect(within(reportRegion).getByText("traces/v001.jsonl")).toBeInTheDocument();
    expect(screen.getByText("sample-1")).toBeInTheDocument();
  });

  it("supports adding rows, bulk-pasting with duplicate guard, and saving seeds", async () => {
    let savedSeedRows: unknown = null;
    const calls = stubApiFetch(
      makeDefaultApi({
        "GET /api/projects/demo-app/distill/seeds": () =>
          jsonResponse({
            seeds: [{ id: "s-1", input: "初始问题", domain: "faq" }],
            count: 1,
            path: "distill/seeds.jsonl",
            snapshots: [],
          }),
        "PUT /api/projects/demo-app/distill/seeds": (req) => {
          savedSeedRows = req.body;
          return jsonResponse({
            ok: true,
            count: 4,
            path: "distill/seeds.jsonl",
            snapshot: "snap-002.jsonl",
            sha256: "abc123",
            audit_ref: "aud-seeds-1",
          });
        },
      }),
    );

    render(<SynthDataWizard name="demo-app" token="tok-1" />);
    await waitFor(() => {
      expect(screen.getByLabelText("种子 1 输入")).toHaveValue("初始问题");
    });

    fireEvent.click(screen.getByRole("button", { name: "新增一行" }));
    fireEvent.change(screen.getByLabelText("种子 2 输入"), { target: { value: "手动新增问题" } });

    const bulkBox = screen.getByLabelText(/批量粘贴种子/);
    fireEvent.change(bulkBox, {
      target: { value: '{"id": "s-1", "input": "重复 ID"}' },
    });
    fireEvent.click(screen.getByRole("button", { name: "应用批量种子（1 条）" }));
    expect(screen.getByRole("alert")).toHaveTextContent(
      "批量追加失败：以下种子 ID 与现有列表重复（s-1）",
    );

    fireEvent.change(bulkBox, {
      target: { value: '纯文本种子\n{"id": "s-3", "input": "JSONL 种子"}' },
    });
    fireEvent.click(screen.getByRole("button", { name: "应用批量种子（2 条）" }));
    expect(screen.getByLabelText("种子 3 输入")).toHaveValue("纯文本种子");
    expect(screen.getByLabelText("种子 4 输入")).toHaveValue("JSONL 种子");
    expect(screen.getByRole("status")).toHaveTextContent("已载入 2 条草稿种子");

    fireEvent.click(screen.getByRole("button", { name: "保存种子版本" }));
    await waitFor(() => {
      expect(screen.getByRole("status")).toHaveTextContent("已保存 4 条种子（快照：snap-002.jsonl）。");
    });

    const putCall = calls.find((c) => c.method === "PUT" && c.url.endsWith("/distill/seeds"));
    expect(putCall?.headers.get("Idempotency-Key")).toBeTruthy();
    expect(savedSeedRows).toEqual({
      seeds: [
        { id: "s-1", input: "初始问题", domain: "faq" },
        { input: "手动新增问题" },
        { input: "纯文本种子" },
        { id: "s-3", input: "JSONL 种子" },
      ],
    });
  });

  it("handles Stage 1 seed generation dry-run estimate, missing-key guard, and confirmation", async () => {
    let estimateCount = 0;
    const calls = stubApiFetch(
      makeDefaultApi({
        "POST /api/projects/demo-app/distill/seeds/generate": (req) => {
          const body = req.body as Record<string, unknown>;
          if (body.dry_run === true) {
            estimateCount += 1;
            if (estimateCount === 1) {
              return jsonResponse({
                configured: true,
                provider: "openai",
                base_url: "/proxy",
                model: "gpt-4o-mini",
                has_api_key: false,
                count: 5,
                timeout_s: 30,
                append: false,
                estimated_tokens_in: 100,
                estimated_tokens_out: 400,
                requires_confirm: true,
                warnings: ["请先配置 API Key"],
              });
            }
            return jsonResponse({
              configured: true,
              provider: "ollama",
              base_url: "/local",
              model: "qwen2.5:7b",
              has_api_key: false,
              count: 5,
              timeout_s: 30,
              append: false,
              estimated_tokens_in: 120,
              estimated_tokens_out: 600,
              requires_confirm: true,
              warnings: [],
            });
          }
          return jsonResponse({
            ok: true,
            generated: 2,
            count: 2,
            added_seeds: [
              { id: "gen-1", input: "生成问题 A" },
              { id: "gen-2", input: "生成问题 B" },
            ],
            seeds: [
              { id: "gen-1", input: "生成问题 A" },
              { id: "gen-2", input: "生成问题 B" },
            ],
            snapshot: "snap-gen.jsonl",
            path: "distill/seeds.jsonl",
            audit_ref: "aud-gen",
          });
        },
      }),
    );

    render(<SynthDataWizard name="demo-app" token="tok-1" />);
    await waitFor(() => {
      expect(screen.getByLabelText("种子 1 输入")).toBeInTheDocument();
    });

    fireEvent.change(screen.getByLabelText(/目标描述/), { target: { value: "  售后退款问答  " } });
    fireEvent.change(screen.getByLabelText(/风格提示/), { target: { value: "口语化" } });
    fireEvent.change(screen.getByLabelText(/生成条数/), { target: { value: "5" } });
    fireEvent.click(screen.getByLabelText("追加到现有种子列表"));

    fireEvent.click(screen.getByRole("button", { name: "预估种子生成" }));
    const blockedCard = await screen.findByRole("region", { name: "种子生成预估确认" });
    expect(within(blockedCard).getByText("缺少 API Key")).toBeInTheDocument();
    expect(within(blockedCard).getByText("请先配置 API Key")).toBeInTheDocument();
    expect(within(blockedCard).getByRole("button", { name: "确认生成种子" })).toBeDisabled();

    fireEvent.click(within(blockedCard).getByRole("button", { name: "取消" }));
    expect(screen.queryByRole("region", { name: "种子生成预估确认" })).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "预估种子生成" }));
    const localCard = await screen.findByRole("region", { name: "种子生成预估确认" });
    expect(within(localCard).getByText("本地免密钥")).toBeInTheDocument();
    expect(within(localCard).getByText("模式：替换现有种子")).toBeInTheDocument();
    expect(within(localCard).getByText("预估 Token：入 120 / 出 600")).toBeInTheDocument();

    fireEvent.click(within(localCard).getByRole("button", { name: "确认生成种子" }));
    await waitFor(() => {
      expect(screen.getByRole("status")).toHaveTextContent(
        "已生成 2 条候选种子，当前共 2 条（已保存快照）。",
      );
    });

    const genCalls = calls.filter(
      (c) => c.method === "POST" && c.url.endsWith("/distill/seeds/generate"),
    );
    expect(genCalls).toHaveLength(3);
    expect(genCalls[0].headers.get("Idempotency-Key")).toBeNull();
    expect(genCalls[0].body).toEqual({
      goal: "售后退款问答",
      count: 5,
      style: "口语化",
      append: false,
      dry_run: true,
    });
    expect(genCalls[2].headers.get("Idempotency-Key")).toBeTruthy();
    expect(genCalls[2].body).toEqual({
      goal: "售后退款问答",
      count: 5,
      style: "口语化",
      append: false,
      dry_run: false,
      confirm: true,
    });
  });

  it("handles Stage 2 distill plan dry-run, R4 approval gate, start run, and SSE progress", async () => {
    let jobStatus: "none" | "running" | "succeeded" = "none";
    const calls = stubApiFetch(
      makeDefaultApi({
        "GET /api/projects/demo-app/jobs": () =>
          jsonResponse({
            jobs: jobStatus === "none" ? [] : [makeRawJob({ id: "job-d9", status: jobStatus })],
          }),
        "POST /api/projects/demo-app/distill/plan": () =>
          jsonResponse({
            samples: 3,
            tokens_in_per_sample: 200,
            tokens_out_per_sample: 600,
            total_cost: null,
            currency: "UNPRICED",
            assumptions: ["按当前种子核算"],
            unpriced: true,
            has_budget: false,
            cli: "ftflow distill plan demo-app",
          }),
        "POST /api/projects/demo-app/distill/run": () => {
          jobStatus = "running";
          return jsonResponse({
            job: makeRawJob({ id: "job-d9", status: "running" }),
            cli: "ftflow distill run demo-app",
          });
        },
        "GET /api/projects/demo-app/jobs/job-d9/logs": () => {
          jobStatus = "succeeded";
          return sseResponse([
            'data: {"type":"log","text":"[distill-progress] {\\"completed\\":1,\\"total\\":2,\\"done\\":1,\\"failed\\":0,\\"cached\\":0}\\n"}\n\n',
            'data: {"type":"done","status":"succeeded"}\n\n',
          ]);
        },
      }),
    );

    render(<SynthDataWizard name="demo-app" token="tok-1" />);
    await waitFor(() => {
      expect(screen.getByRole("tab", { name: "阶段 2 · 合成精修与打包（3）" })).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("tab", { name: "阶段 2 · 合成精修与打包（3）" }));
    fireEvent.change(screen.getByLabelText("预估单条 Token"), { target: { value: "800" } });
    fireEvent.click(screen.getByRole("button", { name: "预估成本" }));

    const planRegion = await screen.findByRole("region", { name: "蒸馏成本预估" });
    expect(within(planRegion).getByText("成本预估（3 条种子）")).toBeInTheDocument();
    expect(within(planRegion).getByText("未配置预算上限")).toBeInTheDocument();

    const startBtn = screen.getByRole("button", { name: "确认并开始合成" });
    expect(startBtn).toBeDisabled();

    const approvalRegion = screen.getByRole("region", { name: "R4 费用与预算显式确认" });
    fireEvent.click(within(approvalRegion).getByRole("checkbox"));
    expect(startBtn).toBeEnabled();

    fireEvent.change(screen.getByLabelText(/目标条数/), { target: { value: "3" } });
    fireEvent.change(screen.getByLabelText(/并发数/), { target: { value: "2" } });
    fireEvent.click(startBtn);

    await waitFor(() => {
      expect(screen.getByRole("region", { name: "合成任务进度" })).toBeInTheDocument();
    });
    await waitFor(() => {
      expect(screen.getByRole("progressbar", { name: "合成任务进度" })).toHaveAttribute(
        "aria-valuenow",
        "50",
      );
    });
    expect(screen.getByText("进度：1 / 2（50%）")).toBeInTheDocument();

    const planCall = calls.find((c) => c.method === "POST" && c.url.endsWith("/distill/plan"));
    expect(planCall?.body).toEqual({ tokens_per_sample: 800 });

    const runCall = calls.find((c) => c.method === "POST" && c.url.endsWith("/distill/run"));
    expect(runCall?.headers.get("Idempotency-Key")).toBeTruthy();
    expect(runCall?.body).toEqual({ limit: 3, concurrency: 2, approve: true });
  });

  it("filters samples and edits a sample into an immutable new trace version", async () => {
    const calls = stubApiFetch(
      makeDefaultApi({
        "PUT /api/projects/demo-app/distill/samples/sample-1": (req) => {
          const patch = req.body as Record<string, unknown>;
          return jsonResponse({
            ok: true,
            sample_id: "sample-1",
            edited_from: "traces/v001.jsonl",
            trace_file: "traces/v002.jsonl",
            audit_ref: "aud-edit-1",
            sample: makeRawSample({
              content: patch.content,
              reasoning_content: patch.reasoning_content,
              verdict: patch.verdict,
            }),
          });
        },
      }),
    );

    render(<SynthDataWizard name="demo-app" token="tok-1" />);
    await waitFor(() => {
      expect(screen.getByRole("tab", { name: "阶段 2 · 合成精修与打包（3）" })).toBeInTheDocument();
    });
    fireEvent.click(screen.getByRole("tab", { name: "阶段 2 · 合成精修与打包（3）" }));

    const workbench = screen.getByRole("region", { name: "样本精修工作台" });
    fireEvent.change(within(workbench).getByLabelText("状态"), { target: { value: "ok" } });
    fireEvent.change(within(workbench).getByLabelText("判定"), { target: { value: "pass" } });

    await waitFor(() => {
      expect(
        calls.some((c) => c.url.endsWith("/distill/samples?status=ok&verdict=pass&offset=0&limit=20")),
      ).toBe(true);
    });

    fireEvent.click(within(workbench).getByRole("button", { name: "编辑" }));
    const editor = within(workbench).getByRole("region", { name: "编辑样本 sample-1" });
    fireEvent.change(within(editor).getByLabelText("输出内容 (content)"), {
      target: { value: "修订后的答复" },
    });
    fireEvent.change(within(editor).getByLabelText("思考链 (reasoningContent)"), {
      target: { value: "修订后的推理" },
    });
    fireEvent.change(within(editor).getByLabelText("判定 (verdict)"), {
      target: { value: "fail" },
    });
    fireEvent.click(within(editor).getByRole("button", { name: "保存新版本" }));

    await waitFor(() => {
      expect(screen.getByRole("status")).toHaveTextContent(
        "样本 sample-1 已保存至新版本 traces/v002.jsonl（原版本 traces/v001.jsonl 未覆盖）。",
      );
    });

    const editCall = calls.find(
      (c) => c.method === "PUT" && c.url.endsWith("/distill/samples/sample-1"),
    );
    expect(editCall?.headers.get("Idempotency-Key")).toBeTruthy();
    expect(editCall?.body).toEqual({
      content: "修订后的答复",
      reasoning_content: "修订后的推理",
      verdict: "fail",
    });
  });

  it("paginates samples and rolls back to the previous page after deleting its last row", async () => {
    let deleted = false;
    const sampleUrls: string[] = [];
    const calls = stubApiFetch(
      makeDefaultApi({
        "GET /api/projects/demo-app/distill/samples": (req) => {
          sampleUrls.push(req.url);
          if (req.url.includes("offset=1")) {
            return jsonResponse({
              trace_file: "traces/v001.jsonl",
              trace_files: ["traces/v001.jsonl"],
              total: 2,
              offset: 1,
              limit: 1,
              samples: [makeRawSample({ id: "sample-2", input: "第二页样本" })],
            });
          }
          return jsonResponse({
            trace_file: deleted ? "traces/v002.jsonl" : "traces/v001.jsonl",
            trace_files: ["traces/v001.jsonl"],
            total: deleted ? 1 : 2,
            offset: 0,
            limit: 1,
            samples: [makeRawSample({ id: "sample-1", input: "第一页样本" })],
          });
        },
        "DELETE /api/projects/demo-app/distill/samples/sample-2": () => {
          deleted = true;
          return jsonResponse({
            ok: true,
            sample_id: "sample-2",
            edited_from: "traces/v001.jsonl",
            trace_file: "traces/v002.jsonl",
            removed: 1,
            remaining: 1,
            audit_ref: "aud-del-1",
          });
        },
      }),
    );

    render(<SynthDataWizard name="demo-app" token="tok-1" />);
    await waitFor(() => {
      expect(screen.getByRole("tab", { name: "阶段 2 · 合成精修与打包（3）" })).toBeInTheDocument();
    });
    fireEvent.click(screen.getByRole("tab", { name: "阶段 2 · 合成精修与打包（3）" }));

    const workbench = screen.getByRole("region", { name: "样本精修工作台" });
    await waitFor(() => {
      expect(within(workbench).getByText("sample-1")).toBeInTheDocument();
    });

    fireEvent.click(within(workbench).getByRole("button", { name: "下一页" }));
    await waitFor(() => {
      expect(within(workbench).getByText("sample-2")).toBeInTheDocument();
    });

    fireEvent.click(within(workbench).getByRole("button", { name: "删除" }));
    const confirmCard = within(workbench).getByRole("region", { name: "确认删除样本 sample-2" });
    fireEvent.click(within(confirmCard).getByRole("button", { name: "确认删除" }));

    await waitFor(() => {
      expect(screen.getByRole("status")).toHaveTextContent(
        "已删除样本 sample-2 并生成新版本 traces/v002.jsonl（剩余 1 条）。",
      );
    });
    await waitFor(() => {
      expect(within(workbench).getByText("sample-1")).toBeInTheDocument();
    });

    const delCall = calls.find(
      (c) => c.method === "DELETE" && c.url.endsWith("/distill/samples/sample-2"),
    );
    expect(delCall?.headers.get("Idempotency-Key")).toBeTruthy();
    expect(sampleUrls.at(-1)).toContain("offset=0");
  });

  it("validates package version and packages dataset into training splits", async () => {
    const onPackaged = vi.fn();
    const calls = stubApiFetch(
      makeDefaultApi({
        "POST /api/projects/demo-app/distill/package": () =>
          jsonResponse({
            version: "v003",
            path: "datasets/processed/v003",
            rows: 12,
            excluded: { failed: 1 },
            input_hash: "sha256-xyz",
            training: {
              dir: "datasets/validated",
              splits: { train: 10, val: 2 },
              hashes: { train: "h1", val: "h2" },
              dataset_yaml: "datasets/validated/dataset.yaml",
              backup: "processed/v002",
            },
            warnings: ["已排除 1 条失败样本"],
            audit_ref: "aud-pkg-3",
          }),
      }),
    );

    render(<SynthDataWizard name="demo-app" token="tok-1" onPackaged={onPackaged} />);
    await waitFor(() => {
      expect(screen.getByRole("tab", { name: "阶段 2 · 合成精修与打包（3）" })).toBeInTheDocument();
    });
    fireEvent.click(screen.getByRole("tab", { name: "阶段 2 · 合成精修与打包（3）" }));

    fireEvent.click(screen.getByRole("button", { name: "打包进入训练（覆盖前自动备份）" }));
    const confirmRegion = screen.getByRole("region", { name: "打包入训确认" });
    const versionInput = within(confirmRegion).getByLabelText(/版本号/);
    const confirmBtn = within(confirmRegion).getByRole("button", { name: "确认打包入训" });

    fireEvent.change(versionInput, { target: { value: "bad-ver" } });
    expect(within(confirmRegion).getByRole("alert")).toHaveTextContent(
      "版本号格式须为 v001 或纯数字（1..6 位）。",
    );
    expect(confirmBtn).toBeDisabled();

    fireEvent.change(versionInput, { target: { value: "v003" } });
    expect(confirmBtn).toBeEnabled();
    fireEvent.click(confirmBtn);

    const resultRegion = await screen.findByRole("region", { name: "打包结果" });
    expect(within(resultRegion).getByText("版本：v003")).toBeInTheDocument();
    expect(within(resultRegion).getByText("样本数：12")).toBeInTheDocument();
    expect(within(resultRegion).getByText("审计：aud-pkg-3")).toBeInTheDocument();
    expect(within(resultRegion).getByText("备份：processed/v002")).toBeInTheDocument();
    expect(within(resultRegion).getByRole("alert")).toHaveTextContent("已排除 1 条失败样本");
    expect(screen.getByRole("status")).toHaveTextContent(
      "已打包版本 v003（12 条）并同步至训练目录。",
    );
    expect(onPackaged).toHaveBeenCalledTimes(1);

    const pkgCall = calls.find((c) => c.method === "POST" && c.url.endsWith("/distill/package"));
    expect(pkgCall?.headers.get("Idempotency-Key")).toBeTruthy();
    expect(pkgCall?.body).toEqual({
      confirm: true,
      to_training: true,
      version: "v003",
    });
  });

  it("shows an error alert on API failure and delegates 401 errors to onAuthError", async () => {
    stubApiFetch(
      makeDefaultApi({
        "GET /api/projects/demo-app/distill/seeds": () =>
          jsonResponse(
            {
              detail: "种子文件损坏",
              hint: "请检查 seeds.jsonl 格式",
            },
            500,
          ),
      }),
    );

    const { unmount } = render(<SynthDataWizard name="demo-app" token="tok-1" />);
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("读取种子列表失败：500 种子文件损坏");
    expect(alert).toHaveTextContent("提示：请检查 seeds.jsonl 格式");
    unmount();

    const onAuthError = vi.fn();
    stubApiFetch(
      makeDefaultApi({
        "GET /api/projects/demo-app/distill/seeds": () =>
          jsonResponse({ detail: "令牌无效" }, 401),
      }),
    );

    render(<SynthDataWizard name="demo-app" token="expired" onAuthError={onAuthError} />);
    await waitFor(() => {
      expect(onAuthError).toHaveBeenCalledTimes(1);
    });
    const firstArg: unknown = onAuthError.mock.calls[0]?.[0];
    expect(firstArg).toBeInstanceOf(ApiError);
    expect((firstArg as ApiError).status).toBe(401);
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });
});
