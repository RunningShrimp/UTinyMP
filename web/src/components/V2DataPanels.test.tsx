import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError } from "../lib/api/client";
import { planDistillV2 } from "../lib/api/v2_data";
import { DistillV2Panel } from "./DistillV2Panel";
import { DocIngestPanel } from "./DocIngestPanel";
import { TraceImportPanel } from "./TraceImportPanel";

type RecordedRequest = {
  method: string;
  url: string;
  headers: Headers;
  body: BodyInit | null | undefined;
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
        body: init?.body,
      };
      recorded.push(req);
      return handler(req);
    }),
  );
  return recorded;
}

function parseJsonBody(body: BodyInit | null | undefined): Record<string, unknown> {
  if (typeof body !== "string") return {};
  return JSON.parse(body) as Record<string, unknown>;
}

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("DocIngestPanel", () => {
  it("does not fetch on mount, detects engines, uploads multipart FormData without Content-Type, and retries to-seeds with stable Idempotency-Key", async () => {
    let failSeedOnce = true;
    const onDataChanged = vi.fn();
    const recorded = installFetchRouter((req) => {
      if (req.method === "GET" && req.url === "/api/data/doc-engines") {
        return jsonResponse({
          builtin: true,
          docling: true,
          mineru: false,
          supported_extensions: [".docx", ".html", ".md", ".pdf", ".txt"],
        });
      }
      if (req.method === "POST" && req.url === "/api/projects/demo/data/documents/parse") {
        return jsonResponse({
          filename: "guide.md",
          format: "md",
          engine_used: "builtin",
          sections_count: 2,
          chunks_count: 3,
          group_count: 2,
          split_preview: { train: 2, valid: 1, test: 0 },
          preview_chunks: [
            {
              chunk_id: "g1-000",
              group_id: "g1",
              section_title: "第一章",
              text: "文档第一段内容。",
              char_count: 8,
              estimated_tokens: 6,
            },
          ],
          warnings: ["章节组数少于 3，无法同时填满 train/valid/test 三个分片"],
        });
      }
      if (req.method === "POST" && req.url === "/api/projects/demo/data/documents/to-seeds") {
        if (failSeedOnce) {
          failSeedOnce = false;
          return jsonResponse({ detail: "临时写入冲突" }, 500);
        }
        return jsonResponse(
          {
            ok: true,
            written: 1,
            seeds_path: "distill/tasks/seeds.jsonl",
            backup_path: "distill/tasks/seeds.bak-001.jsonl",
            group_count: 1,
            replayed: false,
          },
          201,
        );
      }
      throw new Error(`Unexpected request: ${req.method} ${req.url}`);
    });

    render(<DocIngestPanel name="demo" token="tok-1" onDataChanged={onDataChanged} />);
    expect(recorded).toHaveLength(0);

    fireEvent.click(screen.getByRole("button", { name: "检测解析引擎" }));
    await waitFor(() => {
      expect(screen.getByText("builtin: 可用")).toBeInTheDocument();
    });
    expect(screen.getByText("docling: 已安装")).toBeInTheDocument();
    expect(screen.getByText("mineru: 未安装")).toBeInTheDocument();
    expect(recorded[0].headers.get("Authorization")).toBe("Bearer tok-1");

    const fileInput = screen.getByLabelText("选择文档文件") as HTMLInputElement;
    const docFile = new File(["# 第一章\n文档第一段内容。"], "guide.md", {
      type: "text/markdown",
    });
    fireEvent.change(fileInput, { target: { files: [docFile] } });
    fireEvent.change(screen.getByLabelText("解析引擎"), { target: { value: "builtin" } });
    fireEvent.change(screen.getByLabelText("单块最大字符数（max_chars）"), {
      target: { value: "800" },
    });
    fireEvent.change(screen.getByLabelText("块间重叠字符数（overlap_chars）"), {
      target: { value: "100" },
    });

    fireEvent.click(screen.getByRole("button", { name: "解析预览" }));
    await waitFor(() => {
      expect(screen.getByText("章节 2 · 切块 3 · 分组 2")).toBeInTheDocument();
    });
    expect(screen.getByText("train: 2")).toBeInTheDocument();
    expect(screen.getByText("valid: 1")).toBeInTheDocument();
    expect(
      screen.getByText("章节组数少于 3，无法同时填满 train/valid/test 三个分片"),
    ).toBeInTheDocument();
    expect(screen.getByText("g1-000")).toBeInTheDocument();

    const parseCall = recorded.find((r) => r.url.endsWith("/data/documents/parse"));
    expect(parseCall).toBeDefined();
    expect(parseCall?.headers.get("Authorization")).toBe("Bearer tok-1");
    expect(parseCall?.headers.get("Content-Type")).toBeNull();
    expect(parseCall?.body).toBeInstanceOf(FormData);
    const form = parseCall?.body as FormData;
    expect(form.get("file")).toBeInstanceOf(File);
    expect(form.get("engine")).toBe("builtin");
    expect(form.get("max_chars")).toBe("800");
    expect(form.get("overlap_chars")).toBe("100");

    fireEvent.change(screen.getByLabelText("指令前缀（可选）"), {
      target: { value: "请总结以下内容" },
    });
    const saveBtn = screen.getByRole("button", { name: "写入蒸馏种子" });
    fireEvent.click(saveBtn);
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("临时写入冲突");
    expect(onDataChanged).not.toHaveBeenCalled();

    fireEvent.click(saveBtn);
    await waitFor(() => {
      expect(screen.getByText(/已写入 1 条蒸馏种子/)).toBeInTheDocument();
    });
    expect(onDataChanged).toHaveBeenCalledTimes(1);

    const seedCalls = recorded.filter((r) => r.url.endsWith("/data/documents/to-seeds"));
    expect(seedCalls).toHaveLength(2);
    const firstKey = seedCalls[0].headers.get("Idempotency-Key");
    const secondKey = seedCalls[1].headers.get("Idempotency-Key");
    expect(firstKey).toBeTruthy();
    expect(secondKey).toBe(firstKey);
    expect(parseJsonBody(seedCalls[1].body)).toEqual({
      chunks: [
        {
          chunk_id: "g1-000",
          group_id: "g1",
          section_title: "第一章",
          text: "文档第一段内容。",
          char_count: 8,
          estimated_tokens: 6,
        },
      ],
      instruction_prefix: "请总结以下内容",
    });
  });

  it("renders alert and forwards 401 errors to onAuthError", async () => {
    const onAuthError = vi.fn();
    installFetchRouter(() => jsonResponse({ detail: "凭证已过期" }, 401));

    render(<DocIngestPanel name="demo" token="bad-tok" onAuthError={onAuthError} />);
    fireEvent.click(screen.getByRole("button", { name: "检测解析引擎" }));

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("凭证已过期");
    expect(onAuthError).toHaveBeenCalledTimes(1);
    const errArg = onAuthError.mock.calls[0][0];
    expect(errArg).toBeInstanceOf(ApiError);
    expect((errArg as ApiError).status).toBe(401);
  });
});

describe("TraceImportPanel", () => {
  it("does not fetch on mount, loads file via text(), warns on secret_detected, and retries import with stable Idempotency-Key", async () => {
    let failImportOnce = true;
    const onDataChanged = vi.fn();
    const recorded = installFetchRouter((req) => {
      if (req.method === "POST" && req.url === "/api/projects/demo/data/traces/parse") {
        return jsonResponse({
          format_detected: "openai_jsonl",
          total_lines: 2,
          parsed_count: 1,
          skipped_count: 1,
          stripped_system_count: 1,
          pii_counts: { SECRET: 1, EMAIL: 2 },
          redacted_pii_count: 3,
          rejected_pii_count: 0,
          secret_detected: true,
          blocked_by_secret: true,
          warnings: ["检测到潜在密钥"],
          preview_rows: [
            {
              messages: [
                { role: "user", content: "我的邮箱是 [EMAIL]" },
                { role: "assistant", content: "收到，已处理。" },
              ],
            },
          ],
        });
      }
      if (req.method === "POST" && req.url === "/api/projects/demo/data/traces/import") {
        if (failImportOnce) {
          failImportOnce = false;
          return jsonResponse({ detail: "网络抖动" }, 500);
        }
        return jsonResponse(
          {
            ok: true,
            format_detected: "openai_jsonl",
            total_lines: 2,
            parsed_count: 1,
            skipped_count: 1,
            stripped_system_count: 1,
            pii_counts: { SECRET: 1, EMAIL: 2 },
            redacted_pii_count: 3,
            rejected_pii_count: 0,
            secret_detected: true,
            blocked_by_secret: false,
            warnings: [],
            imported_count: 1,
            filtered_test_overlap_count: 0,
            rows: 10,
            snapshot: "v002",
            readiness: null,
            profile_warning: null,
            audit_ref: "aud-trace-1",
            source_tag: "trace",
            rebuilt: true,
            rebuild_error: null,
            leakage: null,
            replayed: false,
          },
          201,
        );
      }
      throw new Error(`Unexpected request: ${req.method} ${req.url}`);
    });

    render(<TraceImportPanel name="demo" token="tok-1" onDataChanged={onDataChanged} />);
    expect(recorded).toHaveLength(0);

    const traceContent =
      '{"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"hello"}]}';
    const traceFile = new File([traceContent], "prod.jsonl", { type: "application/jsonl" });
    Object.defineProperty(traceFile, "text", {
      value: vi.fn(async () => traceContent),
    });
    fireEvent.change(screen.getByLabelText("选择 Trace 文件（.jsonl / .json）"), {
      target: { files: [traceFile] },
    });
    await waitFor(() => {
      expect(screen.getByLabelText("Trace 内容（JSON / JSONL）")).toHaveValue(traceContent);
    });
    expect(recorded).toHaveLength(0);

    fireEvent.change(screen.getByLabelText("Trace 格式"), { target: { value: "openai_jsonl" } });
    fireEvent.change(screen.getByLabelText("剥离 System Prompt"), { target: { value: "all" } });
    fireEvent.change(screen.getByLabelText("PII 处理模式"), { target: { value: "detect" } });

    fireEvent.click(screen.getByRole("button", { name: "解析预览" }));
    const secretAlert = await screen.findByRole("alert");
    expect(secretAlert).toHaveTextContent("检测到密钥");
    expect(secretAlert).toHaveTextContent("fail-closed");
    expect(screen.getByText("格式：openai_jsonl")).toBeInTheDocument();
    expect(screen.getByText("解析 1 条")).toBeInTheDocument();
    expect(screen.getByText("跳过 1 条")).toBeInTheDocument();
    expect(screen.getByText("剥离 System：1")).toBeInTheDocument();
    expect(screen.getByText("SECRET: 1")).toBeInTheDocument();
    expect(screen.getByText("EMAIL: 2")).toBeInTheDocument();
    expect(screen.getByText(/\[user\] 我的邮箱是 \[EMAIL\]/)).toBeInTheDocument();

    fireEvent.click(screen.getByLabelText("导入后重建训练集（rebuild）"));
    const importBtn = screen.getByRole("button", { name: "导入 Trace" });
    fireEvent.click(importBtn);
    await waitFor(() => {
      expect(screen.getByText(/网络抖动/)).toBeInTheDocument();
    });
    expect(onDataChanged).not.toHaveBeenCalled();

    fireEvent.click(importBtn);
    await waitFor(() => {
      expect(screen.getByText(/已导入 1 条样本/)).toBeInTheDocument();
    });
    expect(onDataChanged).toHaveBeenCalledTimes(1);

    const importCalls = recorded.filter((r) => r.url.endsWith("/data/traces/import"));
    expect(importCalls).toHaveLength(2);
    const firstKey = importCalls[0].headers.get("Idempotency-Key");
    const secondKey = importCalls[1].headers.get("Idempotency-Key");
    expect(firstKey).toBeTruthy();
    expect(secondKey).toBe(firstKey);
    expect(parseJsonBody(importCalls[1].body)).toEqual({
      content: traceContent,
      format: "openai_jsonl",
      strip_system_prompt: "all",
      pii_mode: "detect",
      rebuild: true,
    });
  });

  it("forwards 401 errors from trace parse to onAuthError", async () => {
    const onAuthError = vi.fn();
    installFetchRouter(() => jsonResponse({ detail: "未授权" }, 401));

    render(<TraceImportPanel name="demo" token="expired" onAuthError={onAuthError} />);
    fireEvent.change(screen.getByLabelText("Trace 内容（JSON / JSONL）"), {
      target: { value: '{"messages":[]}' },
    });
    fireEvent.click(screen.getByRole("button", { name: "解析预览" }));

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("未授权");
    expect(onAuthError).toHaveBeenCalledTimes(1);
    expect((onAuthError.mock.calls[0][0] as ApiError).status).toBe(401);
  });
});

describe("DistillV2Panel", () => {
  it("does not fetch on mount, plans OPD and SDFT dry-runs without cross-branch keys, and renders VRAM/recipe", async () => {
    const recorded = installFetchRouter((req) => {
      if (req.method === "POST" && req.url === "/api/projects/demo/distill/v2/plan") {
        const payload = parseJsonBody(req.body);
        if (payload.mode === "opd") {
          return jsonResponse({
            mode: "opd",
            project_name: "demo",
            dry_run: true,
            requires_external_teacher: true,
            requires_prefix_full_vocab_logprobs: true,
            teacher_endpoint: "http://127.0.0.1:8000/v1",
            student_params_b: 7,
            teacher_params_b: 32,
            vram_estimate: {
              estimated_total_vram_gb: 18.5,
              logits_vram_saved_gb: 3.9,
              teacher_requires_local_vram: false,
            },
            token_budget: { sample_count: 200, max_seq_len: 2048, max_total_tokens: 409600 },
            warnings: ["请确认教师服务支持 prefix full-vocab logprobs"],
            recipe: { schema_version: "distill-v2/1", method: "opd" },
          });
        }
        return jsonResponse({
          mode: "sdft",
          project_name: "demo",
          dry_run: true,
          requires_external_teacher: false,
          base_params_b: 7,
          vram_estimate: {
            base_weights_gb: 14,
            ema_adapter_vram_gb: 0.28,
            estimated_total_vram_gb: 16.9,
          },
          token_budget: { sample_count: 100, replay_samples: 15, effective_total_samples: 115 },
          warnings: [],
          recipe: { schema_version: "distill-v2/1", method: "sdft" },
        });
      }
      throw new Error(`Unexpected request: ${req.method} ${req.url}`);
    });

    render(<DistillV2Panel name="demo" token="tok-1" />);
    expect(recorded).toHaveLength(0);

    fireEvent.click(screen.getByRole("button", { name: "生成干跑规划" }));
    await waitFor(() => {
      expect(screen.getByText("18.5000")).toBeInTheDocument();
    });
    expect(screen.getByText("3.9000")).toBeInTheDocument();
    expect(screen.getByText("需要外部教师端点")).toBeInTheDocument();
    expect(screen.getByText("请确认教师服务支持 prefix full-vocab logprobs")).toBeInTheDocument();
    expect(screen.getByText(/"method": "opd"/)).toBeInTheDocument();

    const opdBody = parseJsonBody(recorded[0].body);
    expect(opdBody.mode).toBe("opd");
    expect("sdft" in opdBody).toBe(false);
    expect(opdBody.opd).toMatchObject({
      sample_count: 200,
      max_seq_len: 2048,
      chunked_logits: true,
      kl_direction: "reverse_kl",
    });

    fireEvent.click(screen.getByRole("button", { name: "SDFT 自蒸馏" }));
    fireEvent.change(screen.getByLabelText("样本数（sample_count）"), { target: { value: "100" } });
    fireEvent.click(screen.getByRole("button", { name: "生成干跑规划" }));

    await waitFor(() => {
      expect(screen.getByText("16.9000")).toBeInTheDocument();
    });
    expect(screen.getByText("无需外部教师")).toBeInTheDocument();
    expect(screen.getByText(/"method": "sdft"/)).toBeInTheDocument();

    const sdftBody = parseJsonBody(recorded[1].body);
    expect(sdftBody.mode).toBe("sdft");
    expect("opd" in sdftBody).toBe(false);
    expect(sdftBody.sdft).toMatchObject({
      sample_count: 100,
      replay_ratio: 0.15,
      ema_decay: 0.995,
      kl_weight: 0.1,
    });
  });

  it("scores RULER group candidates, supports add/remove, renders rank, advantages, winners, and tie_detected", async () => {
    const recorded = installFetchRouter((req) => {
      if (req.method === "POST" && req.url === "/api/distill/v2/ruler/score") {
        return jsonResponse({
          prompt_len: 10,
          scoring_source: "deterministic",
          group_size: 2,
          mean_score: 0.75,
          std_score: 0.25,
          winner_ids: ["c1", "c2"],
          tie_detected: true,
          dry_run: false,
          warnings: [],
          results: [
            {
              candidate_id: "c1",
              rank: 1,
              score: 0.75,
              advantage: 0.5,
              length_chars: 12,
              length_penalty: 0,
              rubric_score: 0.75,
              reference_score: 0.75,
              grader_score: null,
              grader_passed: null,
            },
            {
              candidate_id: "c2",
              rank: 1,
              score: 0.75,
              advantage: -0.5,
              length_chars: 14,
              length_penalty: 0.01,
              rubric_score: 0.76,
              reference_score: 0.75,
              grader_score: null,
              grader_passed: null,
            },
          ],
        });
      }
      throw new Error(`Unexpected request: ${req.method} ${req.url}`);
    });

    render(<DistillV2Panel name="demo" token="tok-1" />);
    fireEvent.click(screen.getByRole("tab", { name: "RULER 组内相对评分" }));
    expect(recorded).toHaveLength(0);

    fireEvent.click(screen.getByRole("button", { name: "添加候选" }));
    expect(screen.getByText("候选回答列表（3/16）")).toBeInTheDocument();
    const removeButtons = screen.getAllByRole("button", { name: "移除" });
    fireEvent.click(removeButtons[2]);
    expect(screen.getByText("候选回答列表（2/16）")).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText("评测问题"), { target: { value: "解释 LoRA 原理" } });
    fireEvent.change(screen.getByLabelText("评分准则（每行一条）"), {
      target: { value: "低秩矩阵\n冻结基座" },
    });
    fireEvent.change(screen.getByLabelText("参考答案（可选）"), {
      target: { value: "冻结基座并训练低秩矩阵" },
    });
    fireEvent.change(screen.getByLabelText("候选 1 回答"), {
      target: { value: "冻结基座并引入低秩矩阵" },
    });
    fireEvent.change(screen.getByLabelText("候选 2 回答"), {
      target: { value: "使用低秩矩阵微调冻结基座" },
    });

    fireEvent.click(screen.getByRole("button", { name: "计算组内相对分" }));
    await waitFor(() => {
      expect(screen.getByText("存在并列第一")).toBeInTheDocument();
    });
    const table = screen.getByRole("table");
    expect(within(table).getAllByText("#1")).toHaveLength(2);
    expect(within(table).getByText("+0.5000")).toBeInTheDocument();
    expect(within(table).getByText("-0.5000")).toBeInTheDocument();

    expect(parseJsonBody(recorded[0].body)).toEqual({
      prompt: "解释 LoRA 原理",
      candidates: [
        { candidate_id: "c1", output: "冻结基座并引入低秩矩阵" },
        { candidate_id: "c2", output: "使用低秩矩阵微调冻结基座" },
      ],
      rubric_criteria: ["低秩矩阵", "冻结基座"],
      reference: "冻结基座并训练低秩矩阵",
      length_penalty: 0.05,
    });
  });

  it("renders API error alert and forwards 401 to onAuthError on both tabs", async () => {
    const onAuthError = vi.fn();
    installFetchRouter((req) => {
      if (req.url.endsWith("/distill/v2/plan")) {
        return jsonResponse({ detail: "端点不合法" }, 422);
      }
      return jsonResponse({ detail: "登录态失效" }, 401);
    });

    render(<DistillV2Panel name="demo" token="tok-1" onAuthError={onAuthError} />);
    fireEvent.click(screen.getByRole("button", { name: "生成干跑规划" }));
    const planAlert = await screen.findByRole("alert");
    expect(planAlert).toHaveTextContent("端点不合法");
    expect(onAuthError).not.toHaveBeenCalled();

    fireEvent.click(screen.getByRole("tab", { name: "RULER 组内相对评分" }));
    fireEvent.change(screen.getByLabelText("评测问题"), { target: { value: "q" } });
    fireEvent.change(screen.getByLabelText("评分准则（每行一条）"), { target: { value: "r1" } });
    fireEvent.click(screen.getByRole("button", { name: "计算组内相对分" }));

    const rulerAlert = await screen.findByRole("alert");
    expect(rulerAlert).toHaveTextContent("登录态失效");
    expect(onAuthError).toHaveBeenCalledTimes(1);
    expect((onAuthError.mock.calls[0][0] as ApiError).status).toBe(401);
  });
});

function deferredResponse(): { promise: Promise<Response>; resolve: (res: Response) => void } {
  let resolveFn!: (res: Response) => void;
  const promise = new Promise<Response>((resolve) => {
    resolveFn = resolve;
  });
  return { promise, resolve: resolveFn };
}

describe("Round 1 review regressions", () => {
  it("planDistillV2 fails closed when response mode is invalid", async () => {
    installFetchRouter(() =>
      jsonResponse({
        mode: "invalid_mode",
        dry_run: true,
        requires_external_teacher: false,
        vram_estimate: {},
        token_budget: {},
        warnings: [],
        recipe: {},
      }),
    );

    await expect(
      planDistillV2("tok-1", "demo", {
        mode: "sdft",
        sdft: { base_model_id: "Qwen/Qwen2.5-7B-Instruct", sample_count: 10 },
      }),
    ).rejects.toThrow("mode 异常");
  });

  it("DocIngestPanel rejects invalid numeric inputs, clears file on project switch, disables save while busy, and discards stale responses", async () => {
    const parseDef = deferredResponse();
    const enginesDef = deferredResponse();
    const recorded = installFetchRouter((req) => {
      if (req.url === "/api/data/doc-engines") return enginesDef.promise;
      if (req.url === "/api/projects/demo/data/documents/parse") return parseDef.promise;
      throw new Error(`Unexpected request: ${req.method} ${req.url}`);
    });

    const { rerender } = render(<DocIngestPanel name="demo" token="tok-1" />);
    const fileInput = screen.getByLabelText("选择文档文件") as HTMLInputElement;
    const docFile = new File(["# Title\nBody"], "alpha.md", { type: "text/markdown" });
    fireEvent.change(fileInput, { target: { files: [docFile] } });

    fireEvent.change(screen.getByLabelText("单块最大字符数（max_chars）"), {
      target: { value: "-10" },
    });
    fireEvent.click(screen.getByRole("button", { name: "解析预览" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("max_chars必须是非负整数");
    expect(recorded).toHaveLength(0);

    fireEvent.change(screen.getByLabelText("单块最大字符数（max_chars）"), {
      target: { value: "800.5" },
    });
    fireEvent.click(screen.getByRole("button", { name: "解析预览" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("max_chars必须是非负整数");
    expect(recorded).toHaveLength(0);

    fireEvent.change(screen.getByLabelText("单块最大字符数（max_chars）"), {
      target: { value: "1000" },
    });
    fireEvent.click(screen.getByRole("button", { name: "解析预览" }));
    expect(recorded).toHaveLength(1);

    rerender(<DocIngestPanel name="other" token="tok-1" />);
    expect(screen.getByRole("button", { name: "解析预览" })).toBeDisabled();
    expect(screen.queryByText("alpha.md")).not.toBeInTheDocument();

    parseDef.resolve(
      jsonResponse({
        filename: "alpha.md",
        format: "md",
        engine_used: "builtin",
        sections_count: 1,
        chunks_count: 1,
        group_count: 1,
        split_preview: { train: 1 },
        preview_chunks: [
          {
            chunk_id: "stale-001",
            group_id: "g1",
            section_title: "Old",
            text: "Old project chunk",
            char_count: 17,
            estimated_tokens: 5,
          },
        ],
        warnings: [],
      }),
    );
    await Promise.resolve();
    await Promise.resolve();
    expect(screen.queryByText("stale-001")).not.toBeInTheDocument();

    // Verify stale engine detection response is also ignored across project switch.
    fireEvent.click(screen.getByRole("button", { name: "检测解析引擎" }));
    rerender(<DocIngestPanel name="third" token="tok-1" />);
    enginesDef.resolve(
      jsonResponse({ builtin: true, docling: true, mineru: true, supported_extensions: [".md"] }),
    );
    await Promise.resolve();
    await Promise.resolve();
    expect(screen.queryByText("builtin: 可用")).not.toBeInTheDocument();
  });

  it("DocIngestPanel disables save button while engine detection is busy", async () => {
    const enginesDef = deferredResponse();
    installFetchRouter((req) => {
      if (req.url === "/api/projects/demo/data/documents/parse") {
        return jsonResponse({
          filename: "a.md",
          format: "md",
          engine_used: "builtin",
          sections_count: 1,
          chunks_count: 1,
          group_count: 1,
          split_preview: { train: 1 },
          preview_chunks: [
            {
              chunk_id: "c-001",
              group_id: "g1",
              section_title: "Sec",
              text: "Hello world",
              char_count: 11,
              estimated_tokens: 3,
            },
          ],
          warnings: [],
        });
      }
      if (req.url === "/api/data/doc-engines") return enginesDef.promise;
      throw new Error(`Unexpected request: ${req.method} ${req.url}`);
    });

    render(<DocIngestPanel name="demo" token="tok-1" />);
    fireEvent.change(screen.getByLabelText("选择文档文件"), {
      target: { files: [new File(["# Sec\nHello world"], "a.md")] },
    });
    fireEvent.click(screen.getByRole("button", { name: "解析预览" }));
    const saveBtn = await screen.findByRole("button", { name: "写入蒸馏种子" });
    expect(saveBtn).toBeEnabled();

    fireEvent.click(screen.getByRole("button", { name: "检测解析引擎" }));
    expect(saveBtn).toBeDisabled();

    enginesDef.resolve(
      jsonResponse({ builtin: true, docling: false, mineru: false, supported_extensions: [".md"] }),
    );
    await waitFor(() => {
      expect(saveBtn).toBeEnabled();
    });
  });

  it("TraceImportPanel rejects oversized files before text(), clears stale parseResult on edit, and discards stale responses on project switch", async () => {
    const parseDef = deferredResponse();
    installFetchRouter((req) => {
      if (req.url === "/api/projects/demo/data/traces/parse") return parseDef.promise;
      throw new Error(`Unexpected request: ${req.method} ${req.url}`);
    });

    const { rerender } = render(<TraceImportPanel name="demo" token="tok-1" />);

    const hugeFile = new File(["x"], "huge.jsonl", { type: "application/jsonl" });
    Object.defineProperty(hugeFile, "size", { value: 20 * 1024 * 1024 + 1 });
    const textSpy = vi.fn(async () => "should-not-read");
    Object.defineProperty(hugeFile, "text", { value: textSpy });
    fireEvent.change(screen.getByLabelText("选择 Trace 文件（.jsonl / .json）"), {
      target: { files: [hugeFile] },
    });
    expect(await screen.findByRole("alert")).toHaveTextContent("20 MiB");
    expect(textSpy).not.toHaveBeenCalled();

    const traceText = '{"messages":[{"role":"user","content":"u"},{"role":"assistant","content":"a"}]}';
    const smallFile = new File([traceText], "small.jsonl", { type: "application/jsonl" });
    Object.defineProperty(smallFile, "text", { value: vi.fn(async () => traceText) });
    fireEvent.change(screen.getByLabelText("选择 Trace 文件（.jsonl / .json）"), {
      target: { files: [smallFile] },
    });
    await waitFor(() => {
      expect(screen.getByText("small.jsonl")).toBeInTheDocument();
    });

    // Resolve first parse with secret_detected, then verify editing textarea clears it.
    const firstParseDef = deferredResponse();
    installFetchRouter((req) => {
      if (req.url === "/api/projects/demo/data/traces/parse") return firstParseDef.promise;
      throw new Error(`Unexpected request: ${req.method} ${req.url}`);
    });
    fireEvent.click(screen.getByRole("button", { name: "解析预览" }));
    firstParseDef.resolve(
      jsonResponse({
        format_detected: "openai_jsonl",
        total_lines: 1,
        parsed_count: 1,
        skipped_count: 0,
        stripped_system_count: 0,
        pii_counts: { SECRET: 1 },
        redacted_pii_count: 0,
        rejected_pii_count: 1,
        secret_detected: true,
        blocked_by_secret: true,
        warnings: [],
        preview_rows: [],
      }),
    );
    expect(await screen.findByText("检测到密钥")).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText("Trace 内容（JSON / JSONL）"), {
      target: { value: `${traceText}\n` },
    });
    expect(screen.queryByText("检测到密钥")).not.toBeInTheDocument();

    // Start another parse and switch project before it resolves.
    installFetchRouter((req) => {
      if (req.url === "/api/projects/demo/data/traces/parse") return parseDef.promise;
      throw new Error(`Unexpected request: ${req.method} ${req.url}`);
    });
    fireEvent.click(screen.getByRole("button", { name: "解析预览" }));
    rerender(<TraceImportPanel name="other" token="tok-1" />);
    expect(screen.getByLabelText("Trace 内容（JSON / JSONL）")).toHaveValue("");
    expect(screen.queryByText("small.jsonl")).not.toBeInTheDocument();

    parseDef.resolve(
      jsonResponse({
        format_detected: "langfuse",
        total_lines: 1,
        parsed_count: 1,
        skipped_count: 0,
        stripped_system_count: 0,
        pii_counts: {},
        redacted_pii_count: 0,
        rejected_pii_count: 0,
        secret_detected: false,
        blocked_by_secret: false,
        warnings: [],
        preview_rows: [],
      }),
    );
    await Promise.resolve();
    await Promise.resolve();
    expect(screen.queryByText("格式：langfuse")).not.toBeInTheDocument();
  });

  it("DistillV2Panel wires tabpanel ARIA, disables mode switch while loading, and discards stale plan responses on project switch", async () => {
    const planDef = deferredResponse();
    installFetchRouter((req) => {
      if (req.url === "/api/projects/demo/distill/v2/plan") return planDef.promise;
      throw new Error(`Unexpected request: ${req.method} ${req.url}`);
    });

    const { rerender } = render(<DistillV2Panel name="demo" token="tok-1" />);
    const planTab = screen.getByRole("tab", { name: "OPD / SDFT 干跑规划" });
    const planPanel = screen.getByRole("tabpanel");
    expect(planTab.getAttribute("aria-controls")).toBe(planPanel.id);
    expect(planPanel.getAttribute("aria-labelledby")).toBe(planTab.id);

    fireEvent.click(screen.getByRole("button", { name: "生成干跑规划" }));
    expect(screen.getByRole("button", { name: "OPD 在线策略蒸馏" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "SDFT 自蒸馏" })).toBeDisabled();

    rerender(<DistillV2Panel name="other" token="tok-1" />);
    expect(screen.getByRole("button", { name: "OPD 在线策略蒸馏" })).toBeEnabled();
    expect(screen.getByRole("button", { name: "SDFT 自蒸馏" })).toBeEnabled();

    planDef.resolve(
      jsonResponse({
        mode: "opd",
        project_name: "demo",
        dry_run: true,
        requires_external_teacher: true,
        vram_estimate: { estimated_total_vram_gb: 99.1234 },
        token_budget: { sample_count: 200 },
        warnings: [],
        recipe: { method: "opd" },
      }),
    );
    await Promise.resolve();
    await Promise.resolve();
    expect(screen.queryByText("99.1234")).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("tab", { name: "RULER 组内相对评分" }));
    const rulerTab = screen.getByRole("tab", { name: "RULER 组内相对评分" });
    const rulerPanel = screen.getByRole("tabpanel");
    expect(rulerTab.getAttribute("aria-controls")).toBe(rulerPanel.id);
    expect(rulerPanel.getAttribute("aria-labelledby")).toBe(rulerTab.id);
  });
});

