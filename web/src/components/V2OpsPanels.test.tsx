import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  getAutoResearchSession,
  recordAutoResearchRound,
  testRftGrader,
} from "../lib/api/v2_ops";
import { AutoResearchPanel } from "./AutoResearchPanel";
import { RftGraderPanel } from "./RftGraderPanel";
import { UpgradeRegressionPanel } from "./UpgradeRegressionPanel";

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

function sampleSession(overrides?: Record<string, unknown>): Record<string, unknown> {
  return {
    run_id: "ar-111122223333",
    project: "demo",
    status: "active",
    goal: { metric: "char_f1", target_value: 0.85, min_delta: 0.01 },
    budget: {
      max_budget: 50,
      currency: "CNY",
      max_rounds: 5,
      cost_per_round_estimate: 10,
      max_consecutive_no_improve: 3,
    },
    allow_failure_driven_synth: true,
    note: "nightly",
    actor: "web",
    baseline_spec_sha256: "abc123",
    baseline_exp_id: "exp-001",
    total_cost: 12.5,
    rounds: [
      {
        round_index: 1,
        status: "succeeded",
        exp_id: "exp-002",
        dataset_version: "v001",
        mutation: { learning_rate: 0.00016 },
        metric_value: 0.78,
        cost_spent: 12.5,
        currency: "CNY",
        evidence_path: "reports/evaluation.json",
        reason: "首轮小幅收敛",
        improved: true,
        recorded_at: "2026-12-29T01:00:00Z",
      },
    ],
    best_round: 1,
    best_metric_value: 0.78,
    consecutive_no_improve: 0,
    stop_reason: "",
    failure_clusters: [],
    next_mutation: {
      changes: { lora_rank: 32 },
      requires_fresh_exp: true,
      touches_test_set: false,
      rationale: "按 R9 需新建实验目录",
    },
    rolled_back_to_round: null,
    rolled_back_at: null,
    created_at: "2026-12-29T00:00:00Z",
    updated_at: "2026-12-29T01:00:00Z",
    ...overrides,
  };
}

function sampleUpgradeReport(overrides?: Record<string, unknown>): Record<string, unknown> {
  return {
    report_id: "upg-aaaabbbbcccc",
    saved: true,
    replayed: false,
    project: "demo",
    actor: "web",
    created_at: "2026-12-29T02:00:00Z",
    primary_metric: "char_f1",
    direction: "higher",
    thresholds: { min_gain: 0, max_regression_rate: 0.05 },
    verdict: "use_new_base_directly",
    verdict_reason: "new_base 达标且回归率低于上限",
    compared_against: "new_base",
    base_vs_old_regression_rate: 0.02,
    metric_deltas: {
      char_f1: {
        direction: "higher",
        old_finetuned: 0.75,
        new_base: 0.81,
        new_finetuned: null,
        new_base_vs_old: { raw_delta: 0.06, gain: 0.06, improved: true },
        new_finetuned_vs_old: null,
        new_finetuned_vs_new_base: null,
      },
    },
    sample_comparison: {
      compared_label: "new_base",
      aligned_count: 50,
      scored_count: 50,
      unmatched_old: 0,
      unmatched_candidate: 0,
      improved: 10,
      regressed: 1,
      unchanged: 39,
      regression_rate: 0.02,
      top_regressions: [],
      top_wins: [],
    },
    test_sha256_verified: true,
    json_path: "reports/upgrade_regression/upg-aaaabbbbcccc.json",
    md_path: "reports/upgrade_regression/upg-aaaabbbbcccc.md",
    audit_ref: "aud-1",
    ...overrides,
  };
}

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("AutoResearchPanel", () => {
  it("does not fetch on mount, previews plan, gates create & rollback behind R4 checkboxes, and sends Idempotency-Key", async () => {
    let failCreateOnce = true;
    const onDataChanged = vi.fn();
    const recorded = installFetchRouter((req) => {
      if (req.method === "POST" && req.url === "/api/projects/demo/autoresearch/plan") {
        return jsonResponse({
          project: "demo",
          goal: { metric: "char_f1", target_value: 0.85, min_delta: 0.01 },
          budget: {
            max_budget: 50,
            currency: "CNY",
            max_rounds: 5,
            cost_per_round_estimate: 10,
            max_consecutive_no_improve: 3,
          },
          allow_failure_driven_synth: true,
          effective_max_rounds: 5,
          worst_case_cost: 50,
          worst_case_cost_decimal: "50",
          round_schedule: [],
          failure_clusters: [
            {
              cluster_id: "format_json",
              count: 3,
              avg_f1: 0.42,
              sample_prompts: ["输出 JSON"],
              suggested_synth_count: 15,
            },
          ],
          leak_audit: {
            ok: true,
            exit_code: 0,
            missing_splits: [],
            overlap_count: 0,
            message: "0 条重叠",
          },
          active_job_ids: ["job-99"],
          warnings: ["存在活跃任务"],
          requires_approval: true,
          dry_run: true,
        });
      }
      if (req.method === "POST" && req.url === "/api/projects/demo/autoresearch") {
        if (failCreateOnce) {
          failCreateOnce = false;
          return jsonResponse({ detail: "暂时冲突" }, 500);
        }
        return jsonResponse({ session: sampleSession(), replayed: false }, 201);
      }
      if (req.method === "GET" && req.url === "/api/projects/demo/autoresearch?limit=20") {
        return jsonResponse({ sessions: [sampleSession()], count: 1 });
      }
      if (
        req.method === "POST" &&
        req.url === "/api/projects/demo/autoresearch/ar-111122223333/rollback"
      ) {
        return jsonResponse({
          session: sampleSession({
            status: "rolled_back",
            rolled_back_to_round: 1,
            stop_reason: "人工回滚至第 1 轮",
            next_mutation: {},
          }),
          replayed: false,
        });
      }
      throw new Error(`Unexpected request: ${req.method} ${req.url}`);
    });

    render(<AutoResearchPanel name="demo" token="tok-1" onDataChanged={onDataChanged} />);
    expect(recorded).toHaveLength(0);

    const createBtn = screen.getByRole("button", { name: "创建会话" });
    expect(createBtn).toBeDisabled();

    fireEvent.click(screen.getByRole("button", { name: "预演计划" }));
    const planRegion = await screen.findByRole("region", { name: "AutoResearch 预演结果" });
    expect(within(planRegion).getByText("50 CNY")).toBeInTheDocument();
    expect(within(planRegion).getByText("R2 审计通过")).toBeInTheDocument();
    expect(within(planRegion).getByText(/job-99/)).toBeInTheDocument();
    expect(within(planRegion).getByText("format_json")).toBeInTheDocument();

    fireEvent.click(
      screen.getByLabelText("我已核对预算上限与 R2 审计，批准创建 AutoResearch 会话（R4）"),
    );
    expect(createBtn).not.toBeDisabled();

    fireEvent.click(createBtn);
    expect(await screen.findByRole("alert")).toHaveTextContent("暂时冲突");

    fireEvent.click(createBtn);
    await waitFor(() => {
      expect(screen.getByText(/已创建会话 ar-111122223333/)).toBeInTheDocument();
    });

    const createCalls = recorded.filter(
      (r) => r.method === "POST" && r.url === "/api/projects/demo/autoresearch",
    );
    expect(createCalls).toHaveLength(2);
    const firstKey = createCalls[0].headers.get("Idempotency-Key");
    expect(firstKey).toBeTruthy();
    expect(createCalls[1].headers.get("Idempotency-Key")).toBe(firstKey);
    expect(JSON.parse(createCalls[1].body ?? "{}").confirm).toBe(true);

    const inspector = screen.getByRole("region", { name: "会话详情 ar-111122223333" });
    expect(within(inspector).getByText(/requires_fresh_exp/)).toBeInTheDocument();
    expect(within(inspector).getByText(/12.5 \/ 50 CNY/)).toBeInTheDocument();
    expect(within(inspector).getByText(/#1（0.78）/)).toBeInTheDocument();

    const rollbackBtn = within(inspector).getByRole("button", { name: "回滚会话" });
    expect(rollbackBtn).toBeDisabled();
    fireEvent.change(within(inspector).getByLabelText("回滚目标轮次"), { target: { value: "1" } });
    fireEvent.click(
      within(inspector).getByLabelText(
        "我确认执行非破坏性回滚（仅标记回滚点，不删除历史实验与数据，R4）",
      ),
    );
    expect(rollbackBtn).not.toBeDisabled();
    fireEvent.click(rollbackBtn);

    await waitFor(() => {
      expect(screen.getByText(/已执行非破坏性回滚/)).toBeInTheDocument();
    });
    const rollbackCall = recorded.find((r) => r.url.endsWith("/rollback"));
    expect(rollbackCall?.headers.get("Idempotency-Key")).toBeTruthy();
    expect(JSON.parse(rollbackCall?.body ?? "{}")).toEqual({
      target_round: 1,
      confirm: true,
      note: "",
    });
    expect(onDataChanged).toHaveBeenCalledTimes(2);
  });

  it("forwards 401 errors to onAuthError and renders alert banner", async () => {
    const onAuthError = vi.fn();
    installFetchRouter(() => jsonResponse({ detail: "未授权" }, 401));

    render(<AutoResearchPanel name="demo" token="bad" onAuthError={onAuthError} />);
    fireEvent.click(screen.getByRole("button", { name: "加载会话列表" }));

    expect(await screen.findByRole("alert")).toHaveTextContent("未授权");
    expect(onAuthError).toHaveBeenCalledTimes(1);
  });

  it("supports getAutoResearchSession and recordAutoResearchRound with Idempotency-Key", async () => {
    const recorded = installFetchRouter((req) => {
      if (req.method === "GET" && req.url === "/api/projects/demo/autoresearch/ar-111122223333") {
        return jsonResponse({ session: sampleSession() });
      }
      if (
        req.method === "POST" &&
        req.url === "/api/projects/demo/autoresearch/ar-111122223333/rounds"
      ) {
        return jsonResponse({ session: sampleSession({ total_cost: 20 }), replayed: false });
      }
      throw new Error(`Unexpected request: ${req.method} ${req.url}`);
    });

    const fetched = await getAutoResearchSession("demo", "ar-111122223333", "tok-1");
    expect(fetched.session.run_id).toBe("ar-111122223333");

    const updated = await recordAutoResearchRound(
      "demo",
      "ar-111122223333",
      { round_index: 2, status: "succeeded", metric_value: 0.82, cost_spent: 7.5 },
      "tok-1",
      "key-round-2",
    );
    expect(updated.session.total_cost).toBe(20);
    expect(recorded[1].headers.get("Idempotency-Key")).toBe("key-round-2");
  });

  it("resets approval & plan on draft/rollback edits, resets state & keys on project switch, and discards stale responses", async () => {
    let resolveLatePlan: (res: Response) => void = () => {};
    const latePlanPromise = new Promise<Response>((resolve) => {
      resolveLatePlan = resolve;
    });
    let planCount = 0;
    const recorded = installFetchRouter((req) => {
      if (req.method === "POST" && req.url.endsWith("/autoresearch/plan")) {
        planCount += 1;
        if (planCount === 1) {
          return jsonResponse({
            project: "proj-a",
            goal: { metric: "char_f1", target_value: 0.85, min_delta: 0.01 },
            budget: {
              max_budget: 50,
              currency: "CNY",
              max_rounds: 5,
              cost_per_round_estimate: 10,
              max_consecutive_no_improve: 3,
            },
            allow_failure_driven_synth: true,
            effective_max_rounds: 5,
            worst_case_cost: 50,
            worst_case_cost_decimal: "50",
            round_schedule: [],
            failure_clusters: [],
            leak_audit: { ok: true, exit_code: 0, missing_splits: [], overlap_count: 0, message: "ok" },
            active_job_ids: [],
            warnings: [],
            requires_approval: true,
            dry_run: true,
          });
        }
        return latePlanPromise;
      }
      if (req.method === "GET" && req.url.includes("/autoresearch?limit=20")) {
        return jsonResponse({ sessions: [sampleSession({ project: "proj-a" })], count: 1 });
      }
      if (req.method === "POST" && req.url.endsWith("/autoresearch")) {
        return jsonResponse({ detail: "fail" }, 500);
      }
      throw new Error(`Unexpected request: ${req.method} ${req.url}`);
    });

    const { rerender } = render(<AutoResearchPanel name="proj-a" token="tok-1" />);
    fireEvent.click(screen.getByRole("button", { name: "预演计划" }));
    await screen.findByRole("region", { name: "AutoResearch 预演结果" });

    const createApprove = screen.getByLabelText(
      "我已核对预算上限与 R2 审计，批准创建 AutoResearch 会话（R4）",
    ) as HTMLInputElement;
    fireEvent.click(createApprove);
    expect(createApprove.checked).toBe(true);

    // 修改草稿后必须清除预演结果并取消 R4 创建勾选。
    fireEvent.change(screen.getByLabelText("预算上限"), { target: { value: "80" } });
    expect(createApprove.checked).toBe(false);
    expect(screen.queryByRole("region", { name: "AutoResearch 预演结果" })).not.toBeInTheDocument();

    // 验证回滚参数变更会取消 approvedRollback。
    fireEvent.click(screen.getByRole("button", { name: "加载会话列表" }));
    const inspector = await screen.findByRole("region", { name: "会话详情 ar-111122223333" });
    const rollbackApprove = within(inspector).getByLabelText(
      "我确认执行非破坏性回滚（仅标记回滚点，不删除历史实验与数据，R4）",
    ) as HTMLInputElement;
    fireEvent.click(rollbackApprove);
    fireEvent.change(within(inspector).getByLabelText("回滚目标轮次"), { target: { value: "1" } });
    expect(rollbackApprove.checked).toBe(false);
    fireEvent.click(rollbackApprove);
    fireEvent.change(within(inspector).getByLabelText("回滚备注"), { target: { value: "note" } });
    expect(rollbackApprove.checked).toBe(false);

    // 在 proj-a 触发一次失败创建以缓存 createKeyRef，再触发挂起中的预演。
    fireEvent.click(createApprove);
    fireEvent.click(screen.getByRole("button", { name: "创建会话" }));
    await screen.findByRole("alert");
    fireEvent.click(screen.getByRole("button", { name: "预演计划" }));

    // 切换工程至 proj-b：应清空状态/勾选/幂等键并丢弃 proj-a 晚到的预演响应。
    rerender(<AutoResearchPanel name="proj-b" token="tok-1" />);
    expect(screen.queryByRole("region", { name: "会话详情 ar-111122223333" })).not.toBeInTheDocument();
    expect(createApprove.checked).toBe(false);

    resolveLatePlan(
      jsonResponse({
        project: "proj-a",
        goal: { metric: "char_f1", target_value: 0.85, min_delta: 0.01 },
        budget: {
          max_budget: 99,
          currency: "CNY",
          max_rounds: 5,
          cost_per_round_estimate: 10,
          max_consecutive_no_improve: 3,
        },
        allow_failure_driven_synth: true,
        effective_max_rounds: 5,
        worst_case_cost: 99,
        worst_case_cost_decimal: "99",
        round_schedule: [],
        failure_clusters: [],
        leak_audit: { ok: true, exit_code: 0, missing_splits: [], overlap_count: 0, message: "stale" },
        active_job_ids: [],
        warnings: [],
        requires_approval: true,
        dry_run: true,
      }),
    );
    await waitFor(() => {
      expect(screen.queryByText("99 CNY")).not.toBeInTheDocument();
    });

    fireEvent.click(createApprove);
    fireEvent.click(screen.getByRole("button", { name: "创建会话" }));
    await screen.findByRole("alert");
    const createCalls = recorded.filter(
      (r) => r.method === "POST" && r.url.endsWith("/autoresearch"),
    );
    expect(createCalls).toHaveLength(2);
    expect(createCalls[1].headers.get("Idempotency-Key")).not.toBe(
      createCalls[0].headers.get("Idempotency-Key"),
    );
  });
});

describe("UpgradeRegressionPanel", () => {
  it("does not fetch on mount, plans, compares with expected_test_sha256 lock, and lists/opens reports", async () => {
    const onDataChanged = vi.fn();
    const frozenHash = "deadbeef".repeat(8);
    const recorded = installFetchRouter((req) => {
      if (req.method === "POST" && req.url === "/api/projects/demo/upgrade-regression/plan") {
        return jsonResponse({
          project: "demo",
          read_only: true,
          target: "local",
          current_model: { id: "Qwen/Qwen2.5-0.5B", family: "Qwen2.5", modality: "text" },
          new_model: { id: "Qwen/Qwen3-4B", family: "Qwen3", modality: "text" },
          frozen_test: {
            path: "datasets/validated/test.jsonl",
            present: true,
            sha256: frozenHash,
            rows: 50,
            bytes: 4096,
            dataset_version: "v001",
          },
          vram_fit: {
            target: "local",
            hardware_known: true,
            accelerator: "mps",
            budget_gb: 16,
            current_method: "lora",
            cutoff_len: 1024,
            task: "sft",
            params_b_used: 4,
            estimated_gb: 11.2,
            by_method: { full: 40, lora: 11.2, qlora: 6.5 },
            fits: true,
            recommended_method: "lora",
          },
          migration_warnings: [
            { code: "qwen_thinking_template_migration", severity: "warning", message: "注意思考标签" },
          ],
          warnings: ["注意思考标签"],
          workspace_isolated_dir: "experiments/upgrade_regression",
          steps: [
            {
              step: 1,
              id: "eval_old_finetuned",
              title: "评测旧微调基线",
              model_id: "Qwen/Qwen2.5-0.5B",
              output_dir: "experiments/upgrade_regression/old_finetuned",
              uses_frozen_test: true,
              mutates_project_yaml: false,
            },
          ],
        });
      }
      if (req.method === "POST" && req.url === "/api/projects/demo/upgrade-regression/compare") {
        return jsonResponse(sampleUpgradeReport(), 201);
      }
      if (req.method === "GET" && req.url === "/api/projects/demo/upgrade-regression?limit=20") {
        return jsonResponse({
          items: [
            {
              report_id: "upg-aaaabbbbcccc",
              created_at: "2026-12-29T02:00:00Z",
              verdict: "use_new_base_directly",
              verdict_reason: "达标",
              primary_metric: "char_f1",
              old_model_id: "Qwen/Qwen2.5-0.5B",
              new_base_model_id: "Qwen/Qwen3-4B",
              new_finetuned_model_id: null,
              regression_rate: 0.02,
              scored_count: 50,
              json_path: "reports/upgrade_regression/upg-aaaabbbbcccc.json",
              md_path: "reports/upgrade_regression/upg-aaaabbbbcccc.md",
            },
          ],
          count: 1,
        });
      }
      if (
        req.method === "GET" &&
        req.url === "/api/projects/demo/upgrade-regression/upg-aaaabbbbcccc"
      ) {
        return jsonResponse(sampleUpgradeReport());
      }
      throw new Error(`Unexpected request: ${req.method} ${req.url}`);
    });

    render(<UpgradeRegressionPanel name="demo" token="tok-1" onDataChanged={onDataChanged} />);
    expect(recorded).toHaveLength(0);

    fireEvent.change(screen.getByLabelText("新基座模型 ID"), {
      target: { value: "Qwen/Qwen3-4B" },
    });
    fireEvent.click(screen.getByRole("button", { name: "预演升级规划" }));
    const planRegion = await screen.findByRole("region", { name: "基座换代规划结果" });
    expect(within(planRegion).getByText(frozenHash)).toBeInTheDocument();
    expect(within(planRegion).getByText("显存预算可容纳")).toBeInTheDocument();
    expect(within(planRegion).getByText(/注意思考标签/)).toBeInTheDocument();
    expect(within(planRegion).getByText(/评测旧微调基线/)).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText("old_finetuned JSON"), {
      target: {
        value: JSON.stringify({
          label: "old",
          model_id: "Qwen/Qwen2.5-0.5B",
          metrics: { char_f1: 0.75 },
        }),
      },
    });
    fireEvent.change(screen.getByLabelText("new_base JSON"), {
      target: {
        value: JSON.stringify({
          label: "new_base",
          model_id: "Qwen/Qwen3-4B",
          metrics: { char_f1: 0.81 },
        }),
      },
    });
    fireEvent.click(screen.getByLabelText(/锁定冻结 test.jsonl SHA-256（R2）/));
    fireEvent.click(screen.getByRole("button", { name: "执行三方回归对比" }));

    const reportRegion = await screen.findByRole("region", { name: "回归对比报告" });
    expect(within(reportRegion).getByText(/use_new_base_directly/)).toBeInTheDocument();
    expect(within(reportRegion).getByText("SHA-256 核验通过")).toBeInTheDocument();
    expect(within(reportRegion).getByText("+0.0600")).toBeInTheDocument();
    expect(within(reportRegion).getByText(/2.00%/)).toBeInTheDocument();

    const compareCall = recorded.find((r) => r.url.endsWith("/compare"));
    expect(compareCall?.headers.get("Idempotency-Key")).toBeTruthy();
    expect(JSON.parse(compareCall?.body ?? "{}").expected_test_sha256).toBe(frozenHash);
    expect(onDataChanged).toHaveBeenCalledTimes(1);

    fireEvent.click(screen.getByRole("button", { name: "加载历史报告" }));
    const openBtn = await screen.findByRole("button", { name: "查看详情" });
    fireEvent.click(openBtn);
    await waitFor(() => {
      expect(recorded.some((r) => r.url.endsWith("/upg-aaaabbbbcccc"))).toBe(true);
    });
  });

  it("omits Idempotency-Key when save=false and forwards 401 to onAuthError", async () => {
    const onAuthError = vi.fn();
    const recorded = installFetchRouter((req) => {
      if (req.method === "POST" && req.url === "/api/projects/demo/upgrade-regression/compare") {
        return jsonResponse(sampleUpgradeReport({ report_id: null, saved: false }));
      }
      return jsonResponse({ detail: "登录过期" }, 401);
    });

    render(<UpgradeRegressionPanel name="demo" token="tok-1" onAuthError={onAuthError} />);
    fireEvent.change(screen.getByLabelText("old_finetuned JSON"), {
      target: { value: JSON.stringify({ label: "old", model_id: "m1", metrics: { char_f1: 0.5 } }) },
    });
    fireEvent.change(screen.getByLabelText("new_base JSON"), {
      target: { value: JSON.stringify({ label: "base", model_id: "m2", metrics: { char_f1: 0.6 } }) },
    });
    fireEvent.click(screen.getByLabelText(/保存不可变报告/));
    fireEvent.click(screen.getByRole("button", { name: "执行三方回归对比" }));
    await screen.findByRole("region", { name: "回归对比报告" });

    const compareCall = recorded.find((r) => r.url.endsWith("/compare"));
    expect(compareCall?.headers.get("Idempotency-Key")).toBeNull();
    expect(JSON.parse(compareCall?.body ?? "{}").expected_test_sha256).toBeUndefined();

    fireEvent.click(screen.getByRole("button", { name: "加载历史报告" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("登录过期");
    expect(onAuthError).toHaveBeenCalledTimes(1);
  });

  it("clears lockTestHash when re-plan drops sha256, rejects malformed samples/exp_id/blank thresholds, and discards stale project responses", async () => {
    const hashA = "abcd1234".repeat(8);
    let resolveLatePlan: (res: Response) => void = () => {};
    const latePlanPromise = new Promise<Response>((resolve) => {
      resolveLatePlan = resolve;
    });
    let planSeq = 0;
    const recorded = installFetchRouter((req) => {
      if (req.method === "POST" && req.url.endsWith("/upgrade-regression/plan")) {
        planSeq += 1;
        if (planSeq === 3) {
          return latePlanPromise;
        }
        const sha = planSeq === 1 ? hashA : null;
        return jsonResponse({
          project: "proj-a",
          read_only: true,
          target: "local",
          current_model: { id: "m1", family: "Qwen", modality: "text" },
          new_model: { id: "m2", family: "Qwen3", modality: "text" },
          frozen_test: {
            path: "datasets/validated/test.jsonl",
            present: sha !== null,
            sha256: sha,
            rows: sha ? 10 : 0,
            bytes: sha ? 100 : 0,
            dataset_version: null,
          },
          vram_fit: {
            target: "local",
            hardware_known: false,
            accelerator: null,
            budget_gb: null,
            current_method: "lora",
            cutoff_len: 1024,
            task: "sft",
            params_b_used: 1,
            estimated_gb: 2,
            by_method: { lora: 2 },
            fits: null,
            recommended_method: null,
          },
          migration_warnings: [],
          warnings: [],
          workspace_isolated_dir: "experiments/upgrade_regression",
          steps: [],
        });
      }
      if (req.method === "POST" && req.url.endsWith("/upgrade-regression/compare")) {
        return jsonResponse(sampleUpgradeReport({ report_id: "upg-1", saved: true }), 201);
      }
      throw new Error(`Unexpected request: ${req.method} ${req.url}`);
    });

    const { rerender } = render(<UpgradeRegressionPanel name="proj-a" token="tok-1" />);
    fireEvent.change(screen.getByLabelText("新基座模型 ID"), { target: { value: "Qwen/Qwen3-4B" } });
    fireEvent.click(screen.getByRole("button", { name: "预演升级规划" }));
    await screen.findByRole("region", { name: "基座换代规划结果" });

    const lockBox = screen.getByLabelText(/锁定冻结 test.jsonl SHA-256（R2）/) as HTMLInputElement;
    fireEvent.click(lockBox);
    expect(lockBox.checked).toBe(true);

    // 第二次预演未返回 sha256 时必须自动取消勾选，避免禁用死锁。
    fireEvent.click(screen.getByRole("button", { name: "预演升级规划" }));
    await waitFor(() => {
      expect(lockBox.checked).toBe(false);
    });
    expect(lockBox.disabled).toBe(true);

    // 样本数组含非对象元素时应报错而非静默丢弃。
    fireEvent.change(screen.getByLabelText("old_finetuned JSON"), {
      target: {
        value: JSON.stringify({
          label: "old",
          model_id: "m1",
          metrics: { char_f1: 0.5 },
          samples: ["bad-row"],
        }),
      },
    });
    fireEvent.change(screen.getByLabelText("new_base JSON"), {
      target: { value: JSON.stringify({ label: "base", model_id: "m2", metrics: { char_f1: 0.6 } }) },
    });
    fireEvent.click(screen.getByRole("button", { name: "执行三方回归对比" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("samples[0] 必须是对象");

    // exp_id 非法（空串或非字符串）应被拒绝。
    fireEvent.change(screen.getByLabelText("old_finetuned JSON"), {
      target: {
        value: JSON.stringify({ label: "old", model_id: "m1", exp_id: 123, metrics: { char_f1: 0.5 } }),
      },
    });
    fireEvent.click(screen.getByRole("button", { name: "执行三方回归对比" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("exp_id 必须是非空字符串");

    // max_regression_rate 留空不得静默转为 0。
    fireEvent.change(screen.getByLabelText("old_finetuned JSON"), {
      target: { value: JSON.stringify({ label: "old", model_id: "m1", metrics: { char_f1: 0.5 } }) },
    });
    fireEvent.change(screen.getByLabelText("最大回归率"), { target: { value: "" } });
    fireEvent.click(screen.getByRole("button", { name: "执行三方回归对比" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("max_regression_rate 不能为空");

    // 触发有效对比（无 sha256 锁不死锁），再触发挂起中的预演并切换工程。
    fireEvent.change(screen.getByLabelText("最大回归率"), { target: { value: "0.05" } });
    fireEvent.click(screen.getByRole("button", { name: "执行三方回归对比" }));
    await screen.findByRole("region", { name: "回归对比报告" });
    const compareBody = JSON.parse(
      recorded.find((r) => r.url.endsWith("/compare"))?.body ?? "{}",
    ) as Record<string, unknown>;
    expect(compareBody.expected_test_sha256).toBeUndefined();

    fireEvent.click(screen.getByRole("button", { name: "预演升级规划" }));
    rerender(<UpgradeRegressionPanel name="proj-b" token="tok-1" />);
    expect(screen.queryByRole("region", { name: "回归对比报告" })).not.toBeInTheDocument();
    expect(screen.queryByRole("region", { name: "基座换代规划结果" })).not.toBeInTheDocument();

    resolveLatePlan(
      jsonResponse({
        project: "proj-a",
        read_only: true,
        target: "local",
        current_model: { id: "stale-old", family: "Qwen", modality: "text" },
        new_model: { id: "stale-new", family: "Qwen3", modality: "text" },
        frozen_test: {
          path: "datasets/validated/test.jsonl",
          present: true,
          sha256: "f".repeat(64),
          rows: 1,
          bytes: 10,
          dataset_version: null,
        },
        vram_fit: {
          target: "local",
          hardware_known: false,
          accelerator: null,
          budget_gb: null,
          current_method: "lora",
          cutoff_len: 1024,
          task: "sft",
          params_b_used: 1,
          estimated_gb: 2,
          by_method: { lora: 2 },
          fits: null,
          recommended_method: null,
        },
        migration_warnings: [],
        warnings: [],
        workspace_isolated_dir: "experiments/upgrade_regression",
        steps: [],
      }),
    );
    await waitFor(() => {
      expect(screen.queryByText(/stale-new/)).not.toBeInTheDocument();
    });
  });
});

describe("RftGraderPanel", () => {
  it("does not fetch on mount, loads presets, hardcodes allow_python_sandbox: false, and renders outcomes", async () => {
    const recorded = installFetchRouter((req) => {
      if (req.method === "GET" && req.url === "/api/rft/graders/presets") {
        return jsonResponse({
          presets: [
            {
              name: "json_api_output",
              description: "校验 API JSON 输出",
              pass_threshold: 0.8,
              rules: [
                { id: "valid_json", kind: "json_schema", weight: 2, description: "JSON", params: {} },
                { id: "no_refusal", kind: "regex", weight: 1, description: "无拒答", params: {} },
              ],
            },
            {
              name: "math_final_answer",
              description: "数学答案精确匹配",
              pass_threshold: 1.0,
              rules: [
                { id: "final_line_match", kind: "exact_match", weight: 2, description: "末行", params: {} },
              ],
            },
          ],
        });
      }
      if (req.method === "POST" && req.url === "/api/rft/graders/test") {
        return jsonResponse({
          grader_name: "json_api_output",
          pass_threshold: 0.8,
          total: 1,
          passed_count: 1,
          pass_rate: 1.0,
          mean_score: 0.85,
          dry_run: true,
          results: [
            {
              grader_name: "json_api_output",
              score: 0.85,
              pass_threshold: 0.8,
              passed: true,
              dry_run: true,
              warnings: [],
              outcomes: [
                {
                  rule_id: "valid_json",
                  kind: "json_schema",
                  weight: 2,
                  score: 1.0,
                  passed: true,
                  reason: "JSON Schema 校验通过",
                  dry_run: false,
                  rendered_prompt: null,
                  warnings: [],
                },
                {
                  rule_id: "rubric_demo",
                  kind: "rubric_judge",
                  weight: 1,
                  score: 0.0,
                  passed: false,
                  reason: "dry-run 预览",
                  dry_run: true,
                  rendered_prompt: "请打分",
                  warnings: ["未发起外部 API"],
                },
              ],
            },
          ],
        });
      }
      throw new Error(`Unexpected request: ${req.method} ${req.url}`);
    });

    render(<RftGraderPanel token="tok-1" />);
    expect(recorded).toHaveLength(0);
    expect(screen.getByText(/allow_python_sandbox: false/)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "加载预设" }));
    const select = (await screen.findByLabelText("评分器预设")) as HTMLSelectElement;
    await waitFor(() => {
      expect(select.value).toBe("json_api_output");
    });

    fireEvent.change(screen.getByLabelText("样本题目"), { target: { value: "返回状态 JSON" } });
    fireEvent.change(screen.getByLabelText("模型输出"), {
      target: { value: '{"status":"ok","data":{}}' },
    });
    fireEvent.change(screen.getByLabelText("参考答案"), { target: { value: "ok" } });
    fireEvent.click(screen.getByRole("button", { name: "安全试算评分器" }));

    const resultRegion = await screen.findByRole("region", { name: "RFT 评分试算结果" });
    expect(within(resultRegion).getByText("0.8500")).toBeInTheDocument();
    expect(within(resultRegion).getByText("100.0%")).toBeInTheDocument();
    expect(within(resultRegion).getByText("valid_json")).toBeInTheDocument();
    expect(within(resultRegion).getByText("rubric_demo")).toBeInTheDocument();
    expect(within(resultRegion).getByText("请打分")).toBeInTheDocument();

    const testCall = recorded.find((r) => r.url === "/api/rft/graders/test");
    const parsedBody = JSON.parse(testCall?.body ?? "{}") as Record<string, unknown>;
    expect(parsedBody.allow_python_sandbox).toBe(false);
    expect(parsedBody.samples).toEqual([
      { prompt: "返回状态 JSON", response: '{"status":"ok","data":{}}', expected: "ok" },
    ]);
  });

  it("forwards 401 errors to onAuthError and testRftGrader enforces allow_python_sandbox: false", async () => {
    const onAuthError = vi.fn();
    const recorded = installFetchRouter((req) => {
      if (req.url === "/api/rft/graders/presets") {
        return jsonResponse({ detail: "Token 无效" }, 401);
      }
      return jsonResponse({
        grader_name: "g",
        pass_threshold: 0.7,
        total: 1,
        passed_count: 1,
        pass_rate: 1,
        mean_score: 1,
        dry_run: false,
        results: [],
      });
    });

    render(<RftGraderPanel token="expired" onAuthError={onAuthError} />);
    fireEvent.click(screen.getByRole("button", { name: "加载预设" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Token 无效");
    expect(onAuthError).toHaveBeenCalledTimes(1);

    await testRftGrader(
      {
        spec: { name: "g", description: "", pass_threshold: 0.7, rules: [] },
        samples: [{ prompt: "q", response: "a" }],
      },
      "tok-1",
    );
    const body = JSON.parse(recorded[1].body ?? "{}") as Record<string, unknown>;
    expect(body.allow_python_sandbox).toBe(false);
  });
});
