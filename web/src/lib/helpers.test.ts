import { describe, expect, it } from "vitest";
import {
  bounds,
  combinedBounds,
  nearestPointIndex,
  toPolyline,
  toPolylineInBounds,
} from "./chart";
import {
  catalogTierLabel,
  chatStateLabel,
  classifyTargetFailure,
  computeEpochProgress,
  detectUnpricedWarning,
  distillSampleStatusLabel,
  exportFormatLabel,
  filterCatalogModels,
  filterLogLines,
  healthMeta,
  hubSourceLabel,
  isErrorLogLine,
  isPasswordBootstrapAllowed,
  isTrainDeployApproval,
  jobStatusLabel,
  metricDirectionMeta,
  needsApprovalForRun,
  nextTheme,
  parseBlindVoteExport,
  parseFriendlyError,
  pipelineStatusLabel,
  pipelineStepLabel,
  planBadgeTone,
  presetMeta,
  quantOptionHint,
  readinessBadge,
  resolveDeepLinkAnchorId,
  resolvePlaygroundPhase,
  resolveTheme,
  shouldReloadCreatedConversation,
  shouldReopenStream,
  shouldShowBootstrapNotice,
  shouldShowDriftBanner,
  shouldShowTokenPrompt,
  shuffleBlindOrder,
  suggestSlugFromDisplayName,
  templateFamilyBadge,
  toApiProjectMethod,
  verifyCheckLabel,
} from "./domain_ui";
import {
  budgetCurrencyLabel,
  clampProgressPercent,
  formatBytes,
  formatCudaWheelSummary,
  formatCurrencyMap,
  formatDistillCost,
  formatDownloadSize,
  formatEta,
  formatEtaMinutes,
  formatExecutionModeBadge,
  formatHeadroom,
  formatJudgeScore,
  formatPlanReasons,
  formatSpeed,
  formatTargetHardwareSummary,
  formatTargetOption,
  maskSecretPreview,
} from "./format";
import {
  ALLOWED_UPLOAD_EXTENSIONS,
  PROJECT_NAME_RE,
  asImportFormat,
  buildPayloadKey,
  extractLatestProgress,
  hasAllowedUploadExtension,
  hasControlChars,
  isArchiveAllowedHint,
  isLicenseDeniedClient,
  isPullableSource,
  looksLikeSshCommand,
  normalizeLicenseClient,
  parseChatCard,
  parseChatCards,
  parseModelPullProgress,
  parseSeedLines,
  sanitizeLocalCliArg,
  validateAlias,
  validateConfigDraft,
  validateDeepLink,
  validatePort,
  validateUploadCandidate,
} from "./validation";

describe("format helpers", () => {
  it("formats bytes, speeds, ETA, download size, and judge scores", () => {
    expect(formatBytes(0)).toBe("0 B");
    expect(formatBytes(1536)).toBe("1.5 KB");
    expect(formatBytes(-1)).toBe("—");
    expect(formatBytes(null, "0 B")).toBe("0 B");
    expect(formatSpeed(2048)).toBe("2.0 KB/s");
    expect(formatSpeed(0)).toBe("—");
    expect(formatEta(125)).toBe("2 分 5 秒");
    expect(formatEtaMinutes(90)).toBe("约 1 小时 30 分钟");
    expect(clampProgressPercent(120)).toBe(100);
    expect(clampProgressPercent(33.36)).toBe(33.4);
    expect(formatDownloadSize(0)).toBe("已本地缓存（免下载）");
    expect(formatJudgeScore(4)).toBe("4.0");
    expect(formatJudgeScore(4.25)).toBe("4.25");
    expect(maskSecretPreview("sk-1234567890")).toBe("sk-****7890");
    expect(formatHeadroom(9, 10).tone).toBe("warn");
    expect(formatHeadroom(12, 10).tone).toBe("bad");
  });

  it("formats distill costs, targets, hardware, and runtime plans", () => {
    expect(formatCurrencyMap({ usd: 0.004, CNY: 2 })).toBe("CNY 2.00 · USD 0.0040");
    expect(formatDistillCost(null, "MIXED", { USD: 1, CNY: 2 })).toBe("CNY 2.00 · USD 1.00");
    expect(formatDistillCost(null, "UNPRICED")).toBe("未核价（仅按 token）");
    expect(budgetCurrencyLabel("cny")).toBe("人民币 (CNY)");
    expect(formatTargetOption({ alias: "local" })).toBe("本机 (local)");
    expect(
      formatTargetHardwareSummary({
        gpu_name: "RTX 4090",
        gpu_count: 2,
        vram_total_mib: 24576,
        cuda_version: "12.4",
      }),
    ).toBe("2x RTX 4090 · 24 GiB · CUDA 12.4");
    expect(formatExecutionModeBadge({ mode: "container", engine: "docker" })).toBe("Docker");
    expect(formatCudaWheelSummary({ cuda_tag: "cu124", torch_version: "2.5" })).toBe(
      "CUDA cu124 · PyTorch 2.5",
    );
    expect(formatPlanReasons([" ok ", "", "fallback"])).toEqual(["ok", "fallback"]);
  });
});

describe("validation helpers", () => {
  it("validates project names, upload extensions, config drafts, and CLI args", () => {
    expect(PROJECT_NAME_RE.test("my-demo-1")).toBe(true);
    expect(PROJECT_NAME_RE.test("BadName")).toBe(false);
    expect(hasControlChars("ok\x00bad")).toBe(true);
    expect(ALLOWED_UPLOAD_EXTENSIONS).toContain(".xlsx");
    expect(hasAllowedUploadExtension("DATA.XLSX")).toBe(true);
    expect(asImportFormat("csv")).toBe("csv");
    expect(asImportFormat("exe")).toBeNull();
    expect(validateConfigDraft({ epochs: 3, cutoff_len: 512, scheduler: "cosine" })).toBeNull();
    expect(validateConfigDraft({ cutoff_len: 500 })).toContain("64");
    expect(validateConfigDraft({ model_id: "../etc/passwd", model_source: "hf" })).toContain("非法");
    expect(sanitizeLocalCliArg("a'b\0c")).toBe("'a'\\''bc'");
  });

  it("checks archive rules, seeds, distill progress, pull progress, and licenses", () => {
    expect(isArchiveAllowedHint("train/train.py").allowed).toBe(true);
    expect(isArchiveAllowedHint(".env.local").allowed).toBe(false);
    expect(isArchiveAllowedHint("distill/cache/a.json").allowed).toBe(false);
    expect(isArchiveAllowedHint("../secret.txt").allowed).toBe(false);

    const parsed = parseSeedLines('hello\n{"id":"s1","input":"world"}\n{"id":"s1","input":"dup"}');
    expect(parsed.seeds).toHaveLength(2);
    expect(parsed.errors).toHaveLength(1);

    expect(
      extractLatestProgress('noise\n[distill-progress] {"completed":2,"total":5,"done":1,"failed":0,"cached":1}'),
    ).toEqual({ completed: 2, total: 5, done: 1, failed: 0, cached: 1 });

    expect(buildPayloadKey("act", { b: 2, a: 1 })).toBe(buildPayloadKey("act", { a: 1, b: 2 }));
    expect(
      parseModelPullProgress("model.pull.progress", { model_id: "qwen", percent: 50 })?.percent,
    ).toBe(50);
    expect(normalizeLicenseClient("GPLv3+ or CC-BY-NC-4")).toEqual(["gpl-3.0", "cc-by-nc-4.0"]);
    expect(isLicenseDeniedClient("cc-by-nc-4")).toBe(true);
    expect(isLicenseDeniedClient("apache-2.0")).toBe(false);
    expect(isPullableSource("modelscope")).toBe(true);
    expect(isPullableSource("local")).toBe(false);
  });

  it("validates deep links, chat cards, uploads, and SSH target inputs", () => {
    expect(validateDeepLink({ view: "workspace", project: "demo-app", step: "step-2" })).toEqual({
      view: "workspace",
      project: "demo-app",
      step: "step-2",
    });
    expect(validateDeepLink({ view: "workspace", report_ref: "../leak" })).toBeNull();
    expect(
      parseChatCard({
        kind: "eval_summary",
        title: "评测结果",
        actions: [{ id: "go", label: "查看", kind: "send_message", text: "详情" }],
      })?.actions,
    ).toHaveLength(1);
    expect(parseChatCards([null, { kind: "bad" }])).toEqual([]);
    expect(validateUploadCandidate("data.jsonl", 128)).toEqual({ ok: true, ext: ".jsonl" });
    expect(validateUploadCandidate("../evil.jsonl", 128).ok).toBe(false);
    expect(validateAlias("gpu-01")).toBe("gpu-01");
    expect(validateAlias("-bad")).toBeNull();
    expect(validatePort("2222")).toBe(2222);
    expect(validatePort("70000")).toBeNull();
    expect(looksLikeSshCommand("ssh -p 22022 root@1.2.3.4")).toBe(true);
  });
});

describe("domain_ui helpers", () => {
  it("covers theme, friendly errors, catalog, monitoring, and logs", () => {
    expect(toApiProjectMethod("auto")).toBeNull();
    expect(shouldReloadCreatedConversation("failed", new Set(["failed"]))).toBe(true);
    expect(resolvePlaygroundPhase("starting", { running: false, ready: false }, true)).toBe(
      "starting",
    );
    expect(resolveTheme("dark")).toBe("dark");
    expect(nextTheme("dark")).toBe("light");
    expect(parseFriendlyError(401, "x", "自定义建议", null).suggestion).toBe("自定义建议");
    expect(suggestSlugFromDisplayName("Demo App!")).toBe("demo-app");
    expect(suggestSlugFromDisplayName("纯中文")).toBe("");
    expect(shouldShowTokenPrompt(false, 401)).toBe(true);
    expect(readinessBadge({ status: "ready" }).cssClass).toBe("ok");
    expect(catalogTierLabel("small")).toBe("轻量甜点");
    expect(
      filterCatalogModels(
        [
          { id: "qwen-1", series: "Qwen", family: "qwen", tier: "small" },
          { id: "llama-1", series: "Llama", family: "llama", tier: "large" },
        ],
        "Qwen",
        "all",
        "1",
      ),
    ).toHaveLength(1);
    expect(presetMeta("speed").label).toBe("速度优先");
    expect(jobStatusLabel("lost")).toBe("远端失联");
    expect(healthMeta("warn").tone).toBe("warn");
    expect(computeEpochProgress(0.5, 2, 1)).toEqual({ pct: 75, label: "第 1.5 / 2 轮（75%）" });
    expect(filterLogLines("info ok\nERROR boom\n", "error")).toEqual(["ERROR boom"]);
    expect(isErrorLogLine("Completed with 0 errors")).toBe(false);
    expect(isErrorLogLine("Process exited with exit code 137")).toBe(true);
    expect(pipelineStatusLabel("paused")).toBe("等待审批");
    expect(pipelineStepLabel("skipped")).toContain("已跳过");
  });

  it("covers eval, export, distill, chat, target failure, and runtime plan helpers", () => {
    expect(metricDirectionMeta("char_f1").direction).toBe("higher");
    expect(shuffleBlindOrder("seed", 0)).toEqual(shuffleBlindOrder("seed", 0));
    const blind = parseBlindVoteExport([
      { turn_index: 0, prompt: "q", order: ["finetuned", "base"], vote: "finetuned", note: "better" },
    ]);
    expect(blind.summary.revealed_winner).toBe("finetuned");
    expect(exportFormatLabel("ollama")).toContain("Ollama");
    expect(quantOptionHint("q4_k_m")).toContain("清理");
    expect(templateFamilyBadge("qwen", "fallback").isFallback).toBe(true);
    expect(verifyCheckLabel("g6")).toContain("G6");
    expect(detectUnpricedWarning({ unpriced: true, judgePriceUnverified: true })).toContain("未核验");
    expect(distillSampleStatusLabel("ok", "pass", "none").tone).toBe("warn");
    expect(needsApprovalForRun({ hasBudget: false })).toBe(true);
    expect(hubSourceLabel("hf")).toBe("HuggingFace");
    expect(shouldReopenStream("done")).toBe(true);
    expect(shouldReopenStream("cancelled")).toBe(false);
    expect(chatStateLabel("briefing").tone).toBe("warn");
    expect(isTrainDeployApproval("deploy", { action: "train" })).toBe(true);
    expect(resolveDeepLinkAnchorId({ view: "workspace", subview: "export" }, true)).toBe("step-5");
    expect(
      classifyTargetFailure({
        type: "urn:ftflow:error:host-key-mismatch",
        detail: "changed",
      }).kind,
    ).toBe("host_key_mismatch");
    expect(shouldShowDriftBanner({ running: true, drift: true })).toBe(true);
    expect(
      isPasswordBootstrapAllowed({ hasKey: false, fingerprintConfirmed: false, acceptNewChecked: true }),
    ).toBe(true);
    expect(shouldShowBootstrapNotice({ mode: "managed_venv", needs_venv_bootstrap: true })).toBe(
      true,
    );
    expect(planBadgeTone({ mode: "container", fallback_used: true })).toBe("warn");
  });
});

describe("chart geometry", () => {
  it("computes bounds, polylines, combined bounds, and nearest point index", () => {
    const points = [
      { x: 1, y: 1 },
      { x: 2, y: 3 },
      { x: 3, y: 2 },
    ];
    expect(bounds([])).toBeNull();
    expect(bounds(points)).toEqual({ minX: 1, maxX: 3, minY: 1, maxY: 3 });
    expect(toPolyline([], 100, 40)).toBe("");
    const coords = toPolyline(points, 100, 40, 4)
      .split(" ")
      .map((pair) => pair.split(",").map(Number));
    expect(coords[0]![0]).toBeLessThan(coords[1]![0]!);
    expect(coords[1]![1]).toBeLessThan(coords[0]![1]!);

    const box = combinedBounds([points, [{ x: 4, y: 0 }, { x: Number.NaN, y: 10 }]]);
    expect(box).toEqual({ minX: 1, maxX: 4, minY: 0, maxY: 3 });
    expect(toPolylineInBounds([{ x: 1, y: 1 }], box!, 100, 40, 4)).toContain(",");
    expect(nearestPointIndex(points, box!, 6, 100, 4)).toBe(0);
    expect(nearestPointIndex([], box!, 10, 100, 4)).toBeNull();
  });
});
