import { describe, expect, it } from "vitest";
import {
  ApiError,
  type DatasetHubAdapterInfo,
  type DatasetHubPreviewResult,
  type DatasetSearchCandidate,
  type LeakageReport,
} from "../lib/api";
import {
  buildImportFingerprint,
  buildSearchFingerprint,
  CELL_MAX_CHARS,
  CELL_TITLE_MAX_CHARS,
  formatCell,
  formatLeakageSummary,
  formatLicense,
  getCandidateCardKey,
  getCandidateDatasetId,
  isDeniedByPreview,
  licenseBadgeTone,
  normalizeLicenses,
  pickDefaultSource,
  resolveActiveSource,
  resolveCandidateSource,
  resolveScopedKey,
  shouldResetIdempotencyKey,
  type ScopedKey,
} from "./publicDatasetHelpers";

function makeAdapter(overrides: Partial<DatasetHubAdapterInfo> = {}): DatasetHubAdapterInfo {
  return {
    id: "modelscope",
    display_name: "ModelScope",
    available: true,
    requires_token: false,
    note: "",
    ...overrides,
  };
}

function makeCandidate(overrides: Partial<DatasetSearchCandidate> = {}): DatasetSearchCandidate {
  return {
    id: "cand-1",
    name: "ds-name",
    source: "modelscope",
    collect_type: "dataset",
    collect_id: "org/ds",
    dataset_id: "org/ds",
    license: "mit",
    est_bytes: 100,
    rows: 10,
    downloads: 5,
    updated_at: null,
    evidence: null,
    description: "",
    score: null,
    requires_confirm: false,
    ...overrides,
  };
}

function makePreview(overrides: Partial<DatasetHubPreviewResult> = {}): DatasetHubPreviewResult {
  return {
    source: "modelscope",
    dataset_id: "org/ds",
    revision: null,
    config: null,
    split: null,
    columns: ["a"],
    rows: [{ a: "1" }],
    row_count: 1,
    truncated: false,
    license: "mit",
    license_denied: false,
    denied_reasons: [],
    ...overrides,
  };
}

function makeLeakage(overrides: Partial<LeakageReport> = {}): LeakageReport {
  return {
    ok: true,
    overlaps: [],
    missing_splits: [],
    reasons: [],
    ...overrides,
  };
}

describe("publicDatasetHelpers", () => {
  it("shouldResetIdempotencyKey resets on 4xx except 408/409 and preserves on 5xx/plain errors", () => {
    expect(shouldResetIdempotencyKey(new ApiError(400, "bad"))).toBe(true);
    expect(shouldResetIdempotencyKey(new ApiError(401, "unauth"))).toBe(true);
    expect(shouldResetIdempotencyKey(new ApiError(422, "invalid"))).toBe(true);
    expect(shouldResetIdempotencyKey(new ApiError(408, "timeout"))).toBe(false);
    expect(shouldResetIdempotencyKey(new ApiError(409, "conflict"))).toBe(false);
    expect(shouldResetIdempotencyKey(new ApiError(500, "server"))).toBe(false);
    expect(shouldResetIdempotencyKey(new Error("net"))).toBe(false);
  });

  it("pickDefaultSource and resolveActiveSource prefer available modelscope then hf", () => {
    const hfOnly = [makeAdapter({ id: "hf" }), makeAdapter({ id: "modelscope", available: false })];
    expect(pickDefaultSource(hfOnly)).toBe("hf");
    expect(pickDefaultSource([makeAdapter({ id: "hf" }), makeAdapter({ id: "modelscope" })])).toBe(
      "modelscope",
    );
    expect(pickDefaultSource([makeAdapter({ id: "other", available: true })])).toBeNull();

    const both = [makeAdapter({ id: "hf" }), makeAdapter({ id: "modelscope" })];
    expect(resolveActiveSource("hf", both, "modelscope")).toBe("hf");
    expect(resolveActiveSource("hf", [makeAdapter({ id: "modelscope" })], "modelscope")).toBe(
      "modelscope",
    );
    expect(resolveActiveSource(null, both, "modelscope")).toBe("modelscope");
  });

  it("getCandidateDatasetId and getCandidateCardKey apply fallbacks cleanly", () => {
    expect(getCandidateDatasetId(makeCandidate({ dataset_id: " org/real " }))).toBe("org/real");
    expect(getCandidateDatasetId(makeCandidate({ dataset_id: "  ", name: " fallback-name " }))).toBe(
      "fallback-name",
    );
    expect(getCandidateDatasetId(makeCandidate({ dataset_id: "", name: "", id: "raw-id" }))).toBe(
      "raw-id",
    );

    expect(getCandidateCardKey("hf", makeCandidate({ id: " item-1 " }), "org/ds")).toBe(
      "hf:item-1",
    );
    expect(getCandidateCardKey("modelscope", makeCandidate({ id: "  " }), "org/ds")).toBe(
      "modelscope:org/ds",
    );

    expect(resolveCandidateSource(makeCandidate({ source: "hf" }), "modelscope")).toBe("hf");
    expect(resolveCandidateSource(makeCandidate({ source: "modelscope" }), "hf")).toBe(
      "modelscope",
    );
    expect(resolveCandidateSource(makeCandidate({ source: "other" }), "hf")).toBe("hf");
    expect(resolveCandidateSource(makeCandidate({ source: "" }), "modelscope")).toBe("modelscope");
  });

  it("formatLicense, licenseBadgeTone, and normalizeLicenses handle blanks, denied, unknown, and dedupe", () => {
    expect(formatLicense("  ")).toBe("unknown");
    expect(formatLicense(" apache-2.0 ")).toBe("apache-2.0");

    expect(licenseBadgeTone("mit", true)).toBe("bad");
    expect(licenseBadgeTone("unknown", false)).toBe("");
    expect(licenseBadgeTone("mit", false)).toBe("ok-soft");

    expect(normalizeLicenses(["mit", "apache-2.0", "mit"])).toEqual(["apache-2.0", "mit"]);
  });

  it("formatCell handles nulls, primitives, objects, circular refs, and truncation", () => {
    expect(formatCell(null)).toEqual({ display: "-", title: "-" });
    expect(formatCell(undefined)).toEqual({ display: "-", title: "-" });
    expect(formatCell(42)).toEqual({ display: "42", title: "42" });
    expect(formatCell({ k: "v" })).toEqual({ display: '{"k":"v"}', title: '{"k":"v"}' });

    const circular: Record<string, unknown> = {};
    circular.self = circular;
    expect(formatCell(circular)).toEqual({ display: "[对象]", title: "[对象]" });

    const longText = "x".repeat(CELL_TITLE_MAX_CHARS + 50);
    const formatted = formatCell(longText);
    expect(formatted.display.length).toBe(CELL_MAX_CHARS + 1);
    expect(formatted.display.endsWith("…")).toBe(true);
    expect(formatted.title.length).toBe(CELL_TITLE_MAX_CHARS);
    expect(formatted.title.endsWith("…")).toBe(true);
  });

  it("buildSearchFingerprint and buildImportFingerprint normalize whitespace and sort licenses", () => {
    const fpA = buildSearchFingerprint("hf", "  qa  ", ["mit", "apache-2.0", "mit"]);
    const fpB = buildSearchFingerprint("hf", "qa", ["apache-2.0", "mit"]);
    expect(fpA).toBe(fpB);

    const impFp = buildImportFingerprint(
      { source: "modelscope", datasetId: "org/ds", license: "mit" },
      { config: " default ", split: " train ", revision: " v1 " },
    );
    expect(JSON.parse(impFp)).toEqual({
      source: "modelscope",
      dataset_id: "org/ds",
      confirm: true,
      config: "default",
      split: "train",
      revision: "v1",
    });

    const ref: { current: ScopedKey | null } = { current: null };
    const firstKey = resolveScopedKey(ref, fpA);
    expect(resolveScopedKey(ref, fpB)).toBe(firstKey);
    expect(resolveScopedKey(ref, "other")).not.toBe(firstKey);
  });

  it("isDeniedByPreview and formatLeakageSummary match exact source/id and join diagnostics", () => {
    expect(isDeniedByPreview(null, "modelscope", "org/ds")).toBe(false);
    expect(isDeniedByPreview(makePreview({ license_denied: true }), "hf", "org/ds")).toBe(false);
    expect(isDeniedByPreview(makePreview({ license_denied: true }), "modelscope", "org/ds")).toBe(
      true,
    );

    expect(formatLeakageSummary(makeLeakage({ ok: true }))).toBe("通过（无泄漏）");
    expect(formatLeakageSummary(makeLeakage({ ok: false }))).toBe("未通过");
    expect(
      formatLeakageSummary(
        makeLeakage({
          ok: false,
          overlaps: [{ split_a: "train", split_b: "test", text: "dup" }],
          missing_splits: ["test"],
          reasons: ["发现重叠"],
        }),
      ),
    ).toBe("未通过（重叠 1 条，缺分片：test，发现重叠）");
  });
});
