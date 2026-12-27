# M2-A Two-Stage Synthetic Data / Distill Workbench & Budget Fixes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver M2-A (`REQ-ECO-001`): backward-compatible `Budget` schema extension (`limit`/`currency`/`token_only`/`pricing`, preserving `budget.usd`, with `allow_inf_nan=False` and `verified_on` `max_length=64`), strict USD/CNY separation (`total_cost`/`spend`/`cost` = `None` when `currency == "MIXED"`, formatted cleanly everywhere including `distill.py:585-590,679`, `distill_cli.py:39`, `cli/main.py:1532,1537,1553,1567`, `api.ts`, and `App.tsx:1344-1390`), honest unpriced/`anthropic`/custom pricing policy (zero fabricated official prices, `token_only` `PriceEntry.currency=None`), full LLM-as-Judge cost accounting & cache-hit non-double-counting & fingerprint fixes, `include_reasoning` A4 compatibility rules, teacher/judge `trust_env` isolation & `judge_base_url` validation & SSRF/redirect & single-writer stdout progress hardening & `worker.py` skipping auto-restart for `KIND_DISTILL`, two-stage seed → batch → sample edit/delete → package APIs backed by immutable snapshots with `_ensure_idle` & bounds & `<3` R2 audit warning, and the `SynthDataWizard` Web UI while keeping all 8 existing `web/scripts/check_*.mjs` scripts green.

**Architecture:** Strictly obey `AGENTS.md §3.1`, `AGENTS.md §4 #8`, and `scripts/fitness_check.sh`:
- `src/ftflow/core/distill_workbench.py` (new) owns Stage 1 seed CRUD/snapshots/LLM generation, Stage 2 trace sample preview/immutable edit/delete (`vNNN+1.jsonl`), `_ensure_idle(root, name)` guards, and safe `reports/distill.json` JSON reads (returning `{"present", "report"}` — markdown rendering stays solely in `distill.render_report`). It must **NOT** import `ftflow.runtime` (or `api`/`supervisor`/`agent`/`deploy`/`cli`).
- `src/ftflow/runtime/distill.py` + `distill_cli.py` own batch execution (`RunOptions` + `run_with_progress`, leaving existing 5-param `run()` as a thin wrapper), pricing/budget/Judge accounting, teacher/judge client `trust_env` isolation, `on_progress` stdout JSONL emission (single-writer via `worker.py:185-190`), `render_report` markdown, and `package_dataset(..., to_training=True)`.
- `src/ftflow/api/routes_distill.py` (new, mounted in `src/ftflow/api/app.py:399-412`) orchestrates `core/distill_workbench.py` and `runtime/distill.py` (calling `distill.render_report(proj_dir)` for `markdown` and `distill.package_dataset(...)` under dual lock + `_ensure_idle` + `idempotency_release`) without bloating `routes_projects.py`.
- `web/src/lib/m2a_helpers.ts` (new, zero-import erasable TS) + `web/src/components/SynthDataWizard.tsx` (new) mount inside `#step-1` without disturbing any M1-A~E anchor; `renderDistillCard` (`App.tsx:1344-1390`) handles `spend: number | null` and `totalCost: number | null` via `formatCurrencyMap`.

**Tech Stack:** Python 3.12 (`uv`, Pydantic v2, PyYAML, FastAPI, httpx, SQLite, pytest, ruff, mypy — zero new Python deps), React 19.3 + TypeScript 5.9 + Vite 8.3 (`pnpm` — zero new npm deps), Node.js 22 native erasable-TS check scripts (`.mjs`).

**Spec:** `docs/spec/prd-v1.0.md` (`REQ-ECO-001`, lines 155–157, 209–216, 283–301, 360) · **ADR:** `docs/adr/0029-m2a-two-stage-distill-and-budget.md`

## Global Constraints

- **Frozen files (zero diff vs `2c27e44`):** `pyproject.toml`, `uv.lock` (35 packages), `web/package.json`, `web/pnpm-lock.yaml`, `src/ftflow/core/assets/tutorial/raw.jsonl`, `templates/project/*` (only minimal comment sync in `templates/project/distill/teacher.yaml.tpl` allowed if needed), `web/src/components/{DataReports,PlaygroundPanel,ExportDeployPanel,DevExportCard}.tsx`.
- **Environment:** If `~/.cache/uv` is unwritable, set `UV_CACHE_DIR=<repo>/.cache/uv` and `UV_PYTHON_INSTALL_DIR=<repo>/.cache/uv-python` (`AGENTS.md §1.1`).
- **Function limits (`AGENTS.md §4 #2`):** Every new/refactored function and route handler stays `<= 5` parameters (use frozen option dataclasses when needed, e.g. `RunOptions` for `run_with_progress`) and `<= 50` lines.
- **Layer & engine purity (`scripts/fitness_check.sh`):** Zero reverse imports (`api`/`supervisor`/`runtime`/`agent`/`deploy`/`cli`) in `src/ftflow/core/`, zero `supervisor` imports in `src/ftflow/deploy/`, zero `"llamafactory"`/`"unsloth"` literals in `src/ftflow/core/` outside `core/spec.py`.
- **Honesty rule (NO fabricated prices):** Never invent official Anthropic or custom endpoint unit prices in `PRICE_TABLE`, defaults, templates, tests, or UI. `"anthropic"` stays **absent** from `PRICE_TABLE`. `token_only` `PriceEntry.currency` MUST be `None` (never fake `"USD"`!). Unpriced teacher without `token_only=True` fails closed with `EXIT_CONFIG=2` (`pricing` in message/hint). Unpriced Judge records tokens and sets `judge_price_unverified=True` + `judge_currency=None` without breaking legacy tests (`tests/test_distill.py:1071-1143`).
- **Critical repo-verified compatibility locks:**
  1. `src/ftflow/core/spec.py:100-104` keeps `Budget.usd`, `Budget.tokens`, `Budget.on_exceed` intact (`tests/test_spec.py:41`, `tests/test_distill.py:43,267,289`).
  2. `tests/golden/project_schema.json:43-84` matches `Project.model_json_schema()` (`tests/test_spec_task_brief.py:139-156`, `tests/test_lifecycle.py:84-85`).
  3. `src/ftflow/runtime/distill.py:176-182` `DEFAULT_BASE_URLS` must **NOT** gain `"anthropic"` — otherwise `_build_verify_config()` (`distill.py:380`) silently fills `judge_base_url` and breaks `tests/test_distill.py:1255-1293`! (Add `"anthropic"` only in `src/ftflow/core/generator.py:108-119` for template generation.)
  4. `tests/test_distill.py:244-253` expects unknown provider without `pricing:` (and not `token_only=True`) to raise `FtwError(code=2)` mentioning `"pricing"`.
  5. `tests/test_distill.py:379,785` and `tests/test_spec.py:46` pass explicit `output.include_reasoning: true` — must keep strict filtering (`excluded["no_reasoning"] == 2` at `:388`).
  6. `tests/test_distill.py:384` expects `summary["degraded"] == 2` (informational count of `status == "ok" and trace_source == "none"`).
  7. `tests/test_distill.py:1071-1106` (Anthropic judge without `judge.pricing`, under default `budget: {usd: 100.0}`) and `:1124-1143` (local `127.0.0.1:11434/v1` judge override without `judge.pricing`) must still run without raising `EXIT_CONFIG=2` or `EXIT_APPROVAL=6`; `judge_currency=None` must NOT trip cross-currency mismatch against USD budget!
  8. `tests/test_distill.py:240` and `tests/test_api_distill.py:60` assert `total_cost == 0.0` on single-currency `USD` local `vllm` plans; `DistillPlan.total_cost: float | None` stays `0.0` for single-currency `USD` and becomes `None` only when `currency == "MIXED"` or `currency == "UNPRICED"` (never emit `0.0` for `MIXED`).
  9. `tests/test_api_distill.py:49-104` and `tests/test_api_actions.py:378-399` lock existing `/distill`, `/distill/plan`, `/distill/run` (with `Idempotency-Key` + payload fingerprint), and `/distill/traces` behavior.
  10. `src/ftflow/api/app.py:105-106` re-exports `DistillPlanRequest` and `DistillRunRequest` from `routes_projects.py`.
  11. Dual-lock ordering everywhere (`core/data_workbench.py:645,694,873`, `routes_data.py:308,776`): `(runner.project_lock(name), f"edit:{name}")`, with `_ensure_idle(root, name)` inside the lock (`core/data_workbench.py:115-123,646,695`).
  12. `tests/test_distill.py:154` monkeypatches `distill.HTTP_TRANSPORT` (called by `:1141`): dedicated Judge `httpx.Client` must pass `transport=HTTP_TRANSPORT` so MockTransport continues intercepting.
- **Frontend static guards (verified across all 8 `web/scripts/check_*.mjs`):**
  - `check_m1b_onboarding.mjs:374-393` (file 397 lines): `useState<ActiveView>("home")`, `Promise.allSettled([`, `runningJobsCount={runningJobsCount}`, `<ExportDeployPanel`, zero `[✓✗]`, 5 step titles in order.
  - `check_m1c_data_selector.mjs:414-480` (file 483 lines): `HomeView.tsx` has `.xlsx` & `Excel`; `App.tsx` keeps `.xlsx`, `detail?.name === selected` guards, `recommendDetailsOpen`, `handleDataOrConfigChanged`, `handleChildAuthError`, `#step-1` mounts `<DataLabPanel` (before `#step-2`), `#step-2` mounts `<ModelConfigPanel` + lazy `<RecommendCard`, dev mode has no `<details` between `ModelConfigPanel` and `<ProjectCodePage`.
  - `check_m1d_monitoring.mjs:412-418,455-498,562-659` (file 663 lines): `new EventSource` count strictly `1` in `src/lib/chat.ts:287` and `0` elsewhere; `styles.css` keeps `.pill.lost`, z-index rules, and zero raw colors outside `:root` / `[data-theme="light"]` / `[data-theme="dark"]`; `App.tsx` keeps `useEffect([selected])`, `confirmStopJobId`, `renderTrainConflictBanner()` before `renderExportStepCard(`, `#step-3` mounts `renderJobMonitorSection(summary.name, true)`, dev mode mounts `renderAutoPipelineSection` & `renderJobMonitorSection(summary.name, false)`.
  - `check_m1e_eval_export.mjs:214-279,397-460` (file 465 lines): `App.tsx` keeps `function renderExportStepCard(projectName: string, simpleMode: boolean)`, exact self-closing tag counts (`<ExportDeployPanel />` == 1, `<DevExportCard />` == 2, `<PlaygroundPanel />` == 3, `<DataReports />` == 3), `id="step-5"` followed by `<details className="card dev-tools">` closed before `showInlineSlug ?`; all `web/src/**/*.tsx` have zero `/#[0-9a-fA-F]{3,8}\b/` (even in comments/strings), zero `/rgba?\(/`, zero TS `any`, zero `dangerouslySetInnerHTML`, zero `new EventSource`, `<a href>` only `#step-`, zero `confirm/alert/prompt` (except `ProjectCodePage.tsx:203,231`).
  - `web/src/lib/m2a_helpers.ts`: zero `import` / `export ... from`, Node 22 native erasable TS syntax only.
- **Commit hygiene:** Explicit paths only (`git add <file>...`), never `git add -A`.
- **Backend gate:** `uv run pytest -q && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh` (baseline from `AGENTS.md §1.1`, 2026-12-27: 1359 passed, 2 known VM baseline failures + 1 timing flake passing solo, 1 skipped).
- **Frontend gate:** `pnpm -C web build && node web/scripts/check_error_text.mjs && node web/scripts/check_chart.mjs && node web/scripts/check_sse_frames.mjs && node web/scripts/check_m1a_fixes.mjs && node web/scripts/check_m1b_onboarding.mjs && node web/scripts/check_m1c_data_selector.mjs && node web/scripts/check_m1d_monitoring.mjs && node web/scripts/check_m1e_eval_export.mjs && node web/scripts/check_m2a_distill.mjs`.

## Review Focus

1. **Adding `"anthropic"` to `distill.py:176` `DEFAULT_BASE_URLS`**: Would silently populate `judge_base_url` in `_build_verify_config()` (`:380`) and fail `tests/test_distill.py:1255-1293`. Keep it only in `generator.py:108-119`. → **Tasks 1, 2**.
2. **`MIXED` currency `None` crashes & fake `"USD"` sentinels**: `distill.py:585-590` (`%.6f`), `:679`, `:1090-1124`, `distill_cli.py:39`, `cli/main.py:1532,1537,1553,1567`, `api.ts:1344-1422`, and `App.tsx:1344-1390` must all tolerate `None`/`MIXED` via `costs_by_currency`. `token_only` `PriceEntry.currency` and unpriced Judge `judge_currency` MUST be `None` (never fake `"USD"`), skipped from `costs_by_currency` and cross-currency mismatch checks. → **Tasks 2, 4, 6**.
3. **Judge cache double-counting, unpersisted re-evals & `trust_env` cross-leak**: Zero out incremental Judge cost when reusing cached `eval.judge` (`:1725`), call `_write_cache` after re-running `_apply_verification` (`:1727`), validate `judge_base_url`, and create a dedicated `httpx.Client(..., transport=HTTP_TRANSPORT)` when judge `trust_env` differs from teacher's (`:1870,1903`). → **Task 2**.
4. **Cross-layer reverse import (`core/` → `runtime/`), duplicated markdown, or missing `_ensure_idle`**: `scripts/fitness_check.sh:12-14` blocks `ftflow.runtime` in `core/`; `routes_distill.py` calls `distill.render_report` (`:662`) for `markdown`; every mutation (including `POST /distill/package`) acquires `(runner.project_lock(name), f"edit:{name}")` and runs `_ensure_idle`. → **Task 3**.
5. **In-place overwrite, dual-writing `job.log_path`, or accidental paid retry**: Snapshot `seeds.jsonl` before write, emit `vNNN+1.jsonl` on sample edit/delete, emit `[distill-progress] <json>` to `sys.stdout` (`worker.py:185-190,723`), map unexpected exceptions/`EXIT_RUNTIME=9` to `EXIT_TEACHER=15`, AND skip auto-restart loop in `worker.py:625,656` for `KIND_DISTILL` (keeping `describe_for_kind(..., approve=False)` fail-closed). → **Tasks 2, 3**.

---

### Task 1: Spec `Budget` Extension, Golden Schema Sync & Generator Defaults

**Files:**
- Modify: `src/ftflow/core/spec.py:100-104, 376-403`
- Modify: `tests/golden/project_schema.json:43-84` (regenerate directly from `Project.model_json_schema()`)
- Modify: `src/ftflow/core/generator.py:105-120`
- Modify (optional minimal comment only): `templates/project/distill/teacher.yaml.tpl:5-16`
- Test: `tests/test_spec.py` (extend), `tests/test_spec_task_brief.py` (verify unchanged golden match), `tests/test_lifecycle.py` (verify `:65-89`), `tests/test_generator.py` (extend)

**Interfaces:**
- Produces in `src/ftflow/core/spec.py`:
  - `class BudgetPricing(Strict)` (`input_per_million: float = Field(ge=0, allow_inf_nan=False)`, `output_per_million: float = Field(ge=0, allow_inf_nan=False)`, `currency: Literal["USD", "CNY"] = "USD"`, `source: str = Field(min_length=1, max_length=300)`, `verified_on: str = Field(default="", max_length=64)`)
  - Extended `class Budget(Strict)`: preserves `usd: float | None = Field(default=None, ge=0, allow_inf_nan=False)`, `tokens: int | None = Field(default=None, ge=0)`, `on_exceed: Literal["stop", "ask"] = "stop"`; adds `limit: float | None = Field(default=None, ge=0, allow_inf_nan=False)`, `currency: Literal["USD", "CNY"] | None = None`, `token_only: bool = False`, `pricing: BudgetPricing | None = None`.
  - `_budget_errors(project: Project) -> list[SpecError]` called from `_semantic_errors` (`:376-403`):
    - `usd is not None and currency == "CNY"` → `loc="/distill/budget/currency"`
    - `usd is not None and limit is not None` → `loc="/distill/budget/limit"`
    - `token_only and tokens is None` → `loc="/distill/budget/tokens"`
- Produces in `src/ftflow/core/generator.py:105-119`:
  - `DEFAULT_TEACHER_MODEL = "deepseek-v4-flash"` (replaces retired `"deepseek-reasoner"`)
  - `DEFAULT_TEACHER_BASE_URLS` adds `"anthropic": "https://api.anthropic.com"`
  - `DEFAULT_TEACHER_KEY_ENVS` adds `"anthropic": "ANTHROPIC_API_KEY"`
  - Verify `tests/test_generator.py` has no assertion pinning `"deepseek-reasoner"`.

- [ ] **Step 1: Write failing tests**
  - In `tests/test_spec.py`:
    - `test_budget_legacy_usd_and_new_currency_variants()`: verifies `{usd: 20, tokens: 5000000, on_exceed: "stop"}`, `{limit: 50, currency: "CNY"}`, `{token_only: True, tokens: 10000}`, `{limit: 10, currency: "USD", pricing: {...}}` all pass; `{usd: 10, currency: "CNY"}`, `{usd: 10, limit: 20}`, `{token_only: True}` (missing `tokens`), `{currency: "EUR"}`, `NaN`/`Inf` on `usd`/`limit`/`input_per_million`/`output_per_million`, and `verified_on` > 64 chars all fail with exact RFC 6901 `loc`.
  - In `tests/test_generator.py`:
    - `test_default_teacher_model_and_anthropic_base_url()`: asserts `generator.DEFAULT_TEACHER_MODEL == "deepseek-v4-flash"`, rendered `distill/teacher.yaml` for `provider: anthropic` emits `https://api.anthropic.com` and `ANTHROPIC_API_KEY` (when omitted in spec).
- [ ] **Step 2: Run targeted tests to confirm red**
  - `uv run pytest tests/test_spec.py tests/test_generator.py -q`
- [ ] **Step 3: Implement `spec.py`, regenerate `tests/golden/project_schema.json`, update `generator.py` and minimal comment in `teacher.yaml.tpl`**
  - Keep `teacher.yaml.tpl` comment aligned with `deepseek-v4-flash` and `anthropic` (note `tests/test_lifecycle.py:87-88` checks `overview.lock_drift(proj)["drift"] == []` dynamically, so no hardcoded hash breaks).
  - Regenerate golden schema cleanly:
    `uv run python -c 'import json; from pathlib import Path; from ftflow.core.spec import Project; Path("tests/golden/project_schema.json").write_text(json.dumps(Project.model_json_schema(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")'`
- [ ] **Step 4: Run tests & static checks**
  - `uv run pytest tests/test_spec.py tests/test_spec_task_brief.py tests/test_lifecycle.py tests/test_generator.py tests/test_code_proposals.py -q && uv run ruff check src/ftflow/core/spec.py src/ftflow/core/generator.py tests/ && uv run mypy`
- [ ] **Step 5: Commit**
  - `git add src/ftflow/core/spec.py tests/golden/project_schema.json src/ftflow/core/generator.py templates/project/distill/teacher.yaml.tpl tests/test_spec.py tests/test_generator.py`
  - `git commit -m "feat(spec,gen): 扩展多币种 Budget/token_only/pricing 并更新默认教师模型"`

---

### Task 2: `distill.py` Currency Isolation, Honest Pricing, Judge Cost/Cache/Client Isolation, `include_reasoning` A4, Progress, `worker.py` & `cli/main.py`

**Files:**
- Modify: `src/ftflow/runtime/distill.py` (exact anchors verified: `:116-127`, `:176-182`, `:185-252`, `:294-310`, `:366-402`, `:456-594`, `:596-627`, `:662-745`, `:780-839`, `:966-986`, `:1072-1136`, `:1224-1339`, `:1566-1687`, `:1690-1756`, `:1843-1990`, `:2047-2130`, `:2286-2291`)
- Modify: `src/ftflow/runtime/distill_cli.py:17-46` (call `distill.run_with_progress(project_dir, RunOptions(...))`; format `MIXED`/`None` at `:39`)
- Modify: `src/ftflow/cli/main.py:1532,1537,1553,1567` (render `costs_by_currency` cleanly when `currency == "MIXED"` or `total_cost`/`cost`/`spend` is `None`; `:1544` keeps calling existing 5-param `distill.run(...)`)
- Modify: `src/ftflow/core/runner.py:295-305, 406-424`
- Modify: `src/ftflow/core/jobs.py:562-590` (register `"distill_seeds:"`, `"distill_seeds_gen:"`, `"distill_package:"` in `_EXACT_PROJECT_SCOPE_PREFIXES` and `"distill_sample:"` in `_PREFIX_PROJECT_SCOPES`; keep `"distill:"` at `:570`)
- Modify: `src/ftflow/supervisor/service.py:224-253` (align `runner.KIND_DISTILL` with `run_dir=None` to prevent orphan `experiments/exp-NNN`)
- Modify: `src/ftflow/supervisor/worker.py:625,656` (skip automatic restart loop for `runner.KIND_DISTILL` alongside `runner.KIND_MODEL_EXPORT`)
- Test: `tests/test_distill.py` (extend)

**Interfaces & Exact Fixes:**
- **Currency, Budget & `MIXED` `None` formatting (`distill.py:116-127, 185-192, 238-252, 493-497, 508-536, 585-590, 596-627, 679, 1072-1124, 1224-1240, 1950-1990, 2286-2291`):**
  - Change `PriceEntry.currency: str | None` and `TeacherConfig.currency: str | None` (plus `TeacherConfig.unpriced: bool = False`) so `token_only` NEVER emits a fake `"USD"` sentinel.
  - Extend `BudgetConfig` with `limit: float | None = None`, `currency: str | None = None`, `token_only: bool = False`, `pricing: dict[str, Any] | None = None`; helper `_effective_budget_cap(budget: BudgetConfig) -> tuple[float | None, str | None]`.
  - Extend `DistillPlan` with:
    - `total_cost: float | None` (`None` when `currency in {"MIXED", "UNPRICED"}`; float for single-currency — preserves `tests/test_distill.py:240` and `tests/test_api_distill.py:60` returning `0.0` for local `vllm` `USD`!)
    - `currency: str` (single bucket key, `"MIXED"` if >1 priced currency, `"UNPRICED"` if empty and `unpriced=True`, else `cfg.currency or "USD"`)
    - `costs_by_currency: dict[str, float]`
    - `teacher_costs_by_currency: dict[str, float]`
    - `judge_costs_by_currency: dict[str, float]`
    - `judge_tokens_in_per_sample: int = 0` (**explicitly per-sample**, matching `tokens_in_per_sample` at `:243`)
    - `judge_tokens_out_per_sample: int = 0` (**explicitly per-sample**, matching `tokens_out_per_sample` at `:244`)
    - `unpriced: bool = False`
    - `judge_price_unverified: bool = False`
    - `unpriced_currencies: tuple[str, ...] = ()` (sorted deduplicated unpriced labels, e.g. known currency or `"teacher:<provider>"` / `"judge:<provider>"`, never fake `"USD"`)
    - `warnings: tuple[str, ...] = ()`
  - `_check_budget(plan, budget)`:
    - Token formula (zero ambiguity):
      `total_tokens = plan.samples * (plan.tokens_in_per_sample + plan.tokens_out_per_sample + plan.judge_tokens_in_per_sample + plan.judge_tokens_out_per_sample)`
    - Monetary check: skip entries whose `currency is None` when building `costs_by_currency` and checking mismatch (so `token_only` teacher + `CNY` judge is NOT falsely marked `"MIXED"`, and unpriced Judge with `judge_currency=None` does NOT trip mismatch against `budget: {usd: 100.0}` in `tests/test_distill.py:1071-1106`). For priced buckets: same-currency bucket > `cap` triggers `on_exceed` (`EXIT_BUDGET=14` or `EXIT_APPROVAL=6`); any priced bucket with `cur != cap_currency` fails closed with `FtwError(code=EXIT_CONFIG=2)` (never convert silently!).
  - `_raise_budget` (`:1107-1124`): format `costs_by_currency` via helper `_format_cost_display(cost, currency, costs_by_currency)` instead of `plan.total_cost:.4f`.
  - `_check_paid_approval(cfg, fixture, *, approve)`: require `approve=True` (code `EXIT_APPROVAL=6`) if cloud paid teacher has neither monetary cap nor token cap **OR** if `cfg.unpriced` (`token_only=True` without unit price).
  - `status()` & `_summarize()` (`reports/distill.json`): emit `costs_by_currency`, `teacher_costs_by_currency`, `judge_costs_by_currency`, `judge_tokens_in` (realized **batch total**), `judge_tokens_out` (realized **batch total**), `has_unpriced`, `judge_price_unverified`, `unpriced_currencies: list[str]`. When records span >1 priced currency, `spend`/`cost` = `None`, `currency` = `"MIXED"`. Only unpriced entries with empty `costs_by_currency` → `spend`/`cost` = `None`, `currency` = `"UNPRICED"`. Cached/failed rows (`:1706,1741`) store `currency = None if cfg.unpriced else cfg.currency` and are skipped when `cost == 0.0` and `currency is None` (no fake currency buckets!).
  - **Fix all `MIXED`/`None` formatting crash sites:**
    - `distill.py:585-590`: replace `cost=%.6f` (`TypeError` when `cost is None`) with `cost=%s` formatted via `_format_cost_display(summary["cost"], summary["currency"], summary["costs_by_currency"])`.
    - `distill.py:679` (`render_report`): render `costs_by_currency` (+ `unpriced_currencies` note when present) instead of `{data.get('cost')} {data.get('currency')}`.
    - `distill_cli.py:39`: render `cost={_format_cost_display(...)}`.
    - `src/ftflow/cli/main.py:1532,1537,1553,1567`: render `costs_by_currency` cleanly when `currency == "MIXED"` / `"UNPRICED"` or numeric cost is `None`.
- **Honest pricing (`distill.py:131-182, 467, 966-986`):**
  - Keep `PRICE_TABLE` free of `"anthropic"` and keep `DEFAULT_BASE_URLS` (`:176-182`) **free of `"anthropic"`** (protects `tests/test_distill.py:1255-1293`).
  - At `distill.py:467` in `load_teacher()`, pass `spec_pricing=(project.distill.budget.pricing.model_dump() if project.distill.budget.pricing is not None else None)` and `token_only=project.distill.budget.token_only` into `_resolve_price(...)`.
  - `_resolve_price(provider, override, thinking_enabled, *, spec_pricing=None, token_only=False)`:
    1. `teacher.yaml:pricing`
    2. `spec_pricing` (`project.yaml` `distill.budget.pricing`)
    3. `PRICE_TABLE.get(provider)`
    4. If `token_only`: return `PriceEntry(0.0, 0.0, currency=None, source="token_only（未配置单价，仅按 token 限额）", verified_on="")` (caller marks `unpriced=True`; **NOT fake `"USD"`!**)
    5. Else raise `FtwError(..., code=EXIT_CONFIG, hint="...pricing: ...")` (protects `tests/test_distill.py:244-253`).
- **Judge cost, config, client `trust_env` isolation, cache fix & fingerprint (`distill.py:194-209, 294-310, 366-402, 1246-1256, 1604-1655, 1690-1756, 1843-1907`):**
  - Extend `VerifyConfig` with `judge_currency: str | None = None`, `judge_price_in: float = 0.0`, `judge_price_out: float = 0.0`, `judge_price_source: str = ""`, `judge_price_verified_on: str = ""`, `judge_price_unverified: bool = False`.
  - Validate non-empty `cfg.verify.judge_base_url` with `ws_settings.validate_url` before building client / posting.
  - Resolve judge pricing: `teacher.yaml:judge.pricing` > `PRICE_TABLE[judge_provider]` > loopback `0.0 USD` (when `judge_provider` unset & `judge_base_url` is loopback) > teacher price (when `judge_provider` unset & no `judge_base_url` override) > honest unpriced (`judge_price_unverified=True`, `judge_currency=None`, `0.0`, warning — preserves `tests/test_distill.py:1071-1143`).
  - Fix `_judge_trace()` line `:1906`: pass `judge_cfg` (NOT teacher `ctx.cfg`) to `_response_from_payload()`.
  - `_judge_trace()` & `_judge_anthropic()` return `tokens_in`, `tokens_out`, `cost`, `currency`, `price_unverified`; record them on `record["judge"]` and `cache["eval"]["judge"]`.
  - **Fix `_record_from_cache()` (`:1690-1728`)**:
    - Pass `cache_key: str` into `_record_from_cache` (or recompute via `_cache_key`).
    - When `evaluation.get("fingerprint") == _eval_fingerprint(ctx.cfg)` (`:1722`): copy `evaluation["judge"]` with `historical_cost = orig.get("cost")`, set incremental `cost = 0.0`, `cache_hit = True` (mirroring teacher `cost: 0.0` at `:1705`) so re-runs do **NOT** double-count Judge spend!
    - When `eval.fingerprint` changed and `_apply_verification()` re-runs (`:1727`): immediately call `_write_cache(ctx, cache_key, _cache_payload(ctx, cache_key, input_text, record, with_eval=True))` so subsequent runs do not re-bill Judge!
  - Fix `_eval_fingerprint()` (`:1641-1655`) to include `judge_provider` and `judge_base_url`.
  - **Teacher vs Judge `trust_env` isolation (`distill.py:294-310, 1246-1256, 1870, 1903`)**:
    - Track `client_injected: bool = False` on `RunContext` (set `True` when caller passes `client=...`, e.g. `tests/test_distill.py:1004`).
    - Helper `_should_trust_env(provider: str | None, base_url: str) -> bool`: returns `False` when loopback URL AND `(provider in LOCAL_PROVIDERS or not provider)`, else `True`.
    - In `_judge_anthropic` (`:1870`) and `_judge_trace` (`:1903`), when `not ctx.client_injected` and `judge_trust_env != teacher_trust_env` (cloud teacher + loopback judge, OR local teacher + cloud judge), create a dedicated `httpx.Client(timeout=ctx.cfg.timeout_s, follow_redirects=False, trust_env=judge_trust_env, transport=HTTP_TRANSPORT)` inside `try/finally` and close it cleanly (passing `transport=HTTP_TRANSPORT` keeps `tests/test_distill.py:154,1141` `MockTransport` working!).
  - Include estimated judge tokens & cost (or unverified warning) in `estimate()`, `_plan_for()`, `_check_budget()`, `status()`, and `_summarize()`.
- **`include_reasoning` A4 matrix (`distill.py:1937-1947, 2047-2082, 2099-2130`):**
  - Helper `_is_reasoning_teacher(cfg: TeacherConfig) -> bool` (checks model name tokens `reasoner`/`r1`/`qwq`/`o1`/`o3`/`o4-mini`/`thinking` or `params.get("thinking", {}).get("type") == "enabled"`).
  - Helper `_effective_include_reasoning(cfg: TeacherConfig) -> tuple[bool, str]`:
    - If `"include_reasoning"` present in `cfg.output` → `(bool(cfg.output["include_reasoning"]), "explicit")`
    - Else if `cfg.thinking_mode == "answer_only"` → `(False, "auto")`
    - Else → `(_is_reasoning_teacher(cfg), "auto")`
  - `_filter_records()` uses `require_reasoning, _ = _effective_include_reasoning(cfg)`.
  - `_rejection_reason(record, *, require_reasoning: bool = True)` only returns `"no_reasoning"` when `require_reasoning` is `True`.
  - `_summarize()` passes `require_reasoning` to `_rejection_reason()`.
  - `_dataset_meta()` writes effective `include_reasoning` + `include_reasoning_mode`.
  - Keep `summary["degraded"]` / `status()["degraded"]` semantics unchanged (`tests/test_distill.py:384`).
- **SSRF / redirect defense & symlink guard (`distill.py:696-745, 780-839, 1246-1339`):**
  - `_is_loopback_url(url: str) -> bool` checking `hostname in {"127.0.0.1", "localhost", "::1"}`.
  - `_build_client(cfg)`: validate non-empty `cfg.base_url` with `ws_settings.validate_url`, set `follow_redirects=False`, `trust_env=_should_trust_env(cfg.provider, cfg.base_url)`, and `transport=HTTP_TRANSPORT`.
  - `_classify_http_response()` (`:1273-1303`): check `300 <= status < 400` **before JSON parsing**, returning exact 2-tuple `(HttpOutcome(None, f"禁止重定向：HTTP {status}"), None)`. Keep client-level `follow_redirects=False` so mock `_TrackingClient.post(self, url, *, headers, json)` (`tests/test_distill.py:986`) keeps working.
  - Guard `package_dataset()` and `_write_training_split()` with `paths.assert_no_symlink_chain` before reading traces or writing `datasets/processed/` / `datasets/validated/`.
- **`RunOptions`, progress emission, `distill_cli.py`, `runner.py`, `service.py`, `worker.py`, `jobs.py`:**
  - Introduce frozen dataclass `RunOptions` (`limit: int | None = None`, `concurrency: int | None = None`, `approve: bool = False`, `client: Any = None`, `on_progress: Callable[[dict[str, Any]], None] | None = None`) and `run_with_progress(project_dir: Path, opts: RunOptions) -> dict[str, Any]` (`<= 5` params per `AGENTS.md §4 #2`).
  - Keep existing 5-param `run(project_dir: Path, *, limit: int | None = None, concurrency: int | None = None, approve: bool = False, client: Any = None) -> dict[str, Any]` as a thin wrapper calling `_run_impl(project_dir, RunOptions(limit=limit, concurrency=concurrency, approve=approve, client=client))` — **zero churn** across `cli/main.py:1544` and all 38 calls in `tests/test_distill.py`!
  - `distill_cli.py`: call `distill.run_with_progress(Path(args.project), RunOptions(limit=args.limit, concurrency=args.concurrency, approve=bool(args.approve), on_progress=...))` printing `[distill-progress] <json>` to `sys.stdout` (`flush=True`); catch `FtwError` returning `exc.code`; catch unexpected `Exception` returning `distill.EXIT_TEACHER` (15, non-retryable in `worker.py:32`) after printing scrubbed summary to `sys.stderr`.
  - `runner.describe_distill(project_dir, *, limit=None, concurrency=None, approve=False)` appends `"--approve"` when `approve=True`.
  - `runner.describe_for_kind(project_dir, kind)` handles `KIND_DISTILL` → `describe_distill(project_dir, approve=False)` (**explicitly fail-closed R4**: manual retry never silently re-approves paid cloud calls!).
  - `service.start_detached()` passes `run_dir=None` for `runner.KIND_DISTILL` (alongside `KIND_MODEL_EXPORT`).
  - `worker.py:625,656`: skip automatic restart loop for `job.kind == runner.KIND_DISTILL` alongside `runner.KIND_MODEL_EXPORT` (so exit `125` / transient signals never silently double-bill paid cloud calls; manual retry remains available via `describe_for_kind(..., approve=False)`).
  - `jobs.py`: update `_EXACT_PROJECT_SCOPE_PREFIXES` and `_PREFIX_PROJECT_SCOPES`.

- [ ] **Step 1: Write failing tests in `tests/test_distill.py`**
  - Mixed currency budget (`qwen` CNY vs `budget.usd=10`) fails closed with `EXIT_CONFIG=2`; `qwen` CNY vs `budget={limit: 50, currency: "CNY"}` passes and reports `costs_by_currency={"CNY": ...}`; `spec.distill.budget.pricing` overrides `PRICE_TABLE` via `:467`.
  - Mixed trace files (one USD row, one CNY row) produce `status()["currency"] == "MIXED"`, `spend is None`, `total_cost is None` (never `0.0`), zero `TypeError` in `distill.run` logger (`:585-590`), `render_report` (`:679`), `distill_cli` (`:39`), and `cli/main.py` (`:1532,1537,1553,1567`); `token_only` (`currency=None`) + `CNY` judge is NOT falsely `"MIXED"`, and cached/failed rows with `cost == 0.0, currency=None` do not create fake buckets.
  - Unpriced custom provider / `anthropic` with `token_only=True, tokens=50000` estimates with `unpriced=True`, `currency="UNPRICED"`, `unpriced_currencies` populated, and requires `approve=True` (`EXIT_APPROVAL=6` without it).
  - Judge token/cost accounting: OpenAI & Anthropic judge calls populate `tokens_in`/`tokens_out`/`cost`/`currency`, use per-sample `judge_tokens_{in,out}_per_sample` in `_check_budget`, isolate `judge_cfg` from teacher `ctx.cfg`, zero out incremental Judge `cost` on cache hit (storing `historical_cost`), persist refreshed `eval` via `_write_cache` on fingerprint change, invalidate cache when `judge_provider` or `judge_base_url` changes, and unpriced judge emits `judge_price_unverified=True` + `judge_currency=None` without tripping USD budget mismatch.
  - Judge URL & `trust_env` isolation: invalid `judge_base_url` rejected by `validate_url`; both **cloud teacher + loopback judge** and **local teacher + cloud judge** construct a dedicated `httpx.Client` with isolated `trust_env` (still passing `transport=HTTP_TRANSPORT`) and close it in `try/finally`.
  - `include_reasoning` A4 matrix: explicit `True` drops `none`, explicit `False` keeps `none`, `answer_only` keeps `none`, omitted + non-reasoning keeps `none`, omitted + `deepseek-r1` drops `none`, `_rejection_reason` matches effective policy.
  - `302` redirect rejected before JSON parsing returning `(HttpOutcome(None, ...), None)`; `run_with_progress` emits per-seed snapshots; `distill_cli` maps unexpected crash to `EXIT_TEACHER=15`; `worker.py` skips auto-restart loop for `KIND_DISTILL` (including exit `125`); `runner.describe_for_kind(proj, "distill.run")` returns argv without `--approve`; `jobs.clear_project_idempotency` cleans new distill scopes.
- [ ] **Step 2: Run targeted tests to confirm red**
  - `uv run pytest tests/test_distill.py -q`
- [ ] **Step 3: Implement changes in `distill.py`, `distill_cli.py`, `cli/main.py`, `runner.py`, `jobs.py`, `service.py`, `worker.py`**
- [ ] **Step 4: Run targeted tests + `fitness_check.sh` + ruff/mypy**
  - `uv run pytest tests/test_distill.py tests/test_api_distill.py tests/test_api_actions.py tests/test_jobs.py -q && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh`
- [ ] **Step 5: Commit**
  - `git add src/ftflow/runtime/distill.py src/ftflow/runtime/distill_cli.py src/ftflow/cli/main.py src/ftflow/core/runner.py src/ftflow/core/jobs.py src/ftflow/supervisor/service.py src/ftflow/supervisor/worker.py tests/test_distill.py`
  - `git commit -m "feat(distill): 修复币种隔离/诚实定价/Judge计费与缓存/客户端隔离/A4与禁自动重启"`

---

### Task 3: Stage 1 Seed CRUD & LLM Generation, Sample Edit/Delete Snapshots, Report & Package APIs

**Files:**
- Create: `src/ftflow/core/distill_workbench.py` (ZERO import from `ftflow.runtime`!)
- Create: `src/ftflow/api/routes_distill.py`
- Modify: `src/ftflow/api/routes_projects.py:133-138, 1307-1348` (`DistillRunRequest`: `concurrency: le=64`, `approve: bool = False`; pass `approve=payload.approve` to `runner.describe_distill`)
- Modify: `src/ftflow/api/app.py:26-38, 399-412` (mount `routes_distill.build_router`)
- Test: `tests/test_distill_workbench.py` (new), `tests/test_api_distill_workbench.py` (new), `tests/test_api_distill.py` (extend)

**Interfaces & Routes:**
- `src/ftflow/core/distill_workbench.py` (mirrors `core/data_workbench.py` conventions):
  - Dual lock order: `(runner.project_lock(name), f"edit:{name}")`.
  - Active-job guard: `ensure_idle(root, name)` (mirroring `core/data_workbench.py:115-123,646,695` checking `jobs.active_project_jobs(root, name)`, raising `EXIT_CONCURRENT=17`) executed **inside the dual lock** for `save_seeds`, `generate_seeds`, `edit_sample`, `delete_sample` (and called by `routes_distill.py` for `POST /distill/package`).
  - Every file read/write guarded by `paths.assert_no_symlink_chain(path, root)` **before** `.resolve()`.
  - Bounds constants & validation:
    - `SAMPLE_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")` (reject `".."`, slashes, whitespace, control chars before entering `f"distill_sample:{name}:{sample_id}"`).
    - `MAX_SEED_COUNT = 5000`, `MAX_SEED_ITEM_BYTES = 16_384`, `MAX_SEEDS_FILE_BYTES = 4_194_304`.
    - `SeedGenOptions`: `count` bounded `1..100`, `timeout_s` explicit (default `SEED_GEN_TIMEOUT_S = 60`, bounded `1..300`), response byte cap `SEED_GEN_MAX_RESPONSE_BYTES = 1_048_576` (streaming cap before JSON parse).
    - `SampleEditPatch`: `extra="forbid"`, `MAX_SAMPLE_CONTENT_BYTES = 262_144`, `MAX_SAMPLE_REASONING_BYTES = 262_144`.
  - Functions (all `<= 5` params, `<= 50` lines):
    - `ensure_idle(root: Path, name: str) -> None`
    - `load_seeds(root: Path, name: str) -> dict[str, Any]` (`seeds`, `count`, `path`, `snapshots`)
    - `save_seeds(root: Path, name: str, seeds: list[dict[str, Any]]) -> dict[str, Any]` (dual lock + `ensure_idle`, validates non-empty `input` & count/byte caps, snapshots old `seeds.jsonl` to `distill/tasks/snapshots/<stamp>-<seq>.jsonl`, atomic `os.replace`, appends audit via `lifecycle.append_project_audit`)
    - `plan_seed_generation(root: Path, name: str, opts: SeedGenOptions) -> dict[str, Any]` (zero network: checks `settings.resolve_slot(root, "distill_teacher")`, validates `count` `1..100`, estimates tokens, returns `configured`, `has_api_key`, `requires_confirm=True`, `warnings`)
    - `generate_seeds(root: Path, name: str, opts: SeedGenOptions) -> dict[str, Any]` (dual lock + `ensure_idle`, requires `confirm=True` else `EXIT_APPROVAL=6`; `settings.validate_url`; `trust_env=False` for loopback `ollama`/`vllm`; omit `Authorization`/`x-api-key` when `api_key` is empty for local teachers per `core/settings.py:564,574`; `follow_redirects=False` AND explicit `300 <= status < 400` rejection before JSON parsing; OpenAI vs Anthropic request/response branching per `core/settings.py:562-581`; explicit `timeout_s` & streaming response byte cap; parses JSON array of seed objects; enforces count/byte caps; snapshots & writes/appends seeds; appends R4 audit via `lifecycle.append_project_audit`; scrubs all errors & never leaks API key)
    - `read_distill_report(root: Path, name: str) -> dict[str, Any]` (reads `reports/distill.json` safely, scrubs strings, returns `{"present": bool, "report": dict | None}` — **NO duplicated markdown formatting**, `AGENTS.md §4 #8`)
    - `list_samples(root: Path, name: str, opts: SampleQueryOptions) -> dict[str, Any]` (reads latest `distill/traces/vNNN.jsonl`, returns full `content`, `reasoning_content`, `verdict`, `judge`, `error`, `status`, `trace_source`, `cost`, `currency`, `judge_cost`, `judge_currency`, pagination + filter, scrubbed)
    - `edit_sample(root: Path, name: str, sample_id: str, patch: SampleEditPatch) -> dict[str, Any]` (validates `sample_id` + `patch` bounds, dual lock + `ensure_idle`, creates new immutable `distill/traces/vNNN+1.jsonl` with updated row, `edited_from`, `edited_at`, appends audit via `lifecycle.append_project_audit`; never overwrites existing trace!)
    - `delete_sample(root: Path, name: str, sample_id: str) -> dict[str, Any]` (validates `sample_id`, dual lock + `ensure_idle`, creates new immutable `distill/traces/vNNN+1.jsonl` omitting target row, appends audit via `lifecycle.append_project_audit`)
- `src/ftflow/api/routes_distill.py`:
  - `GET /api/projects/{name}/distill/seeds`
  - `PUT /api/projects/{name}/distill/seeds` (`Idempotency-Key`, scope `f"distill_seeds:{name}"`)
  - `POST /api/projects/{name}/distill/seeds/generate` (`dry_run=true` exempt from `Idempotency-Key`; `dry_run=false` requires `Idempotency-Key` scope `f"distill_seeds_gen:{name}"` + `confirm=true`)
  - `GET /api/projects/{name}/distill/report`: calls `distill_workbench.read_distill_report(root, name)` and, when `present` is True, calls `distill.render_report(proj_dir)` (`distill.py:662`) + `settings.scrub_secrets` to populate `"markdown"` (single source of truth!).
  - `GET /api/projects/{name}/distill/samples` (Query: `status`, `source`, `verdict`, `offset`, `limit<=200`)
  - `PUT /api/projects/{name}/distill/samples/{sample_id}` (validates `sample_id` via `SAMPLE_ID_RE` before scope lookup; `Idempotency-Key`, scope `f"distill_sample:{name}:{sample_id}"`)
  - `DELETE /api/projects/{name}/distill/samples/{sample_id}` (validates `sample_id` via `SAMPLE_ID_RE` before scope lookup; `Idempotency-Key`, scope `f"distill_sample:{name}:{sample_id}"`)
  - `POST /api/projects/{name}/distill/package`:
    - `confirm=true` gate else `409`; `Idempotency-Key` scope `f"distill_package:{name}"` with explicit `jobs.idempotency_release(root, scope, key)` in both `except FtwError:` and `except BaseException:` (mirroring `routes_projects.py:1333-1338`).
    - `version: str | None = None`: optional; if omitted/empty, auto-select next unused `vNNN` in `datasets/processed/` (starting `v001`); if provided, validate strict regex `^(?:v)?[0-9]{1,6}$` and return HTTP `409` if `datasets/processed/{version}` already exists (`distill.py:714`).
    - Inside dual lock `(runner.project_lock(name), f"edit:{name}")`: call `distill_workbench.ensure_idle(root, name)`, assert symlink safety, then call `distill.package_dataset(proj_dir, version, to_training=payload.to_training)`.
    - Document & handle `distill.py:822` skipping R2 `audit.audit_overlaps` when `total < 3`: when `to_training=True` and `rows < 3`, append explicit warning to response JSON `warnings: list[str]` (e.g. `"有效样本数 < 3，已跳过 train/valid/test R2 重叠审计"`).
- Update `routes_projects.py:133-138, 1307-1348`:
  - `DistillRunRequest`: `limit: int | None = Field(default=None, ge=1)`, `concurrency: int | None = Field(default=None, ge=1, le=64)`, `approve: bool = False`.
  - Pass `approve=payload.approve` to `runner.describe_distill(...)`.

- [ ] **Step 1: Write failing unit & API tests**
  - `tests/test_distill_workbench.py`: seed snapshot immutability, dual-lock ordering, `_ensure_idle` returning `EXIT_CONCURRENT=17` when job active, symlink rejection, seed count/byte cap & `SampleEditPatch` byte cap, `sample_id` regex rejection, `generate_seeds` dry_run vs unconfirmed (`EXIT_APPROVAL=6`) vs `302` redirect block vs loopback `trust_env=False` + omitted auth header vs OpenAI/Anthropic request/response branching vs `timeout_s` & response byte cap vs key scrubbing, `edit_sample` AND `delete_sample` creating `v002.jsonl` leaving `v001.jsonl` byte-identical AND appending audit records.
  - `tests/test_api_distill_workbench.py`: full two-stage HTTP flow including `Idempotency-Key` replay/409 conflict, `distill/run` accepting `concurrency=64` and `approve=True`, `GET /distill/report` reusing `distill.render_report` markdown, `GET/PUT/DELETE /distill/samples` (invalid `sample_id` rejected before idempotency claim), `POST /distill/package` (`_ensure_idle`, auto-next `vNNN`, explicit existing version returning `409`, `idempotency_release` on failure, `to_training=True` + R2 overlap rollback on conflict, `rows < 3` emitting explicit warning).
- [ ] **Step 2: Run targeted tests to confirm red**
  - `uv run pytest tests/test_distill_workbench.py tests/test_api_distill_workbench.py -q`
- [ ] **Step 3: Implement `core/distill_workbench.py`, `api/routes_distill.py`, update `routes_projects.py` & `app.py`**
- [ ] **Step 4: Run targeted tests + `fitness_check.sh` + ruff/mypy**
  - `uv run pytest tests/test_distill_workbench.py tests/test_api_distill_workbench.py tests/test_api_distill.py tests/test_api_actions.py -q && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh`
- [ ] **Step 5: Commit**
  - `git add src/ftflow/core/distill_workbench.py src/ftflow/api/routes_distill.py src/ftflow/api/routes_projects.py src/ftflow/api/app.py tests/test_distill_workbench.py tests/test_api_distill_workbench.py tests/test_api_distill.py`
  - `git commit -m "feat(api,distill): 新增两阶段造数据种子/样本不可变编辑/报告与打包接口"`

---

### Task 4: Frontend Foundation (`m2a_helpers.ts`, `api.ts`, `styles.css`)

**Files:**
- Create: `web/src/lib/m2a_helpers.ts` (zero `import`, zero `export ... from`, Node 22 erasable TS, zero `any`)
- Modify: `web/src/lib/api.ts:1344-1465` (especially `:1344-1422`: additive types/fields, `spend: number | null`, `totalCost: number | null`, preserve `null` instead of `?? 0`, new Stage 1/2 API clients; preserve all existing exports and M1 helpers)
- Modify: `web/src/styles.css` (append token-only `.synth-*` styles at bottom; zero `#hex` / `rgba?(` outside theme blocks!)

**Interfaces:**
- `web/src/lib/m2a_helpers.ts` pure helpers:
  - `formatCurrencyMap(map: Record<string, number> | null | undefined): string` (renders `"USD 0.12 · CNY 1.50"`, never sums across currencies; empty returns `"—"`)
  - `formatDistillCost(amount: number | null | undefined, currency: string, costsByCurrency?: Record<string, number> | null): string` (renders `formatCurrencyMap` whenever `currency === "MIXED"` or `amount === null` or `costsByCurrency` has >1 key; `"未核价（仅按 token）"` for `"UNPRICED"` when map empty; never displays `"null MIXED"` or fake `0`)
  - `budgetCurrencyLabel(currency: string | null | undefined): string`
  - `detectUnpricedWarning(plan: { unpriced?: boolean; judgePriceUnverified?: boolean; unpricedCurrencies?: string[]; warnings?: string[] }): string | null`
  - `distillSampleStatusLabel(status: string, verdict: string, traceSource: string): { label: string; tone: "ok" | "warn" | "bad" | "muted" }`
  - `parseSeedLines(raw: string): { seeds: Array<{ id?: string; input: string }>; errors: string[] }`
  - `extractLatestProgress(logText: string): { completed: number; total: number; done: number; failed: number; cached: number } | null` (parses last `[distill-progress] {...}` line safely)
  - `needsApprovalForRun(plan: { unpriced?: boolean; judgePriceUnverified?: boolean; hasBudget?: boolean }): boolean`
- `web/src/lib/api.ts:1344-1465` additive changes:
  - `DistillStatus.spend: number | null` (parser at `:1388`: `readNumber(obj, "spend")`, preserving `null` when API returns `null`!)
  - `DistillPlan.totalCost: number | null` (parser at `:1417`: `readNumber(obj, "total_cost")`, preserving `null` when API returns `null`!)
  - Extend `DistillStatus` & `DistillPlan` with optional `costsByCurrency`, `teacherCostsByCurrency`, `judgeCostsByCurrency`, `judgeTokensIn`, `judgeTokensOut`, `hasUnpriced`, `unpriced`, `judgePriceUnverified`, `unpricedCurrencies`, `warnings`.
  - Extend `startDistill(name, token, limit, options?: { concurrency?: number | null; approve?: boolean; idempotencyKey?: string })` (default keeps existing 3-arg callers unchanged!).
  - Add (accepting optional `idempotencyKey` for mutating calls): `fetchDistillSeeds`, `saveDistillSeeds`, `generateDistillSeeds`, `fetchDistillReport`, `fetchDistillSamples`, `editDistillSample`, `deleteDistillSample`, `packageDistillDataset` (including `warnings?: string[]` in response type).

- [ ] **Step 1: Implement `web/src/lib/m2a_helpers.ts` (zero imports, erasable TS)**
- [ ] **Step 2: Add incremental types & API client functions in `web/src/lib/api.ts` (keep all existing exports untouched; preserve `null` for `spend` and `totalCost`)**
- [ ] **Step 3: Append token-only CSS classes for `.synth-*` in `web/src/styles.css`**
- [ ] **Step 4: Verify `pnpm -C web build` and existing 8 `check_*.mjs` scripts**
- [ ] **Step 5: Commit**
  - `git add web/src/lib/m2a_helpers.ts web/src/lib/api.ts web/src/styles.css`
  - `git commit -m "feat(web): 新增 M2-A 蒸馏纯函数助手、API 客户端与主题令牌样式"`

---

### Task 5: Two-Stage Synthetic Data Wizard Component (`SynthDataWizard.tsx`)

**Files:**
- Create: `web/src/components/SynthDataWizard.tsx`

**Design & Safety Requirements:**
- Props: `name: string`, `token: string`, `tick?: number`, `simpleMode?: boolean`, `onPackaged?: () => void`, `onOpenLog?: (jobId: string) => void`, `onAuthError?: (caught: unknown) => void`.
- State & `Idempotency-Key` hygiene:
  - Use `onAuthErrorRef` (avoids effect loops) and `projectEpochRef` incremented on `name` change to discard stale responses from previous project.
  - Reset previews, pending confirmations, edit drafts, errors, progress, and all idempotency key refs on project switch.
  - **Fresh/cleared `Idempotency-Key` ref rotation for ALL 6 mutating actions** (`generateDistillSeeds` with `confirm=true`, `saveDistillSeeds`, `startDistill`, `editDistillSample`, `deleteDistillSample`, `packageDistillDataset`): keep one ref per action keyed by `(action, payloadFingerprint)`; rotate/generate a fresh key whenever the request payload changes, and clear the ref on success so retries reuse the same key only for identical in-flight requests and never hit `409` fingerprint conflicts!
- **Stage 1 (想法 → 可编辑种子):**
  - Goal textarea, count input (`1..100`), optional style hint.
  - Button「预估种子生成」(`dry_run: true`) → shows estimated tokens + honest confirmation card → explicit「确认生成种子」(`confirm: true`, rotated `Idempotency-Key` ref).
  - Editable seed list (add/edit/delete row + bulk JSONL paste validated by `parseSeedLines`) →「保存种子版本」(`PUT /distill/seeds`, rotated `Idempotency-Key` ref) with snapshot count badge.
- **Stage 2 (合成执行 → 样本精修 → 打包入训):**
  - Controls: target count (`limit`), concurrency (`1..64`), budget note/link to config, explicit checkbox for R4 approval when cloud/unpriced/Judge-unverified.
  - 「预估成本」(`POST /distill/plan`) → renders `formatDistillCost` / `formatCurrencyMap` separately for teacher & Judge (never sums mixed currencies, never renders `null MIXED` or fake `0`), displays honest warning banner when `plan.unpriced` or `plan.judgePriceUnverified`, shows `unpricedCurrencies` and `assumptions` list.
  - 「确认并开始合成」(`startDistill(..., { concurrency, approve, idempotencyKey })`) → displays live job link (`onOpenLog`) and parsed progress bar when job running.
  - Sample table (`fetchDistillSamples`): filter by status/source/verdict, paginated, expands full `content`, `reasoning_content`, `verdict`, `judge`, `error`; inline edit modal/drawer (no `window.confirm`!) calling `editDistillSample` / `deleteDistillSample` (each with rotated `Idempotency-Key` ref) with immutable version notice (`vNNN+1`).
  - 「打包进入训练（覆盖前自动备份）」: inline confirmation card (optional version input or auto `vNNN`) → `packageDistillDataset(..., { to_training: true, confirm: true, idempotencyKey })` → displays any `warnings` (specifically `< 3` samples skipping R2 `audit_overlaps`!) and invokes `onPackaged?.()`.
- **Strict static hygiene:** zero `#hex` (even comments/strings), zero `rgba?(`, zero TS `any`, zero `dangerouslySetInnerHTML`, zero `new EventSource`, zero `window.confirm/alert/prompt`, zero bare `<a href>`.

- [ ] **Step 1: Implement `web/src/components/SynthDataWizard.tsx` following `ExportDeployPanel.tsx` / `DataLabPanel.tsx` patterns**
- [ ] **Step 2: Run `pnpm -C web build` to verify strict TS compilation (`tsc --noEmit`)**
- [ ] **Step 3: Commit**
  - `git add web/src/components/SynthDataWizard.tsx`
  - `git commit -m "feat(web): 新增两阶段 AI 合成数据向导组件 SynthDataWizard"`

---

### Task 6: `App.tsx` Wiring, `renderDistillCard` Multi-Currency Fix & `web/scripts/check_m2a_distill.mjs`

**Files:**
- Modify: `web/src/App.tsx`:
  - Update `renderDistillCard` (`:1344-1390`, specifically `:1354,1374`) to format `distill.spend: number | null` and `distillPlan.totalCost: number | null` via `formatDistillCost` / `formatCurrencyMap` from `web/src/lib/m2a_helpers.ts` when `currency === "MIXED"` or `"UNPRICED"` or `costsByCurrency` has >1 currency.
  - Mount `<SynthDataWizard />` inside `#step-1` after `<DataLabPanel />`; preserve EVERY anchor locked by `check_m1a~m1e`!
- Create: `web/scripts/check_m2a_distill.mjs`

**Exact Anchor Preservation Checklist (`web/src/App.tsx`):**
- Keep `useState<ActiveView>("home")` (`:300`), `Promise.allSettled([` (`:393`), `runningJobsCount={runningJobsCount}` (`:2179`), zero `[✓✗]`, 5 step titles in order (`check_m1b_onboarding.mjs:374-393`).
- Keep `.xlsx`, `detail?.name === selected` guards, `recommendDetailsOpen`, `handleDataOrConfigChanged`, `handleChildAuthError`, `<DataLabPanel` inside `#step-1` (`:1781`, before `#step-2` `:1831`), `<ModelConfigPanel` + lazy `<RecommendCard` inside `#step-2`, dev-mode `<ModelConfigPanel` + `<RecommendCard` without `<details` (`check_m1c_data_selector.mjs:414-480`).
- Keep `function renderTrainConflictBanner()` (`:1618`) immediately followed by `function renderExportStepCard(projectName: string, simpleMode: boolean)` (`:1651`), `<ExportDeployPanel />` count == 1 (`:1653`), `<DevExportCard />` count == 2 (`:1967` inside `<details className="card dev-tools">`, `:2103` in dev mode), `<PlaygroundPanel />` count == 3 (`:1917,2094,2134`), `<DataReports />` count == 3 (`:1813,1908,2086`), `id="step-5"` (`:1927`) + `<details className="card dev-tools">` (`:1933`) closed before `showInlineSlug ?` (`:1985`) (`check_m1d_monitoring.mjs:622-659`, `check_m1e_eval_export.mjs:214-275`).
- Keep `new EventSource` count strictly `1` in `src/lib/chat.ts:287` and `0` in all other files (`check_m1d_monitoring.mjs:412-418`).

- [ ] **Step 1: Update `renderDistillCard` (`App.tsx:1344-1390`) for `spend: null` / `totalCost: null` / `MIXED` and mount `<SynthDataWizard />` inside `#step-1`**
  - Wire `onPackaged={handleDataOrConfigChanged}`, `onOpenLog={handleOpenLog}`, `onAuthError={handleChildAuthError}`, `tick={detailTick}`.
  - Wrap behind an explicit toggle or collapsible `<section>` card (do NOT use `<details` in dev-mode recommend slice; `#step-1` allows clean collapsible card or button).
- [ ] **Step 2: Create `web/scripts/check_m2a_distill.mjs`**
  - Runtime checks on ALL pure functions in `web/src/lib/m2a_helpers.ts` (zero-import regex, `formatCurrencyMap` never sums USD+CNY, `formatDistillCost` handles `null`/`MIXED`/`UNPRICED`, `detectUnpricedWarning`, `distillSampleStatusLabel`, `parseSeedLines`, `extractLatestProgress`, `needsApprovalForRun`).
  - Structural checks on `SynthDataWizard.tsx` (Stage 1/2 handlers, `projectEpochRef`, `onAuthErrorRef`, `Idempotency-Key` ref rotation for all 6 mutating actions, `warnings` display for `< 3` R2 skip, `approve` wiring, zero `window.confirm`, zero `#hex`/`rgba?(`/TS `any`/`new EventSource`/`dangerouslySetInnerHTML`), `App.tsx` `#step-1` mount + `renderDistillCard` using `formatDistillCost`/`formatCurrencyMap` + exact counts for existing components, and `styles.css` zero raw colors outside theme blocks.
- [ ] **Step 3: Run full frontend & backend gates**
  - `pnpm -C web build && node web/scripts/check_error_text.mjs && node web/scripts/check_chart.mjs && node web/scripts/check_sse_frames.mjs && node web/scripts/check_m1a_fixes.mjs && node web/scripts/check_m1b_onboarding.mjs && node web/scripts/check_m1c_data_selector.mjs && node web/scripts/check_m1d_monitoring.mjs && node web/scripts/check_m1e_eval_export.mjs && node web/scripts/check_m2a_distill.mjs`
  - `uv run pytest -q && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh`
- [ ] **Step 4: Commit**
  - `git add web/src/App.tsx web/scripts/check_m2a_distill.mjs`
  - `git commit -m "feat(web): 在 #step-1 挂载 SynthDataWizard、修复多币种展示并新增 check_m2a_distill 自检"`
