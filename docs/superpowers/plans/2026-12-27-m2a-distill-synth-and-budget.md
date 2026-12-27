# M2-A Two-Stage Synthetic Data / Distill Workbench & Budget Fixes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver M2-A (`REQ-ECO-001`): backward-compatible `Budget` schema extension (`limit`/`currency`/`token_only`/`pricing`, preserving `budget.usd`), strict USD/CNY separation, honest unpriced/`anthropic`/custom pricing policy (zero fabricated official prices), full LLM-as-Judge cost accounting & fingerprint fixes, `include_reasoning` A4 compatibility rules, SSRF/redirect & single-writer stdout progress hardening, two-stage seed → batch → sample edit/delete → package APIs backed by immutable snapshots, and the `SynthDataWizard` Web UI while keeping all 8 existing `web/scripts/check_*.mjs` scripts green.

**Architecture:** Strictly obey `AGENTS.md §3.1` and `scripts/fitness_check.sh`:
- `src/ftflow/core/distill_workbench.py` (new) owns Stage 1 seed CRUD/snapshots/LLM generation, Stage 2 trace sample preview/immutable edit/delete (`vNNN+1.jsonl`), and safe `reports/distill.json` reads. It must **NOT** import `ftflow.runtime` (or `api`/`supervisor`/`agent`/`deploy`/`cli`).
- `src/ftflow/runtime/distill.py` + `distill_cli.py` own batch execution, pricing/budget/Judge accounting, `on_progress` stdout JSONL emission (single-writer via `worker.py:185-190`), and `package_dataset(..., to_training=True)`.
- `src/ftflow/api/routes_distill.py` (new, mounted in `src/ftflow/api/app.py:399-412`) orchestrates `core/distill_workbench.py` and `runtime/distill.py` without bloating `routes_projects.py`.
- `web/src/lib/m2a_helpers.ts` (new, zero-import erasable TS) + `web/src/components/SynthDataWizard.tsx` (new) mount inside `#step-1` without disturbing any M1-A~E anchor.

**Tech Stack:** Python 3.12 (`uv`, Pydantic v2, PyYAML, FastAPI, httpx, SQLite, pytest, ruff, mypy — zero new Python deps), React 19.3 + TypeScript 5.9 + Vite 8.3 (`pnpm` — zero new npm deps), Node.js 22 native erasable-TS check scripts (`.mjs`).

**Spec:** `docs/spec/prd-v1.0.md` (`REQ-ECO-001`, lines 155–157, 209–216, 283–301, 360) · **ADR:** `docs/adr/0029-m2a-two-stage-distill-and-budget.md`

## Global Constraints

- **Frozen files (zero diff vs `2c27e44`):** `pyproject.toml`, `uv.lock` (35 packages), `web/package.json`, `web/pnpm-lock.yaml`, `src/ftflow/core/assets/tutorial/raw.jsonl`, `templates/project/*` (only minimal comment sync in `templates/project/distill/teacher.yaml.tpl` allowed if needed), `web/src/components/{DataReports,PlaygroundPanel,ExportDeployPanel,DevExportCard}.tsx`.
- **Environment:** If `~/.cache/uv` is unwritable, set `UV_CACHE_DIR=<repo>/.cache/uv` and `UV_PYTHON_INSTALL_DIR=<repo>/.cache/uv-python` (`AGENTS.md §1.1`).
- **Function limits (`AGENTS.md §4 #2`):** Every new/refactored function and route handler stays `<= 5` parameters (use frozen option dataclasses when needed) and `<= 50` lines.
- **Layer & engine purity (`scripts/fitness_check.sh`):** Zero reverse imports (`api`/`supervisor`/`runtime`/`agent`/`deploy`/`cli`) in `src/ftflow/core/`, zero `supervisor` imports in `src/ftflow/deploy/`, zero `"llamafactory"`/`"unsloth"` literals in `src/ftflow/core/` outside `core/spec.py`.
- **Honesty rule (NO fabricated prices):** Never invent official Anthropic or custom endpoint unit prices in `PRICE_TABLE`, defaults, templates, tests, or UI. `"anthropic"` stays **absent** from `PRICE_TABLE`. Unpriced teacher without `token_only=True` fails closed with `EXIT_CONFIG=2` (`pricing` in message/hint). Unpriced Judge records tokens and sets `judge_price_unverified=True` without breaking legacy tests (`tests/test_distill.py:1071-1143`).
- **Critical repo-verified compatibility locks:**
  1. `src/ftflow/core/spec.py:100-104` keeps `Budget.usd`, `Budget.tokens`, `Budget.on_exceed` intact (`tests/test_spec.py:41`, `tests/test_distill.py:43,267,289`).
  2. `tests/golden/project_schema.json:43-84` matches `Project.model_json_schema()` (`tests/test_spec_task_brief.py:139-156`, `tests/test_lifecycle.py:84-85`).
  3. `src/ftflow/runtime/distill.py:176-182` `DEFAULT_BASE_URLS` must **NOT** gain `"anthropic"` — otherwise `_build_verify_config()` (`distill.py:380`) silently fills `judge_base_url` and breaks `tests/test_distill.py:1255-1293`! (Add `"anthropic"` only in `src/ftflow/core/generator.py:108-119` for template generation.)
  4. `tests/test_distill.py:244-253` expects unknown provider without `pricing:` (and not `token_only=True`) to raise `FtwError(code=2)` mentioning `"pricing"`.
  5. `tests/test_distill.py:379,785` and `tests/test_spec.py:46` pass explicit `output.include_reasoning: true` — must keep strict filtering (`excluded["no_reasoning"] == 2` at `:388`).
  6. `tests/test_distill.py:384` expects `summary["degraded"] == 2` (informational count of `status == "ok" and trace_source == "none"`).
  7. `tests/test_distill.py:1071-1106` (Anthropic judge without `judge.pricing`) and `:1124-1143` (local `127.0.0.1:11434/v1` judge override without `judge.pricing`) must still run without raising `EXIT_CONFIG=2` or `EXIT_APPROVAL=6`.
  8. `tests/test_api_distill.py:49-104` and `tests/test_api_actions.py:378-399` lock existing `/distill`, `/distill/plan`, `/distill/run` (with `Idempotency-Key` + payload fingerprint), and `/distill/traces` behavior.
  9. `src/ftflow/api/app.py:105-106` re-exports `DistillPlanRequest` and `DistillRunRequest` from `routes_projects.py`.
  10. Dual-lock ordering everywhere (`core/data_workbench.py:645,694,873`, `routes_data.py:308,776`): `(runner.project_lock(name), f"edit:{name}")`.
- **Frontend static guards (verified across all 8 `web/scripts/check_*.mjs`):**
  - `check_m1b_onboarding.mjs:374-393`: `useState<ActiveView>("home")`, `Promise.allSettled([`, `runningJobsCount={runningJobsCount}`, `<ExportDeployPanel`, zero `[✓✗]`, 5 step titles in order.
  - `check_m1c_data_selector.mjs:414-480`: `HomeView.tsx` has `.xlsx` & `Excel`; `App.tsx` keeps `.xlsx`, `detail?.name === selected` guards, `recommendDetailsOpen`, `handleDataOrConfigChanged`, `handleChildAuthError`, `#step-1` mounts `<DataLabPanel` (before `#step-2`), `#step-2` mounts `<ModelConfigPanel` + lazy `<RecommendCard`, dev mode has no `<details` between `ModelConfigPanel` and `<ProjectCodePage`.
  - `check_m1d_monitoring.mjs:412-418,455-498,562-659`: `new EventSource` count strictly `1` in `src/lib/chat.ts` and `0` elsewhere; `styles.css` keeps `.pill.lost`, z-index rules, and zero raw colors outside `:root` / `[data-theme="light"]` / `[data-theme="dark"]`; `App.tsx` keeps `useEffect([selected])`, `confirmStopJobId`, `renderTrainConflictBanner()` before `renderExportStepCard(`, `#step-3` mounts `renderJobMonitorSection(summary.name, true)`, dev mode mounts `renderAutoPipelineSection` & `renderJobMonitorSection(summary.name, false)`.
  - `check_m1e_eval_export.mjs:214-279,397-460`: `App.tsx` keeps `function renderExportStepCard(projectName: string, simpleMode: boolean)`, exact self-closing tag counts (`<ExportDeployPanel />` == 1, `<DevExportCard />` == 2, `<PlaygroundPanel />` == 3, `<DataReports />` == 3), `id="step-5"` followed by `<details className="card dev-tools">` closed before `showInlineSlug ?`; all `web/src/**/*.tsx` have zero `/#[0-9a-fA-F]{3,8}\b/` (even in comments/strings), zero `/rgba?\(/`, zero TS `any`, zero `dangerouslySetInnerHTML`, zero `new EventSource`, `<a href>` only `#step-`, zero `confirm/alert/prompt` (except `ProjectCodePage.tsx:203,231`).
  - `web/src/lib/m2a_helpers.ts`: zero `import` / `export ... from`, Node 22 native erasable TS syntax only.
- **Commit hygiene:** Explicit paths only (`git add <file>...`), never `git add -A`.
- **Backend gate:** `uv run pytest -q && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh` (baseline from `AGENTS.md §1.1`, 2026-12-27: 1359 passed, 2 known VM baseline failures + 1 timing flake passing solo, 1 skipped).
- **Frontend gate:** `pnpm -C web build && node web/scripts/check_error_text.mjs && node web/scripts/check_chart.mjs && node web/scripts/check_sse_frames.mjs && node web/scripts/check_m1a_fixes.mjs && node web/scripts/check_m1b_onboarding.mjs && node web/scripts/check_m1c_data_selector.mjs && node web/scripts/check_m1d_monitoring.mjs && node web/scripts/check_m1e_eval_export.mjs && node web/scripts/check_m2a_distill.mjs`.

## Review Focus

1. **Adding `"anthropic"` to `distill.py:176` `DEFAULT_BASE_URLS`**: Would silently populate `judge_base_url` in `_build_verify_config()` (`:380`) and fail `tests/test_distill.py:1255-1293`. Keep it only in `generator.py:108-119`. → **Tasks 1, 2**.
2. **Breaking legacy `test_distill.py:1071-1143` with unpriced Judge fail-closed**: Unpriced Judge must record `judge_tokens_*` + `judge_price_unverified=True` + explicit warning (and require R4 confirmation in the Web UI), NOT raise `EXIT_CONFIG=2` in `load_teacher()`/`run()`. → **Task 2**.
3. **Cross-layer reverse import (`core/` → `runtime/`)**: `scripts/fitness_check.sh:12-14` blocks any import of `ftflow.runtime` inside `src/ftflow/core/`. Keep `core/distill_workbench.py` independent and orchestrate inside `api/routes_distill.py`. → **Task 3**.
4. **In-place overwrite of seeds or traces**: Always snapshot `distill/tasks/seeds.jsonl` before write (`distill/tasks/snapshots/`), and always emit a new immutable `distill/traces/vNNN+1.jsonl` on sample edit/delete. → **Task 3**.
5. **Dual-writing `job.log_path` or accidental paid retry on crash**: `worker.py:723` opens `job.log_path` with `"w"` and pipes child stdout (`:171-190`); `distill_cli.py` must emit `[distill-progress] <json>` to `sys.stdout` and map unexpected exceptions / `EXIT_RUNTIME=9` to non-retryable `EXIT_TEACHER=15` (`worker.py:32`). → **Task 2**.

---

### Task 1: Spec `Budget` Extension, Golden Schema Sync & Generator Defaults

**Files:**
- Modify: `src/ftflow/core/spec.py:100-104, 376-404`
- Modify: `tests/golden/project_schema.json:43-84` (regenerate directly from `Project.model_json_schema()`)
- Modify: `src/ftflow/core/generator.py:105-120`
- Modify (optional minimal comment only): `templates/project/distill/teacher.yaml.tpl:5-16`
- Test: `tests/test_spec.py` (extend), `tests/test_spec_task_brief.py` (verify unchanged golden match), `tests/test_lifecycle.py` (verify `:65-89`), `tests/test_generator.py` (extend)

**Interfaces:**
- Produces in `src/ftflow/core/spec.py`:
  - `class BudgetPricing(Strict)` (`input_per_million: float >= 0`, `output_per_million: float >= 0`, `currency: Literal["USD", "CNY"] = "USD"`, `source: str (1..300)`, `verified_on: str = ""`)
  - Extended `class Budget(Strict)`: preserves `usd: float | None = Field(default=None, ge=0)`, `tokens: int | None = Field(default=None, ge=0)`, `on_exceed: Literal["stop", "ask"] = "stop"`; adds `limit: float | None = Field(default=None, ge=0)`, `currency: Literal["USD", "CNY"] | None = None`, `token_only: bool = False`, `pricing: BudgetPricing | None = None`.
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
    - `test_budget_legacy_usd_and_new_currency_variants()`: verifies `{usd: 20, tokens: 5000000, on_exceed: "stop"}`, `{limit: 50, currency: "CNY"}`, `{token_only: True, tokens: 10000}`, `{limit: 10, currency: "USD", pricing: {...}}` all pass; `{usd: 10, currency: "CNY"}`, `{usd: 10, limit: 20}`, `{token_only: True}` (missing `tokens`), and `{currency: "EUR"}` fail with exact RFC 6901 `loc`.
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

### Task 2: `distill.py` Currency Isolation, Honest Pricing, Judge Cost, `include_reasoning` A4, Progress & SSRF Hardening

**Files:**
- Modify: `src/ftflow/runtime/distill.py` (exact anchors verified: `:176-182`, `:186-252`, `:366-402`, `:456-594`, `:596-627`, `:662-746`, `:780-839`, `:966-986`, `:1072-1137`, `:1224-1340`, `:1566-1687`, `:1690-1756`, `:1843-1990`, `:2047-2130`)
- Modify: `src/ftflow/runtime/distill_cli.py:17-46`
- Modify: `src/ftflow/core/runner.py:295-305, 406-424`
- Modify: `src/ftflow/core/jobs.py:562-590` (register `"distill_seeds:"`, `"distill_seeds_gen:"`, `"distill_package:"` in `_EXACT_PROJECT_SCOPE_PREFIXES` and `"distill_sample:"` in `_PREFIX_PROJECT_SCOPES`; keep `"distill:"` at `:570`)
- Modify: `src/ftflow/supervisor/service.py:224-253` (align `runner.KIND_DISTILL` with `run_dir=None` to prevent orphan `experiments/exp-NNN`)
- Test: `tests/test_distill.py` (extend)

**Interfaces & Exact Fixes:**
- **Currency & Budget (`distill.py:186-192, 493-497, 508-536, 596-627, 1072-1124, 1224-1240, 1950-1990`):**
  - Extend `BudgetConfig` with `limit: float | None = None`, `currency: str | None = None`, `token_only: bool = False`, `pricing: dict[str, Any] | None = None`; helper `_effective_budget_cap(budget: BudgetConfig) -> tuple[float | None, str | None]`.
  - Extend `DistillPlan` with `costs_by_currency: dict[str, float]`, `teacher_costs_by_currency: dict[str, float]`, `judge_costs_by_currency: dict[str, float]`, `judge_tokens_in: int = 0`, `judge_tokens_out: int = 0`, `unpriced: bool = False`, `judge_price_unverified: bool = False`, `warnings: tuple[str, ...] = ()` (keep existing `total_cost` & `currency` backward-compatible — when mixed currencies appear, set `currency="MIXED"` and `total_cost=0.0` or `None` only on report dicts; preserve float on `DistillPlan.total_cost` for existing single-currency callers!).
  - `_check_budget(plan, budget)`: check `budget.tokens` against total estimated tokens (teacher + judge); check monetary cap strictly against same-currency bucket in `plan.costs_by_currency`; if any priced bucket has a currency `!= cap_currency`, fail closed with `FtwError(code=EXIT_CONFIG=2)` (never convert silently or compare CNY against USD!).
  - `_check_paid_approval(cfg, fixture, *, approve)`: require `approve=True` (code `EXIT_APPROVAL=6`) if cloud paid teacher has neither monetary cap nor token cap **OR** if `cfg.unpriced` (`token_only=True` without unit price).
  - `status()` & `_summarize()` (`reports/distill.json`): emit `costs_by_currency`, `teacher_costs_by_currency`, `judge_costs_by_currency`, `judge_tokens_in`, `judge_tokens_out`, `has_unpriced`, `judge_price_unverified`. When records span >1 currency, `spend`/`cost` = `None`, `currency` = `"MIXED"`. Never sum USD + CNY!
- **Honest pricing (`distill.py:131-182, 966-986`):**
  - Keep `PRICE_TABLE` free of `"anthropic"` and keep `DEFAULT_BASE_URLS` (`:176-182`) **free of `"anthropic"`** (protects `tests/test_distill.py:1255-1293`).
  - `_resolve_price(provider, override, thinking_enabled, *, spec_pricing=None, token_only=False)`:
    1. `teacher.yaml:pricing`
    2. `spec.distill.budget.pricing`
    3. `PRICE_TABLE.get(provider)`
    4. If `token_only`: return `PriceEntry(0.0, 0.0, currency=..., source="token_only（未配置单价，仅按 token 限额）", verified_on="", ...)` + mark `unpriced=True`
    5. Else raise `FtwError(..., code=EXIT_CONFIG, hint="...pricing: ...")` (protects `tests/test_distill.py:244-253`).
- **Judge cost, config & cache fingerprint (`distill.py:195-209, 366-402, 1604-1655, 1843-1907`):**
  - Extend `VerifyConfig` with `judge_currency: str | None = None`, `judge_price_in: float = 0.0`, `judge_price_out: float = 0.0`, `judge_price_source: str = ""`, `judge_price_verified_on: str = ""`, `judge_price_unverified: bool = False`.
  - Resolve judge pricing: `teacher.yaml:judge.pricing` > `PRICE_TABLE[judge_provider]` > loopback `0.0 USD` (when `judge_provider` unset & `judge_base_url` is loopback) > teacher price (when `judge_provider` unset & no `judge_base_url` override) > honest unpriced (`judge_price_unverified=True`, `judge_currency=None`, `0.0`, warning — preserves `tests/test_distill.py:1071-1143`).
  - Fix `_judge_trace()` line `:1906`: pass `judge_cfg` (NOT teacher `ctx.cfg`) to `_response_from_payload()`.
  - `_judge_trace()` & `_judge_anthropic()` return `tokens_in`, `tokens_out`, `cost`, `currency`, `price_unverified`; record them on `record["judge"]` and `cache["eval"]["judge"]`.
  - Fix `_eval_fingerprint()` (`:1641-1655`) to include `judge_provider` and `judge_base_url`.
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
- **SSRF / redirect defense & symlink guard (`distill.py:696-745, 780-839, 1246-1340`):**
  - `_is_loopback_url(url: str) -> bool` checking `hostname in {"127.0.0.1", "localhost", "::1"}`.
  - `_build_client(cfg)`: validate `cfg.base_url` with `ws_settings.validate_url` (skip empty), set `follow_redirects=False`, and set `trust_env=False` **only** when `cfg.provider in LOCAL_PROVIDERS and _is_loopback_url(cfg.base_url)`.
  - `_post_json()`: pass `follow_redirects=False` when calling `ctx.client.post(...)` (Wait: guard `TypeError` only if test double stubs `.post(url, headers=..., json=...)`? Look at `tests/test_distill.py:986` `_TrackingClient.post(self, url, *, headers, json)`! Keep client-level `follow_redirects=False` on `httpx.Client(...)`, AND handle `300 <= status < 400` in `_classify_http_response()` returning `HttpOutcome(None, f"禁止重定向：HTTP {status}")` so both real `httpx.Client` and existing mock `_TrackingClient` stay safe & compatible!).
  - Guard `package_dataset()` and `_write_training_split()` with `paths.assert_no_symlink_chain` before reading traces or writing `datasets/processed/` / `datasets/validated/`.
- **Progress emission, `distill_cli.py`, `runner.py`, `service.py`, `jobs.py`:**
  - `distill.run(..., on_progress: Callable[[dict[str, Any]], None] | None = None)`: emit compact progress payload after each seed completes (`completed`, `total`, `done`, `failed`, `cached`, `costs_by_currency`, `judge_costs_by_currency`, `has_unpriced`). Keep `distill.run` signature `<= 5` params using a small `RunOptions` dataclass OR keyword-only option if needed (`AGENTS.md §4 #2`).
  - `distill_cli.py`: attach `on_progress` callback printing `[distill-progress] <json>` to `sys.stdout` (`flush=True`); catch `FtwError` returning `exc.code`; catch unexpected `Exception` returning `distill.EXIT_TEACHER` (15, non-retryable in `worker.py:32`) after printing scrubbed summary to `sys.stderr`.
  - `runner.describe_distill(project_dir, *, limit=None, concurrency=None, approve=False)` appends `"--approve"` when `approve=True`.
  - `runner.describe_for_kind(project_dir, kind)` handles `KIND_DISTILL` → `describe_distill(project_dir)`.
  - `service.start_detached()` passes `run_dir=None` for `runner.KIND_DISTILL` (alongside `KIND_MODEL_EXPORT`).
  - `jobs.py`: update `_EXACT_PROJECT_SCOPE_PREFIXES` and `_PREFIX_PROJECT_SCOPES`.

- [ ] **Step 1: Write failing tests in `tests/test_distill.py`**
  - Mixed currency budget (`qwen` CNY vs `budget.usd=10`) fails closed with `EXIT_CONFIG=2`; `qwen` CNY vs `budget={limit: 50, currency: "CNY"}` passes and reports `costs_by_currency={"CNY": ...}`.
  - Mixed trace files (one USD row, one CNY row) produce `status()["currency"] == "MIXED"`, `spend is None`, and accurate `costs_by_currency`.
  - Unpriced custom provider / `anthropic` with `token_only=True, tokens=50000` estimates with `unpriced=True` and requires `approve=True` (`EXIT_APPROVAL=6` without it).
  - Judge token/cost accounting: OpenAI & Anthropic judge calls populate `tokens_in`/`tokens_out`/`cost`/`currency`, affect `estimate()` / `_check_budget()`, isolate `judge_cfg` from teacher `ctx.cfg`, invalidate cache when `judge_provider` or `judge_base_url` changes, and unpriced judge emits `judge_price_unverified=True`.
  - `include_reasoning` A4 matrix: explicit `True` drops `none`, explicit `False` keeps `none`, `answer_only` keeps `none`, omitted + non-reasoning keeps `none`, omitted + `deepseek-r1` drops `none`, `_rejection_reason` matches effective policy.
  - `302` redirect rejected without following; loopback `ollama` client has `trust_env is False`; `on_progress` emits per-seed snapshots; `distill_cli` maps unexpected crash to `EXIT_TEACHER=15`; `runner.describe_for_kind(proj, "distill.run")` succeeds; `jobs.clear_project_idempotency` cleans new distill scopes.
- [ ] **Step 2: Run targeted tests to confirm red**
  - `uv run pytest tests/test_distill.py -q`
- [ ] **Step 3: Implement changes in `distill.py`, `distill_cli.py`, `runner.py`, `jobs.py`, `service.py`**
- [ ] **Step 4: Run targeted tests + `fitness_check.sh` + ruff/mypy**
  - `uv run pytest tests/test_distill.py tests/test_api_distill.py tests/test_api_actions.py tests/test_jobs.py -q && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh`
- [ ] **Step 5: Commit**
  - `git add src/ftflow/runtime/distill.py src/ftflow/runtime/distill_cli.py src/ftflow/core/runner.py src/ftflow/core/jobs.py src/ftflow/supervisor/service.py tests/test_distill.py`
  - `git commit -m "feat(distill): 修复币种隔离/诚实定价/Judge计费/A4推理过滤/SSRF与进度输出"`

---

### Task 3: Stage 1 Seed CRUD & LLM Generation, Sample Edit/Delete Snapshots, Report & Package APIs

**Files:**
- Create: `src/ftflow/core/distill_workbench.py` (ZERO import from `ftflow.runtime`!)
- Create: `src/ftflow/api/routes_distill.py`
- Modify: `src/ftflow/api/routes_projects.py:133-138, 1307-1348` (`DistillRunRequest`: `concurrency: le=64`, `approve: bool = False`; pass `approve=payload.approve` to `runner.describe_distill`)
- Modify: `src/ftflow/api/app.py:26-38, 399-412` (mount `routes_distill.build_router`)
- Test: `tests/test_distill_workbench.py` (new), `tests/test_api_distill_workbench.py` (new), `tests/test_api_distill.py` (extend)

**Interfaces & Routes:**
- `src/ftflow/core/distill_workbench.py` (mirrors `core/eval_report.py` & `core/data_workbench.py` conventions):
  - Dual lock order: `(runner.project_lock(name), f"edit:{name}")`.
  - Every file read/write guarded by `paths.assert_no_symlink_chain(path, root)` **before** `.resolve()`.
  - Functions (all `<= 5` params, `<= 50` lines):
    - `load_seeds(root: Path, name: str) -> dict[str, Any]` (`seeds`, `count`, `path`, `snapshots`)
    - `save_seeds(root: Path, name: str, seeds: list[dict[str, Any]]) -> dict[str, Any]` (validates non-empty `input`, max count/bytes, snapshots old `seeds.jsonl` to `distill/tasks/snapshots/<stamp>-<seq>.jsonl`, atomic `os.replace`, appends audit)
    - `plan_seed_generation(root: Path, name: str, opts: SeedGenOptions) -> dict[str, Any]` (zero network: checks `settings.resolve_slot(root, "distill_teacher")`, estimates tokens, returns `configured`, `has_api_key`, `requires_confirm=True`, `warnings`)
    - `generate_seeds(root: Path, name: str, opts: SeedGenOptions) -> dict[str, Any]` (requires `confirm=True` else `EXIT_APPROVAL=6`; `settings.validate_url`, `httpx.Client(follow_redirects=False, trust_env=...)`, strictly parses JSON array of seed objects, snapshots & writes or appends seeds, appends R4 audit via `lifecycle.append_project_audit`, scrubs all errors & never leaks API key)
    - `read_distill_report(root: Path, name: str) -> dict[str, Any]` (reads `reports/distill.json` safely, scrubs strings, returns `present`, `report`, `markdown`)
    - `list_samples(root: Path, name: str, opts: SampleQueryOptions) -> dict[str, Any]` (reads latest `distill/traces/vNNN.jsonl`, returns full `content`, `reasoning_content`, `verdict`, `judge`, `error`, `status`, `trace_source`, `cost`, `currency`, `judge_cost`, `judge_currency`, pagination + filter, scrubbed)
    - `edit_sample(root: Path, name: str, sample_id: str, patch: SampleEditPatch) -> dict[str, Any]` (creates new immutable `distill/traces/vNNN+1.jsonl` with updated row, `edited_from`, `edited_at`; never overwrites existing trace!)
    - `delete_sample(root: Path, name: str, sample_id: str) -> dict[str, Any]` (creates new immutable `distill/traces/vNNN+1.jsonl` omitting target row, appends audit)
- `src/ftflow/api/routes_distill.py`:
  - `GET /api/projects/{name}/distill/seeds`
  - `PUT /api/projects/{name}/distill/seeds` (`Idempotency-Key`, scope `f"distill_seeds:{name}"`)
  - `POST /api/projects/{name}/distill/seeds/generate` (`dry_run=true` exempt from `Idempotency-Key`; `dry_run=false` requires `Idempotency-Key` scope `f"distill_seeds_gen:{name}"` + `confirm=true`)
  - `GET /api/projects/{name}/distill/report`
  - `GET /api/projects/{name}/distill/samples` (Query: `status`, `source`, `verdict`, `offset`, `limit<=200`)
  - `PUT /api/projects/{name}/distill/samples/{sample_id}` (`Idempotency-Key`, scope `f"distill_sample:{name}:{sample_id}"`)
  - `DELETE /api/projects/{name}/distill/samples/{sample_id}` (`Idempotency-Key`, scope `f"distill_sample:{name}:{sample_id}"`)
  - `POST /api/projects/{name}/distill/package` (`confirm=true` gate else `409`, `Idempotency-Key` scope `f"distill_package:{name}"`, calls `distill.package_dataset(proj_dir, version, to_training=payload.to_training)` under dual-lock + symlink check + R4/R2 audit; returns `version`, `rows`, `excluded`, `training`)
- Update `routes_projects.py:133-138, 1307-1348`:
  - `DistillRunRequest`: `limit: int | None = Field(default=None, ge=1)`, `concurrency: int | None = Field(default=None, ge=1, le=64)`, `approve: bool = False`.
  - Pass `approve=payload.approve` to `runner.describe_distill(...)`.

- [ ] **Step 1: Write failing unit & API tests**
  - `tests/test_distill_workbench.py`: seed snapshot immutability, dual-lock ordering, symlink rejection, `generate_seeds` dry_run vs unconfirmed (`EXIT_APPROVAL=6`) vs `302` redirect block vs key scrubbing, sample edit/delete creating `v002.jsonl` leaving `v001.jsonl` byte-identical.
  - `tests/test_api_distill_workbench.py`: full two-stage HTTP flow including `Idempotency-Key` replay/409 conflict, `distill/run` accepting `concurrency=64` and `approve=True`, `GET /distill/report`, `GET/PUT/DELETE /distill/samples`, and `POST /distill/package` (`to_training=True` + R2 overlap rollback on conflict).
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
- Modify: `web/src/lib/api.ts:1344-1465` (additive types/fields & new Stage 1/2 API clients; preserve all existing exports and M1 helpers)
- Modify: `web/src/styles.css` (append token-only `.synth-*` styles at bottom; zero `#hex` / `rgba?(` outside theme blocks!)

**Interfaces:**
- `web/src/lib/m2a_helpers.ts` pure helpers:
  - `formatCurrencyMap(map: Record<string, number>): string` (renders `"USD 0.12 · CNY 1.50"`, never sums across currencies; empty returns `"—"`)
  - `budgetCurrencyLabel(currency: string | null | undefined): string`
  - `detectUnpricedWarning(plan: { unpriced?: boolean; judgePriceUnverified?: boolean; warnings?: string[] }): string | null`
  - `distillSampleStatusLabel(status: string, verdict: string, traceSource: string): { label: string; tone: "ok" | "warn" | "bad" | "muted" }`
  - `parseSeedLines(raw: string): { seeds: Array<{ id?: string; input: string }>; errors: string[] }`
  - `extractLatestProgress(logText: string): { completed: number; total: number; done: number; failed: number; cached: number } | null` (parses last `[distill-progress] {...}` line safely)
  - `needsApprovalForRun(plan: { unpriced?: boolean; judgePriceUnverified?: boolean; hasBudget?: boolean }): boolean`
- `web/src/lib/api.ts` additive changes:
  - Extend `DistillStatus` & `DistillPlan` with optional `costsByCurrency`, `teacherCostsByCurrency`, `judgeCostsByCurrency`, `judgeTokensIn`, `judgeTokensOut`, `hasUnpriced`, `unpriced`, `judgePriceUnverified`, `warnings`.
  - Extend `startDistill(name, token, limit, options?: { concurrency?: number | null; approve?: boolean })` (default keeps existing 3-arg callers unchanged!).
  - Add: `fetchDistillSeeds`, `saveDistillSeeds`, `generateDistillSeeds`, `fetchDistillReport`, `fetchDistillSamples`, `editDistillSample`, `deleteDistillSample`, `packageDistillDataset`.

- [ ] **Step 1: Implement `web/src/lib/m2a_helpers.ts` (zero imports, erasable TS)**
- [ ] **Step 2: Add incremental types & API client functions in `web/src/lib/api.ts` (keep all existing exports untouched)**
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
- State hygiene:
  - Use `onAuthErrorRef` (avoids effect loops) and `projectEpochRef` incremented on `name` change to discard stale responses from previous project.
  - Reset previews, pending confirmations, edit drafts, errors, and progress on project switch.
- **Stage 1 (想法 → 可编辑种子):**
  - Goal textarea, count input (`1..100`), optional style hint.
  - Button「预估种子生成」(`dry_run: true`) → shows estimated tokens + honest confirmation card → explicit「确认生成种子」(`confirm: true`, fresh `Idempotency-Key` ref cleared on success).
  - Editable seed list (add/edit/delete row + bulk JSONL paste validated by `parseSeedLines`) →「保存种子版本」(`PUT /distill/seeds`) with snapshot count badge.
- **Stage 2 (合成执行 → 样本精修 → 打包入训):**
  - Controls: target count (`limit`), concurrency (`1..64`), budget note/link to config, explicit checkbox for R4 approval when cloud/unpriced/Judge-unverified.
  - 「预估成本」(`POST /distill/plan`) → renders `formatCurrencyMap(plan.costsByCurrency)` separately for teacher & Judge (never sums mixed currencies!), displays honest warning banner when `plan.unpriced` or `plan.judgePriceUnverified`, shows `assumptions` list.
  - 「确认并开始合成」(`startDistill(..., { limit, concurrency, approve })`) → displays live job link (`onOpenLog`) and parsed progress bar when job running.
  - Sample table (`fetchDistillSamples`): filter by status/source/verdict, paginated, expands full `content`, `reasoning_content`, `verdict`, `judge`, `error`; inline edit modal/drawer (no `window.confirm`!) calling `editDistillSample` / `deleteDistillSample` with immutable version notice (`vNNN+1`).
  - 「打包进入训练（覆盖前自动备份）」: inline confirmation card → `packageDistillDataset(..., { to_training: true, confirm: true })` → invokes `onPackaged?.()`.
- **Strict static hygiene:** zero `#hex` (even comments/strings), zero `rgba?(`, zero TS `any`, zero `dangerouslySetInnerHTML`, zero `new EventSource`, zero `window.confirm/alert/prompt`, zero bare `<a href>`.

- [ ] **Step 1: Implement `web/src/components/SynthDataWizard.tsx` following `ExportDeployPanel.tsx` / `DataLabPanel.tsx` patterns**
- [ ] **Step 2: Run `pnpm -C web build` to verify strict TS compilation (`tsc --noEmit`)**
- [ ] **Step 3: Commit**
  - `git add web/src/components/SynthDataWizard.tsx`
  - `git commit -m "feat(web): 新增两阶段 AI 合成数据向导组件 SynthDataWizard"`

---

### Task 6: `App.tsx` Wiring & `web/scripts/check_m2a_distill.mjs`

**Files:**
- Modify: `web/src/App.tsx` (mount `<SynthDataWizard />` inside `#step-1` after `<DataLabPanel />`; preserve EVERY anchor locked by `check_m1a~m1e`!)
- Create: `web/scripts/check_m2a_distill.mjs`

**Exact Anchor Preservation Checklist (`web/src/App.tsx`):**
- Keep `useState<ActiveView>("home")`, `Promise.allSettled([`, `runningJobsCount={runningJobsCount}`, zero `[✓✗]`, 5 step titles in order (`check_m1b_onboarding.mjs:374-393`).
- Keep `.xlsx`, `detail?.name === selected` guards, `recommendDetailsOpen`, `handleDataOrConfigChanged`, `handleChildAuthError`, `<DataLabPanel` inside `#step-1` (`id="step-1"`..`id="step-2"`), `<ModelConfigPanel` + lazy `<RecommendCard` inside `#step-2`, dev-mode `<ModelConfigPanel` + `<RecommendCard` without `<details` (`check_m1c_data_selector.mjs:414-480`).
- Keep `function renderTrainConflictBanner()` immediately followed by `function renderExportStepCard(projectName: string, simpleMode: boolean)`, `<ExportDeployPanel />` count == 1, `<DevExportCard />` count == 2 (1 inside `<details className="card dev-tools">`, 1 in dev mode), `<PlaygroundPanel />` count == 3, `<DataReports />` count == 3 (`check_m1d_monitoring.mjs:622-659`, `check_m1e_eval_export.mjs:214-275`).
- Keep `new EventSource` count strictly `1` in `src/lib/chat.ts` and `0` in all other files (`check_m1d_monitoring.mjs:412-418`).

- [ ] **Step 1: Mount `<SynthDataWizard />` inside `#step-1` in `web/src/App.tsx`**
  - Wire `onPackaged={handleDataOrConfigChanged}`, `onOpenLog={handleOpenLog}`, `onAuthError={handleChildAuthError}`, `tick={detailTick}`.
  - Wrap behind an explicit toggle or collapsible `<section>` card (do NOT use `<details` in dev-mode recommend slice; `#step-1` allows clean collapsible card or button).
- [ ] **Step 2: Create `web/scripts/check_m2a_distill.mjs`**
  - Runtime checks on ALL pure functions in `web/src/lib/m2a_helpers.ts` (zero-import regex, `formatCurrencyMap` never sums USD+CNY, `detectUnpricedWarning`, `distillSampleStatusLabel`, `parseSeedLines`, `extractLatestProgress`, `needsApprovalForRun`).
  - Structural checks on `SynthDataWizard.tsx` (Stage 1/2 handlers, `projectEpochRef`, `onAuthErrorRef`, `approve` wiring, zero `window.confirm`, zero `#hex`/`rgba?(`/TS `any`/`new EventSource`/`dangerouslySetInnerHTML`), `App.tsx` `#step-1` mount + exact counts for existing components, and `styles.css` zero raw colors outside theme blocks.
- [ ] **Step 3: Run full frontend & backend gates**
  - `pnpm -C web build && node web/scripts/check_error_text.mjs && node web/scripts/check_chart.mjs && node web/scripts/check_sse_frames.mjs && node web/scripts/check_m1a_fixes.mjs && node web/scripts/check_m1b_onboarding.mjs && node web/scripts/check_m1c_data_selector.mjs && node web/scripts/check_m1d_monitoring.mjs && node web/scripts/check_m1e_eval_export.mjs && node web/scripts/check_m2a_distill.mjs`
  - `uv run pytest -q && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh`
- [ ] **Step 4: Commit**
  - `git add web/src/App.tsx web/scripts/check_m2a_distill.mjs`
  - `git commit -m "feat(web): 在 #step-1 挂载 SynthDataWizard 并新增 check_m2a_distill 自检"`
