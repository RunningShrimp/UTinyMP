# M1-E Eval Compare, Streaming Playground & Model Export/Deploy Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver M1-E (`REQ-EVAL-101~102`, `REQ-EXP-101~103`, `OQ-01`): multi-turn 256-token evaluation with Chinese summaries and platform-side LLM Judge, sequential dual-lane SSE streaming Playground with adapter-mismatch guard / blind A/B vote / test-sample draw / OpenAI snippets, single-lock background `model.export` with 5-family templates and automatic `model-f16.gguf` cleanup, honest fail-closed pinned `llama.cpp` installer, and developer-mode G1–G6 verify / streaming skeleton ZIP / read-only sweeps UI.

**Architecture:** Unfreeze **only** `templates/project/eval.py.tpl` and `templates/project/serve/app.py.tpl` while keeping G1–G6 intact (zero `import ftflow`, all relative paths, zero new pip deps). Keep `AGENTS.md §3.1` plane boundaries (`scripts/fitness_check.sh` exit 0: zero reverse imports and zero `"llamafactory"`/`"unsloth"` literals inside `src/ftflow/core/` outside `core/spec.py`). Route background model export through `runtime/model_export_cli.py` → `model_export.run_export_with_held_lock()` so `service.start_detached` owns the sole lock and `JobStore` row. Build zero-import `web/src/lib/m1e_helpers.ts` and sibling React components while preserving all M1-A/B/C/D anchors.

**Tech Stack:** Python 3.12 (`uv`, Pydantic v2, PyYAML, FastAPI, httpx, SQLite, pytest, ruff, mypy — zero new Python deps), React 19.3 + TypeScript 5.9 + Vite 8.3 (`pnpm` — zero new npm deps), Node.js 22 native erasable-TS check scripts (`.mjs`).

**Spec:** `docs/spec/prd-v1.0.md` (`REQ-EVAL-101~102`, `REQ-EXP-101~103`, `§8.3 #11` / `OQ-01`) · **ADR:** `docs/adr/0028-m1e-eval-compare-and-export.md`

## Global Constraints

- **Frozen files (zero diff vs `ac6a64e`):** `pyproject.toml`, `uv.lock` (35 packages), `web/package.json`, `web/pnpm-lock.yaml`, `templates/project/*` **EXCEPT** `templates/project/eval.py.tpl` and `templates/project/serve/app.py.tpl`, `src/ftflow/core/spec.py`, `tests/golden/project_schema.json`, `src/ftflow/core/assets/tutorial/raw.jsonl`.
- **Environment:** If `~/.cache/uv` is unwritable, set `UV_CACHE_DIR=<repo>/.cache/uv` and `UV_PYTHON_INSTALL_DIR=<repo>/.cache/uv-python` (`AGENTS.md §1.1`).
- **Function limits (`AGENTS.md §4 #2`):** Every new/refactored function and route handler stays `<= 5` parameters (use frozen option dataclasses when needed) and `<= 50` lines.
- **Layer & engine purity (`scripts/fitness_check.sh`):** Zero reverse imports (`api`/`supervisor`/`runtime`/`agent`/`deploy`/`cli`) in `src/ftflow/core/`, zero `supervisor` imports in `src/ftflow/deploy/`, zero `"llamafactory"`/`"unsloth"` literals in `src/ftflow/core/` outside `core/spec.py`.
- **Honesty rule (`OQ-01`):** `https://api.github.com/repos/ggml-org/llama.cpp/releases/latest` returned HTTP `403` from this VM on 2026-12-26. **NEVER** fabricate fake SHA-256 hex digests in `core/llama_cpp.py`, tests, or docs; ship empty `sha256` / `convert_script_sha256` with `verified=False` that **fail closed** (exit `10`, pointing to `FTFLOW_LLAMA_CPP_DIR` or manual digest verification). Unit tests build temp archives and compute real hashes with `hashlib.sha256`.
- **Red lines (R1 / R2 / R4 / R5 / R6 / R12 / G1–G6):**
  - Never silently kill a running Playground process on adapter switch (return `409` and require explicit stop).
  - Never pass API keys into project subprocesses, logs, `cmd.json`, or `reports/evaluation_judge.json`.
  - Keep `eval` gated by R2 leakage audit (`audit.audit_overlaps(..., require_splits=True)`).
  - Check `paths.assert_no_symlink_chain` **before** `.resolve()` on every user-controlled file path (adapters, reports, exports, test samples, sweeps, archive entries).
  - Keep `git check-ignore` guard on model exports and exclude `.env`/data/weights/symlinks from skeleton ZIP.
- **Backward compatibility locks:**
  - `runner.describe_eval(project_dir, adapter="")` keeps exact existing argv when `max_new_tokens is None` (`tests/test_eval.py:36,53,69`).
  - `serve/app.py.tpl` keeps `stream=False` JSON payload identical (`tests/test_eval.py:311`, `tests/test_api_onboarding.py:426`).
  - `model_export.render_ollama_modelfile("model-q8_0.gguf", system="...")` keeps ChatML default (`tests/test_model_export.py:219`).
  - `GET /api/projects/{name}/reports` keeps all 7 existing keys (`tests/test_api_data.py:471-483`).
  - `web/src/lib/api.ts` preserves `errorText()` (`:49-55`), `streamJobLogs` (`:1302-1334`), `streamJobEvents` (`:4524-4564`); `web/src/lib/chart.ts` preserves `bounds` and `toPolyline`.
- **Frontend static guards:**
  - Zero `/#[0-9a-fA-F]{3,8}\b/` (even in comments/strings) and zero `/rgba?\(/` in any `web/src/**/*.tsx`; token-only CSS outside `:root`/`[data-theme="light"]`/`[data-theme="dark"]`; zero bare `✓`/`✗` in `App.tsx`; zero `any`; zero `window.confirm` (outside untouched `ProjectCodePage.tsx:188,216`); zero bare `<a href>` downloads.
  - Keep `DataReports.tsx:148` (`"请先在第 1 步完成「构建数据」"`), `App.tsx:1631` (`function renderExportStepCard(` for `check_m1d_monitoring.mjs:623`), and ALL `check_m1a_fixes.mjs:111-175` slice anchors in `PlaygroundPanel.tsx`.
  - Update **only** `web/scripts/check_m1b_onboarding.mjs:377` obsolete `"M1-E"` placeholder assertion.
  - `web/src/lib/m1e_helpers.ts`: strictly zero `import` / `export ... from`, Node 22 erasable TS syntax only.
- **Commit hygiene:** Explicit paths only (`git add <file>...`), never `git add -A`.
- **Backend gate:** `uv run pytest -q && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh` (VM baseline `ac6a64e`: 1301 passed, 2 pre-existing VM failures — `test_container.py::test_build_command_mounts_only_project` and `test_supervisor_lifecycle.py::test_stop_job_stops_container_before_signalling_group` — 1 skipped).
- **Frontend gate:** `pnpm -C web build && node web/scripts/check_error_text.mjs && node web/scripts/check_chart.mjs && node web/scripts/check_sse_frames.mjs && node web/scripts/check_m1a_fixes.mjs && node web/scripts/check_m1b_onboarding.mjs && node web/scripts/check_m1c_data_selector.mjs && node web/scripts/check_m1d_monitoring.mjs && node web/scripts/check_m1e_eval_export.mjs`.

## Review Focus

1. **`DeepSeek-R1-Distill-Qwen-*` template mis-match**: ID contains `"Qwen"` — `match_export_template` must check `deepseek` **before** `qwen` so it emits `deepseekr1` + `<｜end▁of▁sentence｜>` instead of ChatML. → **Task 3**.
2. **Double-lock / double-job on background `model.export`**: `service.start_detached` already acquires locks and creates the `running` job row; `runtime/model_export_cli.py` must call `run_export_with_held_lock()`, never `export_model()`. → **Task 3**.
3. **Stale `model-f16.gguf` hash in `export_manifest.json`**: Unlink `model-f16.gguf` **only after** `q4_k_m`/`q8_0` quantization exits `0` with non-empty output, and **before** calling `_collect_manifest_files(plan.destination)`. Keep `model-f16.gguf` when `quant == "f16"`. → **Task 3**.
4. **`llama_cpp:install` scope leak on project deletion**: `"model_export:"` and `"eval_judge:"` belong in `jobs._EXACT_PROJECT_SCOPE_PREFIXES`; `"llama_cpp:install"` is workspace-global and must **NOT** be added there. → **Task 3**.
5. **Unchecked `adapter_config.json`, symlink chains, and `sweep.load_summary` traversal**: Enforce `assert_no_symlink_chain` before `.resolve()` on `eval`, `model_export`, file downloads, test samples, ZIP archive, and `sweeps/{key}` (plus strict `^[0-9a-f]{8}$` key validation). → **Tasks 1, 2, 3**.

---

### Task 1: Multi-Turn Eval Template, Chinese Summary, Adapters API & Platform-Side LLM Judge (`REQ-EVAL-101`)

**Files:**
- Modify: `templates/project/eval.py.tpl:50,200-208,253-329,340-386`
- Create: `src/ftflow/core/eval_report.py`
- Modify: `src/ftflow/core/runner.py:316-331,433-455`
- Modify: `src/ftflow/core/data_workbench.py:48,452-471`
- Modify: `src/ftflow/core/jobs.py:562-580` (add `"eval_judge:"` to `_EXACT_PROJECT_SCOPE_PREFIXES`; note Task 3 also adds `"model_export:"`)
- Modify: `src/ftflow/api/routes_projects.py:98-102,982-1044`
- Test: `tests/test_eval.py` (extend), `tests/test_eval_judge.py` (new)

**Interfaces:**
- Consumes: `settings.resolve_slot(root, "eval_judge")` (`core/settings.py:402-410`), `settings.validate_url`, `settings.scrub_secrets`, `lifecycle.append_project_audit` (`core/data_workbench.py:368` pattern), `paths.assert_no_symlink_chain` (`core/paths.py:27-46`), `audit.audit_overlaps`, `data_workbench.read_workbench_reports` (`core/data_workbench.py:452-470`).
- Produces:
  - `runner.list_adapters(project_dir: Path) -> list[dict[str, Any]]` (newest first, `{name, path, has_config, created_at}` or `{path, exp_id}`)
  - `runner.describe_eval(project_dir: Path, adapter: str = "", *, max_new_tokens: int | None = None) -> tuple[str, str, list[str]]`
  - `eval_report.build_evaluation_summary(evaluation: dict[str, Any]) -> dict[str, Any]` (ranks improved/regressed samples by `char_f1` delta only — no per-sample `loss` in `eval.py.tpl:320`)
  - `eval_report.plan_eval_judge(root: Path, project_dir: Path, *, max_samples: int = 20, blind: bool = True) -> dict[str, Any]`
  - `eval_report.run_eval_judge(root: Path, project_dir: Path, *, opts: JudgeRunOptions) -> dict[str, Any]` (where `JudgeRunOptions(confirm: bool, max_samples: int, blind: bool, http_post: ... | None = None)`; sync cap `max_samples <= 50`, `JUDGE_PER_SAMPLE_TIMEOUT_S = 30.0`, `JUDGE_TOTAL_TIMEOUT_S = 180.0`)
  - Routes: `GET /api/projects/{name}/adapters`, `POST /api/projects/{name}/eval` (with `max_new_tokens: int = Field(default=256, ge=16, le=2048)` + `adapter_config.json` & symlink check), `POST /api/projects/{name}/eval/judge` (`dry_run` exempt from `Idempotency-Key` like `distill_plan` at `routes_projects.py:1103`; `dry_run=false` requires `Idempotency-Key` + `confirm=true` + R4 audit via `lifecycle.append_project_audit`), enriched `GET /api/projects/{name}/reports` (`evaluation_summary`, `evaluation_judge`).
- Error mappings (`api/common.py:117-125`): `EXIT_CONFIG=2` → `422` (missing `reports/evaluation.json` / `finetuned.samples`, symlink chain, invalid adapter); `EXIT_PREFLIGHT=10` → `422` (`eval_judge` slot `base_url` / `model` unconfigured); `EXIT_APPROVAL=6` → `409` (`confirm=false` on paid judge run).

- [ ] **Step 1: Write failing tests in `tests/test_eval.py` and `tests/test_eval_judge.py`**

```python
# tests/test_eval.py: test template defaults, multi-turn split_conversation, list_adapters, describe_eval compat
def test_eval_template_multiturn_and_max_new_tokens(tmp_path: Path) -> None:
    # load rendered eval.py via importlib with stubbed torch/yaml/peft/transformers
    # assert module.MAX_NEW_TOKENS == 256
    # msgs, last_user, gold = module.split_conversation({
    #     "messages": [
    #         {"role": "system", "content": "你是客服"},
    #         {"role": "user", "content": "第一问"},
    #         {"role": "assistant", "content": "第一答"},
    #         {"role": "user", "content": "第二问"},
    #         {"role": "assistant", "content": "最终答"},
    #     ]
    # })
    # assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    # assert last_user == "第二问" and gold == "最终答"
    # also covers trailing user after last assistant, consecutive user turns, mid-conversation system
    # assert module.split_messages(row) == ("第二问", "最终答")  # compat
    # invalid --max-new-tokens 4 exits 2 (EXIT_CONFIG)
    ...

def test_describe_eval_compat_and_max_new_tokens(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # max_new_tokens=None keeps exact ["/fake/python", "eval.py"]
    # max_new_tokens=512 appends ["--max-new-tokens", "512"]
    ...

def test_list_adapters_filters_config_and_rejects_symlink(tmp_path: Path) -> None:
    # exp-001 (valid), exp-002 (no adapter_config.json), exp-003 (symlink escaping project_dir)
    # returns only exp-001; symlink rejected/skipped cleanly
    ...

# tests/test_eval_judge.py:
def test_evaluation_summary_directions_and_top_samples() -> None:
    # asserts loss/ppl direction == "lower", char_f1 direction == "higher"
    # asserts improved/regressed top sample pairs ranked by char_f1 delta only (no per-sample loss) & low-sample warning (< 30)
    ...

def test_eval_judge_plan_confirm_gate_blind_map_and_secret_scrub(tmp_path: Path) -> None:
    # dry_run=True without Idempotency-Key -> 200, zero HTTP calls, requires_confirm=True & token estimate
    # missing evaluation.json / finetuned.samples -> HTTP 422 code == 2 (EXIT_CONFIG)
    # unconfigured eval_judge base_url/model -> HTTP 422 code == 10 (EXIT_PREFLIGHT)
    # confirm=False -> HTTP 409 code == 6 (EXIT_APPROVAL)
    # confirm=True with OpenAI & Anthropic stub transports:
    #   - follow_redirects=False enforced; empty api_key omits Authorization / x-api-key (local Ollama/vLLM)
    #   - candidate answers wrapped in data delimiters (anti-prompt-injection); strict JSON winner parsing
    #   - blind=True swaps A/B and maps winner back to base/finetuned/tie
    #   - partial sample failure / wall-clock timeout persists status="partial" + failed_count (all fail -> "failed" / 502)
    #   - R4 audit event appended via lifecycle.append_project_audit
    #   - report file, logs, audit, idempotency row, and error detail contain ZERO api_key literals
    #   - max_samples validated <= 50 (51 -> 422)
    #   - same Idempotency-Key replays compact result ref (EVAL_JUDGE_REL_PATH + summary counts, NOT raw sample bodies)
    #   - symlink at reports/evaluation_judge.json rejected with EXIT_CONFIG (422)
    ...

def test_eval_route_rejects_missing_adapter_config_and_symlink(tmp_path: Path) -> None: ...
def test_reports_endpoint_includes_summary_and_judge_preserving_legacy_keys(tmp_path: Path) -> None: ...
```

- [ ] **Step 2: Run tests to verify failure**

Run: `uv run pytest tests/test_eval.py tests/test_eval_judge.py -v`
Expected: FAIL (`eval_report` missing, `MAX_NEW_TOKENS == 48`, `list_adapters` missing).

- [ ] **Step 3: Update `templates/project/eval.py.tpl`**

Set `MAX_NEW_TOKENS = 256`; add `--max-new-tokens` validated to `[16, 2048]` (else `fail(..., EXIT_CONFIG)`); add `split_conversation(row)` anchored on the **last `assistant` message index** with non-empty content (handling trailing `user`, consecutive `user` turns, and mid-conversation `system`: take `messages[:last_assistant_idx]` as `prompt_messages` and the last `user` within `prompt_messages` as `last_user`; skip if no assistant or no preceding user) while keeping `split_messages(row)` returning `(last_user, gold)`; pass `prompt_messages` to `answer_loss`/`generate` and `max_new_tokens` to `model.generate(...)`; record `max_new_tokens` on report root and `turns` on each sample (`eval.py.tpl:320` keeps `prompt`/`gold`/`answer`/`f1` + `turns`, no per-sample `loss`). Direct-CLI `eval.py` cannot import `ftflow` (G1), so CLI checks `resolve().is_relative_to(ROOT.resolve())` while platform API enforces `assert_no_symlink_chain`. Keep zero `import ftflow`, all relative paths, zero new deps.

- [ ] **Step 4: Create `src/ftflow/core/eval_report.py` and update `core/runner.py`, `core/data_workbench.py`, `core/jobs.py`, `api/routes_projects.py`**

Keep all functions `<= 5` params and `<= 50` lines.
- `core/eval_report.py`: `EVAL_JUDGE_REL_PATH = "reports/evaluation_judge.json"`, `MAX_JUDGE_SAMPLES = 50`, `JUDGE_PER_SAMPLE_TIMEOUT_S = 30.0`, `JUDGE_TOTAL_TIMEOUT_S = 180.0`, `JudgeRunOptions`, `build_evaluation_summary` (ranks improved/regressed samples by `char_f1` delta only), `plan_eval_judge` (`EXIT_CONFIG=2` when `evaluation.json`/`finetuned.samples` missing), `run_eval_judge` (strictly using `settings.resolve_slot(root, "eval_judge")` — `EXIT_PREFLIGHT=10` if `base_url`/`model` unconfigured; OpenAI `/chat/completions` & Anthropic `/v1/messages` with `follow_redirects=False` and omitting auth header when `api_key` is empty per `settings.py:564,574`; `settings.validate_url`; `settings.scrub_secrets`; delimited `<candidate_a>`/`<candidate_b>` anti-prompt-injection prompts; strict JSON/score parsing for `winner` ∈ `{"A","B","tie"}`; per-sample failure records `status="error"` + scrubbed reason + `failed_count` and stops on `JUDGE_TOTAL_TIMEOUT_S`, atomically writing `reports/evaluation_judge.json` with `status` = `"succeeded" | "partial" | "failed"` and `stopped_reason` after `assert_no_symlink_chain`; blind A/B swap with deterministic `random.Random` seed recorded). Zero reverse imports, zero engine literals.
- `core/runner.py`: add `list_adapters(project_dir)` (descending `exp-NNN`, verify `adapter_config.json` is regular file, `assert_no_symlink_chain`); extend `describe_eval` with keyword-only `max_new_tokens: int | None = None`.
- `core/data_workbench.py`: read optional `evaluation_judge` via `_read_optional_json` (already calls `assert_no_symlink_chain`), compute `evaluation_summary` via `eval_report.build_evaluation_summary` when `evaluation` is a `dict`, keep all 7 existing keys intact.
- `core/jobs.py`: add `"eval_judge:"` to `_EXACT_PROJECT_SCOPE_PREFIXES`.
- `api/routes_projects.py`: add `GET /api/projects/{name}/adapters`, `max_new_tokens` + `adapter_config.json`/symlink check in `start_eval`, and `POST /api/projects/{name}/eval/judge` (`EvalJudgeRequest.max_samples <= 50`; exempt `dry_run=true` from requiring `Idempotency-Key` like `distill_plan` at `:1103`; record R4 audit via `lifecycle.append_project_audit(root, name, ...)` matching `data_workbench.py:368` on confirmed runs; scrub secrets and store compact ref `{ref, status, judged_count, failed_count}` — NOT full raw sample bodies — via `jobs.idempotency_bind`; return `200` if `judged_count > 0` or `502` Problem Details if `judged_count == 0`).

- [ ] **Step 5: Run tests, lint, typecheck & fitness check**

Run: `uv run pytest tests/test_eval.py tests/test_eval_judge.py tests/test_api_data.py tests/test_api_data_workbench.py tests/test_api_onboarding.py tests/test_verify.py -q && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh`
Expected: PASS (exit 0).

- [ ] **Step 6: Commit**

```bash
git add templates/project/eval.py.tpl src/ftflow/core/eval_report.py src/ftflow/core/runner.py src/ftflow/core/data_workbench.py src/ftflow/core/jobs.py src/ftflow/api/routes_projects.py tests/test_eval.py tests/test_eval_judge.py
git commit -m "feat(eval): 支持多轮 256 token 评测、适配器列表、中文汇总与平台侧 LLM Judge"
```

---

### Task 2: Streaming `serve/app.py.tpl` & Dual-Lane Sequential SSE Playground (`REQ-EVAL-102`)

**Files:**
- Modify: `templates/project/serve/app.py.tpl:25-30,74-79,154-219`
- Modify: `src/ftflow/api/routes_playground.py:1-436`
- Modify: `src/ftflow/api/common.py` (optional helper `extra` param on `problem_body` only if needed for `blocking_job`)
- Test: `tests/test_eval.py` (extend for `serve` SSE), `tests/test_playground_stream.py` (new)

**Interfaces:**
- Consumes: `runner.list_adapters`, `runner.newest_adapter`, `runner.reject_concurrent`, `jobs.running_job`, `jobs.active_jobs` (`core/jobs.py:481`, cross-project lookup on `locks.acquire` contention), `paths.assert_no_symlink_chain`, `templates/project/serve/app.py.tpl` (`stream: bool = False`).
- Produces:
  - `POST /v1/chat/completions` (`chat_completions(...) -> Any`; `stream=True` returns OpenAI SSE chunks + `data: [DONE]`; `stream=False` unchanged)
  - `POST /api/projects/{name}/playground/start` (unified rule: empty `req.adapter` (`""`/whitespace) reuses active serve `200`; same resolved adapter reuses `200`; explicit non-empty `req.adapter` resolving to a different adapter returns `409` without killing active serve; `blocking_job: {id, kind, status, project}` or `None` on R6 `409`/`17`)
  - `GET /api/projects/{name}/playground/status` (adds `endpoint_url`, `curl_snippet`, `python_snippet` when `ready`)
  - `POST /api/projects/{name}/playground/compare` (`prompt: str = Field(default="", max_length=MAX_COMPARE_PROMPT_CHARS)` relaxed from `min_length=1` at `:54`; adds optional `messages`, `base_messages`, `finetuned_messages`; validates at least one non-empty input)
  - `POST /api/projects/{name}/playground/compare/stream` (returns Problem Details JSON `409`/`422`/`503` **before** constructing `StreamingResponse`; sequential dual-lane SSE: `meta`, `lane_start`, `delta`, `lane_done`, `lane_error`, `done`, with automatic non-stream JSON fallback)
  - `GET /api/projects/{name}/playground/test-sample` (random row from `datasets/validated/test.jsonl`, symlink-checked)

- [ ] **Step 1: Write failing tests in `tests/test_eval.py` and `tests/test_playground_stream.py`**

```python
# tests/test_eval.py:
def test_serve_streaming_sse_and_non_stream_compat(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # chat_completions annotation is Any (does not fail FastAPI response validation on StreamingResponse)
    # stream=False returns exact legacy JSON keys (model, mode, choices, usage)
    # stream=True returns text/event-stream with delta chunks, finish_reason="stop", and "[DONE]"
    # INFER_LOCK acquired BEFORE thread start, released if thread.start() raises and in thread finally
    # TextIteratorStreamer receives timeout=STREAM_TOKEN_TIMEOUT_SECONDS; queue.Empty emits SSE error + [DONE]
    # touch_activity() called on start/chunk/exit
    ...

# tests/test_playground_stream.py:
def test_playground_start_returns_409_on_changed_adapter_without_killing(workspace: Path) -> None:
    # active serve loaded exp-001; start with non-empty adapter="artifacts/adapters/exp-002"
    # returns 409 with current_adapter/requested_adapter; stop_job NOT called
    # start with same adapter or empty/whitespace adapter returns 200 reuse
    ...

def test_playground_r6_conflict_includes_blocking_job(workspace: Path) -> None:
    # running train job (same project or cross-project GPU lock via jobs.active_jobs) ->
    #   409 code=17 with blocking_job={"id": ..., "kind": ..., "status": "running", "project": ...}
    # external CLI flock with no active DB row -> 409 code=17 with blocking_job=None
    ...

def test_playground_compare_stream_sequential_isolated_lanes_and_json_fallback(workspace: Path) -> None:
    # prompt="" with base_messages/finetuned_messages succeeds (min_length=1 relaxed)
    # all inputs empty -> HTTP 422 Problem Details JSON (before StreamingResponse)
    # inactive / unready serve -> HTTP 409 / 503 Problem Details JSON (before StreamingResponse)
    # base_messages and finetuned_messages stay completely separate
    # assert lane order: base lane_start -> deltas -> lane_done -> finetuned lane_start -> deltas -> lane_done -> done
    # assert upstream application/json fallback still emits delta + lane_done
    ...

def test_playground_status_snippets_and_test_sample_symlink_guard(workspace: Path) -> None:
    # ready status exposes loopback endpoint_url, curl_snippet, python_snippet
    # test-sample returns random prompt/gold/turns; symlink test.jsonl rejected with 422
    ...
```

- [ ] **Step 2: Run tests to verify failure**

Run: `uv run pytest tests/test_eval.py tests/test_playground_stream.py -v`
Expected: FAIL (`stream` ignored, `adapter` mismatch ignored, `/compare/stream` 404).

- [ ] **Step 3: Implement `stream: bool = False` in `templates/project/serve/app.py.tpl`**

Add `StreamingResponse` import and `STREAM_TOKEN_TIMEOUT_SECONDS = 60.0`; change `chat_completions` return annotation (`:186`) from `-> dict[str, Any]` to `-> Any`; add `stream: bool = False` to `ChatRequest`; add `_stream_chat_response(model, tokenizer, prompt_ids, request)` importing `TextIteratorStreamer` inside the function so lightweight test stubs stay green; call `INFER_LOCK.acquire()` **before** spawning the daemon thread (releasing in outer `except BaseException:` if `thread.start()` fails, and in the thread's `finally:` once started); pass `timeout=STREAM_TOKEN_TIMEOUT_SECONDS` to `TextIteratorStreamer` and catch `queue.Empty` to emit SSE `error` frame + `data: [DONE]\n\n`; call `touch_activity()` on start/chunk/exit; emit OpenAI SSE chunks + final `finish_reason: "stop"` + `data: [DONE]\n\n`. Keep `stream=False` JSON path intact and zero `import ftflow` / zero new deps.

- [ ] **Step 4: Enhance `src/ftflow/api/routes_playground.py`**

- Check `_resolve_active_adapter(proj_dir, active, health)` in `playground_start`: **empty `req.adapter` (`""`/whitespace) reuses active serve (`200`), same resolved adapter reuses (`200`), explicit non-empty `req.adapter` resolving to a different adapter returns `409` Problem Details** with `current_adapter`, `requested_adapter`, `hint` (R1 safe — never auto-stop).
- Attach `blocking_job` on `EXIT_CONCURRENT` (`409`/`17`): check `jobs.running_job(root, name)` on `runner.reject_concurrent`, and `jobs.active_jobs(root)` (`core/jobs.py:481`, cross-project) on `locks.acquire` contention (`None` if held by external CLI flock).
- Add `endpoint_url`, `curl_snippet`, `python_snippet` to `playground_status` when `ready` and `port` present.
- Relax `PlaygroundCompareRequest.prompt` (`routes_playground.py:54`) from `min_length=1` to `default=""` (keeping `max_length=MAX_COMPARE_PROMPT_CHARS`); add optional `messages`, `base_messages`, `finetuned_messages` (`<=64` items, `<=8192` chars, role ∈ `{system,user,assistant}`); validate non-empty input across all four fields (`422` otherwise).
- Add `POST /api/projects/{name}/playground/compare/stream`: perform all validations, active serve lookup, and `/health` readiness checks **before** creating `StreamingResponse` (returning Problem Details JSON `409`/`422`/`503` on error); then stream via sync `httpx.Client.stream(...)` strictly sequentially (`base` then `finetuned`), falling back to single-chunk JSON parse if upstream replies `application/json`.
- Add `GET /api/projects/{name}/playground/test-sample` guarded by `paths.assert_no_symlink_chain` (`404`/`422` when missing/empty).
- Validate every new/changed function stays `<= 5` params and `<= 50` lines.

- [ ] **Step 5: Run tests, lint, typecheck & fitness check**

Run: `uv run pytest tests/test_eval.py tests/test_playground_stream.py tests/test_api_onboarding.py tests/test_verify.py -q && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh`
Expected: PASS (exit 0).

- [ ] **Step 6: Commit**

```bash
git add templates/project/serve/app.py.tpl src/ftflow/api/routes_playground.py src/ftflow/api/common.py tests/test_eval.py tests/test_playground_stream.py
git commit -m "feat(playground): 支持 serve 流式 SSE、多轮隔离双路对比、版本冲突提示与测试集抽题"
```

---

### Task 3: `llama.cpp` Fail-Closed Installer, 5-Family Export Templates, Background `model_export_cli`, Auto-Cleanup & Dev Export/Verify/Sweeps APIs (`OQ-01`, `REQ-EXP-101~103`)

**Files:**
- Create: `src/ftflow/core/llama_cpp.py`
- Modify: `src/ftflow/core/model_export.py:115-152,210-254,320-368,402-465,493-525,576-640,691-731`
- Create: `src/ftflow/runtime/model_export_cli.py`
- Modify: `src/ftflow/supervisor/service.py:224-240` (skip `prepare_run()`/`exp-NNN` for `model.export`, pass `run_dir=None`)
- Modify: `src/ftflow/supervisor/worker.py:629-637,652-689` (gate `_heal_plan()` strictly to `train.*`; skip auto-retry for `model.export`)
- Modify: `src/ftflow/core/runner.py:193-220` (narrow Darwin MPS parity in `lock_resources` strictly to `model.export` so `train.*`/`eval.*`/containers stay unchanged)
- Modify: `src/ftflow/core/sweep.py:431-436` (add strict key regex `^[0-9a-f]{8}$` + `assert_no_symlink_chain` + `list_sweeps`)
- Modify: `src/ftflow/core/jobs.py:562-580` (add `"model_export:"` ONLY — **DO NOT** add `"llama_cpp:install"`!)
- Create: `src/ftflow/api/routes_export.py`
- Modify: `src/ftflow/api/app.py:26-37,398-410` (mount `routes_export.build_router`)
- Test: `tests/test_llama_cpp.py` (new), `tests/test_model_export.py` (extend), `tests/test_api_export.py` (new)

**Interfaces:**
- Consumes: `export.is_excluded` (`core/export.py:62-71`), `verify.verify_project` (`core/verify.py:699-711`; `copytree` at `:661` stays inside the documented `verify.py:7-10` trust boundary), `paths.assert_no_symlink_chain`, `locks.acquire` / `locks.lock_path`, `service.start_detached`, `llamafactory.render_export_recipe` / `export_command`.
- Produces:
  - `llama_cpp.probe_status(root: Path) -> dict[str, Any]` (uses `importlib.util.find_spec("gguf")`, never raw `import gguf`)
  - `llama_cpp.find_tool(tool_name: str, *, root: Path | None = None, which: Callable[[str], str | None] | None = None) -> Path | None`
  - `llama_cpp.install_llama_cpp(root: Path, *, options: InstallOptions) -> dict[str, Any]` (where `InstallOptions(confirm: bool = False, downloader=None, manifest_override=None)`)
  - `model_export.match_export_template(model_id: str) -> ExportTemplateSpec` (5 families: DeepSeek before Qwen, Llama-3, Gemma-2, GLM-4, Qwen + fallback warning; precedence: `backend_options.template` > `match_export_template(project.model.id)` > `"qwen"`)
  - `model_export.render_ollama_modelfile(gguf_filename: str, *, system: str = "", model_id: str = "", template_name: str = "") -> str`
  - `model_export.describe_model_export(root: Path, name: str, *, options: ExportOptions) -> tuple[str, str, list[str], dict[str, Any]]`
  - `model_export.run_export_with_held_lock(root: Path, name: str, job_id: str, options: ExportOptions) -> dict[str, Any]` (streams step output to `sys.stdout` — `worker.py:720` is the sole writer to `job.log_path`)
  - `sweep.list_sweeps(project_dir: Path) -> list[dict[str, Any]]`, `sweep.load_report(project_dir: Path, key: str) -> str`
  - Routes (`routes_export.py`): `GET /api/llama-cpp/status`, `POST /api/llama-cpp/install`, `POST /api/projects/{name}/model/exports` (`dry_run=true` exempt from `Idempotency-Key` like `distill_plan`), `GET /api/projects/{name}/model/exports`, `GET /api/projects/{name}/model/exports/{export_id}/files/{filename:path}` (**excludes `cmd.json`**!), `POST /api/projects/{name}/verify`, `GET /api/projects/{name}/export/archive`, `GET /api/projects/{name}/sweeps`, `GET /api/projects/{name}/sweeps/{key}`.
- Exact HTTP mappings (`api/common.py:117-132`): `EXIT_PREFLIGHT=10` → **`422`**, `EXIT_APPROVAL=6` (`confirm=False`) → **`409`**, `EXIT_CONFIG=2` → **`422`**, `EXIT_EXPORT=8` → **`409`**, `EXIT_CONCURRENT=17` → **`409`**.

- [ ] **Step 1: Write failing tests in `tests/test_llama_cpp.py`, `tests/test_model_export.py`, and `tests/test_api_export.py`**

```python
# tests/test_llama_cpp.py (ALL hashes computed from local temp bytes via hashlib.sha256 — ZERO fake digests!):
def test_default_manifest_empty_digests_fail_closed(tmp_path: Path) -> None:
    # confirm=True with default manifest -> EXIT_PREFLIGHT (10, HTTP 422) citing FTFLOW_LLAMA_CPP_DIR
    ...
def test_install_requires_confirm_and_manual_redirect_allowlist(tmp_path: Path) -> None:
    # confirm=False -> EXIT_APPROVAL (6, HTTP 409)
    # follow_redirects=False enforced; manual hop-by-hop check rejects >5 hops, non-HTTPS, off-allowlist, userinfo/fragment
    # identical HTTPS allowlist + redirect + size cap + SHA-256 + unlink-on-mismatch applied to convert_hf_to_gguf.py
    ...
def test_install_sha256_mismatch_unlinks_temp_and_fails_closed(tmp_path: Path) -> None: ...
def test_safe_extract_blocks_zipslip_tarslip_symlink_special_bits_and_caps(tmp_path: Path) -> None:
    # ZIP: rejects S_ISLNK(external_attr >> 16), non-reg/dir, '\', '\x00', 'C:', strips setuid/setgid, chmod +x ONLY on llama-quantize
    # Tar: rejects issym/islnk/isdev/ischr/isblk/isfifo, '\', '\x00', 'C:', '..', absolute paths
    # enforces BOTH per-file cap (256 MiB) AND total streamed cap (512 MiB) + <=1000 members
    # tag/platform_key regex validated + assert_no_symlink_chain before atomic os.replace
    ...
def test_install_valid_fixture_archive_env_fallback_and_find_spec(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None: ...

# tests/test_model_export.py:
def test_five_family_templates_match_deepseek_before_qwen_and_precedence() -> None:
    # deepseek-ai/DeepSeek-R1-Distill-Qwen-7B -> deepseekr1 + <｜end▁of▁sentence｜>
    # meta-llama/Llama-3.1-8B-Instruct -> llama3 + <|eot_id|>
    # google/gemma-2-2b-it -> gemma + <end_of_turn>
    # THUDM/glm-4-9b-chat -> glm4 + <|endoftext|>
    # Qwen/Qwen2.5-7B-Instruct -> qwen + <|im_end|>
    # unknown/model -> fallback qwen + warning=True
    # backend_options.template overrides match_export_template(model_id); render_ollama_modelfile empty args stay ChatML
    ...
def test_export_dir_naming_includes_quant_for_gguf_and_ollama(tmp_path: Path) -> None:
    # merged -> exp-001-merged (compat test_model_export.py:161)
    # gguf q4_k_m -> exp-001-gguf-q4_k_m; q8_0 -> exp-001-gguf-q8_0 (no collision)
    ...
def test_gguf_quant_auto_cleans_f16_and_manifest_has_no_stale_hash(tmp_path: Path) -> None:
    # quant="q4_k_m" and "q8_0": model-f16.gguf deleted, manifest["cleaned_intermediate"] == ["model-f16.gguf"],
    #   "model-f16.gguf" NOT in manifest["files"], final gguf hash matches disk bytes
    # quant="f16": model-f16.gguf KEPT and present in manifest["files"]
    ...
def test_run_export_with_held_lock_streams_stdout_no_relock_no_retry_no_orphan_exp(tmp_path: Path) -> None:
    # hold project_lock externally + pre-create running job_id with run_dir=None;
    # call model_export_cli.main(...) -> exits 0, job count stays 1, no EXIT_CONCURRENT,
    #   step output written to stdout (does NOT open log_path in "a" mode),
    #   EXIT_RUNTIME/unexpected exception exits EXIT_EXPORT=8 (non-retryable)
    # service.start_detached(kind="model.export") leaves run_dir=None and creates zero experiments/exp-NNN
    # worker.py skips _heal_plan() and auto-retry for model.export
    ...
def test_resolve_adapter_requires_adapter_config_and_no_symlink(tmp_path: Path) -> None: ...
def test_darwin_mps_export_lock_omits_gpu_lock_without_changing_train(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None: ...

# tests/test_api_export.py:
def test_model_export_routes_dry_run_background_list_and_stream_download(tmp_path: Path) -> None:
    # dry_run=true works without Idempotency-Key
    # excludes cmd.json even if listed, rejects unmanifested files, "..", absolute paths, symlinks
    # sets Cache-Control: no-store, X-Content-Type-Options: nosniff, sanitized Content-Disposition: attachment
    ...
def test_llama_cpp_install_idempotency_survives_project_purge(tmp_path: Path) -> None:
    # confirm=False -> 409 (EXIT_APPROVAL=6); unverified manifest -> 422 (EXIT_PREFLIGHT=10)
    # asserts "llama_cpp:install" NOT cleared by jobs.clear_project_idempotency; "model_export:demo" IS cleared
    ...
def test_verify_route_static_and_standalone_g1_g6(tmp_path: Path) -> None: ...
def test_export_archive_excludes_secrets_data_artifacts_git_and_symlinks(tmp_path: Path) -> None:
    # excludes .env, .env.local, *.pem, *.key, secrets.json, datasets/, artifacts/, .git/, symlinks
    # uses os.walk(followlinks=False) pruning excluded dirs; closes TemporaryFile on error & disconnect
    ...
def test_sweeps_routes_reject_traversal_and_symlinks(tmp_path: Path) -> None: ...
```

- [ ] **Step 2: Run tests to verify failure**

Run: `uv run pytest tests/test_llama_cpp.py tests/test_model_export.py tests/test_api_export.py -v`
Expected: FAIL (`llama_cpp` / `routes_export` / `model_export_cli` missing).

- [ ] **Step 3: Implement `src/ftflow/core/llama_cpp.py`**

Create `ReleaseAsset`, `RELEASE_MANIFEST` (explicit `sha256=""`, `convert_script_sha256=""`, `verified=False` — honest fail-closed per 2026-12-26 HTTP 403 check!), `InstallOptions`, `probe_status` (using `importlib.util.find_spec("gguf")`, not raw `import gguf`), `find_tool(tool_name, *, root=None, which=None)`, `safe_extract_archive` (ZIP: `stat.S_ISLNK(info.external_attr >> 16)`, reject non-regular/dir, `\`, `\x00`, drive prefixes like `C:`, strip setuid/setgid, `chmod` executable **only** on `llama-quantize`; Tar: reject `issym`/`islnk`/`isdev`/`ischr`/`isblk`/`isfifo`, `\`, `\x00`, drive prefixes, `..`, absolute paths; enforce BOTH `MAX_ENTRY_BYTES = 256 MiB` per-file cap AND `512 MiB` total streamed cap + member count `<= 1000`), `install_llama_cpp` (`confirm=True` gate → `EXIT_APPROVAL=6` / `409`; `follow_redirects=False` with manual hop-by-hop redirect validation max `5` hops, HTTPS-only + host allowlist + no userinfo/fragment; apply identical HTTPS allowlist + redirect + size cap + SHA-256 + `unlink`-on-mismatch to **both** archive and `convert_hf_to_gguf.py`; validate `tag`/`platform_key` regex `^[A-Za-z0-9._-]+$` + `assert_no_symlink_chain` before atomic `os.replace` into `<workspace>/cache/tools/llama.cpp/<tag>/<platform_key>/`; leaf `flock("llama-cpp-install")`).

- [ ] **Step 4: Update `core/model_export.py`, `core/runner.py`, `supervisor/service.py`, `supervisor/worker.py`, and create `runtime/model_export_cli.py`**

- `core/model_export.py`:
  - Add `EXPORT_TEMPLATES` + `match_export_template` (checking `deepseek` before `qwen`!); template precedence: `project.training.backend_options.get("template")` > `match_export_template(project.model.id)` > `"qwen"` (fallback warning).
  - Pass both `model_id=plan.project.model.id` and `template_name=plan.template` to `render_ollama_modelfile(...)` at `:633` (keeping ChatML default when both empty for `test_model_export.py:219`).
  - Update `:338` from `f"{adapter_id}-{fmt}"` to `f"{adapter_id}-{fmt}-{quant}"` for `gguf`/`ollama` (keeping `merged` as `f"{adapter_id}-merged"` so `test_model_export.py:161` passes and `q4_k_m` vs `q8_0` never collide).
  - Enforce `assert_no_symlink_chain` + `(resolved / "adapter_config.json").is_file()` in `resolve_adapter`; align `_export_lock_names` with Darwin MPS parity.
  - Keep `which=shutil.which` injectable (defaulting to `model_export.shutil.which`) into `_find_llama_cpp_tool` → `llama_cpp.find_tool` so `tests/test_model_export.py:292,:355` monkeypatches keep working.
  - Auto-clean `model-f16.gguf` after successful `q4_k_m`/`q8_0` quantize **before** `_collect_manifest_files`.
  - Add `ExportOptions`, `describe_model_export`, and `run_export_with_held_lock` reusing shared `_execute_export_under_job` (no lock re-acquire, no duplicate `create_job`/`mark_finished`), streaming step output to `sys.stdout` (never opening `job.log_path` in `"a"` mode; foreground CLI `export_model()` keeps `"a"` mode).
- `core/runner.py`: narrow Darwin MPS parity in `lock_resources` (`:193-220`) strictly to `model.export`, leaving `is_gpu_kind` and `train.*`/`eval.*`/`export.*`/containers unchanged.
- `supervisor/service.py`: in `start_detached` (`:224-239`), when `kind == model_export.KIND_MODEL_EXPORT`, skip `runner.prepare_run()`, `runner.write_credentials()`, and `runner.write_run_state()`, passing `argv=base_argv, run_dir=None` to `jobs.create_job(...)` (`jobs.py:388`; `worker.py` and `service.terminal_refs` already handle `run_dir=None`, zero orphan `exp-NNN` / bogus `summary.json`).
- `supervisor/worker.py`: gate **both** `_heal_plan()` call sites (`:630`, `:660`) strictly to `job.kind.startswith("train.")`, and skip auto-retry (`:652-689` / `_should_retry`) when `job.kind == "model.export"` so partial non-empty export dirs never trigger retry masking.
- `runtime/model_export_cli.py`: parse `<root> <project> --job-id <id> --format <fmt> [--adapter] [--quant] [--ollama-name] [--register]`, invoke `model_export.run_export_with_held_lock`, preserve non-retryable `FtwError.code`, and catch `EXIT_RUNTIME` (`9`) or unexpected exceptions to exit non-retryable `EXIT_EXPORT` (`8`).

- [ ] **Step 5: Harden `core/sweep.py`, update `core/jobs.py`, create `api/routes_export.py`, and mount in `api/app.py`**

- `core/sweep.py`: add `SWEEP_KEY_RE = re.compile(r"^[0-9a-f]{8}$")`, validate `key` + `assert_no_symlink_chain` in `load_summary`, add `list_sweeps` and `load_report`.
- `core/jobs.py`: add `"model_export:"` to `_EXACT_PROJECT_SCOPE_PREFIXES` (**NOT** `"llama_cpp:install"`).
- `api/routes_export.py`: implement all 9 endpoints with RFC 9457 Problem Details, `Idempotency-Key` (`llama_cpp:install` global, `model_export:{name}` per-project; `dry_run=true` exempt like `distill_plan` at `routes_projects.py:1103`), server-derived export destination under `artifacts/exports/<adapter>-<fmt>[-<quant>]`, single-file streaming `1 MiB` download (**explicitly excluding `cmd.json`**, allowlisting only manifest files minus `cmd.json`, `export_manifest.json`, and `Modelfile`; `assert_no_symlink_chain` on every segment before `.resolve()`; `X-Content-Type-Options: nosniff`, sanitized `Content-Disposition: attachment`, `Cache-Control: no-store`), disk-buffered `tempfile.TemporaryFile()` streaming ZIP (`export.is_excluded` plus `.env.*`, `*.pem`, `*.key`, `secrets.json`; `os.walk(proj_dir, followlinks=False)` pruning excluded dirs up front; close `TemporaryFile` on both build-error and client-disconnect `finally:` paths; `256 MiB`/`5000`-file caps, `64 KiB` chunks), G1–G6 `verify` (`verify.py:661` `copytree` inside `verify.py:7-10` trust boundary), and read-only `sweeps`.
- `api/app.py`: import & register `routes_export.build_router`.

- [ ] **Step 6: Run tests, lint, typecheck & fitness check**

Run: `uv run pytest tests/test_llama_cpp.py tests/test_model_export.py tests/test_api_export.py tests/test_lock.py tests/test_sweep.py tests/test_export.py tests/test_verify.py tests/test_cli_m12.py -q && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh`
Expected: PASS (exit 0; zero reverse imports, zero engine literals in `core/`).

- [ ] **Step 7: Commit**

```bash
git add src/ftflow/core/llama_cpp.py src/ftflow/core/model_export.py src/ftflow/core/runner.py src/ftflow/core/sweep.py src/ftflow/core/jobs.py src/ftflow/supervisor/service.py src/ftflow/supervisor/worker.py src/ftflow/runtime/model_export_cli.py src/ftflow/api/routes_export.py src/ftflow/api/app.py tests/test_llama_cpp.py tests/test_model_export.py tests/test_api_export.py
git commit -m "feat(export): 新增五族模板导出后台入口、f16清理、llama.cpp fail-closed安装与开发者验收ZIP接口"
```

---

### Task 4: Frontend Foundation (`m1e_helpers.ts`, `api.ts`, `Icons.tsx`, `styles.css`)

**Files:**
- Create: `web/src/lib/m1e_helpers.ts` (zero imports, erasable TS only)
- Modify: `web/src/lib/api.ts` (append M1-E types, fetchers, `streamPlaygroundCompare`, `downloadExportFile`, `downloadProjectArchive` — **do NOT touch** `errorText`, `streamJobLogs`, `streamJobEvents`)
- Modify: `web/src/components/Icons.tsx` (add minimal icons only if needed, e.g. `TerminalIcon` / `ShieldCheckIcon` / `ShuffleIcon` — zero `#hex`/`rgba?(`)
- Modify: `web/src/styles.css` (token-only styles appended at end — zero raw colors outside theme blocks)

**Interfaces:**
- Consumes: Task 1–3 REST & SSE response contracts.
- Produces:
  - `m1e_helpers.ts`: `metricDirectionMeta`, `formatJudgeScore`, `shuffleBlindOrder` (returns `{order, swapped}` without leaking labels prior to reveal), `parseBlindVoteExport`, `exportFormatLabel`, `quantOptionHint`, `templateFamilyBadge`, `formatBytes`, `sanitizeLocalCliArg`, `verifyCheckLabel`, `isArchiveAllowedHint`.
  - `api.ts`: `fetchAdapters`, `runEvaluation` (optional `maxNewTokens`), `planEvalJudge`, `runEvalJudge`, `startPlayground` (exposes `blocking_job` / adapter mismatch on `ApiError`), `streamPlaygroundCompare` (always `fetch`, never `EventSource`), `fetchPlaygroundTestSample`, `fetchLlamaCppStatus`, `installLlamaCpp`, `startModelExport`, `fetchModelExports`, `downloadExportFile` (auth `fetch` → Blob URL), `verifyProject`, `downloadProjectArchive` (auth `fetch` → Blob URL), `fetchSweeps`, `fetchSweepDetail`.

- [ ] **Step 1: Create zero-import `web/src/lib/m1e_helpers.ts`**

Pure functions only, strictly zero `import` / `export ... from`, no TS `enum` / parameter properties (Node 22 erasable-TS compatible).

- [ ] **Step 2: Append M1-E types and API helpers in `web/src/lib/api.ts`**

Reuse existing module-private `getJson`, `postJson`, `isSafeDownloadFilename`, and `parseContentDispositionFilename` directly inside `web/src/lib/api.ts` (alongside `authHeaders` and `ApiError`). Preserve `errorText`, `streamJobLogs`, `streamJobEvents`, `parseEvaluation`, `Reports` (incrementally parsing `evaluation_summary` and `evaluation_judge` as optional nullable fields).

- [ ] **Step 3: Add minimal icons (if needed) in `web/src/components/Icons.tsx` and token-only CSS in `web/src/styles.css`**

Use only `var(--...)` tokens in `styles.css` (zero `#hex`/`rgb()` outside theme blocks; preserve `.pill.lost` and z-index rules).

- [ ] **Step 4: Build & run existing web checks**

Run: `pnpm -C web build && node web/scripts/check_error_text.mjs && node web/scripts/check_chart.mjs && node web/scripts/check_sse_frames.mjs && node web/scripts/check_m1a_fixes.mjs && node web/scripts/check_m1b_onboarding.mjs && node web/scripts/check_m1c_data_selector.mjs && node web/scripts/check_m1d_monitoring.mjs`
Expected: PASS (exit 0).

- [ ] **Step 5: Commit**

```bash
git add web/src/lib/m1e_helpers.ts web/src/lib/api.ts web/src/components/Icons.tsx web/src/styles.css
git commit -m "feat(web): 新增 M1-E 纯辅助模块、评测/流式试聊/导出 API 客户端与令牌化样式"
```

---

### Task 5: Sibling UI Components & Surgical `DataReports` / `PlaygroundPanel` Integration

**Files:**
- Create: `web/src/components/EvalComparePanel.tsx`
- Modify: `web/src/components/DataReports.tsx` (mount `<EvalComparePanel>` inside `view="eval"`, **preserving line 148** `"请先在第 1 步完成「构建数据」"` and zero `any`)
- Create: `web/src/components/PlaygroundTurnView.tsx`
- Create: `web/src/components/PlaygroundSnippets.tsx`
- Modify: `web/src/components/PlaygroundPanel.tsx` (**preserving ALL `check_m1a_fixes.mjs:111-175` slice anchors verbatim!**)
- Create: `web/src/components/LlamaCppConfirmModal.tsx`
- Create: `web/src/components/ExportDeployPanel.tsx`
- Create: `web/src/components/DevExportCard.tsx`

**Interfaces:**
- Consumes: Task 4 `web/src/lib/api.ts` & `web/src/lib/m1e_helpers.ts`, `Icons.tsx`.
- Produces:
  - `<EvalComparePanel name token simpleMode evaluationSummary evaluationJudge onEvalStarted />`
  - `<PlaygroundPanel name token simpleMode onStatusChange onOpenLog? />` (adapter selector, explicit stop-and-switch on `409` mismatch, R6 `blocking_job` jump-to-log button, multi-turn isolated histories via `streamPlaygroundCompare`, blind A/B shuffle/reveal/vote toggle, test-sample button, JSON export incl. votes, `<PlaygroundSnippets>` copyable endpoint/`curl`/`python`)
  - `<ExportDeployPanel name token simpleMode onExportJobStarted? onOpenLog? />` (adapter picker, `merged`/`gguf`/`ollama` selector, quant `q4_k_m`/`q8_0`/`f16`, dry-run preview showing matched 5-family template + `f16` auto-cleanup note, `llama.cpp` status badge + `<LlamaCppConfirmModal>`, background job progress, export list with auth Blob single-file download excluding `cmd.json` & copyable local path / Ollama / LM Studio / Cherry Studio instructions, `git_ignored` status)
  - `<DevExportCard name token />` (`POST /verify` static vs `--standalone` G1–G6 table, `downloadProjectArchive` skeleton ZIP button, read-only `sweeps` list & `report.md` viewer, copyable CLI commands)

- [ ] **Step 1: Build `EvalComparePanel.tsx` and wire into `DataReports.tsx`**

Adapter dropdown (`fetchAdapters`), `max_new_tokens` selector (`128/256/512/1024`), metric direction cards (`loss`/`ppl` lower, `char_f1` higher), plain-Chinese summary, highlighted top improved/regressed samples (ranked by `char_f1` delta), two-step LLM Judge (`planEvalJudge` cost preview → explicit confirm modal → `runEvalJudge` with `max_samples <= 50` cap and `blind` toggle). Zero raw `#hex`/`rgba?(`/bare `✓`/`✗`/`any`/`window.confirm`. Keep `DataReports.tsx:148` verbatim.

- [ ] **Step 2: Build `PlaygroundTurnView.tsx`, `PlaygroundSnippets.tsx`, and enhance `PlaygroundPanel.tsx`**

In `PlaygroundPanel.tsx`, do **NOT** alter `clearPollTimer`, `pollUntilReady`, `refreshStatus`, `setPhase(...)` updater purity, `pollEpochRef`, `refreshEpochRef`, `phaseRef`, or `// 切换工程时清空历史与轮询并重新拉取状态。` marker. Add:
- Adapter selector (`exp-NNN`); on `409` mismatch, display inline confirmation button「停止并切换到目标版本」 (calls `stopPlayground` then `startPlayground`).
- R6 `409`/`17` `blocking_job` hint with shortcut button calling `onOpenLog(blockingJob.id)`.
- Multi-turn isolated `baseMessages` / `finetunedMessages` state sent to `streamPlaygroundCompare` (abortable via `AbortController`, resets on project switch).
- Blind A/B shuffle/reveal/vote toggle (`PlaygroundTurnView`), `fetchPlaygroundTestSample` button, JSON history export via Blob download, `<PlaygroundSnippets>` for copyable OpenAI-compatible `endpoint_url`/`curl`/`python`.

- [ ] **Step 3: Build `LlamaCppConfirmModal.tsx`, `ExportDeployPanel.tsx`, and `DevExportCard.tsx`**

- `LlamaCppConfirmModal.tsx`: shows pinned tag, platform key, SHA-256 verification state (if `download_available === false`, disables online install honestly and highlights `FTFLOW_LLAMA_CPP_DIR` offline guide!), never triggers unconfirmed download.
- `ExportDeployPanel.tsx`: full `merged`/`gguf`/`ollama` workflow with dry-run template preview, `f16` cleanup notice, auth Blob download button (zero bare `<a href>`), local path copy & Ollama/LM Studio/Cherry Studio setup snippets, `git check-ignore` badge.
- `DevExportCard.tsx`: G1–G6 verify trigger (`standalone: false | true`), auth Blob skeleton ZIP download (`downloadProjectArchive`), read-only sweeps table & markdown report view, copyable CLI commands.

- [ ] **Step 4: Build & run checks (verify M1-A/B/C/D anchors intact)**

Run: `pnpm -C web build && node web/scripts/check_error_text.mjs && node web/scripts/check_chart.mjs && node web/scripts/check_sse_frames.mjs && node web/scripts/check_m1a_fixes.mjs && node web/scripts/check_m1b_onboarding.mjs && node web/scripts/check_m1c_data_selector.mjs && node web/scripts/check_m1d_monitoring.mjs`
Expected: PASS (exit 0).

- [ ] **Step 5: Commit**

```bash
git add web/src/components/EvalComparePanel.tsx web/src/components/DataReports.tsx web/src/components/PlaygroundTurnView.tsx web/src/components/PlaygroundSnippets.tsx web/src/components/PlaygroundPanel.tsx web/src/components/LlamaCppConfirmModal.tsx web/src/components/ExportDeployPanel.tsx web/src/components/DevExportCard.tsx
git commit -m "feat(web): 新增评测对比/流式盲测对比/模型导出/开发者验收兄弟组件"
```

---

### Task 6: `App.tsx` Wiring, `check_m1b_onboarding.mjs:377` Update & `check_m1e_eval_export.mjs`

**Files:**
- Modify: `web/src/App.tsx:1631-1662,1915-1927,1936-1970,2084-2095`
- Modify: `web/scripts/check_m1b_onboarding.mjs:377`
- Create: `web/scripts/check_m1e_eval_export.mjs`

**Interfaces:**
- Consumes: Task 5 `<ExportDeployPanel>`, `<DevExportCard>`, `<PlaygroundPanel onOpenLog={handleOpenLog}>`, Task 4 `m1e_helpers.ts`, `api.ts`.
- Produces: Complete M1-E user workflow in `#step-4`, `#step-5`, simple-mode `<details className="card dev-tools">`, and developer mode; automated self-check suite `web/scripts/check_m1e_eval_export.mjs`.

- [ ] **Step 1: Wire `App.tsx`**

- **KEEP** `function renderExportStepCard(projectName: string, simpleMode: boolean)` verbatim signature (`check_m1d_monitoring.mjs:623`), replacing its placeholder body with `<ExportDeployPanel name={projectName} token={token} simpleMode={simpleMode} onExportJobStarted={handleEvalStarted} onOpenLog={handleOpenLog} />`. (Add a dedicated `handleExportJobStarted` if distinct toast text is desired, reusing `reloadJobs` + `handleOpenLog`.)
- Mount `<DevExportCard name={summary.name} token={token} />` inside simple-mode `<details className="card dev-tools">` (`:1936-1969`) AND in developer mode below `renderExportStepCard` (`:2090`).
- Pass `onOpenLog={handleOpenLog}` to `<PlaygroundPanel>` instances (`:1915`, `:2084`, `:2117`).
- Keep zero bare `✓`/`✗`, zero `any`, zero `window.confirm`, ordered 5 step titles.

- [ ] **Step 2: Update `web/scripts/check_m1b_onboarding.mjs:377` and create `web/scripts/check_m1e_eval_export.mjs`**

- `check_m1b_onboarding.mjs:377`: replace `assert.ok(appSrc.includes("M1-E"), ...)` with `assert.ok(appSrc.includes("<ExportDeployPanel"), "App.tsx 第 5 步应挂载 ExportDeployPanel 真实导出面板");`.
- `check_m1e_eval_export.mjs`: assert:
  - `m1e_helpers.ts` has zero `import` / `export ... from` and all pure helpers pass (`metricDirectionMeta`, `shuffleBlindOrder`, `formatBytes`, `exportFormatLabel`, `templateFamilyBadge`, `verifyCheckLabel`).
  - `App.tsx` keeps `function renderExportStepCard(` mounting `<ExportDeployPanel` and mounts `<DevExportCard`.
  - `DataReports.tsx` mounts `<EvalComparePanel` and keeps `"请先在第 1 步完成「构建数据」"`.
  - Recursive scan of `web/src/**/*.tsx` finds zero `#hex`, zero `rgba?(`, zero `any`, zero bare `<a href` downloads; `styles.css` outside theme blocks has zero raw colors.
  - `web/src/components/LlamaCppConfirmModal.tsx` disables online download when `!status.download_available` and surfaces `FTFLOW_LLAMA_CPP_DIR`.

- [ ] **Step 3: Run full backend + frontend gates**

Run:
```bash
pnpm -C web build
node web/scripts/check_error_text.mjs
node web/scripts/check_chart.mjs
node web/scripts/check_sse_frames.mjs
node web/scripts/check_m1a_fixes.mjs
node web/scripts/check_m1b_onboarding.mjs
node web/scripts/check_m1c_data_selector.mjs
node web/scripts/check_m1d_monitoring.mjs
node web/scripts/check_m1e_eval_export.mjs
uv run ruff check .
uv run mypy
bash scripts/fitness_check.sh
uv run pytest -q
```
Expected: All frontend checks, `build`, `ruff`, `mypy`, and `fitness_check.sh` exit `0`; `pytest` reports zero new failures (only the 2 pre-existing VM baseline failures on `ac6a64e`).

- [ ] **Step 4: Commit**

```bash
git add web/src/App.tsx web/scripts/check_m1b_onboarding.mjs web/scripts/check_m1e_eval_export.mjs
git commit -m "feat(web): 接线第5步导出面板与开发者验收卡片并补齐 check_m1e 自检"
```

---

## Final Fix Wave / Merge Note

- **`AGENTS.md §1.3` single final sync**: During the single final `AGENTS.md` sync before merge, add the HTTP `403` fail-closed `llama.cpp` status entry (empty `sha256` / `convert_script_sha256`, `verified=False`, online download returns `EXIT_PREFLIGHT=10` / HTTP `422`, offline fallback via `FTFLOW_LLAMA_CPP_DIR`), while keeping `AGENTS.md` strictly within `<= 400 lines / < 32,768 bytes`.

