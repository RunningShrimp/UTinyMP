# M1-A Critical Fixes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Clear all 7 blocking runtime and Web UI bugs (`REQ-FIX-001` through `REQ-FIX-007`) so QLoRA 4-bit eval/serve, offline ModelScope snapshot caching, recommendation writeback, CJK-aware profiling/filtering, container lifecycle/cache parity, actionable OOM recovery, and 5 Web UI defects are fixed before M1-B/C feature work begins.

**Architecture:** Harden each plane without breaking `AGENTS.md §3.1` dependency boundaries or adding control-plane dependencies: unify workspace cache constants in leaf `core/paths.py`, add a stdlib PEP 508 marker parser in `core/verify.py`, share precision/quantization/cache logic across `eval.py.tpl` and `serve/app.py.tpl`, close the `generator` ↔ `drift` round-trip, switch `profile.py` to CJK-aware estimation and distribution-derived `max_chars`, align container job kinds/`--name`/cache mounts across `adapters/container.py`, `core/runner.py`, `supervisor/`, and `deploy/remote.py`, make out-of-whitelist OOM recovery executable with atomic multi-field rollback, and fix 5 targeted Web UI bugs with a zero-dependency Node ESM self-check.

**Tech Stack:** Python 3.12 (`uv`, Pydantic v2, PyYAML, FastAPI, pytest, ruff, mypy), React 19 + TypeScript 5.9 + Vite 8.3 (`pnpm`), Node.js ESM check scripts, Podman, Dockerfiles (`python:3.12-slim`).

**Spec:** `docs/spec/prd-v1.0.md` (§6.2 `REQ-FIX-001~007`, §8.3 #10 `OQ-10`) · **ADR:** `docs/adr/0024-m1a-runtime-and-ui-hardening.md`

## Global Constraints

- Zero changes to `pyproject.toml`, `uv.lock`, `web/pnpm-lock.yaml`, and `src/ftflow/core/spec.py` (keep `tests/golden/project_schema.json` byte-identical).
- Zero `import accelerate` in `templates/project/eval.py.tpl` or `templates/project/serve/app.py.tpl`.
- Zero G3 absolute-path literals (even in comments) in `templates/project/` files.
- Keep `templates/project/requirements.txt.tpl` at exactly 3 segments (`# --- base: 数据管线 ---`, `# --- train ---`, `# --- serve ---`).
- Keep `.cache/train-venv` untouched in `src/ftflow/core/runner.py` and `src/ftflow/adapters/llamafactory.py`.
- Preserve `AGENTS.md §3.1` dependency rules (`bash scripts/fitness_check.sh` must exit 0 after every task).
- Run `uv run pytest -q`, `uv run ruff check .`, `uv run mypy`, `bash scripts/fitness_check.sh` (plus `pnpm -C web build` and `node web/scripts/check_*.mjs` for Task 7) before committing each task.
- Never use `git add -A`; commit explicit file paths per task.
- Do not fabricate GPU runtime verification: note `docker/ftflow-train-gpu.Dockerfile` build and `cuda:0` smoke remain pending on a CUDA 13 Linux host (`AGENTS.md §0.3`).

## Review Focus

1. **Malformed PEP 508 markers or non-`==` version specs in `requirements.txt`** (e.g., `bitsandbytes>=0.50; sys_platform == "linux"`, `bitsandbytes==0.51.0;`, trailing tokens) must fail G4 rather than pass silently or crash, and `_pinned_versions()` / `_engine_version()` must strip `; <marker>` before lock comparison. → Pinned in **Task 2** (`test_g4_validates_pep508_markers_and_strips_for_lock`).
2. **Mixed ModelScope `snapshots/` layouts** (older snapshot with `config.json` vs newer incomplete dir without `config.json`, plus bare `snapshots/master` without `config.json` used by `test_model_export.py` & `test_sweep.py`, plus direct `{hub/models,hub,models,""}/<Org>/<Name>/config.json`) must pick `config.json` snapshots first and fall back to newest subdir only when none have `config.json`. → Pinned in **Task 2** (`test_resolve_snapshot_prefers_config_json_with_fallback`).
3. **Legacy projects missing `scheduler` / `warmup_ratio` in `project.yaml`** must report zero false drift, while hand-editing `lr_scheduler_type` / `warmup_ratio` in `train/recipe.yaml` must surface in `drift.detect_drift()` and round-trip into `project.yaml` via `drift.resolve_code_wins()`. → Pinned in **Task 3** (`test_scheduler_warmup_no_legacy_drift_and_code_wins_roundtrip`).
4. **Local container training whose resolved snapshot lives outside `<workspace>/cache`** (e.g., `~/.cache/modelscope`) must NOT write a nonexistent host path into the container recipe; it must keep `project.model.id` instead. → Pinned in **Task 5** (`test_write_run_recipe_maps_cache_snapshot_or_keeps_model_id`).
5. **Empty legacy `recovery.json` approval record, multi-field rollback failure, and `HealDecisionRequest` fingerprint stability** — approving a record with `plan: []` and no `options` must fail closed (`EXIT_CONFIG`), a mid-patch recipe error during a multi-field option must restore `project.yaml` and all recipes verbatim, and `option_id=None` must keep `request_fingerprint` identical to `{"job_id": ..., "approved": ...}` (`tests/test_api_ops.py:303`). → Pinned in **Task 6** (`test_decide_approval_empty_legacy_fails_closed`, `test_apply_plan_multifield_rollback`, `test_heal_decision_option_id_fingerprint_compat`).

---

### Task 1: Unify Workspace Model Cache Constant (`REQ-FIX-007`)

**Files:**
- Modify: `src/ftflow/core/paths.py:11-24`
- Modify: `src/ftflow/core/workspace.py:20-29,91-98`
- Modify: `src/ftflow/core/models.py:23-25,65-69`
- Modify: `src/ftflow/core/doctor.py:27,38,232-271,342-356`
- Modify: `src/ftflow/cli/main.py:2380`
- Test: `tests/test_doctor.py:24-25,53,99-106,114,148` (and add non-workspace guard test)
- Test: `tests/test_cli_m12.py:316,367,383,391`

**Interfaces:**
- Produces: `WORKSPACE_CACHE_DIR: str = "cache"` in `src/ftflow/core/paths.py`.
- Consumes: `WORKSPACE_FILE` from `src/ftflow/core/paths.py`.

- [ ] **Step 1: Write failing tests**

Note: `init_workspace()` already creates `root / "cache"` (`src/ftflow/core/workspace.py:29`), whereas `agent/audit` stays absent after `init_workspace()`. Update:
- `tests/test_doctor.py`:
  - In `_make_workspace_missing_dirs` (lines 24–25): explicitly call `shutil.rmtree(root / WORKSPACE_CACHE_DIR)` and assert `not (root / WORKSPACE_CACHE_DIR).exists()` (keeping `not (root / "agent" / "audit").exists()`).
  - In `test_req_ux_004_apply_fixes_blocks_when_job_running_exits_17` (lines 99–106): explicitly call `shutil.rmtree(root / WORKSPACE_CACHE_DIR)` before `doctor.run_checks(root)` so `cache/` is genuinely missing alongside `agent/audit/`.
  - Update assertions on lines 53, 114, 148 to check `root / WORKSPACE_CACHE_DIR`.
- `tests/test_cli_m12.py`:
  - Explicitly call `shutil.rmtree(workspace / WORKSPACE_CACHE_DIR)` before line 316 so `cache/` is absent for the read-only, approval-gate (exit 6), and running-job guard (exit 17) checks, and update assertions on lines 316, 367, 383, 391 to `workspace / WORKSPACE_CACHE_DIR`.
- Add `test_model_cache_not_autofixable_outside_workspace` in `tests/test_doctor.py`:

```python
def test_model_cache_not_autofixable_outside_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty = tmp_path / "not-a-ws"
    empty.mkdir()
    monkeypatch.setattr(doctor.shutil, "which", lambda name: "/usr/bin/modelscope" if name == "modelscope" else None)
    monkeypatch.delenv(models.MODELSCOPE_CACHE_ENV, raising=False)
    checks = doctor.run_checks(empty)
    cache_check = next(c for c in checks if c.id == "model_cache")
    assert cache_check.ok is False
    assert cache_check.auto_fixable is False
    assert paths.WORKSPACE_CACHE_DIR == "cache"
```

- [ ] **Step 2: Run tests to verify failure**

Run: `uv run pytest tests/test_doctor.py tests/test_cli_m12.py -k "doctor or cache" -v`
Expected: FAIL (`ImportError: cannot import name 'WORKSPACE_CACHE_DIR'` or assertion mismatch on `.cache` vs `cache`).

- [ ] **Step 3: Add `WORKSPACE_CACHE_DIR = "cache"` and wire all 4 consumers**

- `src/ftflow/core/paths.py`: define `WORKSPACE_CACHE_DIR = "cache"` next to `WORKSPACE_FILE`.
- `src/ftflow/core/workspace.py`: import `WORKSPACE_CACHE_DIR`; use it in `WORKSPACE_DIRS` and `ftflow.yaml` `"cache": WORKSPACE_CACHE_DIR`.
- `src/ftflow/core/models.py`: import `WORKSPACE_CACHE_DIR`; return `project_dir.parent.parent / WORKSPACE_CACHE_DIR` in `platform_cache()`.
- `src/ftflow/core/doctor.py`: import `WORKSPACE_CACHE_DIR`; replace `".cache"` in `WHITELIST_WORKSPACE_DIRS`, `_check_model_cache()`, and `plan_fixes()`; in `_check_model_cache()`, set `auto_fixable=(root / WORKSPACE_FILE).is_file()` on the missing-workspace-cache branch (falling through to `auto_fixable=False` when not a workspace).
- `src/ftflow/cli/main.py`: use `WORKSPACE_CACHE_DIR` from `ftflow.core.paths` at line 2380.
- Do NOT touch `.cache/train-venv` in `src/ftflow/core/runner.py` or `src/ftflow/adapters/llamafactory.py`.

- [ ] **Step 4: Run tests and gates**

Run: `uv run pytest tests/test_doctor.py tests/test_cli_m12.py tests/test_workspace.py tests/test_pull.py tests/test_llamafactory.py tests/test_jobs.py -q && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh`
Expected: all PASS, exit 0.

- [ ] **Step 5: Commit**

```bash
git add src/ftflow/core/paths.py src/ftflow/core/workspace.py src/ftflow/core/models.py src/ftflow/core/doctor.py src/ftflow/cli/main.py tests/test_doctor.py tests/test_cli_m12.py
git commit -m "fix(doctor,paths): 统一工作区模型缓存目录常量为 cache 并保护非工作区自愈"
```

---

### Task 2: G4 PEP 508 Markers, GPU Dockerfile, Auto-Precision/4-bit & Unified Cache (`REQ-FIX-001`, `REQ-FIX-002`)

**Files:**
- Modify: `src/ftflow/core/verify.py:51,282-330`
- Modify: `src/ftflow/core/generator.py:252-256`
- Modify: `templates/project/requirements.txt.tpl:9-15`
- Modify: `docker/ftflow-train-gpu.Dockerfile:8-15`
- Modify: `src/ftflow/core/models.py:55-96`
- Modify: `templates/project/eval.py.tpl:63-78,213-269`
- Modify: `templates/project/serve/app.py.tpl:256-308`
- Test: `tests/test_verify.py`
- Test: `tests/test_eval.py`
- Test: `tests/test_pull.py`

**Interfaces:**
- Produces:
  - `verify._split_marker(line: str) -> tuple[str, str | None]` and `verify._valid_marker(marker: str) -> bool` (pure stdlib, no `packaging` import).
  - `models._newest_snapshot(snapshots: Path) -> Path | None` preferring subdirs containing `config.json`, falling back to newest subdir in `snapshots/`.
  - Intentional G1 standalone duplication (explicit exception to `AGENTS.md §4 #8`: generated projects cannot import `ftflow`) in both `templates/project/eval.py.tpl` and `templates/project/serve/app.py.tpl`: `_resolve_model_path(model_id: str) -> str`, `_select_dtype(device: str, recipe: dict) -> Any`, `_load_quant_config(device: str, recipe: dict, compute_dtype: Any) -> Any | None`.
- Consumes: `WORKSPACE_CACHE_DIR` from Task 1 (in `models.py`).

- [ ] **Step 1: Write failing tests**

Add these tests:
1. In `tests/test_verify.py`:
   - `test_g4_validates_pep508_markers_and_strips_for_lock`: verifies `bitsandbytes==0.51.0; sys_platform == "linux"` and `("linux" in sys_platform and python_version >= "3.11")` pass G4; verifies `bitsandbytes>=0.50; sys_platform == "linux"`, `bitsandbytes==0.51.0;`, `bitsandbytes==0.51.0; os_name == "posix" bogus`, `bitsandbytes==0.51.0; sys_platform === "linux" and` fail G4; verifies prose comments (`# 依赖按段分组...`) are NOT flagged while `# bitsandbytes==0.51.0; sys_platform == "linux"` IS flagged as `"依赖被注释掉，视为未钉死"`; verifies `llamafactory==0.9.5; sys_platform == "linux"` matches `ftflow.lock` `engine.version: "0.9.5"`; verifies `requirements.txt` has exactly 3 segments and includes `bitsandbytes==0.51.0; sys_platform == "linux"` under `# --- train ---`.
2. In `tests/test_pull.py`:
   - `test_resolve_snapshot_prefers_config_json_with_fallback`: older `snapshots/rev-a` with `config.json` beats newer `snapshots/rev-b` without `config.json`; when no snapshot dir has `config.json` (like `test_model_export.py:153` & `test_sweep.py:224`), returns newest subdir.
3. In `tests/test_eval.py`:
   - `test_eval_and_serve_precision_4bit_and_workspace_cache`: iterate over **both** `(eval_mod, serve_mod)` on every branch below (preventing G1 duplication drift):
     - Workspace cache `<ws>/cache/models/Org--Name/snapshots/<rev>/config.json` resolves ahead of `$MODELSCOPE_CACHE` and `~/.cache/modelscope`; direct `{hub/models,hub,models,""}/<Org>/<Name>/config.json` still resolves;
     - CUDA + `quantization_bit: 4` + stubbed `bitsandbytes` spec & `BitsAndBytesConfig` passes `dtype=compute_dtype`, `quantization_config`, and `device_map={"": 0}` to `AutoModelForCausalLM.from_pretrained(...)` and calls `.to()` zero times on base and `PeftModel`;
     - CUDA + `quantization_bit: 4` without `bitsandbytes` prints stderr warning and falls back to `bf16`/`fp16` via `dtype=`;
     - CUDA without `bf16`/`fp16` uses `is_bf16_supported()`;
     - MPS never enables 4-bit (uses recipe `bf16`/`fp16` else `float16` via `dtype=`);
     - CPU uses `float32` via `dtype=` and never enables 4-bit;
     - `eval.py` skips loading an empty adapter dir lacking `adapter_config.json`;
     - Neither generated script contains `import accelerate`, `torch_dtype=`, or G3 absolute-path literals (including comments).

- [ ] **Step 2: Run tests to verify failure**

Run: `uv run pytest tests/test_verify.py tests/test_eval.py tests/test_pull.py -v`
Expected: FAIL on new tests.

- [ ] **Step 3: Implement Task 2 changes**

- `src/ftflow/core/verify.py`:
  - Add stdlib `_split_marker()` and recursive-descent `_valid_marker()` supporting parentheses, `and`/`or`, operators (`==`, `!=`, `<`, `<=`, `>`, `>=`, `===`, `~=`, `in`, `not in`), PEP 508 variable names, and single/double quoted strings.
  - Validate `<spec>` against `PINNED` and optional `<marker>` with `_valid_marker()`.
  - On `#` comment lines (`verify.py:303-307`), flag `"依赖被注释掉，视为未钉死"` **only** when the comment body itself parses as a valid pinned `name==ver[; marker]` requirement — never flag prose comments.
  - Strip `; <marker>` (and whitespace) in `_pinned_versions()`.
- `src/ftflow/core/generator.py`: update `_engine_version()` regex to stop before `;`, whitespace, or `#` (`rf"^{re.escape(package)}==([^\s;#]+)"`).
- `templates/project/requirements.txt.tpl`: under `# --- train ---`, add `bitsandbytes==0.51.0; sys_platform == "linux"` (keep exactly 3 segments).
- `docker/ftflow-train-gpu.Dockerfile`: add pinned `bitsandbytes==0.51.0`, `liger-kernel==0.8.6`, and `flash-attn==2.8.3` (`--no-build-isolation`), with an explicit comment stating `python:3.12-slim` lacks `nvcc`/`g++`/`ninja` and CUDA headers, so if PyPI has no matching prebuilt wheel for Python 3.12 + PyTorch 2.15 + CUDA 13 on the target host, use a SHA-256-verified prebuilt wheel, a multi-stage `nvcc`/`g++`/`ninja` builder, or PyTorch default `sdpa` fallback rather than letting Docker builds hard-fail unexpectedly.
- `src/ftflow/core/models.py`: update `_newest_snapshot()` to prefer subdirs containing `config.json` (max by `_mtime`), falling back to max subdir by `_mtime`.
- `templates/project/eval.py.tpl` & `templates/project/serve/app.py.tpl` (intentional G1 duplication; keep both strictly aligned):
  - Update `_resolve_model_path()` to check local dir → `ROOT.parent.parent / "cache"` (when `ROOT.parent.name == "projects"`) → `$MODELSCOPE_CACHE` → `~/.cache/modelscope`, supporting both `models/<Org--Name>/snapshots/<newest>` (preferring `config.json`, falling back to newest subdir) and direct `{hub/models,hub,models,""}/<Org>/<Name>/config.json`.
  - Add `_select_dtype()` and `_load_quant_config()` using `getattr(torch, ...)` and `importlib.util.find_spec("bitsandbytes")` + lazy `from transformers import BitsAndBytesConfig` (no `import accelerate`, no G3 paths even in comments).
  - Always pass `dtype=compute_dtype` (for `transformers==5.6.0`, never `torch_dtype=`); when 4-bit active, pass `quantization_config=...`, `device_map={"": 0}`, and skip `.to(device)` on both base and `PeftModel`.
  - In `eval.py.tpl:249`, guard `if adapter.is_dir() and (adapter / "adapter_config.json").is_file():` before calling `PeftModel.from_pretrained`.

- [ ] **Step 4: Run tests and gates**

Run: `uv run pytest tests/test_verify.py tests/test_eval.py tests/test_pull.py tests/test_model_export.py tests/test_sweep.py -q && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh`
Expected: all PASS, exit 0.

- [ ] **Step 5: Commit**

```bash
git add src/ftflow/core/verify.py src/ftflow/core/generator.py src/ftflow/core/models.py templates/project/requirements.txt.tpl docker/ftflow-train-gpu.Dockerfile templates/project/eval.py.tpl templates/project/serve/app.py.tpl tests/test_verify.py tests/test_eval.py tests/test_pull.py
git commit -m "fix(verify,eval,serve,docker): 支持 PEP 508 标记、统一模型缓存并补齐自动精度与 4-bit 加载"
```

---

### Task 3: Recommendation Writeback & Drift Round-Trip (`REQ-FIX-003` Backend)

**Files:**
- Modify: `src/ftflow/core/generator.py:58-66,164-219,719-836`
- Test: `tests/test_generator.py`
- Test: `tests/test_api_recommend.py`
- Test: `tests/test_drift.py`

**Interfaces:**
- Produces:
  - `generator.SPEC_PARAM_MAP` extended with `"/training/hyperparameters/scheduler": "lr_scheduler_type"` and `"/training/hyperparameters/warmup_ratio": "warmup_ratio"`.
  - `generator.apply_recommendation()` writing `model` via `{**project.model.model_dump(), "id": choice.model}`, `scheduler`, and `warmup_ratio`, and emitting their diffs in `spec_diff.changes`.
- Consumes: `Choice.model`, `Choice.hyperparams.scheduler`, `Choice.hyperparams.warmup_ratio` from `src/ftflow/core/selector.py`.
- Constraint: `src/ftflow/core/spec.py` and `tests/golden/project_schema.json` remain untouched.

- [ ] **Step 1: Write failing tests**

- In `tests/test_generator.py`: extend `test_apply_recommendation_diff_and_keeps_user_keys` (or add `test_apply_recommendation_writes_model_scheduler_warmup`) asserting `model.id == choice.model`, `model.source` preserved, `hyperparameters["scheduler"] == choice.hyperparams.scheduler`, `hyperparameters["warmup_ratio"] == choice.hyperparams.warmup_ratio`, all 3 JSON Pointers appear in `diff["changes"]`, clean recipes render `lr_scheduler_type` and `warmup_ratio`, and replaying is idempotent (`changes == []`).
- In `tests/test_api_recommend.py`: assert `POST /api/projects/demo/recommend/apply` sets `raw["model"]["id"] == "Qwen/Qwen3-4B"`, `scheduler == "cosine"`, `warmup_ratio == 0.03`, and keeps `model.source`.
- In `tests/test_drift.py`: add `test_scheduler_warmup_no_legacy_drift_and_code_wins_roundtrip` asserting a fresh project without `scheduler`/`warmup_ratio` reports zero drift; after setting them via `apply_recommendation`, `detect_drift` is clean; after hand-editing `lr_scheduler_type: linear` and `warmup_ratio: 0.1` in both recipes, `detect_drift` reports both pointers and `resolve_code_wins` migrates both back to `project.yaml` and returns recipes to `GENERATED_CLEAN`.

- [ ] **Step 2: Run tests to verify failure**

Run: `uv run pytest tests/test_generator.py tests/test_api_recommend.py tests/test_drift.py -v`
Expected: FAIL on missing `model.id`, `scheduler`, `warmup_ratio` writeback and recipe mappings.

- [ ] **Step 3: Implement Task 3 changes in `src/ftflow/core/generator.py`**

- Add `"/training/hyperparameters/scheduler": "lr_scheduler_type"` and `"/training/hyperparameters/warmup_ratio": "warmup_ratio"` to `SPEC_PARAM_MAP`.
- In `_recipe_values()`: emit `lr_scheduler_type: ...` only if `"scheduler"` in `hyper` (and not `None`), and `warmup_ratio: ...` only if `"warmup_ratio"` in `hyper` (and not `None`).
- Update the stale docstring at `src/ftflow/core/generator.py:727` (`model.id 不写...`) to document that `model.id` is written while preserving `model.source` and sibling fields.
- In `apply_recommendation()`: append `_change("/model/id", project.model.id, choice.model)`, include `"scheduler": hyper.scheduler` and `"warmup_ratio": hyper.warmup_ratio` in `recommended_hyper`, and patch `"model": {**project.model.model_dump(), "id": choice.model}` alongside `"training"`.

- [ ] **Step 4: Run tests and gates**

Run: `uv run pytest tests/test_generator.py tests/test_api_recommend.py tests/test_drift.py tests/test_spec.py -q && git diff tests/golden/project_schema.json && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh`
Expected: all PASS, `project_schema.json` diff empty, exit 0.

- [ ] **Step 5: Commit**

```bash
git add src/ftflow/core/generator.py tests/test_generator.py tests/test_api_recommend.py tests/test_drift.py
git commit -m "fix(generator,drift): 补齐推荐写回 model.id/scheduler/warmup_ratio 与配方双向漂移映射"
```

---

### Task 4: CJK-Aware Token Estimation & Distribution Length Filter (`REQ-FIX-004`)

**Files:**
- Modify: `src/ftflow/core/profile.py:31-41,92-95,199-225`
- Modify: `src/ftflow/agent/proposals.py:205-217`
- Modify: `templates/project/build_data.py.tpl:260-269`
- Test: `tests/test_agent.py:44,52` (update `TOKEN_METHOD` expectation and add CJK/long-row tests)
- Test: `tests/test_build_data_split.py`

**Interfaces:**
- Produces:
  - `profile.TOKEN_METHOD = "cjk-aware (estimate)"`
  - `profile.CJK_CHARS_PER_TOKEN = 1.5`, `profile.ASCII_CHARS_PER_TOKEN = 4.0`
  - `profile.DEFAULT_MAX_CHARS_FLOOR = 8192`, `profile.MAX_CHARS_P99_FACTOR = 1.5`
  - `profile._token_estimate(text: str) -> int` computing `math.ceil(cjk / 1.5 + other / 4.0)` (`0` for empty string).
  - `quality_filter(rows: list[dict], params: dict) -> list[dict]` enforcing `max_chars` only when explicitly present, non-`bool`, and positive (`> 0`).

- [ ] **Step 1: Write failing tests**

- In `tests/test_agent.py`: update lines 44 & 52 to `"cjk-aware (estimate)"`; add `test_profile_cjk_token_estimate_and_distribution_max_chars` checking:
  - Pure Chinese text of 150 chars estimates `100` tokens (`math.ceil(150 / 1.5)`), pure ASCII of 160 chars estimates `40` tokens; mixed string matches `math.ceil(cjk / 1.5 + other / 4.0)`; empty string gives `0`;
  - Rows of length 3000 chars report `quality["max_chars"] == 8192` and `long_rows == 0`;
  - A dataset whose `p99_chars == 7000` reports `quality["max_chars"] == math.ceil(7000 * 1.5) == 10500` (positive `int`);
  - `proposals._candidate_steps()` omits `max_chars` from `quality_filter.params` when `quality.get("max_chars")` is `None`, `bool`, or `<= 0` rather than defaulting to `2048`.
- In `tests/test_build_data_split.py`: add `test_quality_filter_respects_explicit_max_chars_only` asserting a 3000-char row is kept when `max_chars` is omitted, `None`, `True`, `False`, `0`, or `-1`, and filtered out when `max_chars=2048` is explicitly set.

- [ ] **Step 2: Run tests to verify failure**

Run: `uv run pytest tests/test_agent.py tests/test_build_data_split.py -v`
Expected: FAIL on token method, CJK estimate, `max_chars`, and `quality_filter`.

- [ ] **Step 3: Implement Task 4 changes**

- `src/ftflow/core/profile.py`:
  - Remove dead constants `CHARS_PER_TOKEN` (line 32) and `MAX_CHARS` (line 41).
  - Add `CJK_CHARS_PER_TOKEN = 1.5`, `ASCII_CHARS_PER_TOKEN = 4.0`, `DEFAULT_MAX_CHARS_FLOOR = 8192`, `MAX_CHARS_P99_FACTOR = 1.5`; set `TOKEN_METHOD = "cjk-aware (estimate)"`.
  - Rewrite `_token_estimate()` using CJK Unicode codepoint ranges (`\u3400-\u4dbf`, `\u4e00-\u9fff`, `\uf900-\ufaff`, `\u3000-\u303f`, `\uff00-\uffef`).
  - Update `_quality()` to compute `sizes` first, derive `max_chars = max(DEFAULT_MAX_CHARS_FLOOR, math.ceil(_percentile(sorted(sizes), 0.99) * MAX_CHARS_P99_FACTOR))`, and count `long_rows` against it (keep `MIN_CHARS = 4`).
- `src/ftflow/agent/proposals.py`: in `_candidate_steps()`, construct `quality_filter` params with `"min_chars": int(quality.get("min_chars", 4))`, and only include `"max_chars": int(raw_max)` when `raw_max is not None and not isinstance(raw_max, bool) and int(raw_max) > 0`.
- `templates/project/build_data.py.tpl`: in `quality_filter()`, parse `raw_max = params.get("max_chars")`; compute `max_chars = int(raw_max) if raw_max is not None and not isinstance(raw_max, bool) and int(raw_max) > 0 else None`; filter `size >= min_chars and (max_chars is None or size <= max_chars)`.

- [ ] **Step 4: Run tests and gates**

Run: `uv run pytest tests/test_agent.py tests/test_build_data_split.py tests/test_agent_apply.py tests/test_data_version.py -q && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh`
Expected: all PASS, exit 0.

- [ ] **Step 5: Commit**

```bash
git add src/ftflow/core/profile.py src/ftflow/agent/proposals.py templates/project/build_data.py.tpl tests/test_agent.py tests/test_build_data_split.py
git commit -m "fix(profile,build_data): 改用中英文感知 token 估算与分布驱动长度过滤阈值"
```

---

### Task 5: Container Execution Parity (`--name`, `KIND_TRAIN_CONTAINER`, Cache Mount & Mapping) (`REQ-FIX-005`)

**Files:**
- Modify: `src/ftflow/adapters/container.py:185-203`
- Modify: `src/ftflow/core/runner.py:38-40,138-146,234-243,338-355,414-476,571-598,1130-1155`
- Modify: `src/ftflow/supervisor/worker.py:63-79`
- Modify: `src/ftflow/supervisor/service.py:213-225`
- Modify: `src/ftflow/deploy/remote.py:1246-1272`
- Test: `tests/test_runtime_mode.py`
- Test: `tests/test_remote.py`

**Interfaces:**
- Produces (keeping all functions `<= 5` params per `AGENTS.md §4 #2`):
  - `ContainerTrainOptions(model_source: str = "", cache_dir: Path | None = None, name: str | None = None)` frozen dataclass in `src/ftflow/adapters/container.py`.
  - `container.train_command(project_dir: Path, recipe_path: Path, image: str = IMAGE, gpu: str = "", *, options: ContainerTrainOptions | None = None) -> list[str]` (positional compatible).
  - `runner.KIND_TRAIN_CONTAINER = f"train.{llamafactory.KIND}.container"`.
  - `runner.RunOptions` extended with `job_id: str | None = None` (`prepare_run()` remains 5 params).
- Consumes: `models.platform_cache`, `models.resolve_snapshot`, `container.hub_env`, `runner.container_name`.

- [ ] **Step 1: Write failing tests**

- In `tests/test_runtime_mode.py`:
  - Update `test_container_mode_builds_podman_argv` to assert `kind == runner.KIND_TRAIN_CONTAINER`, cache mount `-v <ws>/cache:/cache`, `MODELSCOPE_CACHE=/cache`, `HF_HOME=/cache/hf`, and `USE_MODELSCOPE_HUB=1` (for `model_source="modelscope"`).
  - Add `test_container_train_command_options_and_name`: verifies `ContainerTrainOptions(model_source="modelscope", cache_dir=ws_cache, name="ftflow-job-1")` places `["--name", "ftflow-job-1"]` right after `"run"`, mounts `cache_dir` to `/cache`, sets `MODELSCOPE_CACHE=/cache` & `HF_HOME=/cache/hf`, and preserves positional-only compatibility.
  - Add `test_prepare_run_and_execute_preserve_container_name`: verifies `prepare_run(..., options=runner.RunOptions(job_id="job-123"))` emits `["--name", "ftflow-job-123"]` without being overwritten; verifies `describe_for_kind(project, runner.KIND_TRAIN_CONTAINER)` returns `KIND_TRAIN_CONTAINER`; verifies `worker._argv` checks `endswith(".container")` before `startswith("train.")`, uses `project_dir / job.run_dir / "recipe.yaml"` when present (falling back to `llamafactory.recipe_path(project_dir)`), and does NOT call `llamafactory.train_argv` or `build_data.py`.
  - Add `test_write_run_recipe_maps_cache_snapshot_or_keeps_model_id`: when `settings.mode == "container"` and snapshot is under `<ws>/cache/models/.../snapshots/master`, recipe `model_name_or_path` becomes `/cache/models/.../snapshots/master`; when snapshot is outside `<ws>/cache` (e.g. `~/.cache/modelscope`) OR when `cache_dir is None`, recipe keeps `project.model.id` (never crashes calling `relative_to(None)`).
- In `tests/test_remote.py`:
  - Extend `test_container_train_argv_mounts_the_remote_run_dir` to assert `"--name"` and `f"ftflow-{job_id}"` immediately follow `"run"` (and existing `MODELSCOPE_CACHE=/cache/modelscope` assertion remains green).

- [ ] **Step 2: Run tests to verify failure**

Run: `uv run pytest tests/test_runtime_mode.py tests/test_remote.py -v`
Expected: FAIL on `ContainerTrainOptions`, `KIND_TRAIN_CONTAINER`, `--name`, cache mount, and recipe path mapping.

- [ ] **Step 3: Implement Task 5 changes**

- `src/ftflow/adapters/container.py`: add frozen dataclass `ContainerTrainOptions`; update `train_command(project_dir, recipe_path, image=IMAGE, gpu="", *, options=None)`. Insert `["--name", opts.name]` right after `"run"` when set; append `["-v", f"{opts.cache_dir}:/cache", "-e", "MODELSCOPE_CACHE=/cache", "-e", "HF_HOME=/cache/hf"]` when set; append `*hub_env(opts.model_source)`.
- `src/ftflow/core/runner.py`:
  - Add `KIND_TRAIN_CONTAINER = f"train.{llamafactory.KIND}.container"` (and `TIMEOUT_BY_KIND[KIND_TRAIN_CONTAINER] = None`).
  - Add `job_id: str | None = None` to `RunOptions`.
  - `describe_train()` returns `KIND_TRAIN_CONTAINER` when `settings.mode == "container"`, passing `options=container.ContainerTrainOptions(model_source=settings.model_source, cache_dir=models.platform_cache(project_dir))`.
  - `describe_for_kind()` handles `KIND_TRAIN_CONTAINER` → `describe_train(project_dir)`.
  - `write_run_recipe()` accepts `container_cache_dir: Path | None = None` (or `in_container: bool = False`): in container mode, if `container_cache_dir is None`, keep `project.model.id` (do NOT call `snapshot.relative_to(None)`); if `snapshot` is inside `container_cache_dir`, map to `f"/cache/{snapshot.relative_to(container_cache_dir).as_posix()}"`, else keep `project.model.id`.
  - `_train_argv()` reads `opts.job_id` (4 params total) and passes `ContainerTrainOptions(model_source=settings.model_source, cache_dir=models.platform_cache(project_dir), name=container_name(job_id) if job_id else None)`.
  - `prepare_run()` remains 5 params and passes `opts` to `write_run_recipe()` and `_train_argv()`; `execute()` generates `job_id` before `prepare_run()` and sets `dataclasses.replace(options or RunOptions(), job_id=job_id)`.
- `src/ftflow/supervisor/service.py`: in `start_detached()`, pass `options=dataclasses.replace(options or runner.RunOptions(), job_id=job_id)` to `runner.prepare_run(...)`.
- `src/ftflow/supervisor/worker.py`: in `_argv()`, check `if job.kind.endswith(".container"):` BEFORE `if job.kind.startswith("train."):`. Inside the `.container` branch, if `job.kind == runner.KIND_TRAIN_CONTAINER`, resolve `candidate = (project_dir / job.run_dir / "recipe.yaml") if job.run_dir else None`, choose `recipe = candidate if (candidate is not None and candidate.is_file()) else llamafactory.recipe_path(project_dir)`, and call `container.train_command(project_dir, recipe, settings.image_ref(), settings.gpu, options=container.ContainerTrainOptions(model_source=settings.model_source, cache_dir=models.platform_cache(project_dir), name=runner.container_name(job.id)))`; otherwise call `container.build_command(...)`.
- `src/ftflow/deploy/remote.py`: import `runner` from `ftflow.core` (valid `deploy -> core` direction per `AGENTS.md §3.1`); insert `"--name", runner.container_name(job_id)` right after `"run"` in `container_train_argv()`.

- [ ] **Step 4: Run tests and gates**

Run: `uv run pytest tests/test_runtime_mode.py tests/test_remote.py tests/test_container.py tests/test_dispatch.py tests/test_supervisor_lifecycle.py -q && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh`
Expected: all PASS, exit 0.

- [ ] **Step 5: Commit**

```bash
git add src/ftflow/adapters/container.py src/ftflow/core/runner.py src/ftflow/supervisor/worker.py src/ftflow/supervisor/service.py src/ftflow/deploy/remote.py tests/test_runtime_mode.py tests/test_remote.py
git commit -m "fix(container,runner,remote): 统一容器任务标记 KIND_TRAIN_CONTAINER、补齐 --name 与模型缓存挂载"
```

---

### Task 6: OOM Window, Structured `error.json` & Executable Out-of-Whitelist Recovery (`REQ-FIX-006`)

**Files:**
- Modify: `src/ftflow/supervisor/recovery.py:46-56,72-165,193-297,323-352,445-503`
- Modify: `src/ftflow/supervisor/monitor/evaluator.py:117-124`
- Modify: `src/ftflow/supervisor/worker.py:216-225,318-364`
- Modify: `src/ftflow/api/routes_ops.py:46-51,129-165`
- Test: `tests/test_recovery.py`
- Test: `tests/test_api_ops.py`

**Interfaces:**
- Produces (keeping all functions `<= 5` params and `<= 50` lines per `AGENTS.md §4 #2`):
  - `recovery.LOG_TAIL_LINES = 120`; `"cublas_status_alloc_failed"` in `recovery.OOM_PATTERNS`.
  - `recovery.detect_oom_from_error_report(run_dir: Path | None) -> list[str]`.
  - `recovery.Fix(field: str, before: int | float | str, after: int | float | str, reason: str)`.
  - `recovery.RecoveryOption(id: str, label: str, description: str, fixes: tuple[Fix, ...], requires_new_run: bool = True)`.
  - `recovery.ApprovalDecision(approved: bool, actor: str = "human", option_id: str | None = None)`.
  - `recovery.Plan(..., options: tuple[RecoveryOption, ...] = ())`.
  - `recovery.plan_fix(hyper: dict[str, Any], options: dict[str, Any], evidence: list[str], *, step_context: dict[str, Any] | None = None) -> Plan` (delegates option building to `_out_of_whitelist_options()`).
  - `recovery.decide_approval(run_dir: Path | None, project_dir: Path, job_id: str, decision: ApprovalDecision) -> dict[str, Any]` (4 params; update both repo callers: `routes_ops.py:154` and `tests/test_recovery.py:202`).
  - `HealApprovalSignal.options: list[dict[str, Any]] = Field(default_factory=list)`.
  - `HealDecisionRequest.option_id: str | None = None`.
- Consumes: `generator.recipe_method`, `generator.SPEC_PARAM_MAP`, `llamafactory.diagnose`.

- [ ] **Step 1: Write failing tests**

- In `tests/test_recovery.py`:
  - Update line 202 call site to `recovery.decide_approval(run_dir, project, "job-heal-fail", recovery.ApprovalDecision(approved=True))`.
  - Update `test_plan_fix_requires_approval_when_whitelist_exhausted` (assert `plan.requires_approval is True`, `len(plan.options) >= 1`, `len(plan.fixes) >= 1`, `plan.fixes == plan.options[0].fixes`) and `test_worker_stops_for_approval_when_whitelist_exhausted` (assert `sig["plan"]` non-empty and `sig["options"]` non-empty).
  - Add `test_detect_oom_window_120_cublas_and_error_json`: OOM at line -25 of log detected; `"CUBLAS_STATUS_ALLOC_FAILED"` detected; fresh failure detected via `llamafactory.diagnose(tail)` inside `_heal_plan()` even before `error.json` exists; pre-existing/remote-collected `error.json` with `code: "OOM"` detected even if log tail lacks keywords.
  - Add `test_plan_fix_ranked_out_of_whitelist_options`: verify ordering for `full` → `lora`, `lora` → `qlora`, `lora.rank/alpha` halving down to `rank=4`, `bf16` → `fp16`, and `cutoff_len` `256` → `128` (always non-empty even at `qlora + fp16 + rank=4 + cutoff=256`; explicitly allowed as approved out-of-whitelist override even though `MIN_CUTOFF_LEN = 256` is the auto-heal floor).
  - Add `test_decide_approval_empty_legacy_and_bad_types_fail_closed`: historical `recovery.json` with `plan: []` and no `options`, or `batch_size.after = True` / `"bad"`, raises `FtwError` with `EXIT_CONFIG` and keeps record pending (no `heal_approved`).
  - Add `test_apply_plan_multifield_and_rollback`:
    - `precision` (`bf16 -> fp16`): removes `bf16: true`, inserts `fp16: true` in recipes (mutually exclusive) and updates `project.yaml`;
    - `method` (`full -> lora`): inserts `lora_rank`, `lora_alpha`, AND `lora_target: all` in recipes and populates `raw["training"]["steps"][0]["lora"]` in `project.yaml`;
    - Injecting a recipe validation failure during multi-field patch restores `project.yaml` and all recipes verbatim.
- In `tests/test_api_ops.py`:
  - Add `test_heal_decision_option_id_fingerprint_compat`: verify `POST .../heal/decision` with `{"approved": True}` (no `option_id`) uses the exact fingerprint `jobs.request_fingerprint({"job_id": JOB_ID, "approved": True})`, and passing `option_id` selects the corresponding option in `recovery.json` (unknown `option_id` → 422).

- [ ] **Step 2: Run tests to verify failure**

Run: `uv run pytest tests/test_recovery.py tests/test_api_ops.py tests/test_monitor.py -v`
Expected: FAIL on new assertions.

- [ ] **Step 3: Implement Task 6 changes**

- `src/ftflow/supervisor/recovery.py`:
  - Set `LOG_TAIL_LINES = 120`, add `"cublas_status_alloc_failed"` to `OOM_PATTERNS`, add `detect_oom_from_error_report(run_dir)`.
  - Widen `Fix.before` / `Fix.after` to `int | float | str` (keep `RECIPE_KEYS` as the 3 whitelist keys).
  - Add `RecoveryOption` and `ApprovalDecision` dataclasses and `options: tuple[RecoveryOption, ...] = ()` on `Plan`.
  - Extract `_out_of_whitelist_options(cutoff: int, step_context: dict[str, Any] | None) -> tuple[RecoveryOption, ...]` so `plan_fix()` stays `<= 50` lines: rank `method` (`full→lora` / `lora→qlora`), `lora.rank`/`alpha` halving (`rank >= 4`, `alpha >= 8`), `precision` (`bf16→fp16`), and `cutoff_len` (`256→128`; note in comment that `MIN_CUTOFF_LEN = 256` applies only to auto-heal). Set `Plan.fixes = options[0].fixes`.
  - Remove `int(...)` casts in `decide_approval()` (`recovery.py:479-480`) and validate per-field types explicitly (reject `bool` for numeric fields, reject non-`str` for `method`/`precision`, reject unknown `option_id` or empty final `fixes` with `FtwError(..., code=EXIT_CONFIG)`).
  - Update `_apply_to_spec()`, `_recipe_values()`, `_patch_recipe_text()`, `_assert_recipe_values()`, and `_patch_recipes()`:
    - `precision` (`bf16 -> fp16`): **remove** `bf16: true` and **insert** `fp16: true` (mutually exclusive).
    - `method` (`full -> lora`): **insert** `lora_rank`, `lora_alpha`, AND `lora_target: all` in recipes, and populate `raw["training"]["steps"][0]["lora"]` in `project.yaml`; `lora -> qlora` sets `quantization_bit: 4`.
    - `_assert_recipe_values()`: validate `bool` for `bf16`/`fp16`, absent/`None` for removed keys, `str` for `finetuning_type` / `lora_target`, and non-`bool` `int` for numeric keys; roll back `project.yaml` and all recipe files on any error.
- `src/ftflow/supervisor/monitor/evaluator.py`: add `options: list[dict[str, Any]] = Field(default_factory=list)` to `HealApprovalSignal` (compatible with `extra="forbid"` and `tests/test_monitor.py:361`).
- `src/ftflow/supervisor/worker.py`: in `_heal_plan()`, read 120-line tail (`_log_tail(root / job.log_path)`), combine `recovery.detect_oom(tail)`, `llamafactory.diagnose(tail)` (when `code == "OOM"` — handles fresh local failures since `worker.py:578-584` only writes `error.json` **after** `_run_with_restart()` returns), and `recovery.detect_oom_from_error_report(run_dir)` (pre-existing/remote-collected `error.json`), deduplicating lines, and pass `step_context` from `project.yaml` to `recovery.plan_fix()`; in `_note_approval()`, serialize `options` into both `recovery.json` and `train.heal.approval_required`.
- `src/ftflow/api/routes_ops.py`: add `option_id: str | None = None` to `HealDecisionRequest`; include `"option_id": payload.option_id` in `request_fingerprint` ONLY when `payload.option_id is not None`; call `recovery.decide_approval(run_dir, proj_dir, job_id, recovery.ApprovalDecision(approved=payload.approved, actor="human", option_id=payload.option_id))`.

- [ ] **Step 4: Run tests and gates**

Run: `uv run pytest tests/test_recovery.py tests/test_api_ops.py tests/test_monitor.py tests/test_supervisor_lifecycle.py -q && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh`
Expected: all PASS, exit 0.

- [ ] **Step 5: Commit**

```bash
git add src/ftflow/supervisor/recovery.py src/ftflow/supervisor/monitor/evaluator.py src/ftflow/supervisor/worker.py src/ftflow/api/routes_ops.py tests/test_recovery.py tests/test_api_ops.py
git commit -m "fix(recovery,worker,api): 扩大 OOM 扫描窗口并支持可执行越界自愈方案与原子回滚"
```

---

### Task 7: Fix 5 Web UI Bugs & Add Pure ESM Self-Check (`REQ-FIX-003`, `REQ-FIX-007` Frontend)

**Files:**
- Modify: `web/src/lib/api.ts:2171-2179`
- Modify: `web/src/components/NewProjectModal.tsx:121,164-170,391-407`
- Modify: `web/src/components/ChatView.tsx:603-625`
- Modify: `web/src/components/RecommendCard.tsx:125-165`
- Modify: `web/src/components/PlaygroundPanel.tsx:120-157`
- Modify: `web/src/components/EditConfirmCard.tsx:160-179`
- Create: `web/src/lib/m1a_fixes.ts` (zero imports — never import `./chat` or `./api`)
- Create: `web/scripts/check_m1a_fixes.mjs`

**Interfaces:**
- Produces:
  - Keep `CreateProjectMethod = "lora" | "qlora" | "full"` in `web/src/lib/api.ts`; widen `CreateProjectPayload.method?: CreateProjectMethod | null`.
  - Zero-import pure helpers in `web/src/lib/m1a_fixes.ts` (like `web/src/lib/chart.ts`; MUST NOT import `./chat` or `./api` because `chat.ts:1-10` uses extensionless `from "./api"` which fails in Node ESM):
    - `toApiProjectMethod(method: "auto" | "lora" | "qlora" | "full"): "lora" | "qlora" | "full" | null` (`"auto"` → `null`)
    - `shouldReloadCreatedConversation(state: string, terminalStates: ReadonlySet<string>): boolean` (`terminalStates.has(state)`)
    - `resolvePlaygroundPhase(current: "loading" | "stopped" | "starting" | "running", status: { running: boolean; ready: boolean }, silent: boolean): "stopped" | "starting" | "running"` (when `silent === false` and `!status.running`, returns `"stopped"`; when `silent === true` and `current === "starting"` and `!status.running`, stays `"starting"`)
- Consumes: `CHAT_TERMINAL_STATES` passed from `web/src/components/ChatView.tsx` into `shouldReloadCreatedConversation(...)`.

- [ ] **Step 1: Write failing ESM check `web/scripts/check_m1a_fixes.mjs`**

Match `web/scripts/check_chart.mjs` style using `node:assert/strict` importing directly from `../src/lib/m1a_fixes.ts`:
- Assert `toApiProjectMethod("auto") === null` and passthrough for `"lora"`, `"qlora"`, `"full"`.
- Assert with `const terminal = new Set(["done", "failed", "cancelled"])`: `shouldReloadCreatedConversation("failed", terminal) === true`, `("cancelled", terminal) === true`, `("clarifying", terminal) === false`.
- Assert `resolvePlaygroundPhase("starting", { running: false, ready: false }, false) === "stopped"`, while `silent = true` preserves `"starting"`, and `running: true, ready: true` returns `"running"`.
- Assert via `fs.readFileSync` static checks that `m1a_fixes.ts` has zero `import` statements, `RecommendCard.tsx` does NOT use `className="errors"` for alternatives/warnings/spec_diff, `PlaygroundPanel.tsx` does not call `setLastActivityAt` or `onStatusChangeRef` inside `setPhase(`, and `EditConfirmCard.tsx` has only one `onConfirm(` button handler with updated copy (`确认并校验保存`).

- [ ] **Step 2: Run ESM check to verify failure**

Run: `node web/scripts/check_m1a_fixes.mjs`
Expected: FAIL (`ERR_MODULE_NOT_FOUND` for `m1a_fixes.ts`).

- [ ] **Step 3: Implement `web/src/lib/m1a_fixes.ts` and patch the 5 components**

- `web/src/lib/m1a_fixes.ts`: implement the 3 pure zero-import functions matching the exact signatures above.
- `web/src/lib/api.ts`: keep `export type CreateProjectMethod = "lora" | "qlora" | "full";` and widen `CreateProjectPayload.method?: CreateProjectMethod | null;`.
- `web/src/components/NewProjectModal.tsx`: default `method` state to `"auto"` (typed `"auto" | CreateProjectMethod`), add `<option value="auto">自动探测（推荐）</option>`, send `method: toApiProjectMethod(method)` (`null` for `"auto"`).
- `web/src/components/ChatView.tsx`: in `handleCreate()`, if `shouldReloadCreatedConversation(result.conversation.state, CHAT_TERMINAL_STATES)` is `true`, call `getConversation(token, result.conversation.id, 0)` and populate `conversation`, `messages` (`sortMessages(detail.messages)`), and `decided` (`decisionsFromDetail(detail)`) so immediate server error messages are displayed.
- `web/src/components/RecommendCard.tsx`: render `alternatives` and `warnings` with neutral/warning styling (`className="warn-list"` inside `.banner` / `.notice`) and render `spec_diff` with `.banner ok-banner` / neutral `<ul>` (zero `className="errors"` on non-error content).
- `web/src/components/PlaygroundPanel.tsx`: in `refreshStatus()`, remove impure side effects (`setLastActivityAt(null)` and `onStatusChangeRef.current?.(false)`) from inside `setPhase((prev) => ...)`; compute `nextPhase = resolvePlaygroundPhase(phaseRef.current, next, silent)` (using a ref synced to `phase`, or checking `silent`/`next.running` outside the updater) and then call `setPhase(nextPhase)`, `setLastActivityAt(...)`, and `onStatusChangeRef.current?.(...)` cleanly at the top level of the `try` block.
- `web/src/components/EditConfirmCard.tsx`: replace the two duplicate `onClick={() => onConfirm(draft)}` buttons with a single confirm button `确认并校验保存` alongside `拒绝`, and update the stale label copy at line 161 (`再点「确认并校验保存」提交`).

- [ ] **Step 4: Run web build, all ESM checks, and repo gates**

Run: `pnpm -C web build && node web/scripts/check_chart.mjs && node web/scripts/check_error_text.mjs && node web/scripts/check_sse_frames.mjs && node web/scripts/check_m1a_fixes.mjs && bash scripts/fitness_check.sh`
Expected: all PASS, `tsc --noEmit` 0 errors, exit 0.

- [ ] **Step 5: Commit**

```bash
git add web/src/lib/api.ts web/src/lib/m1a_fixes.ts web/src/components/NewProjectModal.tsx web/src/components/ChatView.tsx web/src/components/RecommendCard.tsx web/src/components/PlaygroundPanel.tsx web/src/components/EditConfirmCard.tsx web/scripts/check_m1a_fixes.mjs
git commit -m "fix(web): 修复新建默认 auto_method、首轮失败报错、推荐样式、试聊刷新与重复确认按钮"
```
