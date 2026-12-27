# M2-C Chat Assistant Closure, Selector/Target Binding, Embedded Cards & Deep Links Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver M2-C (`REQ-ECO-004`, `REQ-ECO-005`): zero-DDL `chat.db` backward-compatible extension (`TextContent`/`TrainReportContent` optional `cards`/`links` omitted when `None`, strict `DeepLink`/`CardAction`/`ChatCard`); `DONE` unlock (`MESSAGE_CLOSED_STATES = {CANCELLED}`, edge #14 `done -> clarifying`, in-place post-train actions without clobbering `conversations.job_id`, SSE replay `terminal` fix); no-`data_path` triage (`SLOT_DATA_STRATEGY` in `planner-state.json`), novice default acceptance, and expanded `_MODEL_TOKEN` + catalog + `"auto"`; `TOOL_REGISTRY` additions (`selector.recommend`, `target.list`, `eval.run`, `model.export`, `playground.status`) with strict layering (`EXEC_LIST_TARGETS`, `EXEC_PREFLIGHT_REMOTE`, `register_remote_deploy_preflight`); `_code_generate` forwarding `method` (`auto_method=True` default) and `target` into `NewProjectOptions` + `selector.recommend` wired into `_run_staging_chain`; deploy card target reading & pending target override; `LlmChatBackend` confirm-loop fix + `BRIEF_KEY` phase guard + `_approved_card` strict matching + full action routing (`logs`, `diagnose`, `targets`, `eval`, `export`, `playground`, `reopen`); `POST /api/conversations/{cid}/uploads` streaming pre-project upload (100 MiB cap, symlink-safe) + `approval_details`/key-stripped `targets` on `GET /api/conversations/{cid}`; and `m2c_helpers.ts`, `ChatDataUploadCard.tsx`, `ChatActionCards.tsx`, `ChatView.tsx`, `App.tsx` deferred `pendingDeepLink`, CSS theme tokens, and 11th check script `web/scripts/check_m2c_chat.mjs`.

**Architecture:** Strictly obey `AGENTS.md §3.1`, `AGENTS.md §3.5`, `AGENTS.md §4 #2/#4/#8/#11`, and `scripts/fitness_check.sh`:
- `src/ftflow/core/chat.py` and `src/ftflow/core/workspace.py` stay leaf-level domain modules (zero imports from `api`/`supervisor`/`runtime`/`agent`/`deploy`/`cli`; remote deploy preflight enters `core/chat.py` via `register_remote_deploy_preflight`, matching `register_job_listener` at `core/chat.py:329`).
- `src/ftflow/agent/tools.py` imports zero `api`/`supervisor`/`deploy`/`runtime`; `EXEC_LIST_TARGETS` and `EXEC_PREFLIGHT_REMOTE` are injected via `planner.Executors` in `src/ftflow/api/app.py:336-342` and `src/ftflow/cli/main.py:2679-2685` (`src/ftflow/cli/` has zero `fastapi` imports).
- `src/ftflow/agent/planner.py` owns `SLOT_DATA_STRATEGY`, `DEFAULT_NOVICE_ACCEPTANCE`, `_MODEL_TOKEN`, `LlmChatBackend` loop fix, `BRIEF_KEY` phase guards, `_approved_card` strict matching, staging `selector.recommend` hook, and post-train action routing (`eval`/`export` never call `chat.set_job`).
- `src/ftflow/api/routes_chat.py` keeps `"approvals": {aid: status}` intact while adding scrubbed `"approval_details"` and key-stripped `"targets"`, adds streaming `POST /api/conversations/{cid}/uploads` reusing `routes_data.py:71` `MAX_UPLOAD_BYTES` and `importer.preview_upload` (`core/importer.py:1510`), validates `ApprovalDecisionRequest.target` before deciding pending deploy cards, and derives SSE `terminal` from current `conversation.state`.
- `web/src/lib/m2c_helpers.ts` (zero-import erasable TS) + `ChatDataUploadCard.tsx` + `ChatActionCards.tsx` + `ChatView.tsx` + `App.tsx` use `<button type="button">` ONLY (zero `<a href>`), retain the sole `new EventSource` in `web/src/lib/chat.ts:287`, place the `pendingDeepLink` effect strictly after `useEffect([selected])` (`App.tsx:460-474`) and `useEffect([view])` (`App.tsx:486-488`), and keep all 10 existing `web/scripts/check_*.mjs` green plus new `check_m2c_chat.mjs`.

**Tech Stack:** Python 3.12 (`uv`, Pydantic v2, PyYAML, FastAPI, SQLite, pytest, ruff, mypy — zero new Python deps, `uv.lock` stays 35 pkgs), React 19.3 + TypeScript 5.9 + Vite 8.3 (`pnpm` — zero new npm deps), Node.js 22 native erasable-TS check scripts (`.mjs`).

**Spec:** `docs/spec/prd-v1.0.md §6.4` (lines 160–161: `REQ-ECO-004`, `REQ-ECO-005`), `§11` (line 304), `§12.2` (lines 363–364) · **ADR:** `docs/adr/0031-m2c-chat-assistant-and-cards.md`

## Global Constraints

- **Frozen files (zero diff vs `ab41cd7`):** `pyproject.toml`, `uv.lock` (35 packages), `web/package.json`, `web/pnpm-lock.yaml`, `src/ftflow/core/assets/tutorial/raw.jsonl`, `src/ftflow/core/spec.py`, `tests/golden/project_schema.json`, `src/ftflow/adapters/container.py`, `src/ftflow/core/settings.py`, `src/ftflow/core/importer.py`, `src/ftflow/core/data_workbench.py`, `src/ftflow/core/models.py`, `src/ftflow/core/model_pull.py`, `src/ftflow/agent/dataset_hub.py`, `src/ftflow/api/{routes_projects,routes_ops,routes_data,routes_models,routes_targets,routes_export,routes_playground}.py`, `web/src/components/{DataLabPanel,SynthDataWizard,PublicDatasetPanel,DataReports,ModelConfigPanel,ModelCatalogModal,ModelPullCard,PlaygroundPanel,ExportDeployPanel,DevExportCard,HomeView}.tsx`, and `AGENTS.md` (currently **388 lines / 32,559 bytes** — only **209 bytes** headroom under 32 KiB; do NOT modify!).
- **Environment:** If `~/.cache/uv` is unwritable, set `UV_CACHE_DIR=<repo>/.cache/uv` and `UV_PYTHON_INSTALL_DIR=<repo>/.cache/uv-python` (`AGENTS.md §1.1`).
- **Function limits (`AGENTS.md §4 #2`):** Every new or refactored function, method, helper, and route handler stays `<= 5` parameters (group options into dataclasses/Pydantic models) and `<= 50` lines.
- **Layer purity (`scripts/fitness_check.sh`):** Zero reverse imports (`api`/`supervisor`/`runtime`/`agent`/`deploy`/`cli`) in `src/ftflow/core/`, zero `supervisor` imports in `src/ftflow/deploy/`, zero `"llamafactory"`/`"unsloth"` literals in `src/ftflow/core/` outside `core/spec.py`, zero `api`/`supervisor`/`deploy`/`runtime` imports in `src/ftflow/agent/tools.py`, and zero `fastapi` imports in `src/ftflow/cli/`.
- **Repo-verified compatibility locks (at `ab41cd7`):**
  1. `chat.db` SQLite `CHECK` constraints (`src/ftflow/core/chat.py:344-428`) stay unchanged (Zero-DDL).
  2. `TextContent(text="x").model_dump(mode="json") == {"text": "x"}` stays preserved (`tests/test_chat_contract.py:174`, `tests/test_chat_store.py:96,217`, `tests/test_api_chat.py:380`, `tests/test_api_chat_sse.py:106`).
  3. `STREAM_TERMINAL_STATES` stays `{DONE, FAILED, CANCELLED}` (`tests/test_api_chat_sse.py:127-154` keeps passing).
  4. `tests/test_chat_backends.py:72-82` (`test_req_m1_003_rule_backend_clarify_no_key`), `:193-200` (`test_req_m1_003_rule_skip_rejected_on_required_slot`), `:232-243` (`test_req_m1_003_rule_acceptance_unparsed_degrades`), and `tests/test_agent_tools_chat.py:197-208` (`test_req_m1_005_task_analyze_gaps_and_evidence`) stay green unmodified.
  5. `GET /api/conversations/{cid}` preserves `"approvals": {aid: status}` (`tests/test_api_chat.py:123`).
  6. `routes_targets.py:59-63` `_public_target` convention: SSH `"key"` MUST be popped from `target.list` tool output and `GET /api/conversations/{cid}` `targets`.
  7. `eval.run` enforces R2 `audit.audit_overlaps(project_dir, require_splits=True)` (`core/audit.py:386`). `model.export` never invokes `llama_cpp.install_llama_cpp` (`core/llama_cpp.py:551`).
  8. `conversations.job_id` stores ONLY the primary training job (`core/chat.py:353,1189-1194`); post-train `eval`/`export` jobs never call `chat.set_job`.
- **Pre-M2-C Test Reconciliation (updated intentionally in Task 1):**
  - `tests/test_chat_contract.py:54-94` -> add `("done", "clarifying")` (14 edges); keep `("done", "running")` and `("briefing", "running")` illegal (code `31`); assert `("cancelled", "clarifying")` illegal (code `31`).
  - `tests/test_chat_contract.py:364-392` -> `MESSAGE_CLOSED_STATES == frozenset({ConversationState.CANCELLED})`; `done` and `failed` pass `ensure_message_open`; `cancelled` raises `EXIT_INVALID_STATE = 31`.
  - `tests/test_chat_store.py:26-34` -> add `"done"` path to `PATH_TO_STATE` so `test_every_legal_transition_appends_exactly_one_event` verifies edge #14.
  - `tests/test_chat_store.py:153-159` -> assert `done -> running` and `cancelled -> clarifying` raise `EXIT_INVALID_STATE = 31`, and `done -> clarifying` succeeds while retaining prior `running -> done` audit row.
- **Frontend static guards (10 existing `web/scripts/check_*.mjs`, verified at `ab41cd7`):**
  - `check_m1a_fixes.mjs:195-206`: keep `shouldReloadCreatedConversation`, `detailCause`, and failed-no-error fallback wording in `ChatView.tsx`.
  - `check_m1c_data_selector.mjs:416-479` & `check_m2a_distill.mjs:408-424` & `check_m2b_hub.mjs:407-456`: `#step-1` order `<DataLabPanel` (`App.tsx:1848`) < `<SynthDataWizard` (`:1872`) < `<PublicDatasetPanel` (`:1900`) < `id="step-2"` (`:1911`) < `<ModelConfigPanel` (`:1913`) < `id="step-3"` (`:1942`); dev branch `<ModelConfigPanel` (`:2079`) < `<ProjectCodePage` (`:2099`) with zero `<details` inside `devSlice`; `ChatView` at `:2256`.
  - `check_m1d_monitoring.mjs:412-418`: `new EventSource` strictly `1` in `web/src/lib/chat.ts:287` and `0` elsewhere.
  - `check_m1e_eval_export.mjs:222-268,397-456` & `check_m2a_distill.mjs:484-487` & `check_m2b_hub.mjs:139,423-435`: exact self-closing JSX counts (`ExportDeployPanel`=1, `DevExportCard`=2, `PlaygroundPanel`=3, `DataReports`=3, `SynthDataWizard`=1, `PublicDatasetPanel`=1); all `web/src/**/*.tsx` have zero `#hex` / `rgb()` / `rgba()` (scanned on **raw `content`**, including comments!), zero `hsl()` / `hsla()`, zero TS `any`, zero `dangerouslySetInnerHTML`, zero `confirm/alert/prompt` (except `ProjectCodePage.tsx`), zero bare `✓`/`✗`, zero external `<a href>` (use `<button type="button">` in all M2-C components!).
  - `web/src/lib/m2c_helpers.ts`: zero `import` / `export ... from`, Node 22 native erasable TS syntax only.
- **Commit hygiene:** Explicit paths only (`git add <file>...`), never `git add -A`.
- **Backend gate:** `uv run pytest -q && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh` (VM baseline from `AGENTS.md §1.1`, 2026-12-27: 1359 passed, 2 known VM baseline failures + 1 timing flake passing solo, 1 skipped).
- **Frontend gate:** `pnpm -C web build && node web/scripts/check_error_text.mjs && node web/scripts/check_chart.mjs && node web/scripts/check_sse_frames.mjs && node web/scripts/check_m1a_fixes.mjs && node web/scripts/check_m1b_onboarding.mjs && node web/scripts/check_m1c_data_selector.mjs && node web/scripts/check_m1d_monitoring.mjs && node web/scripts/check_m1e_eval_export.mjs && node web/scripts/check_m2a_distill.mjs && node web/scripts/check_m2b_hub.mjs && node web/scripts/check_m2c_chat.mjs`.

## Review Focus

1. **Zero-DDL & `None`-omission serialization + edge #14 reconciliation**: `TextContent(text="x").model_dump(mode="json")` must equal `{"text": "x"}`; `DeepLink` rejects `..`, absolute paths, URL schemes, `\`, and control chars; `MESSAGE_CLOSED_STATES == {CANCELLED}` while `STREAM_TERMINAL_STATES` keeps `{DONE, FAILED, CANCELLED}`; `done -> running` and `cancelled -> clarifying` remain illegal (`EXIT_INVALID_STATE = 31`). → **Task 1**.
2. **Layer purity & CPU-safe selector/export/target tools**: `agent/tools.py` zero `api`/`supervisor`/`deploy`/`runtime` imports, `core/chat.py` zero `deploy` imports, `cli/` zero `fastapi` imports; `selector.recommend` handles `choices == []` without crashing and respects explicit user `model_id`; `target.list` pops `"key"`; `eval.run` runs `audit_overlaps(require_splits=True)`; `model.export` never invokes `llama_cpp.install_llama_cpp`. → **Task 2**.
3. **LLM confirm loop, `BRIEF_KEY` phase guard, `_approved_card` strict match & `job_id` safety**: `_edit_intent_turn` runs before LLM call; `BRIEFING` + `INTENT_CONFIRM` + `not changed` returns `actions=(ACTION_CONFIRM_BRIEF,)` without `BRIEF_KEY`; `BRIEF_KEY` emitted/consumed strictly in `DRAFTING/CLARIFYING/BRIEFING`; `_approved_card(action=None)` matches only `None | "" | "train"`; post-train `eval`/`export` never overwrite `conversations.job_id`. → **Task 3**.
4. **SSE replay bug, streaming upload cap & approval target override race**: `_collect_chat_events` computes `terminal` from current `conversation.state`; `POST /api/conversations/{cid}/uploads` streams with 100 MiB cap, checks `assert_no_symlink_chain`, rejects `cancelled` (`409`); `ApprovalDecisionRequest.target` validates target & preflight BEFORE `update_pending_approval_payload` (`WHERE status='pending'`) + `decide_approval`. → **Task 4**.
5. **Frontend static locks & deferred `pendingDeepLink` ordering**: `m2c_helpers.ts` zero imports; `<button type="button">` only (zero `<a href>`); single `new EventSource` (`chat.ts:287`); zero raw colors even in `.tsx` comments; `App.tsx` `pendingDeepLink` effect strictly AFTER `useEffect([selected])` (`:460-474`) and `useEffect([view])` (`:486-488`); all 11 `check_*.mjs` pass. → **Tasks 5, 6**.

---

### Task 1: Zero-DDL `chat.py` Extension, `DONE` Unlock, Deploy Target Hook & `workspace.NewProjectOptions.target`

**Files:**
- Modify: `src/ftflow/core/chat.py:53-60, 113-130, 178-182, 233-246, 314-340, 1085-1155, 1285-1349`
- Modify: `src/ftflow/core/workspace.py:179-210`
- Modify: `tests/test_chat_contract.py:54-94, 364-392` (plus new round-trip & validation tests for `DeepLink`, `CardAction`, `ChatCard`, `None`-omission)
- Modify: `tests/test_chat_store.py:26-34, 153-159` (plus tests for `update_pending_approval_payload`, `_create_deploy_card` target reading & `register_remote_deploy_preflight`)
- Verify: `tests/test_chat_job_report.py`

**Interfaces & Exact Rules:**
- `src/ftflow/core/chat.py`:
  - `MESSAGE_CLOSED_STATES = frozenset({ConversationState.CANCELLED})`; keep `STREAM_TERMINAL_STATES = frozenset({DONE, FAILED, CANCELLED})` and `TERMINAL_STATES = STREAM_TERMINAL_STATES`.
  - Add `(ConversationState.DONE, ConversationState.CLARIFYING)` (#14) to `LEGAL_TRANSITIONS`.
  - Add strict Pydantic models (`Strict`, `extra="forbid"`):
    - `DeepLink`: `view` (`Literal["home", "workspace", "playground", "chat", "doctor"]`), `project: str | None = None` (`PROJECT_NAME_PATTERN`), `step: Literal["step-1", "step-2", "step-3", "step-4", "step-5"] | None = None`, `subview: Literal["data_lab", "synth", "public_hub", "model_config", "recommend", "eval", "export", "code", "logs", "series"] | None = None`, `job_id: str | None = None` (`<= 64`, safe charset), `report_ref: str | None = None`, `label: str | None = Field(default=None, max_length=40)`. Reject `..` parts, leading `/`, URL schemes (`://`, `javascript:`, `data:`), `\`, and control chars (`ord(ch) < 0x20 or ord(ch) == 0x7f`).
    - `CardAction`: `id: str` (`<= 48`), `label: str` (`<= 24`), `kind: Literal["send_message", "deep_link", "open_upload", "reopen"]`, `text: str | None = Field(default=None, max_length=500)`, `link: DeepLink | None = None`.
    - `ChatCard`: `kind: Literal["upload_data", "data_branch", "selector_summary", "target_picker", "post_train", "export_summary", "eval_summary", "playground_status", "logs_excerpt", "diagnose_summary"]`, `title: str` (`<= 80`), `summary: str = ""` (`<= 300`), `payload: dict[str, Any] = Field(default_factory=dict)`, `actions: list[CardAction] = Field(default_factory=list)`, `links: list[DeepLink] = Field(default_factory=list)`.
  - Extend `TextContent` (`cards: list[ChatCard] | None = None`, `links: list[DeepLink] | None = None`) and `TrainReportContent` (`links: list[DeepLink] | None = None`) with `@model_serializer(mode="wrap")` dropping keys whose value is `None` so `TextContent(text="x").model_dump(mode="json") == {"text": "x"}` stays exact.
  - Add `RemoteDeployPreflight = Callable[[Path, str, str], list[dict[str, Any]]]` and `register_remote_deploy_preflight(fn)` (module-level optional callback, zero `deploy` import in `core/`).
  - Update `_create_deploy_card(root, cid, project)`: read `projects/<project>/project.yaml` `training.target` (default `"local"`), set `scope_key = f"deploy:{project}:{target}"`; when `target != "local"` and hook registered, call hook for `preflight` (else record safe fallback entry); update `summary` with `target={target}`.
  - Add `update_pending_approval_payload(root, cid, approval_id, updates: Mapping[str, Any]) -> ApprovalRecord`: `BEGIN IMMEDIATE`, expire-check via `_expire_if_due`, reject missing (`EXIT_CONVERSATION_NOT_FOUND = 30`) and non-pending (`EXIT_APPROVAL_DECIDED = 32`), merge `updates` into `payload_json` with `WHERE id = ? AND status = 'pending'`.
- `src/ftflow/core/workspace.py:179-210`:
  - Add `target: str | None = None` to `NewProjectOptions` (5 fields total).
  - In `_apply_spec_options`, set `spec.setdefault("training", {})["target"] = opts.target` when `opts.target` is non-empty.

- [ ] **Step 1: Update & write failing tests**
  - Update `tests/test_chat_contract.py:54-94, 364-392` and `tests/test_chat_store.py:26-34, 153-159` per Pre-M2-C Test Reconciliation table.
  - Add tests covering `TextContent(text="x").model_dump(mode="json") == {"text": "x"}`, `TextContent` with `cards`/`links` round-trip, `TrainReportContent` with `links` round-trip, `DeepLink` rejections (`..`, `/abs`, `https://evil`, `javascript:alert(1)`, `a\\b`, `\x00`, `\n`), `update_pending_approval_payload` on pending vs approved/expired, `_create_deploy_card` reading `project.yaml` `training.target` + registered remote preflight hook, and `workspace.new_project` writing `training.target` via `NewProjectOptions(target="gpu198")`.
- [ ] **Step 2: Run targeted tests to confirm red**
  - `uv run pytest tests/test_chat_contract.py tests/test_chat_store.py -q`
- [ ] **Step 3: Implement `src/ftflow/core/chat.py` and `src/ftflow/core/workspace.py`**
- [ ] **Step 4: Run targeted tests & static checks**
  - `uv run pytest tests/test_chat_contract.py tests/test_chat_store.py tests/test_chat_job_report.py -q && uv run ruff check src/ftflow/core/chat.py src/ftflow/core/workspace.py tests/test_chat_contract.py tests/test_chat_store.py && uv run mypy && bash scripts/fitness_check.sh`
- [ ] **Step 5: Commit**
  - `git add src/ftflow/core/chat.py src/ftflow/core/workspace.py tests/test_chat_contract.py tests/test_chat_store.py`
  - `git commit -m "feat(chat,core): 扩展零 DDL 卡片/深链模型、解锁 DONE 边 #14 与目标机部署钩子"`

---

### Task 2: `TOOL_REGISTRY` Selector, Target, Eval, Export & Playground Tools + Composition-Root Wiring

**Files:**
- Modify: `src/ftflow/agent/tools.py:48-85, 417-449, 808-835, 1487-1582` (plus new param models & handlers; zero `api`/`supervisor`/`deploy`/`runtime` imports!)
- Modify: `src/ftflow/api/app.py:193-200, 336-342` (wire `EXEC_LIST_TARGETS`, `EXEC_PREFLIGHT_REMOTE`, and `chat.register_remote_deploy_preflight`)
- Modify: `src/ftflow/cli/main.py:2662-2688` (wire `EXEC_LIST_TARGETS`, `EXEC_PREFLIGHT_REMOTE`, and `chat.register_remote_deploy_preflight`; zero `fastapi` imports!)
- Modify: `tests/test_agent_tools_chat.py` (keep `:152`, `:197-208` green; add tests for 5 new tools, `_code_generate` forwarding `method`/`target`, strict `_require_approval` action separation, CPU-safe `selector.recommend`, SSH `"key"` stripping, `eval.run` R2 gate, and `model.export` never calling `llama_cpp.install_llama_cpp`)

**Interfaces & Exact Rules:**
- New tool constants & executor keys in `src/ftflow/agent/tools.py`:
  - `TOOL_SELECTOR_RECOMMEND = "selector.recommend"` (`tier="L2"`, `params`: `project`, `target="local"`, `apply=False`, `allow_model_override=False`)
  - `TOOL_TARGET_LIST = "target.list"` (`tier="L1"`, `params`: `include_local=True`)
  - `TOOL_EVAL_RUN = "eval.run"` (`tier="L3"`, `approval_kind="deploy"`, `params`: `project`, `adapter=""`, `max_new_tokens=256`, `idempotency_key`)
  - `TOOL_MODEL_EXPORT = "model.export"` (`tier="L3"`, `approval_kind="deploy"`, `params`: `project`, `fmt="merged"`, `quant="q4_k_m"`, `adapter=""`, `dry_run=False`, `idempotency_key`; when `dry_run=True` preview path works via `model_export.describe_model_export` — note: make a read-only helper or allow `dry_run=True` bypass in `_require_approval` strictly when `registry_spec.name == TOOL_MODEL_EXPORT` and validated `params.dry_run is True` so L1 preview needs no card while `dry_run=False` enforces `approved` `kind=deploy` + `action="export"`!)
  - `TOOL_PLAYGROUND_STATUS = "playground.status"` (`tier="L1"`, `params`: `project`)
  - `EXEC_LIST_TARGETS = "list_targets"`, `EXEC_PREFLIGHT_REMOTE = "preflight_remote"` (added to `EXECUTOR_KEYS`).
- `_require_approval` (`tools.py:417-449`):
  - `TOOL_TRAIN_DEPLOY`: allow only `payload.get("action") in (None, "", "train")`.
  - `TOOL_TRAIN_STOP`: require `action == "stop"`.
  - `TOOL_EVAL_RUN`: require `action == "eval"`.
  - `TOOL_MODEL_EXPORT`: require `action == "export"` when `dry_run=False`.
- `_code_generate` (`tools.py:808-834`):
  - Extract optional `method` from `params.spec["training"]["steps"][0]["method"]` and `target` from `params.spec["training"]["target"]`; pass `workspace.NewProjectOptions(brief=..., method=method, auto_method=(method is None), target=target)` into `workspace.new_project`.
- `_selector_recommend`:
  - Call `hardware.collect_local()` (or remote profile via `EXEC_PREFLIGHT_REMOTE` when `target != "local"`) + `selector.recommend(...)`.
  - When `recommendation.choices == []`: return `choices: []`, `warnings: [...]`, `applied: False` (CPU-safe, zero crash, zero `project.yaml` write).
  - When `apply=True` and a choice exists: preserve existing `project.yaml` `model.id` unless `allow_model_override=True`; write selected `method`/`backend`/preset hyperparams cleanly via validated YAML dump.
- `_target_list`:
  - Call `EXEC_LIST_TARGETS(root)`; strip `"key"` from every target dict (`dict(row).pop("key", None)`); prepend `{"alias": "local", "kind": "local"}` when `include_local=True`.
- `_eval_run`:
  - Run R2 `audit.audit_overlaps(project_dir, require_splits=True)` first; write `reports/leakage.json` safely (`paths.assert_no_symlink_chain`); fail with `EXIT_LEAK = 11` if not `ok`; else call `runner.describe_eval` + `EXEC_START_DETACHED` (idempotency scope `f"eval:{project}"`).
- `_model_export`:
  - Call `model_export.describe_model_export(root, project, options=ExportOptions(...))`; if `dry_run=True`, return preview without launching a job; else call `EXEC_START_DETACHED` (idempotency scope `f"model_export:{project}"`). Never call `llama_cpp.install_llama_cpp`.
- `api/app.py` and `cli/main.py`:
  - Wire `list_targets` (wrapping `remote.list_remotes` with `"key"` popped), `preflight_remote` (wrapping `orchestrate.preflight_deploy`), and `chat.register_remote_deploy_preflight` (guarded once, matching `_CHAT_JOB_LISTENER_REGISTERED`). Note: `planner.Executors` fields are added in Task 3 OR added in Task 2 with minimal lines in `planner.py`? Wait: strictly respect brief Task 2 allowlist (`agent/tools.py`, `api/app.py`, `cli/main.py`) vs Task 3 (`agent/planner.py`). In Task 2, `api/app.py` & `cli/main.py` can inject `EXEC_LIST_TARGETS`/`EXEC_PREFLIGHT_REMOTE` via `extra` mapping or `chat.register_remote_deploy_preflight` and Task 3 wires the dataclass fields on `planner.Executors`! Even cleaner: verify in Task 2 via `as_mapping()` compatibility or pass `extra` keys until Task 3 adds typed `list_targets`/`preflight_remote` fields to `planner.Executors` (let's note that explicitly so Task 2 never touches `agent/planner.py`!).

- [ ] **Step 1: Write failing tests in `tests/test_agent_tools_chat.py`**
  - Verify `tests/test_agent_tools_chat.py:197-208` stays unmodified.
  - Test layer guard: AST/import scan confirming `src/ftflow/agent/tools.py` imports zero `api`/`supervisor`/`deploy`/`runtime` and `src/ftflow/cli/` imports zero `fastapi`.
  - Test `selector.recommend` CPU-only (`choices == []`), explicit `model_id` preservation when `allow_model_override=False`, override when `allow_model_override=True`.
  - Test `target.list` pops SSH `"key"`.
  - Test `_code_generate` forwards `method` (`auto_method=True` when omitted) and `target` into `project.yaml`.
  - Test `eval.run` fails closed (`EXIT_LEAK = 11`) when splits missing/overlapping, rejects `action="stop"` / `action=None` cards, launches detached eval on `action="eval"` approved card.
  - Test `model.export` `dry_run=True` works without calling `llama_cpp.install_llama_cpp` or starting a job; `dry_run=False` requires `action="export"` approved card.
  - Test `playground.status` read-only output.
  - Test `train.deploy` rejects `action="eval"` and `action="export"` cards.
- [ ] **Step 2: Run targeted tests to confirm red**
  - `uv run pytest tests/test_agent_tools_chat.py -q`
- [ ] **Step 3: Implement `src/ftflow/agent/tools.py`, `src/ftflow/api/app.py`, and `src/ftflow/cli/main.py`**
- [ ] **Step 4: Run targeted tests & static checks**
  - `uv run pytest tests/test_agent_tools_chat.py -q && uv run ruff check src/ftflow/agent/tools.py src/ftflow/api/app.py src/ftflow/cli/main.py tests/test_agent_tools_chat.py && uv run mypy && bash scripts/fitness_check.sh`
- [ ] **Step 5: Commit**
  - `git add src/ftflow/agent/tools.py src/ftflow/api/app.py src/ftflow/cli/main.py tests/test_agent_tools_chat.py`
  - `git commit -m "feat(agent,tools): 注册选型/目标/评测/导出/试聊工具并接线远端预检执行器"`

---

### Task 3: `planner.py` Triage, Defaults, `LlmChatBackend` Loop Fix, Staging Selector & Full Action Routing

**Files:**
- Modify: `src/ftflow/agent/planner.py:105-240, 360-495, 600-755, 940-1018, 1323-1342, 1556-1745, 2245-2375, 2454-2510`
- Modify: `tests/test_chat_backends.py` (keep `:72-82`, `:193-200`, `:232-243` green; add tests for no-data triage, novice acceptance, expanded `_MODEL_TOKEN` + `"auto"`, LLM `_edit_intent_turn` priority, `INTENT_EDIT` in `LLM_INTENTS`, `BRIEFING` + `INTENT_CONFIRM` loop fix, `BRIEF_KEY` phase guard)
- Modify: `tests/test_chat_job_report.py` (add tests for staging `selector.recommend`, no-data scaffold skipping `run_import`, `_approved_card` strict action match, `DONE` post-train `eval`/`export`/`playground`/`logs`/`diagnose`/`targets`/`reopen`, and `conversations.job_id` untouched by `eval`/`export`)

**Interfaces & Exact Rules:**
- **No-data triage & defaults:**
  - `SLOT_DATA_STRATEGY = "data_strategy"` stored in `planner-state.json` (outside `SLOT_KEYS` so `task.analyze` gap contract stays intact).
  - Recognize explicit no-data phrases (`"没有数据"`, `"没数据"`, `"造数据"`, `"合成数据"`, `"搜公开数据集"`, `"找公开数据"`, `"上传数据"`) -> map to `synth` / `search` / `upload`, emit `upload_data` or `data_branch` `ChatCard` + `DeepLink(view="workspace", step="step-1", subview="data_lab"|"synth"|"public_hub")`.
  - `DEFAULT_NOVICE_ACCEPTANCE = "测试集基座对比指标优于基座 + 试聊对比人工体验通过"`: auto-filled ONLY when goal + (`data_path` or `data_strategy`) + (`base_model` or `"auto"`) exist and no explicit metric or `_ACCEPTANCE_KEYWORD` matched.
  - Expand `_MODEL_TOKEN` (`:187-189`) to `qwen|deepseek|llama|mistral|gemma|glm|chatglm|yi|phi|baichuan|internlm|minicpm` (plus `selector.DEFAULT_CANDIDATES` / `CATALOG_SERIES` lookup and `"auto"` / `"自动选型"`).
- **`Executors` typed fields (`planner.py:1324-1341`):**
  - Add `list_targets` and `preflight_remote` optional fields to `Executors` and expose `EXEC_LIST_TARGETS`, `EXEC_PREFLIGHT_REMOTE` in `as_mapping()`.
- **`draft_spec_mapping` & `_run_staging_chain`:**
  - Stop hardcoding `"method": "qlora"` in `draft_spec_mapping` (`:2278`); leave method selection to explicit slot or `NewProjectOptions(auto_method=True)` + `selector.recommend`.
  - In `_run_staging_chain` (`:1556-1645`): when `data_strategy in ("synth", "search")` and no source file exists yet, skip `importer.run_import` / `data.profile` / `audit.run` / `KIND_BUILD` cleanly after `code.generate` + `selector.recommend`, emit `data_branch` card + deep link to `#step-1` (`subview=data_strategy` mapped to `"synth"` / `"public_hub"`). Otherwise run `code.generate` -> `data.import` -> `data.profile` -> `selector.recommend(apply=True, allow_model_override=(model_slot == "auto"))` -> `audit.run` -> `KIND_BUILD`.
- **`LlmChatBackend` loop fix & `BRIEF_KEY` guard:**
  - Add `INTENT_EDIT` to `LLM_INTENTS` (`:131-137`).
  - In `LlmChatBackend.turn` (`:943-962`), call `_edit_intent_turn(user_input)` BEFORE calling `self._complete(prompt)`.
  - Rewrite `_resolve_llm` (`:987-1015`): when `state == ChatState.BRIEFING` and `intent == INTENT_CONFIRM` and `not changed`, return `Turn(intent=INTENT_CONFIRM, slot_updates={}, reply=..., actions=(ACTION_CONFIRM_BRIEF,))` **WITHOUT `BRIEF_KEY`**.
  - Emit AND consume `BRIEF_KEY` strictly when `current in (ChatState.DRAFTING, ChatState.CLARIFYING, ChatState.BRIEFING)` (both backend helpers and `handle_user_message:2370-2371`).
- **Full action routing & `_approved_card` fix:**
  - Add `ACTION_TARGETS = "targets"`, `ACTION_EVAL = "eval"`, `ACTION_EXPORT = "export"`, `ACTION_PLAYGROUND = "playground"`, `ACTION_REOPEN = "reopen"` and corresponding keywords in `_ACTION_WORDS` (`:225-237`).
  - Wire handlers in `handle_user_message` (`:2336-2361`) for both Rule and LLM backends: `ACTION_LOGS` (`TOOL_JOB_LOGS`), `ACTION_DIAGNOSE` (`TOOL_TRAIN_DIAGNOSE`), `ACTION_TARGETS` (`TOOL_TARGET_LIST`), `ACTION_EVAL` (create `kind=deploy`, `action="eval"` card; on approve call `TOOL_EVAL_RUN`, NEVER call `chat.set_job`), `ACTION_EXPORT` (run `dry_run=True` preview + create `kind=deploy`, `action="export"` card; on approve call `TOOL_MODEL_EXPORT`, NEVER call `chat.set_job`), `ACTION_PLAYGROUND` (`TOOL_PLAYGROUND_STATUS`), `ACTION_REOPEN` (`DONE -> CLARIFYING` via edge #14).
  - Fix `_approved_card(root, cid, *, action: str | None)` (`:1689-1701`): `action is None` matches `payload_action in (None, "", "train")`; otherwise requires `payload_action == action`.
  - Wire `eval` / `export` branches in `run_decision_consequences` (`:2487-2492`).
  - Update `on_job_terminal` (`:2108`) to include `links` (`logs`, `series`, `eval`, `playground`, `export`) on `TrainReportContent` without breaking existing `TrainReportContent` assertions.

- [ ] **Step 1: Write failing tests in `tests/test_chat_backends.py` and `tests/test_chat_job_report.py`**
  - Confirm the 3 locked tests (`test_req_m1_003_rule_backend_clarify_no_key`, `test_req_m1_003_rule_skip_rejected_on_required_slot`, `test_req_m1_005_task_analyze_gaps_and_evidence`) and `test_req_m1_003_rule_acceptance_unparsed_degrades` stay untouched.
- [ ] **Step 2: Run targeted tests to confirm red**
  - `uv run pytest tests/test_chat_backends.py tests/test_chat_job_report.py -q`
- [ ] **Step 3: Implement `src/ftflow/agent/planner.py`**
- [ ] **Step 4: Run targeted tests & static checks**
  - `uv run pytest tests/test_chat_backends.py tests/test_chat_job_report.py tests/test_agent_tools_chat.py -q && uv run ruff check src/ftflow/agent/planner.py tests/test_chat_backends.py tests/test_chat_job_report.py && uv run mypy && bash scripts/fitness_check.sh`
- [ ] **Step 5: Commit**
  - `git add src/ftflow/agent/planner.py tests/test_chat_backends.py tests/test_chat_job_report.py`
  - `git commit -m "feat(chat,planner): 修复 LLM 确认死循环、补齐无数据分流/选型链/全动作路由"`

---

### Task 4: `routes_chat.py` SSE Replay Fix, `approval_details`/Key-Stripped `targets`, Target Override & Streaming Pre-Project Upload

**Files:**
- Modify: `src/ftflow/api/routes_chat.py:62-67, 121-134, 252-270, 308-365` (plus new `POST /api/conversations/{cid}/uploads`)
- Modify: `tests/test_api_chat.py` (keep `:123`, `:380` green; add tests for `approval_details`, SSH `"key"` stripped from `targets`, `target` override on pending deploy card returning `422` on invalid target / `409` on decided card / preflight failure not approving, `POST /conversations/{cid}/uploads` streaming 100 MiB cap, symlink rejection, bad extension, `cancelled` 409, `DONE` message acceptance)
- Modify: `tests/test_api_chat_sse.py` (keep `:106`, `:127-154` green; add test confirming `done -> clarifying` reopen replays prior `running -> done` history event WITHOUT prematurely closing stream!)

**Interfaces & Exact Rules:**
- `src/ftflow/api/routes_chat.py`:
  - `_collect_chat_events` (`:121-133`): read `conversation = chat.get_conversation(root, cid)` once; set `stage = conversation.stage` and `terminal = conversation.state in CHAT_TERMINAL_STATES` (never derive `terminal` from historical event rows!).
  - `GET /api/conversations/{cid}` (`:252-269`): keep `"approvals": {aid: status}` unchanged; add `"approval_details"` (scrubbed list/dict with `approval_id`, `kind`, `status`, `payload`, `expires_at`, `decided_at`, `decided_by`) and `"targets"` (via `ctx.executors.list_targets` or `remote.list_remotes` with `"key"` popped, matching `routes_targets.py:59-63`).
  - `ApprovalDecisionRequest` (`:62-66`): add `target: str | None = Field(default=None, max_length=64)`. In `decide_conversation_approval` (`:308-363`): when `decision == "approve"` and `record.status == "pending"` and `record.kind == ApprovalKind.DEPLOY` and `payload.target` is supplied (and card is a train deploy card with `action in (None, "", "train")`):
    1. Validate `target == "local"` or `target` in registered targets (else release idempotency claim & return `422`).
    2. Run preflight via local `runner.preflight` or `orchestrate.preflight_deploy` (if any check has `ok is False`, release idempotency claim & return `422`/preflight error WITHOUT approving!).
    3. Call `chat.update_pending_approval_payload(root, cid, aid, {"target": target, "scope_key": f"deploy:{project}:{target}", "preflight": checks})` before `chat.decide_approval`.
  - `POST /api/conversations/{cid}/uploads`:
    - Accept `UploadFile` (`multipart/form-data`). Reject `cancelled` conversation with HTTP `409` (`EXIT_INVALID_STATE = 31`).
    - Enforce extension allowlist `{".jsonl", ".json", ".csv", ".xlsx"}`, reject filenames with `/`, `\`, `..`, or control chars.
    - Enforce streaming `MAX_UPLOAD_BYTES = 100 * 1024 * 1024` (reading `FTFLOW_MAX_UPLOAD_BYTES` same as `routes_data.py:71-72,235-239`), reading in `65536`-byte chunks and aborting with HTTP `413` + temp cleanup on overflow.
    - Stage to `agent/chat/<cid>/uploads/<upload_id>/source<ext>` with `paths.assert_no_symlink_chain` on every parent/file.
    - Call `importer.preview_upload(dest_path)` (`core/importer.py:1510`) and return scrubbed `{upload_id, staging_path, filename, size_bytes, preview}` (201).
  - Ensure `post_conversation_message` (`:270-306`) accepts `DONE` conversations cleanly (since `ensure_message_open` now allows `DONE` and `FAILED`, rejecting only `CANCELLED`).

- [ ] **Step 1: Write failing tests in `tests/test_api_chat.py` and `tests/test_api_chat_sse.py`**
- [ ] **Step 2: Run targeted tests to confirm red**
  - `uv run pytest tests/test_api_chat.py tests/test_api_chat_sse.py -q`
- [ ] **Step 3: Implement `src/ftflow/api/routes_chat.py`**
- [ ] **Step 4: Run targeted tests & static checks**
  - `uv run pytest tests/test_api_chat.py tests/test_api_chat_sse.py -q && uv run ruff check src/ftflow/api/routes_chat.py tests/test_api_chat.py tests/test_api_chat_sse.py && uv run mypy && bash scripts/fitness_check.sh`
- [ ] **Step 5: Commit**
  - `git add src/ftflow/api/routes_chat.py tests/test_api_chat.py tests/test_api_chat_sse.py`
  - `git commit -m "feat(api,chat): 修复 SSE 重开回放、新增建工程前流式上传与审批目标机覆写"`

---

### Task 5: Frontend `m2c_helpers.ts`, `api.ts`/`chat.ts` Extensions, `ChatDataUploadCard.tsx` & `ChatActionCards.tsx`

**Files:**
- Create: `web/src/lib/m2c_helpers.ts` (zero `import`, Node 22 native erasable TS syntax only)
- Modify: `web/src/lib/api.ts:2258, 2311, 2346` (plus `decideApproval` optional `target` and `uploadConversationData`)
- Modify: `web/src/lib/chat.ts` (add reopen stream helper constant/predicate while keeping sole `new EventSource` at `:287` untouched!)
- Create: `web/src/components/ChatDataUploadCard.tsx`
- Create: `web/src/components/ChatActionCards.tsx`

**Interfaces & Exact Rules:**
- `web/src/lib/m2c_helpers.ts` (zero `import` / `export ... from`):
  - Types & pure helpers: `DeepLinkSpec`, `ChatCardSpec`, `ChatCardAction`, `validateDeepLink(raw: unknown): DeepLinkSpec | null` (whitelist `view`/`step`/`subview`, reject `..`, leading `/`, URL schemes, `\`, control chars), `validateUploadCandidate(fileName: string, sizeBytes: number, maxBytes?: number)`, `shouldReopenStream(prevState: string | null): boolean` (true for `"done"` and `"failed"`), `formatTargetOption(target: { alias: string; host?: string; gpu?: string })`, `parseChatCards(raw: unknown)`, `parseChatLinks(raw: unknown)`, `isTrainDeployApproval(kind: string, payload: Record<string, unknown> | undefined)`.
- `web/src/lib/api.ts`:
  - Extend `ChatTextContent` (`cards?`, `links?`), `ChatTrainReportContent` (`links?`), `ConversationDetail` (`approval_details?`, `targets?`).
  - Update `decideApproval` to accept optional `target?: string | null` and export `uploadConversationData(token, cid, file, onProgress?)`.
- `web/src/components/ChatDataUploadCard.tsx`:
  - Supports drag-and-drop & file picker for `.jsonl`/`.json`/`.csv`/`.xlsx` (pre-project calls `uploadConversationData` and emits staging path preview + quick button to insert/send `data_path`; post-project offers deep-link `<button type="button">` to `#step-1` `data_lab`).
- `web/src/components/ChatActionCards.tsx`:
  - Exports `ChatContextBar` (displays `project`, `job_id`, `state`, `stage` + quick `<button type="button">` deep links to Workspace/Logs/Eval/Playground/Export), `DeployTargetApprovalCard` (renders dropdown of `"local"` + key-stripped `targets` for pending train deploy cards and calls `onDecide(id, "approve", selectedTarget)`), and `ChatEmbeddedCards` (renders `cards` & `links` with `<button type="button">` ONLY).
- **Hygiene rules (all new `.tsx`):**
  - ZERO `<a href>` (only `<button type="button">`).
  - ZERO `new EventSource`.
  - ZERO `#hex` / `rgb()` / `rgba()` (scanned on raw `content`, including comments!) / `hsl()` / `hsla()`.
  - ZERO TS `any`, ZERO `dangerouslySetInnerHTML`, ZERO `window.confirm`/`alert`/`prompt`, ZERO bare `✓`/`✗`.

- [ ] **Step 1: Create `web/src/lib/m2c_helpers.ts` and extend `web/src/lib/api.ts` & `web/src/lib/chat.ts`**
- [ ] **Step 2: Create `web/src/components/ChatDataUploadCard.tsx` and `web/src/components/ChatActionCards.tsx`**
- [ ] **Step 3: Verify build and existing scripts**
  - `pnpm -C web build && node web/scripts/check_m1d_monitoring.mjs && node web/scripts/check_m1e_eval_export.mjs && node web/scripts/check_m2b_hub.mjs`
- [ ] **Step 4: Commit**
  - `git add web/src/lib/m2c_helpers.ts web/src/lib/api.ts web/src/lib/chat.ts web/src/components/ChatDataUploadCard.tsx web/src/components/ChatActionCards.tsx`
  - `git commit -m "feat(web,chat): 新增 m2c_helpers、拖拽上传卡片与嵌入动作/目标审批卡片"`

---

### Task 6: `ChatView.tsx` Integration, `App.tsx` Deferred `pendingDeepLink`, CSS Tokens & `check_m2c_chat.mjs`

**Files:**
- Modify: `web/src/components/ChatView.tsx` (preserve `check_m1a_fixes.mjs:195-206` assertions; wire `ChatContextBar`, `DeployTargetApprovalCard`, `ChatEmbeddedCards`, `ChatDataUploadCard`, `onNavigateDeepLink`, `shouldReopenStream` for both `"done"` and `"failed"`, `approval_details` & `targets`)
- Modify: `web/src/App.tsx` (pass `onNavigateDeepLink` to `<ChatView />` at `:2256`; add `pendingDeepLink` state and deferred `useEffect` strictly **after** `useEffect([selected])` `:460-474` and `useEffect([view])` `:486-488`; preserve all `#step-1..5` anchors and exact JSX counts)
- Modify: `web/src/styles.css` (append `chat-m2c-*` classes using CSS theme tokens ONLY — zero raw color literals)
- Create: `web/scripts/check_m2c_chat.mjs` (11th frontend check script)

**Interfaces & Exact Rules:**
- `web/src/components/ChatView.tsx`:
  - Add optional `onNavigateDeepLink?: (link: DeepLinkSpec) => void` prop.
  - Seed `approvalDetails` & `targets` from `ConversationDetail`.
  - Render `DeployTargetApprovalCard` for pending `kind === "deploy"` train cards (`isTrainDeployApproval`).
  - Render `ChatEmbeddedCards` on `text` messages with `cards`/`links` and links on `train_report` messages.
  - Render `ChatContextBar` inside `chat-shell` and toggleable/inline `ChatDataUploadCard` for pre-project upload (or on `open_upload` card action).
  - In `sendText` (`:659`), replace `const wasFailed = stateRef.current === "failed";` with `const wasClosed = shouldReopenStream(stateRef.current);` so sending in both `"done"` and `"failed"` resets `streamLost` and bumps `streamEpoch`.
  - Preserve `shouldReloadCreatedConversation`, `detailCause`, and failed-no-error fallback wording (`check_m1a_fixes.mjs:195-206`).
- `web/src/App.tsx`:
  - Add `const [pendingDeepLink, setPendingDeepLink] = useState<DeepLinkSpec | null>(null);`.
  - Place deferred `useEffect` strictly **after** `useEffect([selected])` (`:460-474`) and `useEffect([view])` (`:486-488`):
    1. If `pendingDeepLink.project` is missing from `projects`, call `fetchProjects(token)` once to refresh before `setSelected`.
    2. Set `view` to target (`"workspace"` / `"playground"` / `"doctor"` / `"home"` / `"chat"`).
    3. If `subview === "synth"` or `subview === "public_hub"`, switch `uiMode` to `"simple"` (and set `setSynthWizardOpen(true)` for `"synth"`).
    4. Wait until `selected === pendingDeepLink.project` (when project specified) and `view === pendingDeepLink.view` so `[selected]`/`[view]` cleanup effects have already run, then set `logTarget` / `seriesTarget` (when `job_id` present) and scroll to `step` anchor, then clear `pendingDeepLink`.
  - Keep `#step-1` ordering (`<DataLabPanel` < `<SynthDataWizard` < `<PublicDatasetPanel` < `id="step-2"`), dev branch (`<ModelConfigPanel` < `<ProjectCodePage`, zero `<details>` in `devSlice`), and exact self-closing JSX counts (`ExportDeployPanel`=1, `DevExportCard`=2, `PlaygroundPanel`=3, `DataReports`=3, `SynthDataWizard`=1, `PublicDatasetPanel`=1).
- `web/scripts/check_m2c_chat.mjs`:
  - Imports & runtime-tests pure helpers from `../src/lib/m2c_helpers.ts` (`validateDeepLink` rejections & allowlist, `validateUploadCandidate`, `shouldReopenStream` true for `done`/`failed` and false for `cancelled`/`running`, `isTrainDeployApproval`, `parseChatCards`, `parseChatLinks`).
  - Scans `ChatDataUploadCard.tsx`, `ChatActionCards.tsx`, and `ChatView.tsx` for zero `#hex`/`rgb`/`hsl` (raw content), zero TS `any`, zero `dangerouslySetInnerHTML`, zero `new EventSource`, zero `confirm|alert|prompt`, zero `<a href`, zero bare `✓`/`✗`.
  - Asserts `web/src/lib/chat.ts` keeps exactly 1 `new EventSource`.
  - Asserts `styles.css` non-theme blocks have zero raw colors and every `chat-m2c-*` class used in the M2-C components exists in `styles.css`.
  - Asserts `App.tsx` places `pendingDeepLink` effect strictly AFTER `useEffect([selected])` and `useEffect([view])`, passes `onNavigateDeepLink` to `<ChatView`, and preserves all JSX counts.
  - Asserts `api.ts` exports `uploadConversationData` and `decideApproval` accepts `target`.

- [ ] **Step 1: Update `ChatView.tsx`, `App.tsx`, and append `chat-m2c-*` theme-token CSS to `styles.css`**
- [ ] **Step 2: Create `web/scripts/check_m2c_chat.mjs`**
- [ ] **Step 3: Run full Frontend Gate (all 11 check scripts + `pnpm -C web build`)**
  - `pnpm -C web build && node web/scripts/check_error_text.mjs && node web/scripts/check_chart.mjs && node web/scripts/check_sse_frames.mjs && node web/scripts/check_m1a_fixes.mjs && node web/scripts/check_m1b_onboarding.mjs && node web/scripts/check_m1c_data_selector.mjs && node web/scripts/check_m1d_monitoring.mjs && node web/scripts/check_m1e_eval_export.mjs && node web/scripts/check_m2a_distill.mjs && node web/scripts/check_m2b_hub.mjs && node web/scripts/check_m2c_chat.mjs`
- [ ] **Step 4: Run full Backend Gate**
  - `uv run pytest -q && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh`
- [ ] **Step 5: Commit**
  - `git add web/src/components/ChatView.tsx web/src/App.tsx web/src/styles.css web/scripts/check_m2c_chat.mjs`
  - `git commit -m "feat(web,chat): 接入嵌入卡片/拖拽上传/延迟深链与 check_m2c_chat 自检"`
