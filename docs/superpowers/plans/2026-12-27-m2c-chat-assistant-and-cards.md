# M2-C Chat Assistant Closure, Selector/Target Binding, Embedded Cards & Deep Links Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver M2-C (`REQ-ECO-004`, `REQ-ECO-005`): zero-DDL `chat.db` backward-compatible extension (`TextContent`/`TrainReportContent` optional `cards`/`links` omitted when `None`, strict bounded `DeepLink`/`CardAction`/`ChatCard`, `chat.latest_event_seq`, atomic `payload_updates` on `chat.decide_approval`); `DONE` unlock (`MESSAGE_CLOSED_STATES = {CANCELLED}`, edge #14 `done -> clarifying`, in-place post-train actions without clobbering `conversations.job_id`, SSE replay `terminal` + `initialCursor` fix); no-`data_path` triage (`SLOT_DATA_STRATEGY` in `planner-state.json`), novice default acceptance, and expanded `_MODEL_TOKEN` + catalog + `"auto"`; `TOOL_REGISTRY` additions (`selector.recommend`, `target.list`, `eval.run`, `model.export`, `playground.status`) with strict layering (`EXEC_LIST_TARGETS`, `EXEC_PREFLIGHT_REMOTE`, single-slot `register_remote_deploy_preflight`); `_code_generate` forwarding `method` (`auto_method=True` default, Darwin-only fallback) and `target` into `NewProjectOptions` + `selector.recommend` wired into `_run_staging_chain` (local hardware profile + L2 atomic write/audit; remote skips rewrite safely); deploy card target reading & pending target override (single `decide_approval` transaction + fingerprint includes `target` + passes `decided`); `LlmChatBackend` confirm-loop/all-intent fix + `RuleChatBackend` `DONE`/post-train emitter guard + `_ACTION_WORDS` precedence + `BRIEF_KEY` phase guard + `_approved_card` strict matching + full action routing (`logs`, `diagnose`, `targets`, `eval`, `export`, `playground`, `reopen`); `POST /api/conversations/{cid}/uploads` streaming pre-project upload (HTTP 413 cap, `CID_PATTERN`, `unquote` validation, full cleanup, `asyncio.to_thread`, TTL cleanup, symlink-safe) + canonical `approval_details`/key-stripped `targets`/`last_event_seq` on `GET /api/conversations/{cid}`; and `m2c_helpers.ts`, `api.ts` runtime parsers (`parseTextContent`, `parseTrainReportContent`, `getConversation`), `chat.ts` `initialCursor`/`currentState` guard, `ChatDataUploadCard.tsx`, `ChatActionCards.tsx`, `ChatView.tsx`, `App.tsx` deferred `pendingDeepLink` (missing-project exit + all `view`/`step`/`subview` behaviors), CSS theme tokens, and 11th check script `web/scripts/check_m2c_chat.mjs`.

**Architecture:** Strictly obey `AGENTS.md §3.1`, `AGENTS.md §3.5`, `AGENTS.md §4 #2/#4/#8/#11`, and `scripts/fitness_check.sh`:
- `src/ftflow/core/chat.py` and `src/ftflow/core/workspace.py` stay leaf-level domain modules (zero imports from `api`/`supervisor`/`runtime`/`agent`/`deploy`/`cli`; remote deploy preflight enters `core/chat.py` via single-slot `register_remote_deploy_preflight`, matching `hardware.register_remote_runner` at `core/hardware.py:251`).
- `src/ftflow/agent/tools.py` imports zero `api`/`supervisor`/`deploy`/`runtime`; `EXEC_LIST_TARGETS` and `EXEC_PREFLIGHT_REMOTE` are enriched unconditionally via `setdefault` on `executors_map` in `src/ftflow/api/app.py:390` and `src/ftflow/cli/main.py:2687` (`src/ftflow/cli/` has zero `fastapi` imports). `selector.recommend` uses `hardware.profile("local", root)` only when `target == "local"` (since `orchestrate.preflight_deploy` returns `list[runner.Check]`, not `HardwareProfile`).
- `src/ftflow/agent/planner.py` owns `SLOT_DATA_STRATEGY`, `DEFAULT_NOVICE_ACCEPTANCE`, `_MODEL_TOKEN`, `LlmChatBackend` all-intent + loop fix (`LLM_SYSTEM_PROMPT` + `LLM_INTENTS`), `RuleChatBackend` non-editable-state emitter guard, `_ACTION_WORDS` precedence, `BRIEF_KEY` phase guards, `_approved_card` strict matching, staging `selector.recommend` hook, and post-train action routing (`eval`/`export` never call `chat.set_job`).
- `src/ftflow/api/routes_chat.py` keeps `"approvals": {aid: status}` intact while adding canonical `"approval_details"` (`dict[str, dict[str, Any]]`), key-stripped `"targets"` (`list[dict[str, Any]]` with `"local"` first, identical to `target.list`), and `"last_event_seq"` (`int`), adds streaming `POST /api/conversations/{cid}/uploads` (HTTP `413` via `problem_response`, `CID_PATTERN`, `unquote` filename checks, `shutil.rmtree` cleanup on all failures, `asyncio.to_thread(importer.preview_upload, ...)`, `Idempotency-Key` exemption, TTL cleanup), validates `ApprovalDecisionRequest.target` + preflight BEFORE atomic `chat.decide_approval(..., payload_updates=...)` (with `"target"` in `request_fingerprint` and passing `decided` to `run_decision_consequences`), and derives SSE `terminal` from current `conversation.state`.
- `web/src/lib/m2c_helpers.ts` (zero-import erasable TS) + `api.ts` runtime parsers + `chat.ts` (`initialCursor` + non-terminal `currentState` replay guard, sole `new EventSource` at `:287`) + `ChatDataUploadCard.tsx` + `ChatActionCards.tsx` + `ChatView.tsx` (sync/clear `approvalDetails`/`targets`/`lastEventSeq` across all 5 lifecycle points) + `App.tsx` (`pendingDeepLink` effect strictly after `useEffect([selected])` `:460-474` and `useEffect([view])` `:486-488`, missing-project exit) use `<button type="button">` ONLY (zero `<a href>`) and keep all 10 existing `web/scripts/check_*.mjs` green plus new `check_m2c_chat.mjs`.

**Tech Stack:** Python 3.12 (`uv`, Pydantic v2, PyYAML, FastAPI, SQLite, pytest, ruff, mypy — zero new Python deps, `uv.lock` stays 35 pkgs), React 19.3 + TypeScript 5.9 + Vite 8.3 (`pnpm` — zero new npm deps), Node.js 22 native erasable-TS check scripts (`.mjs`).

**Spec:** `docs/spec/prd-v1.0.md §6.4` (lines 160–161: `REQ-ECO-004`, `REQ-ECO-005`), `§11` (line 304), `§12.2` (lines 363–364) · **ADR:** `docs/adr/0031-m2c-chat-assistant-and-cards.md`

## Global Constraints

- **Frozen files (zero diff vs `ab41cd7`):** `pyproject.toml`, `uv.lock` (35 packages), `web/package.json`, `web/pnpm-lock.yaml`, `src/ftflow/core/assets/tutorial/raw.jsonl`, `src/ftflow/core/spec.py`, `tests/golden/project_schema.json`, `src/ftflow/adapters/container.py`, `src/ftflow/core/settings.py`, `src/ftflow/core/importer.py`, `src/ftflow/core/data_workbench.py`, `src/ftflow/core/models.py`, `src/ftflow/core/model_pull.py`, `src/ftflow/agent/dataset_hub.py`, `src/ftflow/api/{routes_projects,routes_ops,routes_data,routes_models,routes_targets,routes_export,routes_playground}.py`, `web/src/components/{DataLabPanel,SynthDataWizard,PublicDatasetPanel,DataReports,ModelConfigPanel,ModelCatalogModal,ModelPullCard,PlaygroundPanel,ExportDeployPanel,DevExportCard,HomeView}.tsx`, and `AGENTS.md` (currently **388 lines / 32,559 bytes** — only **209 bytes** headroom under 32 KiB; do NOT modify!).
- **Environment:** If `~/.cache/uv` is unwritable, set `UV_CACHE_DIR=<repo>/.cache/uv` and `UV_PYTHON_INSTALL_DIR=<repo>/.cache/uv-python` (`AGENTS.md §1.1`).
- **Function limits (`AGENTS.md §4 #2`):** Every new or refactored function, method, helper, and route handler stays `<= 5` parameters (group options into dataclasses/Pydantic models) and `<= 50` lines. Note legacy exemptions where existing public signatures already have `>= 6` params (`chat.decide_approval` keyword-only `payload_updates`; `api.ts:2657` `decideApproval` takes an optional trailing options object `{ target?: string | null }` rather than a 7th positional param).
- **Layer purity (`scripts/fitness_check.sh`):** Zero reverse imports (`api`/`supervisor`/`runtime`/`agent`/`deploy`/`cli`) in `src/ftflow/core/`, zero `supervisor` imports in `src/ftflow/deploy/`, zero `"llamafactory"`/`"unsloth"` literals in `src/ftflow/core/` outside `core/spec.py`, zero `api`/`supervisor`/`deploy`/`runtime` imports in `src/ftflow/agent/tools.py`, and zero `fastapi` imports in `src/ftflow/cli/`.
- **Repo-verified compatibility locks (at `ab41cd7`):**
  1. `chat.db` SQLite `CHECK` constraints (`src/ftflow/core/chat.py:344-428`) stay unchanged (Zero-DDL).
  2. `TextContent(text="x").model_dump(mode="json") == {"text": "x"}` stays preserved (`tests/test_chat_contract.py:174`, `tests/test_chat_store.py:96,217`, `tests/test_api_chat.py:380`, `tests/test_api_chat_sse.py:106`).
  3. `STREAM_TERMINAL_STATES` stays `{DONE, FAILED, CANCELLED}` (`tests/test_api_chat_sse.py:127-154` keeps passing).
  4. `tests/test_chat_backends.py:72-82` (`test_req_m1_003_rule_backend_clarify_no_key`), `:193-200` (`test_req_m1_003_rule_skip_rejected_on_required_slot`), `:232-243` (`test_req_m1_003_rule_acceptance_unparsed_degrades`), and `tests/test_agent_tools_chat.py:197-208` (`test_req_m1_005_task_analyze_gaps_and_evidence`) stay green unmodified.
  5. `GET /api/conversations/{cid}` preserves `"approvals": {aid: status}` (`tests/test_api_chat.py:123`).
  6. `routes_targets.py:59-63` `_public_target` convention: SSH `"key"` MUST be popped from `target.list` tool output and `GET /api/conversations/{cid}` `targets`; both share the exact `list[dict[str, Any]]` shape with `"local"` first.
  7. `eval.run` enforces R2 `audit.audit_overlaps(project_dir, require_splits=True)` (`core/audit.py:386`) and propagates `result.get("exit_code") or EXIT_LEAK`. `model.export` never invokes `llama_cpp.install_llama_cpp` (`core/llama_cpp.py:551`).
  8. `conversations.job_id` stores ONLY the primary training job (`core/chat.py:353,1189-1194`); post-train `eval`/`export` jobs never call `chat.set_job`.
- **Pre-M2-C Test Reconciliation (updated intentionally in Task 1):**
  - `tests/test_chat_contract.py:54-94` -> add `("done", "clarifying")` (14 edges); keep `("done", "running")` and `("briefing", "running")` illegal (code `31`); assert `("cancelled", "clarifying")` illegal (code `31`).
  - `tests/test_chat_contract.py:364-392` -> `MESSAGE_CLOSED_STATES == frozenset({ConversationState.CANCELLED})`; `done` and `failed` pass `ensure_message_open`; `cancelled` raises `EXIT_INVALID_STATE = 31`.
  - `tests/test_chat_store.py:26-34` -> add `"done"` path to `PATH_TO_STATE` so `test_every_legal_transition_appends_exactly_one_event` verifies edge #14.
  - `tests/test_chat_store.py:153-159` -> assert `done -> running` and `cancelled -> clarifying` raise `EXIT_INVALID_STATE = 31`, and `done -> clarifying` succeeds while retaining prior `running -> done` audit row.
- **Frontend static guards (10 existing `web/scripts/check_*.mjs`, verified at `ab41cd7`):**
  - `check_m1a_fixes.mjs:195-220`: keep `shouldReloadCreatedConversation`, `detailCause`, failed-no-error fallback wording (`:195-206`), AND `setNotice(null)` inside `openConversation`..`useEffect(`, `leaveConversation`..`const reload =`, and `handleCreate`..`const sendText =` (`:208-220`) in `ChatView.tsx`.
  - `check_m1c_data_selector.mjs:416-479` & `check_m2a_distill.mjs:408-424` & `check_m2b_hub.mjs:407-456`: `#step-1` order `<DataLabPanel` (`App.tsx:1848`) < `<SynthDataWizard` (`:1872`) < `<PublicDatasetPanel` (`:1900`) < `id="step-2"` (`:1911`) < `<ModelConfigPanel` (`:1913`) < `id="step-3"` (`:1942`); dev branch `<ModelConfigPanel` (`:2079`) < `<ProjectCodePage` (`:2099`) with zero `<details` inside `devSlice`; `ChatView` at `:2256`.
  - `check_m1d_monitoring.mjs:412-418`: `new EventSource` strictly `1` in `web/src/lib/chat.ts:287` and `0` elsewhere.
  - `check_m1e_eval_export.mjs:222-268,397-456` & `check_m2a_distill.mjs:484-487` & `check_m2b_hub.mjs:139,423-435`: exact self-closing JSX counts (`ExportDeployPanel`=1, `DevExportCard`=2, `PlaygroundPanel`=3, `DataReports`=3, `SynthDataWizard`=1, `PublicDatasetPanel`=1); all `web/src/**/*.tsx` have zero `#hex` / `rgb()` / `rgba()` (scanned on **raw `content`**, including comments!), zero `hsl()` / `hsla()`, zero TS `any`, zero `dangerouslySetInnerHTML`, zero `confirm/alert/prompt` (except `ProjectCodePage.tsx`), zero bare `✓`/`✗`, zero external `<a href>` (use `<button type="button">` in all M2-C components!).
  - `web/src/lib/m2c_helpers.ts`: zero `import` / `export ... from`, Node 22 native erasable TS syntax only.
- **Commit hygiene:** Explicit paths only (`git add <file>...`), never `git add -A`.
- **Backend gate:** `uv run pytest -q && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh` (VM baseline from `AGENTS.md §1.1`, 2026-12-27: 1359 passed, 2 known VM baseline failures + 1 timing flake passing solo, 1 skipped).
- **Frontend gate:** `pnpm -C web build && node web/scripts/check_error_text.mjs && node web/scripts/check_chart.mjs && node web/scripts/check_sse_frames.mjs && node web/scripts/check_m1a_fixes.mjs && node web/scripts/check_m1b_onboarding.mjs && node web/scripts/check_m1c_data_selector.mjs && node web/scripts/check_m1d_monitoring.mjs && node web/scripts/check_m1e_eval_export.mjs && node web/scripts/check_m2a_distill.mjs && node web/scripts/check_m2b_hub.mjs && node web/scripts/check_m2c_chat.mjs`.

## Review Focus

1. **Zero-DDL, strict bounds, `None`-omission serialization, edge #14, `latest_event_seq` & atomic `decide_approval`**: `TextContent(text="x").model_dump(mode="json")` equals `{"text": "x"}`; `DeepLink.report_ref` matches strict relative-path allowlist, `job_id` matches `^[A-Za-z0-9._-]{1,64}$`, `ChatCard.payload` bounds enforced, `CardAction` cross-field validated, list `max_length` caps enforced; `MESSAGE_CLOSED_STATES == {CANCELLED}` (`ensure_message_open` docstring updated) while `STREAM_TERMINAL_STATES` keeps `{DONE, FAILED, CANCELLED}`; `done -> running` and `cancelled -> clarifying` remain illegal (`EXIT_INVALID_STATE = 31`); `decide_approval(..., payload_updates=...)` updates payload & status in ONE `BEGIN IMMEDIATE` transaction; single-slot `register_remote_deploy_preflight` + safe `yaml` load + `FtwError` catch in `_create_deploy_card`. → **Task 1**.
2. **Layer purity, local-only `selector.recommend` + L2 audit, unconditional `executors_map` wiring, `_require_approval` `params` & `_eval_run` idempotency**: `agent/tools.py` zero `api`/`supervisor`/`deploy`/`runtime` imports, `core/chat.py` zero `deploy` imports, `cli/` zero `fastapi` imports; `executors_map` enriched unconditionally via `setdefault` in `api/app.py` and `cli/main.py` (no `planner.py` edits in Task 2); `selector.recommend` uses `hardware.profile("local", root)` only on `target == "local"` (remote returns `{feasible: None, applied: False, choices: [], warning: ...}`), L2 apply validates Spec + `assert_no_symlink_chain` + atomic write + `append_project_audit`, CPU-safe on `choices == []`; `target.list` pops `"key"` with `"local"` first; `_require_approval` takes optional `params` and bypasses only `TOOL_MODEL_EXPORT` with `StrictBool` `dry_run is True`; `_eval_run` runs idempotency lifecycle + `audit_overlaps(require_splits=True)` + propagates `exit_code or EXIT_LEAK`; `model.export` never invokes `llama_cpp.install_llama_cpp`. → **Task 2**.
3. **LLM all-intent + confirm loop, `RuleChatBackend` emitter guard, `_ACTION_WORDS` precedence, `BRIEF_KEY` phase guard, `_approved_card` strict match & `ACTION_REOPEN` guard**: `LLM_SYSTEM_PROMPT` & `LLM_INTENTS` include `edit_code`; `_edit_intent_turn` runs before LLM call; `_resolve_llm` covers `BRIEFING` + `confirm`/`revise`/`off_topic`, `INTENT_ACTION` (`_detect_actions` + allowlist), `INTENT_EDIT`; `RuleChatBackend.turn` / `_resolve_complete` never emit `BRIEF_KEY` or `"简报已就绪"` in `STAGING`/`RUNNING`/`DONE`; specific `_ACTION_WORDS` suppress generic `"开始"`; `_approved_card(action=None)` matches only `None | "" | "train"`; `ACTION_REOPEN` guarded to `DONE` and clears `slots`/`data_strategy`/`approval_id`/`deploy_failed`; post-train `eval`/`export` never overwrite `conversations.job_id`. → **Task 3**.
4. **SSE replay bug, `last_event_seq`, HTTP 413 upload hardening, canonical schemas & `decide_conversation_approval` race/stale fix**: `_collect_chat_events` computes `terminal` from current `conversation.state`; `GET /api/conversations/{cid}` returns canonical `approval_details`, `targets`, and `last_event_seq`; `POST /api/conversations/{cid}/uploads` validates `CID_PATTERN` + raw/`unquote` filename, exempts `Idempotency-Key`, cleans stale uploads (TTL) and cleans `<upload_id>` dir on all failures, returns HTTP `413` via `problem_response` (not `EXIT_SOURCE`/502), checks `assert_no_symlink_chain`, runs `importer.preview_upload` via `asyncio.to_thread`, rejects `cancelled` (`409`); `decide_conversation_approval` includes `"target"` in `request_fingerprint`, validates target & preflight BEFORE atomic `decide_approval(..., payload_updates=...)`, and passes `decided` (not stale `record`) to `run_decision_consequences`. → **Task 4**.
5. **Frontend runtime parsers, `initialCursor` SSE guard, `ChatView` 5-point sync, static locks & deferred `pendingDeepLink` completeness**: `api.ts` updates `parseTextContent`, `parseTrainReportContent`, `getConversation`, plus new helpers and `decideApproval` options object; `chat.ts` supports `initialCursor` & non-terminal `currentState` replay guard with sole `new EventSource` (`:287`); `m2c_helpers.ts` zero imports; `<button type="button">` only (zero `<a href>`); zero raw colors even in `.tsx` comments; `ChatView.tsx` keeps `check_m1a_fixes.mjs:195-220` and syncs/clears `approvalDetails`/`targets`/`lastEventSeq` across all 5 points; `App.tsx` `pendingDeepLink` effect strictly AFTER `useEffect([selected])` (`:460-474`) and `useEffect([view])` (`:486-488`), exits cleanly on missing project, and covers all `view`/`step`/`subview` values; all 11 `check_*.mjs` pass. → **Tasks 5, 6**.

---

### Task 1: Zero-DDL `chat.py` Extension, `DONE` Unlock, `latest_event_seq`, Atomic `decide_approval`, Deploy Hook & `workspace.NewProjectOptions.target`

**Files:**
- Modify: `src/ftflow/core/chat.py:53-60, 113-130, 178-182, 233-246, 314-340, 508-515, 1085-1155, 1285-1349, 1478-1484` (plus `import yaml`, `CID_PATTERN`)
- Modify: `src/ftflow/core/workspace.py:179-210`
- Modify: `tests/test_chat_contract.py:54-94, 364-392` (plus new round-trip & strict validation tests for `DeepLink`, `CardAction`, `ChatCard`, `None`-omission)
- Modify: `tests/test_chat_store.py:26-34, 153-159` (plus tests for `latest_event_seq`, `decide_approval(..., payload_updates=...)`, `_create_deploy_card` target reading, corrupt `project.yaml` fallback, single-slot `register_remote_deploy_preflight` & `FtwError` catch)
- Verify: `tests/test_chat_job_report.py`

**Interfaces & Exact Rules:**
- `src/ftflow/core/chat.py`:
  - `import yaml`; define/export `CID_PATTERN = r"^conv-\d{8}-\d{6}-[0-9a-f]{4}$"` (matching `agent/tools.py:87`, zero reverse imports).
  - `MESSAGE_CLOSED_STATES = frozenset({ConversationState.CANCELLED})`; update `ensure_message_open` docstring at `:509` (`done/cancelled` -> `cancelled`); keep `STREAM_TERMINAL_STATES = frozenset({DONE, FAILED, CANCELLED})` and `TERMINAL_STATES = STREAM_TERMINAL_STATES`.
  - Add `(ConversationState.DONE, ConversationState.CLARIFYING)` (#14) to `LEGAL_TRANSITIONS`.
  - Add strict Pydantic models (`Strict`, `extra="forbid"`):
    - `DeepLink`: `view` (`Literal["home", "workspace", "playground", "chat", "doctor"]`), `project: str | None = None` (`PROJECT_NAME_PATTERN`), `step: Literal["step-1", "step-2", "step-3", "step-4", "step-5"] | None = None`, `subview: Literal["data_lab", "synth", "public_hub", "model_config", "recommend", "eval", "export", "code", "logs", "series"] | None = None`, `job_id: str | None = None` (`max_length=64`, regex `^[A-Za-z0-9._-]{1,64}$`), `report_ref: str | None = None` (`max_length=256`, strict relative-path allowlist regex `^[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*$` rejecting `..` and `.` segments, leading `/`, `%2e`, `:`, `\`, whitespace, control chars), `label: str | None = Field(default=None, max_length=40)`.
    - `CardAction`: `id: str` (`max_length=48`), `label: str` (`max_length=24`), `kind: Literal["send_message", "deep_link", "open_upload", "reopen"]`, `text: str | None = Field(default=None, max_length=500)`, `link: DeepLink | None = None`, plus `@model_validator(mode="after")` requiring non-empty `text` when `kind == "send_message"` and non-null `link` when `kind == "deep_link"`.
    - `ChatCard`: `kind: Literal["upload_data", "data_branch", "selector_summary", "target_picker", "post_train", "export_summary", "eval_summary", "playground_status", "logs_excerpt", "diagnose_summary"]`, `title: str` (`max_length=80`), `summary: str = ""` (`max_length=300`), `payload: dict[str, Any] = Field(default_factory=dict)` (validator: keys `<= 32`, depth `<= 4`, serialized JSON bytes `<= 16_384`), `actions: list[CardAction] = Field(default_factory=list, max_length=8)`, `links: list[DeepLink] = Field(default_factory=list, max_length=8)`.
  - Extend `TextContent` (`cards: list[ChatCard] | None = Field(default=None, max_length=8)`, `links: list[DeepLink] | None = Field(default=None, max_length=12)`) and `TrainReportContent` (`links: list[DeepLink] | None = Field(default=None, max_length=12)`) with `@model_serializer(mode="wrap")` dropping keys whose value is `None` so `TextContent(text="x").model_dump(mode="json") == {"text": "x"}` stays exact.
  - Add `latest_event_seq(root: Path, cid: str) -> int` next to `events_after` (`:1478`), returning `SELECT COALESCE(MAX(seq), 0) FROM chat_events WHERE conversation_id = ?` (`0` if none).
  - Add **single-slot** callback `RemoteDeployPreflight = Callable[[Path, str, str], list[dict[str, Any]]]`, `_REMOTE_DEPLOY_PREFLIGHT: RemoteDeployPreflight | None = None`, and `register_remote_deploy_preflight(fn: RemoteDeployPreflight | None)` (matches `hardware.register_remote_runner` `:248-254`; idempotent on repeated `create_app()`, zero `deploy` import in `core/`).
  - Update `_create_deploy_card(root, cid, project)`: safely load `projects/<project>/project.yaml` via `yaml.safe_load`, guard missing/corrupt/non-dict file and invalid `training.target` (defaulting to `"local"`), set `scope_key = f"deploy:{project}:{target}"`; when `target != "local"` and hook registered, call hook inside `try ... except FtwError` (recording a failed check entry `ok=False` instead of aborting `on_job_terminal`; if unregistered record safe fallback entry); update `summary` with `target={target}`.
  - Extend `decide_approval(root, cid, approval_id, decision, *, note: str | None = None, decided_by: str = "human", payload_updates: Mapping[str, Any] | None = None) -> ApprovalRecord` (legacy signature exemption per `AGENTS.md §4 #2`): inside its **single `BEGIN IMMEDIATE` transaction** (`:1108-1143`), merge `payload_updates` into `payload` (preserving reserved key `decision_note` when `note` is set) and atomically update `status`, `decided_at`, `decided_by`, and `payload_json` with `WHERE id = ? AND status = 'pending'` (eliminating TOCTOU race between concurrent approvals; no separate `update_pending_approval_payload` function).
- `src/ftflow/core/workspace.py:179-210`:
  - Add `target: str | None = None` to `NewProjectOptions` (5 fields total).
  - In `_apply_spec_options`, set `spec.setdefault("training", {})["target"] = opts.target` when `opts.target` is non-empty.
  - Note: `workspace.py:194` only selects `"lora"` on `platform.system() == "Darwin"`; Linux CPU VMs keep template default when `selector.recommend` finds `choices == []`.

- [ ] **Step 1: Update & write failing tests**
  - Update `tests/test_chat_contract.py:54-94, 364-392` and `tests/test_chat_store.py:26-34, 153-159` per Pre-M2-C Test Reconciliation table.
  - Add tests covering `TextContent(text="x").model_dump(mode="json") == {"text": "x"}`, `TextContent` with `cards`/`links` round-trip, `TrainReportContent` with `links` round-trip, `DeepLink` (`report_ref` allowlist rejecting `..`, `.`, `/abs`, `%2e`, `:`, `\\`, spaces, control chars; `job_id` regex), `CardAction` cross-field checks, `ChatCard.payload` (keys/depth/bytes) & list `max_length` caps, `latest_event_seq` (`0` and max seq), `decide_approval(..., payload_updates=...)` atomic merge on pending vs approved/expired (`EXIT_APPROVAL_DECIDED = 32`), `_create_deploy_card` safe `yaml` fallback + single-slot `register_remote_deploy_preflight` + `FtwError` catch, and `workspace.new_project` writing `training.target` via `NewProjectOptions(target="gpu198")`.
- [ ] **Step 2: Run targeted tests to confirm red**
  - `uv run pytest tests/test_chat_contract.py tests/test_chat_store.py -q`
- [ ] **Step 3: Implement `src/ftflow/core/chat.py` and `src/ftflow/core/workspace.py`**
- [ ] **Step 4: Run targeted tests & static checks**
  - `uv run pytest tests/test_chat_contract.py tests/test_chat_store.py tests/test_chat_job_report.py -q && uv run ruff check src/ftflow/core/chat.py src/ftflow/core/workspace.py tests/test_chat_contract.py tests/test_chat_store.py && uv run mypy && bash scripts/fitness_check.sh`
- [ ] **Step 5: Commit**
  - `git add src/ftflow/core/chat.py src/ftflow/core/workspace.py tests/test_chat_contract.py tests/test_chat_store.py`
  - `git commit -m "feat(chat,core): 扩展零 DDL 卡片/深链模型、解锁 DONE 边 #14 与单事务目标部署审批"`

---

### Task 2: `TOOL_REGISTRY` Selector, Target, Eval, Export & Playground Tools + Unconditional Composition-Root Wiring

**Files:**
- Modify: `src/ftflow/agent/tools.py:48-85, 417-449, 486, 808-835, 1487-1582` (plus new param models & handlers; zero `api`/`supervisor`/`deploy`/`runtime` imports!)
- Modify: `src/ftflow/api/app.py:193-200, 386-399` (wire `EXEC_LIST_TARGETS`, `EXEC_PREFLIGHT_REMOTE` unconditionally via `setdefault` on `executors_map`, and single-slot `chat.register_remote_deploy_preflight`)
- Modify: `src/ftflow/cli/main.py:2662-2688` (wire `EXEC_LIST_TARGETS`, `EXEC_PREFLIGHT_REMOTE` unconditionally via `setdefault` on `executors_map`, and single-slot `chat.register_remote_deploy_preflight`; zero `fastapi` imports!)
- Modify: `tests/test_agent_tools_chat.py` (keep `:152`, `:197-208` green; add tests for 5 new tools, `_code_generate` forwarding `method`/`target`, `_require_approval(params=...)` `StrictBool` `dry_run` bypass, `_eval_run` idempotency + `exit_code or EXIT_LEAK`, local-only CPU-safe `selector.recommend` + L2 atomic write/audit + remote warning skip, SSH `"key"` stripping with `"local"` first, and `model.export` never calling `llama_cpp.install_llama_cpp`)

**Interfaces & Exact Rules:**
- New tool constants & executor keys in `src/ftflow/agent/tools.py`:
  - `TOOL_SELECTOR_RECOMMEND = "selector.recommend"` (`tier="L2"`, `params`: `project`, `target="local"`, `apply=False`, `allow_model_override=False`)
  - `TOOL_TARGET_LIST = "target.list"` (`tier="L1"`, `params`: `include_local=True`)
  - `TOOL_EVAL_RUN = "eval.run"` (`tier="L3"`, `approval_kind="deploy"`, `params`: `project`, `adapter=""`, `max_new_tokens=256`, `idempotency_key`)
  - `TOOL_MODEL_EXPORT = "model.export"` (`tier="L3"`, `approval_kind="deploy"`, `params`: `project`, `fmt="merged"`, `quant="q4_k_m"`, `adapter=""`, `dry_run: StrictBool = False`, `idempotency_key`)
  - `TOOL_PLAYGROUND_STATUS = "playground.status"` (`tier="L1"`, `params`: `project`)
  - `EXEC_LIST_TARGETS = "list_targets"`, `EXEC_PREFLIGHT_REMOTE = "preflight_remote"` (added to `EXECUTOR_KEYS`).
- `_require_approval(registry_spec: ToolSpec, approval: ApprovalLike, params: Any = None)` (`tools.py:417, 486`):
  - Bypass approval check **ONLY** when `registry_spec.name == TOOL_MODEL_EXPORT` and `getattr(params, "dry_run", False) is True` (`dry_run: StrictBool = False`).
  - `TOOL_TRAIN_DEPLOY`: allow only `payload.get("action") in (None, "", "train")`.
  - `TOOL_TRAIN_STOP`: require `action == "stop"`.
  - `TOOL_EVAL_RUN`: require `action == "eval"`.
  - `TOOL_MODEL_EXPORT` (`dry_run is False`): require `action == "export"`.
- `_code_generate` (`tools.py:808-834`):
  - Extract optional `method` from `params.spec["training"]["steps"][0]["method"]` and `target` from `params.spec["training"]["target"]`; pass `workspace.NewProjectOptions(brief=..., method=method, auto_method=(method is None), target=target)` into `workspace.new_project`.
- `_selector_recommend`:
  - **When `target != "local"`**: do **NOT** call `EXEC_PREFLIGHT_REMOTE` (because `orchestrate.preflight_deploy` at `deploy/orchestrate.py:322` returns `list[runner.Check]`, not `HardwareProfile`!). Return `{"feasible": None, "applied": False, "choices": [], "warnings": [], "warning": "远端目标暂未注入硬件画像执行器，已跳过自动改写 project.yaml"}` cleanly without failing or modifying `project.yaml`.
  - **When `target == "local"`**: call `hardware.profile("local", root)` (`core/hardware.py:404`) + `selector.recommend(...)` (`core/selector.py:891`).
  - When `recommendation.choices == []`: return `choices: []`, `warnings: [...]`, `applied: False` (CPU-safe, zero crash, zero `project.yaml` write; Linux CPU VMs keep template default).
  - When `apply=True` and a choice exists (`target == "local"`): preserve existing `project.yaml` `model.id` unless `allow_model_override=True`; validate via `spec.validate_mapping` (or reuse `generator.apply_recommendation` safe write path at `core/generator.py:772`), verify `paths.assert_no_symlink_chain`, write atomically (`tempfile` + `os.replace`), and append audit record via `lifecycle.append_project_audit(root, project, {...})` (`core/lifecycle.py:153`).
- `_target_list`:
  - Call `EXEC_LIST_TARGETS(root)`; strip `"key"` from every remote dict (`dict(row).pop("key", None)`); prepend `{"alias": "local", "label": "本机", "kind": "local"}` when `include_local=True` (identical `list[dict[str, Any]]` shape to `GET /api/conversations/{cid}` `targets`).
- `_eval_run`:
  - Run `jobs.idempotency_lookup` / `idempotency_claim` / `idempotency_bind` / `idempotency_release` (matching `tools.py:793/885/991/1237/1379`, scope `f"eval:{project}"`).
  - Run R2 `audit.audit_overlaps(project_dir, require_splits=True)` first; write `reports/leakage.json` safely (`paths.assert_no_symlink_chain`); on failure release idempotency claim and raise `FtwError(..., code=int(result.get("exit_code") or EXIT_LEAK))` (matching `tools.py:1476`); else call `runner.describe_eval` + `EXEC_START_DETACHED` and bind `job_id`.
- `_model_export`:
  - Call `model_export.describe_model_export(root, project, options=ExportOptions(...))`; if `params.dry_run is True`, return preview without launching a job; else call `EXEC_START_DETACHED` (idempotency scope `f"model_export:{project}"`). Never call `llama_cpp.install_llama_cpp`.
- `api/app.py:390` and `cli/main.py:2687` (Task 2 does NOT edit `agent/planner.py`!):
  - Construct `executors_map = {**executors.as_mapping()}` and enrich unconditionally via `executors_map.setdefault(EXEC_LIST_TARGETS, ...)` (wrapping `remote.list_remotes` with `"key"` popped) and `executors_map.setdefault(EXEC_PREFLIGHT_REMOTE, ...)` (wrapping `orchestrate.preflight_deploy`) — even when callers pass custom `executors` into `create_app`.
  - Register `chat.register_remote_deploy_preflight(_remote_preflight_adapter)` (single-slot, idempotent on repeated `create_app()`).

- [ ] **Step 1: Write failing tests in `tests/test_agent_tools_chat.py`**
  - Verify `tests/test_agent_tools_chat.py:197-208` stays unmodified.
  - Test layer guard: AST/import scan confirming `src/ftflow/agent/tools.py` imports zero `api`/`supervisor`/`deploy`/`runtime` and `src/ftflow/cli/` imports zero `fastapi`.
  - Test `selector.recommend` local CPU-only (`choices == []`), remote target (`target="gpu198"` returns `feasible=None, applied=False, warning=...` without touching `project.yaml`), explicit `model_id` preservation when `allow_model_override=False`, override when `allow_model_override=True`, and L2 `apply=True` invoking Spec validation, atomic write & `lifecycle.append_project_audit`.
  - Test `target.list` prepends `{"alias": "local", "label": "本机", "kind": "local"}` and pops SSH `"key"`.
  - Test `_code_generate` forwards `method` (`auto_method=True` when omitted) and `target` into `project.yaml`.
  - Test `eval.run` idempotency replay/release, R2 fail-closed propagating `result.get("exit_code") or EXIT_LEAK`, rejecting `action="stop"` / `action=None` cards, and launching detached eval on `action="eval"` approved card.
  - Test `model.export` `StrictBool` `dry_run=True` bypass (and non-bool rejection like `dry_run="true"`), no `llama_cpp.install_llama_cpp` call, and `dry_run=False` requiring `action="export"` approved card.
  - Test `playground.status` read-only output and `train.deploy` rejecting `action="eval"`/`"export"` cards.
- [ ] **Step 2: Run targeted tests to confirm red**
  - `uv run pytest tests/test_agent_tools_chat.py -q`
- [ ] **Step 3: Implement `src/ftflow/agent/tools.py`, `src/ftflow/api/app.py`, and `src/ftflow/cli/main.py`**
- [ ] **Step 4: Run targeted tests & static checks**
  - `uv run pytest tests/test_agent_tools_chat.py -q && uv run ruff check src/ftflow/agent/tools.py src/ftflow/api/app.py src/ftflow/cli/main.py tests/test_agent_tools_chat.py && uv run mypy && bash scripts/fitness_check.sh`
- [ ] **Step 5: Commit**
  - `git add src/ftflow/agent/tools.py src/ftflow/api/app.py src/ftflow/cli/main.py tests/test_agent_tools_chat.py`
  - `git commit -m "feat(agent,tools): 注册选型/目标/评测/导出/试聊工具并接线远端预检执行器"`

---

### Task 3: `planner.py` Triage, Defaults, `LlmChatBackend` All-Intent/Loop Fix, `RuleChatBackend` Guard, `_ACTION_WORDS` Precedence & Full Action Routing

**Files:**
- Modify: `src/ftflow/agent/planner.py:105-263, 360-495, 533-560, 599-755, 940-1018, 1323-1342, 1556-1745, 2108, 2245-2375, 2454-2510`
- Modify: `tests/test_chat_backends.py` (keep `:72-82`, `:193-200`, `:232-243` green; add tests for no-data triage, novice acceptance, expanded `_MODEL_TOKEN` + `"auto"`, `LLM_SYSTEM_PROMPT` + `LLM_INTENTS` `edit_code`, LLM `_edit_intent_turn` priority, ALL `_resolve_llm` intents when `not gaps`, `RuleChatBackend` `DONE`/non-editable-state emitter guard, `BRIEF_KEY` phase guard, and `_ACTION_WORDS` `"开始评测"`/`"开始导出"` suppression)
- Modify: `tests/test_chat_job_report.py` (add tests for staging `selector.recommend` local vs remote, no-data scaffold skipping `run_import`, `_approved_card` strict action match, `DONE` post-train `eval`/`export`/`playground`/`logs`/`diagnose`/`targets`/`reopen`, `ACTION_REOPEN` non-`DONE` exit `31` + cleared `planner-state.json` keys, and `conversations.job_id` untouched by `eval`/`export`)

**Interfaces & Exact Rules:**
- **No-data triage & defaults:**
  - `SLOT_DATA_STRATEGY = "data_strategy"` stored in `planner-state.json` (outside `SLOT_KEYS` so `task.analyze` gap contract stays intact).
  - Recognize explicit no-data phrases (`"没有数据"`, `"没数据"`, `"造数据"`, `"合成数据"`, `"搜公开数据集"`, `"找公开数据"`, `"上传数据"`) -> map to `synth` / `search` / `upload`, emit `upload_data` or `data_branch` `ChatCard` + `DeepLink(view="workspace", step="step-1", subview="data_lab"|"synth"|"public_hub")`.
  - `DEFAULT_NOVICE_ACCEPTANCE = "测试集基座对比指标优于基座 + 试聊对比人工体验通过"`: auto-filled ONLY when goal + (`data_path` or `data_strategy`) + (`base_model` or `"auto"`) exist and no explicit metric or `_ACCEPTANCE_KEYWORD` matched.
  - Expand `_MODEL_TOKEN` (`:187-189`) to `qwen|deepseek|llama|mistral|gemma|glm|chatglm|yi|phi|baichuan|internlm|minicpm` (plus `selector.DEFAULT_CANDIDATES` / `CATALOG_SERIES` lookup and `"auto"` / `"自动选型"`).
- **`Executors` typed fields (`planner.py:1324-1341`):**
  - Add optional `list_targets` and `preflight_remote` fields to `Executors` and expose `EXEC_LIST_TARGETS`, `EXEC_PREFLIGHT_REMOTE` in `as_mapping()` (keeping `app.py`/`cli/main.py` `setdefault` compatibility intact).
- **`draft_spec_mapping` & `_run_staging_chain`:**
  - Stop hardcoding `"method": "qlora"` in `draft_spec_mapping` (`:2278`); leave method selection to explicit slot or `NewProjectOptions(auto_method=True)` + `selector.recommend`.
  - In `_run_staging_chain` (`:1556-1645`): when `data_strategy in ("synth", "search")` and no source file exists yet, skip `importer.run_import` / `data.profile` / `audit.run` / `KIND_BUILD` cleanly after `code.generate` + `selector.recommend`, emit `data_branch` card + deep link to `#step-1` (`subview` `"synth"` / `"public_hub"`). Otherwise run `code.generate` -> `data.import` -> `data.profile` -> `selector.recommend(project=name, target=target, apply=True, allow_model_override=(model_slot == "auto"))` -> `audit.run` -> `KIND_BUILD`.
- **`LlmChatBackend` all-intent + loop fix & `RuleChatBackend` emitter guard:**
  - Add `INTENT_EDIT` to `LLM_INTENTS` (`:131-137`) AND add `edit_code` to `LLM_SYSTEM_PROMPT` intent schema (`:253`).
  - In `LlmChatBackend.turn` (`:943-962`), call `_edit_intent_turn(user_input)` BEFORE calling `self._complete(prompt)`.
  - Rewrite `_resolve_llm` (`:987-1015`) when `not gaps` to handle ALL intents explicitly:
    - `state == BRIEFING` + `INTENT_CONFIRM` + `not changed` -> `Turn(..., actions=(ACTION_CONFIRM_BRIEF,))` **without `BRIEF_KEY`**.
    - `state == BRIEFING` + `INTENT_REVISE` + `not changed` -> `next_state = _propose_state(state, ChatState.CLARIFYING)` (revoking pending brief via `_reject_pending_brief` `:2150`/`:2361-2362`), **without `BRIEF_KEY`**.
    - `state == BRIEFING` + `INTENT_OFF_TOPIC` -> no `BRIEF_KEY`; preserve 2-turn `ACTION_ESCALATE` (`OFF_TOPIC_ESCALATE_AFTER = 2`).
    - `intent == INTENT_ACTION` -> run `_detect_actions(user_input)` (plus structured LLM `actions` allowlist if provided).
    - `intent == INTENT_EDIT` -> run `_edit_intent_turn(user_input)`.
    - Emit `BRIEF_KEY` ONLY when `state in (DRAFTING, CLARIFYING, BRIEFING)` AND `not gaps` AND `(changed or state != BRIEFING)`.
  - In `RuleChatBackend.turn` (`:746-751`) and `_resolve_complete` (`:599-617`): guard emitter so in `DONE` (and `STAGING`/`RUNNING`/`APPROVED`/`FAILED`/`CANCELLED`), slot-like edits never hit `_resolve_complete` or emit `"简报已就绪，请确认。"`; instead prompt to reopen (`ACTION_REOPEN` / 「开始新回合」) or run post-train actions.
  - Consume `BRIEF_KEY` strictly in `(DRAFTING, CLARIFYING, BRIEFING)` (`handle_user_message:2370-2371`).
- **Full action routing, `_ACTION_WORDS` precedence, `ACTION_REOPEN` guard & `_approved_card` fix:**
  - Add `ACTION_TARGETS = "targets"`, `ACTION_EVAL = "eval"`, `ACTION_EXPORT = "export"`, `ACTION_PLAYGROUND = "playground"`, `ACTION_REOPEN = "reopen"` and corresponding keywords in `_ACTION_WORDS` (`:225-237`).
  - In `_detect_actions` (`:533`), specific actions (`ACTION_EVAL`, `ACTION_EXPORT`, `ACTION_PLAYGROUND`, `ACTION_REOPEN`, `ACTION_TARGETS`, `ACTION_LOGS`, `ACTION_DIAGNOSE`, `ACTION_STATUS`, `ACTION_STOP`) suppress generic `("开始", ACTION_DEPLOY)`.
  - Wire handlers in `handle_user_message` (`:2336-2361`) for both Rule and LLM backends: `ACTION_LOGS`, `ACTION_DIAGNOSE`, `ACTION_TARGETS`, `ACTION_EVAL` (never calls `chat.set_job`), `ACTION_EXPORT` (`dry_run=True` preview + card; never calls `chat.set_job`), `ACTION_PLAYGROUND`, `ACTION_REOPEN` (**guard `current == ChatState.DONE`, else `EXIT_INVALID_STATE = 31`**; clear `planner-state.json` keys `slots`, `data_strategy`, `approval_id`, `deploy_failed`; note `conversations.job_id`/`project` persist via `COALESCE` until new staging calls `set_job`).
  - Fix `_approved_card(root, cid, *, action: str | None)` (`:1689-1701`): `action is None` matches `payload_action in (None, "", "train")`; otherwise requires `payload_action == action`.
  - Wire `eval` / `export` branches in `run_decision_consequences` (`:2487-2492`).
  - Update `on_job_terminal` (`:2108`) to include `links` (`logs`, `series`, `eval`, `playground`, `export`) on `TrainReportContent` without breaking existing assertions.

- [ ] **Step 1: Write failing tests in `tests/test_chat_backends.py` and `tests/test_chat_job_report.py`**
  - Confirm the 3 locked tests (`test_req_m1_003_rule_backend_clarify_no_key`, `test_req_m1_003_rule_skip_rejected_on_required_slot`, `test_req_m1_005_task_analyze_gaps_and_evidence`) and `test_req_m1_003_rule_acceptance_unparsed_degrades` stay untouched.
- [ ] **Step 2: Run targeted tests to confirm red**
  - `uv run pytest tests/test_chat_backends.py tests/test_chat_job_report.py -q`
- [ ] **Step 3: Implement `src/ftflow/agent/planner.py`**
- [ ] **Step 4: Run targeted tests & static checks**
  - `uv run pytest tests/test_chat_backends.py tests/test_chat_job_report.py tests/test_agent_tools_chat.py -q && uv run ruff check src/ftflow/agent/planner.py tests/test_chat_backends.py tests/test_chat_job_report.py && uv run mypy && bash scripts/fitness_check.sh`
- [ ] **Step 5: Commit**
  - `git add src/ftflow/agent/planner.py tests/test_chat_backends.py tests/test_chat_job_report.py`
  - `git commit -m "feat(chat,planner): 修复 LLM 全意图确认循环、Rule 发射守卫与全动作优先级路由"`

---

### Task 4: `routes_chat.py` SSE Replay Fix, Canonical `approval_details`/Key-Stripped `targets`/`last_event_seq`, Atomic Target Override & Hardened Streaming Upload

**Files:**
- Modify: `src/ftflow/api/routes_chat.py:62-67, 121-134, 252-270, 308-365` (plus new `async def` `POST /api/conversations/{cid}/uploads` with `CID_PATTERN`, `unquote`, TTL cleanup, `problem_response(request, 413, ...)`, `asyncio.to_thread`)
- Modify: `tests/test_api_chat.py` (keep `:123`, `:380` green; add tests for canonical `approval_details` dict, SSH `"key"` stripped from `targets` with `"local"` first, `last_event_seq`, `target` override fingerprint conflict / `422` invalid target / `409` decided card / preflight `FtwError` exit 13 & 18 releasing idempotency lock without approving / `decided` passed into `run_decision_consequences`, `POST /conversations/{cid}/uploads` HTTP `413` cap, `CID_PATTERN`, `unquote` traversal/control chars, `preview_upload` error cleanup, `Idempotency-Key` exemption, TTL cleanup, symlink rejection, bad extension, `cancelled` 409, `DONE` message acceptance)
- Modify: `tests/test_api_chat_sse.py` (keep `:106`, `:127-154` green; add test confirming `done -> clarifying` reopen replays prior `running -> done` history event WITHOUT prematurely closing stream!)

**Interfaces & Exact Rules:**
- `src/ftflow/api/routes_chat.py`:
  - `_collect_chat_events` (`:121-133`): read `conversation = chat.get_conversation(root, cid)` once; set `stage = conversation.stage` and `terminal = conversation.state in CHAT_TERMINAL_STATES` (never derive `terminal` from historical event rows!).
  - `GET /api/conversations/{cid}` (`:252-269`): keep `"approvals": {aid: status}` unchanged; lock ONE canonical JSON schema:
    - `"approval_details": dict[str, dict[str, Any]]` (`{aid: scrub_obj(root, record.model_dump(mode="json"))}`, keyed by `approval_id`);
    - `"targets": list[dict[str, Any]]` (always includes `{"alias": "local", "label": "本机", "kind": "local", ...}` first, followed by registered remotes with `"key"` popped matching `routes_targets.py:59-63` `_public_target` + optional cached hardware summary — identical shape to `target.list`);
    - `"last_event_seq": int` (`>= 0`, via `chat.latest_event_seq(root, cid)`).
  - `ApprovalDecisionRequest` (`:62-66`): add `target: str | None = Field(default=None, max_length=64)`. In `decide_conversation_approval` (`:308-363`):
    1. Include `"target": payload.target` in `jobs.request_fingerprint({"decision": payload.decision, "note": payload.note, "target": payload.target})` (`:323-325`).
    2. When `decision == "approve"` and `record.status == "pending"` and `record.kind == ApprovalKind.DEPLOY` and `payload.target` is supplied (and card is a train deploy card with `action in (None, "", "train")`):
       - Validate `target == "local"` or `target` in registered targets (else `jobs.idempotency_release` & return `problem_response(request, 422, ...)`).
       - Run local `runner.preflight` or `orchestrate.preflight_deploy` **BEFORE** `chat.decide_approval`; if preflight raises `FtwError` (e.g., exit `13`/`18`) or any check has `ok is False`, call `jobs.idempotency_release` and return the corresponding Problem response WITHOUT approving!
       - Prepare `payload_updates = {"target": target, "scope_key": f"deploy:{project}:{target}", "preflight": checks}`.
    3. Call `decided = chat.decide_approval(root, cid, aid, payload.decision, note=payload.note, decided_by="gui", payload_updates=payload_updates)` (ONE atomic `BEGIN IMMEDIATE` transaction!).
    4. Pass **`decided`** (NOT stale `record` fetched at `:314`!) into `planner.run_decision_consequences(root, cid, decided, payload.decision, executors=ctx.executors_map, scrub_fn=_scrub_text)` (`:352-359`).
  - `POST /api/conversations/{cid}/uploads` (`async def`):
    - Exempt from `Idempotency-Key` deduplication (each upload creates a unique `upl-<hex12>` staging dir; optional header accepted without collision).
    - Validate `cid` against `chat.CID_PATTERN` before constructing `agent/chat/<cid>/uploads/...`.
    - Run stale-upload TTL cleanup (`UPLOAD_TTL_SECONDS = 24 * 3600`, matching `routes_data.py:73, 247` `_cleanup_stale_uploads`).
    - Accept raw `application/octet-stream` body with `X-Filename` header (zero extra dependency, matching `routes_data.py`). Reject `cancelled` conversation with HTTP `409` (`EXIT_INVALID_STATE = 31`).
    - Validate BOTH raw and `unquote()`d filename against `..`, `/`, `\`, and control chars (`ord(ch) < 0x20 or ord(ch) == 0x7f`, matching `routes_data.py:271-274`); enforce extension allowlist `{".jsonl", ".json", ".csv", ".xlsx"}`.
    - Enforce streaming `MAX_UPLOAD_BYTES = 100 * 1024 * 1024` (`FTFLOW_MAX_UPLOAD_BYTES`, matching `routes_data.py:71-72`), reading `65536`-byte chunks; on overflow immediately clean up `<upload_id>` dir and return **`problem_response(request, 413, ...)`** (NOT `FtwError(code=EXIT_SOURCE)`, which `api/common.py:119` maps to HTTP `502`!).
    - Stage to `agent/chat/<cid>/uploads/<upload_id>/source<ext>` with `paths.assert_no_symlink_chain` on every parent/file.
    - Clean up `<upload_id>` dir (`shutil.rmtree(upload_dir, ignore_errors=True)`) on **ALL** failures (`413`, `preview_upload` `FtwError`, `BaseException`).
    - Call `await asyncio.to_thread(importer.preview_upload, dest_path)` (`core/importer.py:1510`) and return scrubbed `{upload_id, staging_path, filename, size_bytes, preview}` (201).
  - Ensure `post_conversation_message` (`:270-306`) accepts `DONE` conversations cleanly (since `ensure_message_open` now allows `DONE` and `FAILED`, rejecting only `CANCELLED`).

- [ ] **Step 1: Write failing tests in `tests/test_api_chat.py` and `tests/test_api_chat_sse.py`**
- [ ] **Step 2: Run targeted tests to confirm red**
  - `uv run pytest tests/test_api_chat.py tests/test_api_chat_sse.py -q`
- [ ] **Step 3: Implement `src/ftflow/api/routes_chat.py`**
- [ ] **Step 4: Run targeted tests & static checks**
  - `uv run pytest tests/test_api_chat.py tests/test_api_chat_sse.py -q && uv run ruff check src/ftflow/api/routes_chat.py tests/test_api_chat.py tests/test_api_chat_sse.py && uv run mypy && bash scripts/fitness_check.sh`
- [ ] **Step 5: Commit**
  - `git add src/ftflow/api/routes_chat.py tests/test_api_chat.py tests/test_api_chat_sse.py`
  - `git commit -m "feat(api,chat): 修复 SSE 重开回放、新增建工程前流式上传与单事务审批覆写"`

---

### Task 5: Frontend `m2c_helpers.ts`, `api.ts` Runtime Parsers, `chat.ts` `initialCursor` Guard, `ChatDataUploadCard.tsx` & `ChatActionCards.tsx`

**Files:**
- Create: `web/src/lib/m2c_helpers.ts` (zero `import`, Node 22 native erasable TS syntax only)
- Modify: `web/src/lib/api.ts:2258, 2311, 2346, 2408, 2510, 2587, 2657` (types + **runtime parsers** `parseTextContent`, `parseTrainReportContent`, `getConversation`, new `parseDeepLink`/`parseChatCard`/`parseApprovalDetail`/`parseChatTarget` helpers, `decideApproval` optional options object, and `uploadConversationData`)
- Modify: `web/src/lib/chat.ts:72-78, 141, 183-193` (add `initialCursor?: number`, `currentState?: string | null` replay guard & `shouldReopenStream` usage while keeping sole `new EventSource` at `:287` untouched!)
- Create: `web/src/components/ChatDataUploadCard.tsx`
- Create: `web/src/components/ChatActionCards.tsx`

**Interfaces & Exact Rules:**
- `web/src/lib/m2c_helpers.ts` (zero `import` / `export ... from`):
  - Types & pure helpers: `DeepLinkSpec`, `ChatCardSpec`, `ChatCardAction`, `validateDeepLink(raw: unknown): DeepLinkSpec | null` (whitelist `view`/`step`/`subview`, `job_id` regex `^[A-Za-z0-9._-]{1,64}$`, `report_ref` strict relative-path allowlist regex `^[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*$` rejecting `..` & `.`), `validateUploadCandidate(fileName: string, sizeBytes: number, maxBytes?: number)`, `shouldReopenStream(prevState: string | null): boolean` (true for `"done"` and `"failed"`), `formatTargetOption(target: { alias: string; label?: string; host?: string; gpu?: string })`, `parseChatCards(raw: unknown)`, `parseChatLinks(raw: unknown)`, `isTrainDeployApproval(kind: string, payload: Record<string, unknown> | undefined)`.
- `web/src/lib/api.ts`:
  - Types: extend `ChatTextContent` (`:2258`: `cards?`, `links?`), `ChatTrainReportContent` (`:2311`: `links?`), `ConversationDetail` (`:2346`: `approval_details?: Record<string, ApprovalDetail>`, `targets?: ChatTarget[]`, `last_event_seq?: number`).
  - **Runtime parsers (required!)**:
    - New helpers `parseDeepLink`, `parseChatCard`, `parseApprovalDetail`, `parseChatTarget` (strictly validating canonical shapes, key-free `targets` list, bounded arrays).
    - Update `parseTextContent` (`:2408`) to parse optional `cards` (max 8) and `links` (max 12).
    - Update `parseTrainReportContent` (`:2510`) to parse optional `links` (max 12).
    - Update `getConversation` (`:2587`) to parse `approval_details` (`Record<string, ApprovalDetail>`), `targets` (`ChatTarget[]`), and `last_event_seq` (`number`, default `0`).
  - `decideApproval` (`:2657`): keep existing 6 params (legacy exemption per `AGENTS.md §4 #2`) and accept optional trailing `options?: { target?: string | null }` object instead of adding a 7th positional param; include `target` in JSON body when specified.
  - Export `uploadConversationData(token, cid, file, onProgress?)`.
- `web/src/lib/chat.ts`:
  - Extend `ConversationStreamOptions` (`:72-78`) with `initialCursor?: number` (default `0`; initializes `let cursor = Math.max(0, options.initialCursor ?? 0)` at `:141`) and `currentState?: string | null`.
  - In `handleEvent` (`:183-193`), when caller supplies a non-terminal `currentState` (i.e., `!CHAT_TERMINAL_STATES.has(currentState)`), ignore terminal `chat.state.changed` replay frames (`id <= initialCursor`) so reopened `clarifying` conversations never close or revert on historical terminal events.
- `web/src/components/ChatDataUploadCard.tsx`:
  - Supports drag-and-drop & file picker for `.jsonl`/`.json`/`.csv`/`.xlsx` (pre-project calls `uploadConversationData` and emits staging path preview + quick button to insert/send `data_path`; post-project offers deep-link `<button type="button">` to `#step-1` `data_lab`).
- `web/src/components/ChatActionCards.tsx`:
  - Exports `ChatContextBar` (displays `project`, `job_id`, `state`, `stage` + quick `<button type="button">` deep links to Workspace/Logs/Eval/Playground/Export), `DeployTargetApprovalCard` (renders dropdown of canonical `targets` with `"local"` first for pending train deploy cards and calls `onDecide(id, "approve", selectedTarget)`), and `ChatEmbeddedCards` (renders `cards` & `links` with `<button type="button">` ONLY).
- **Hygiene rules (all new `.tsx`):**
  - ZERO `<a href>` (only `<button type="button">`).
  - ZERO `new EventSource`.
  - ZERO `#hex` / `rgb()` / `rgba()` (scanned on raw `content`, including comments!) / `hsl()` / `hsla()`.
  - ZERO TS `any`, ZERO `dangerouslySetInnerHTML`, ZERO `window.confirm`/`alert`/`prompt`, ZERO bare `✓`/`✗`.

- [ ] **Step 1: Create `web/src/lib/m2c_helpers.ts` and extend `web/src/lib/api.ts` (including runtime parsers) & `web/src/lib/chat.ts`**
- [ ] **Step 2: Create `web/src/components/ChatDataUploadCard.tsx` and `web/src/components/ChatActionCards.tsx`**
- [ ] **Step 3: Verify build and existing scripts**
  - `pnpm -C web build && node web/scripts/check_m1d_monitoring.mjs && node web/scripts/check_m1e_eval_export.mjs && node web/scripts/check_m2b_hub.mjs`
- [ ] **Step 4: Commit**
  - `git add web/src/lib/m2c_helpers.ts web/src/lib/api.ts web/src/lib/chat.ts web/src/components/ChatDataUploadCard.tsx web/src/components/ChatActionCards.tsx`
  - `git commit -m "feat(web,chat): 新增 m2c_helpers、api 运行时解析器、initialCursor 守卫与卡片组件"`

---

### Task 6: `ChatView.tsx` Integration, `App.tsx` Deferred `pendingDeepLink`, CSS Tokens & `check_m2c_chat.mjs`

**Files:**
- Modify: `web/src/components/ChatView.tsx:504-695` (preserve `check_m1a_fixes.mjs:195-220` assertions; sync/clear `approvalDetails`, `targets`, `lastEventSeq` across all 5 lifecycle points; pass `initialCursor` & `currentState` to `openConversationEvents`; wire `ChatContextBar`, `DeployTargetApprovalCard`, `ChatEmbeddedCards`, `ChatDataUploadCard`, `onNavigateDeepLink`, `shouldReopenStream` for both `"done"` and `"failed"`)
- Modify: `web/src/App.tsx` (pass `onNavigateDeepLink` to `<ChatView />` at `:2256`; add `pendingDeepLink` state and deferred `useEffect` strictly **after** `useEffect([selected])` `:460-474` and `useEffect([view])` `:486-488` with missing-project exit and full `view`/`step`/`subview` routing; preserve all `#step-1..5` anchors and exact JSX counts)
- Modify: `web/src/styles.css` (append `chat-m2c-*` classes using CSS theme tokens ONLY — zero raw color literals)
- Create: `web/scripts/check_m2c_chat.mjs` (11th frontend check script)

**Interfaces & Exact Rules:**
- `web/src/components/ChatView.tsx`:
  - Add optional `onNavigateDeepLink?: (link: DeepLinkSpec) => void` prop.
  - Track `approvalDetails`, `targets`, and `lastEventSeq` (plus `lastEventSeqRef`), syncing/clearing them consistently across ALL 5 lifecycle points:
    1. `openConversation` (`:504-521`, keeping `setNotice(null)` per `check_m1a_fixes.mjs:208-220`);
    2. restore `useEffect` (`:523-545`);
    3. `leaveConversation` (`:547-556`, resetting to `{}`/`[]`/`0`, keeping `setNotice(null)`);
    4. `reload` (`:558-568`);
    5. `handleCreate` (`:606-650`, keeping `setNotice(null)` and `shouldReloadCreatedConversation`/`detailCause`/fallback error wording per `check_m1a_fixes.mjs:195-206`).
  - Pass `{ token, initialCursor: lastEventSeqRef.current, currentState: stateRef.current }` into `openConversationEvents` (`:570-604`) so historical `running -> done` / `running -> failed` frames are never replayed over a reopened `clarifying` conversation.
  - Render `DeployTargetApprovalCard` for pending `kind === "deploy"` train cards (`isTrainDeployApproval`); update `handleDecide` (`:677-708`) to pass optional `{ target }` to `decideApproval`.
  - Render `ChatEmbeddedCards` on `text` messages with `cards`/`links` and links on `train_report` messages.
  - Render `ChatContextBar` inside `chat-shell` and toggleable/inline `ChatDataUploadCard` for pre-project upload (or on `open_upload` card action).
  - In `sendText` (`:659`), replace `const wasFailed = stateRef.current === "failed";` with `const wasClosed = shouldReopenStream(stateRef.current);` so sending in both `"done"` and `"failed"` calls `reload()` (updating `lastEventSeqRef`) then resets `streamLost` and bumps `streamEpoch`.
  - Strictly preserve `check_m1a_fixes.mjs:195-220`: `shouldReloadCreatedConversation`, `catch (detailCause)`, failed-no-error fallback wording (`:195-206`), and `setNotice(null)` in `openConversation`..`useEffect(`, `leaveConversation`..`const reload =`, and `handleCreate`..`const sendText =` (`:208-220`).
- `web/src/App.tsx`:
  - Add `const [pendingDeepLink, setPendingDeepLink] = useState<DeepLinkSpec | null>(null);`.
  - Place deferred `useEffect` strictly **after** `useEffect([selected])` (`:460-474`) and `useEffect([view])` (`:486-488`):
    1. If `pendingDeepLink.project` is missing from `projects`, call `fetchProjects(token)` once (guarded by a ref/flag for that link); **if target project still does not exist after refresh, clear `pendingDeepLink` and surface error/notice** (`setError` / notice).
    2. Set `view` (`"home" | "workspace" | "playground" | "chat" | "doctor"`).
    3. Handle ALL `subview` & `step` values cleanly once `view === pendingDeepLink.view` and (when specified) `selected === pendingDeepLink.project` so `[selected]`/`[view]` cleanup effects have already run:
       - `data_lab`: scroll to `#step-1`;
       - `synth`: switch `uiMode` to `"simple"`, `setSynthWizardOpen(true)`, scroll to `#step-1`;
       - `public_hub`: switch `uiMode` to `"simple"`, scroll to `#step-1` (PublicDatasetPanel section);
       - `model_config`: scroll to `#step-2`;
       - `recommend`: set `setRecommendDetailsOpen(true)`, scroll to `#step-2`;
       - `eval`: scroll to `#step-4`;
       - `export`: scroll to `#step-5`;
       - `code`: scroll to code panel (`ProjectCodePage` anchor/section);
       - `logs`: when `job_id` present, set `setLogTarget({ project, jobId })` and scroll to `#job-monitor-section`;
       - `series`: when `job_id` present, set `setSeriesTarget({ project, jobId })` and scroll to `#job-monitor-section`;
       - `step` only (`"step-1".."step-5"`): scroll directly to `#<step>`.
       - Clear `pendingDeepLink` once executed.
  - Keep `#step-1` ordering (`<DataLabPanel` < `<SynthDataWizard` < `<PublicDatasetPanel` < `id="step-2"`), dev branch (`<ModelConfigPanel` < `<ProjectCodePage`, zero `<details>` in `devSlice`), and exact self-closing JSX counts (`ExportDeployPanel`=1, `DevExportCard`=2, `PlaygroundPanel`=3, `DataReports`=3, `SynthDataWizard`=1, `PublicDatasetPanel`=1).
- `web/scripts/check_m2c_chat.mjs`:
  - Imports & runtime-tests pure helpers from `../src/lib/m2c_helpers.ts` (`validateDeepLink` strict `report_ref` allowlist & `job_id` regex, `validateUploadCandidate`, `shouldReopenStream` true for `done`/`failed` and false for `cancelled`/`running`, `isTrainDeployApproval`, `parseChatCards`, `parseChatLinks`).
  - Scans `ChatDataUploadCard.tsx`, `ChatActionCards.tsx`, and `ChatView.tsx` for zero `#hex`/`rgb`/`hsl` (raw content), zero TS `any`, zero `dangerouslySetInnerHTML`, zero `new EventSource`, zero `confirm|alert|prompt`, zero `<a href`, zero bare `✓`/`✗`.
  - Asserts `web/src/lib/chat.ts` keeps exactly 1 `new EventSource` and supports `initialCursor`.
  - Asserts `styles.css` non-theme blocks have zero raw colors and every `chat-m2c-*` class used in the M2-C components exists in `styles.css`.
  - Asserts `App.tsx` places `pendingDeepLink` effect strictly AFTER `useEffect([selected])` and `useEffect([view])`, passes `onNavigateDeepLink` to `<ChatView`, and preserves all JSX counts.
  - Asserts `api.ts` exports `uploadConversationData`, updates `parseTextContent`/`parseTrainReportContent`/`getConversation`, and `decideApproval` accepts options `{ target }`.

- [ ] **Step 1: Update `ChatView.tsx`, `App.tsx`, and append `chat-m2c-*` theme-token CSS to `styles.css`**
- [ ] **Step 2: Create `web/scripts/check_m2c_chat.mjs`**
- [ ] **Step 3: Run full Frontend Gate (all 11 check scripts + `pnpm -C web build`)**
  - `pnpm -C web build && node web/scripts/check_error_text.mjs && node web/scripts/check_chart.mjs && node web/scripts/check_sse_frames.mjs && node web/scripts/check_m1a_fixes.mjs && node web/scripts/check_m1b_onboarding.mjs && node web/scripts/check_m1c_data_selector.mjs && node web/scripts/check_m1d_monitoring.mjs && node web/scripts/check_m1e_eval_export.mjs && node web/scripts/check_m2a_distill.mjs && node web/scripts/check_m2b_hub.mjs && node web/scripts/check_m2c_chat.mjs`
- [ ] **Step 4: Run full Backend Gate**
  - `uv run pytest -q && uv run ruff check . && uv run mypy && bash scripts/fitness_check.sh`
- [ ] **Step 5: Commit**
  - `git add web/src/components/ChatView.tsx web/src/App.tsx web/src/styles.css web/scripts/check_m2c_chat.mjs`
  - `git commit -m "feat(web,chat): 接入嵌入卡片/拖拽上传/延迟深链与 check_m2c_chat 自检"`
