# 09 · 对话式训练工作流 · 接口与数据契约细化稿

> 日期 2026-11-12｜状态：~~设计稿 · 待评审~~ → 已评审收口（2026-11-13）｜上游：[00-overview.md](00-overview.md)（§4 为契约基线）、[01-conversation.md](01-conversation.md)、[05-ops.md](05-ops.md)
> 2026-11-15 复核：§5 末尾的 `POST /projects/{name}/deploy` 请求/响应示例为**待实现口径（11d 接线批）**，`api/app.py` 44 条路由中尚无该路由；本文件不新建路由、不改既有路由字符串。
> 格式对齐：Problem Details 与 SSE 照 `src/ftflow/api/app.py`；CLI 信封 `{ok, code, message, hint, data}` 照 `src/ftflow/cli/main.py`；DDL/幂等表/审计行范式照 `src/ftflow/core/jobs.py`。公共契约（schema、事件名、错误码）只在本文件一处定义，实现后进 OpenAPI/schema 快照测试。

## 0 对总览的修订

| # | 修订 | 原因 |
| --- | --- | --- |
| 1 | 总览 §4.2 注册表补 `code.generate`（01 稿 §4 已有、总览表漏收）；注册表为 ~~22 个命名工具~~ → 20 个已注册 + 2 个后续（2026-11-15，实测 `agent/tools.py` 的 20 个 `TOOL_*`；同 00-overview §10 #6 与本文 §4） | M1 清单要求；与 `code.propose/apply`（增量改码，11c）区分 |
| 2 | SSE 游标统一为 `chat_events.seq`（审计行即事件日志），`messages.seq` 仅是消息序号；G-CHAT-006「按 seq 补发」以此为准 | 01 稿写「messages.seq 是 SSE 游标」，但 `chat.state.changed` 等事件并无消息行，单游标要求事件表自带 seq |
| 3 | SSE 帧引入标准 `event:`/`id:` 头，扩展 `app.py` 现行 `_sse`（仅 `data:` 行）；既有日志流帧**不变** | 13 个事件名靠 `event:` 区分，前端不必解析载荷判型 |
| 4 | `FtwError` 新增会话域码 30/31/32 与三个专用 URN（仿 host-key 专用 URN 先例） | 现有 PROBLEM_TYPES 按状态码分类，会话域需要稳定类别 |
| 5 | `content_json` 只存协议对象的 `content` 字段；`{seq, role, type, content, refs, ts}` 是 Repository 拼装的协议视图，不是存储视图 | 01 §3.2 的统一形状按列拆存后避免 seq/时间双写 |
| 6 | 项目部署预检失败（码 10）HTTP 映射 **422 + `checks[]` 扩展字段**；远端环境预检沿既有 `_target_failure` → 507 | 预检结果是字段级可修复清单，属 validation 语义；**未实现 / 11d 接线批**：`POST /projects/{name}/deploy` 生产零接线，`422 + checks[]` 属待实现口径，现行 507 为既有远端预检 |

## 1 chat.db 完整 DDL（`<workspace>/state/chat.db`，SQLite WAL）

单写入口 `core/chat.py`，范式照抄 `core/jobs.py`：`isolation_level=None` + `BEGIN IMMEDIATE` + 条件 UPDATE 看 rowcount；`busy_timeout=5000`；时间一律 ISO 秒级文本。`seq` 在同一事务内 `COALESCE(MAX(seq),0)+1` 分配，消息、事件同会话各自单调。

```sql
PRAGMA journal_mode = WAL;
PRAGMA busy_timeout = 5000;

CREATE TABLE IF NOT EXISTS conversations (
    id          TEXT PRIMARY KEY,            -- conv-<yyyymmdd-HHMMSS>-<hex4>，生成式同 jobs.next_id
    title       TEXT NOT NULL DEFAULT '',    -- 首条输入截 40 字
    state       TEXT NOT NULL DEFAULT 'drafting' CHECK (state IN
                ('drafting','clarifying','briefing','approved','staging','running','done','failed','cancelled')),
    stage       TEXT NOT NULL DEFAULT 'clarify' CHECK (stage IN
                ('clarify','data','select','codegen','ops')),
    project     TEXT,                        -- 产出/接管的工程名，至多一个
    job_id      TEXT,                        -- 训练主 Job；会话不拥有进程（§3.5 #1）
    brief_json  TEXT,                        -- 简报草稿（task.brief 形状），确认前可变
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    seq             INTEGER NOT NULL,        -- 会话内自增；消息序号（非 SSE 游标，见修订 #2）
    role            TEXT NOT NULL CHECK (role IN
                    ('user','assistant','tool_call','tool_result','system','approval')),
    type            TEXT NOT NULL CHECK (type IN
                    ('text','tool_call','tool_result','approval','stage','error','train_report')),
    content_json    TEXT NOT NULL,           -- 只存 content，schema 见 §2
    refs_json       TEXT,                    -- ["reports/profile.json", ...] 相对工作区路径
    created_at      TEXT NOT NULL,
    UNIQUE (conversation_id, seq)
);
CREATE INDEX IF NOT EXISTS idx_messages_conv_seq ON messages (conversation_id, seq);

CREATE TABLE IF NOT EXISTS approvals (
    id              TEXT PRIMARY KEY,        -- apr-<hex8>
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    kind            TEXT NOT NULL CHECK (kind IN ('brief','collect','split','deploy','code','heal')),
    payload_json    TEXT NOT NULL,           -- §3
    status          TEXT NOT NULL DEFAULT 'pending'
                    CHECK (status IN ('pending','approved','rejected','expired')),
    expires_at      TEXT,                    -- ChatManager 扫描置 expired；不改会话状态
    created_at      TEXT NOT NULL,
    decided_at      TEXT,
    decided_by      TEXT NOT NULL DEFAULT 'human' CHECK (decided_by IN ('human','cli','gui'))
);
CREATE INDEX IF NOT EXISTS idx_approvals_conv_status ON approvals (conversation_id, status);

CREATE TABLE IF NOT EXISTS chat_events (     -- 审计行即 SSE 事件日志，一处两用（修订 #2）
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    seq             INTEGER NOT NULL,        -- 会话内自增；SSE 帧 id = 此 seq
    event           TEXT NOT NULL CHECK (event IN
                    ('chat.state.changed','chat.message.appended',
                     'chat.approval.requested','chat.stage.entered')),
    from_state      TEXT NOT NULL,
    to_state        TEXT NOT NULL,
    actor           TEXT NOT NULL CHECK (actor IN ('system','planner','human')),
    reason          TEXT,
    detail          TEXT,                    -- JSON，形状见 §6
    at              TEXT NOT NULL,
    UNIQUE (conversation_id, seq)            -- SSE 游标唯一性，与 messages 同规
);
CREATE INDEX IF NOT EXISTS idx_chat_events_conv_seq ON chat_events (conversation_id, seq);
```

**迁移策略**：chat.db 随 11e 首次交付创建，无存量库，无迁移负担——四个 `CREATE TABLE IF NOT EXISTS` 即全量 schema；后续加列走 `jobs.MIGRATIONS` 同款 `PRAGMA table_info` + `ALTER TABLE ADD COLUMN`（SQLite ADD COLUMN 必须带默认值）。不并入 jobs.db（总览开放问题 #2 按独立落地）；删 chat.db 只重置会话域，各阶段产物是文件即事实源（总览 §4.1），不受影响。

## 2 messages.content_json 的 JSON Schema

协议视图 `{seq, role, type, content, refs, ts}`；下表是各 type 的 `content` 形状（`content_json` 存的就是它）。

| type | content 形状 | 必填 |
| --- | --- | --- |
| text | `{text: str(1..8000)}` | text |
| tool_call | `{call_id: str(1..64), name: str(§4 注册名), params: object}` | 全部 |
| tool_result | `{call_id, ok: bool, summary: str(≤500), job_id?: str, exit_code?: int}` | call_id, ok, summary |
| approval | `{approval_id, kind: enum(§3), summary: str(≤200), diff_ref?: str, expires_at: ISO}` | approval_id, kind, summary, expires_at |
| stage | `{stage: enum(clarify/data/select/codegen/ops), from_state: enum, to_state: enum, note?: str(≤200)}` | stage, to_state |
| error | `{code: int(§7), message: str(≤500), retryable: bool, hint?: str}` | code, message, retryable |
| train_report | `{status: succeeded\|failed, elapsed_s?, epochs?, final_loss?, eval_loss?, vram_peak_mib?, tokens_per_s?, findings: [Finding(05 §4)], evidence: [str(相对路径)], buttons: [str(≤20)]}` | status, evidence, buttons |

示例一（澄清消息，G-CHAT-001 的产物）：

```json
{"seq": 7, "role": "assistant", "type": "text",
 "content": {"text": "还差两件事就能定简报：① 数据在哪、什么形态（jsonl/csv、约多少行）？② 验收怎么算过（给一条可复现判据，如「exact-match ≥ 0.6」）？"},
 "refs": [], "ts": "2026-11-12T10:02:11+08:00"}
```

示例二（审批卡片，kind=brief）：

```json
{"seq": 12, "role": "approval", "type": "approval",
 "content": {"approval_id": "apr-9f3c21ab", "kind": "brief",
   "summary": "简报已就绪：Qwen2.5-0.5B LoRA 微调工单分类，验收 exact-match≥0.6；确认后写入 /task/brief",
   "diff_ref": "agent/chat/conv-20261112-100001-0a3f/brief-v1.yaml",
   "expires_at": "2026-11-12T10:35:00+08:00"},
 "refs": ["agent/chat/conv-20261112-100001-0a3f/brief-v1.yaml"], "ts": "2026-11-12T10:05:00+08:00"}
```

## 3 approval payload

各 kind 的 `payload_json` 字段表：

| kind | 字段 | 说明 |
| --- | --- | --- |
| brief | `brief{background, goal, non_goals[], acceptance[{criterion, how_to_verify}]}`、`project_name: str\|null`、`spec_ref: str`（将写入的工程 Spec 路径） | 批准后 planner 调 `spec.draft→spec.validate` 写 `/task/brief`（01 §3.3） |
| collect | `sources[{id, uri, est_bytes: int\|null, paid: bool}]`、`total_est_bytes: int\|null`、`reason: str`（>2GB/付费/体积未知三者之一）、`manifest_ref: str` | 阈值口径与 `agent/collect.py` 现有审批一致 |
| split | `version: "vNNN"`、`strategy: random\|stratified\|temporal\|by_source`、`ratios{train, valid, test}`（和=1）、`key_field?: str`、`plan_ref: str` | ADR-0018 范围 |
| deploy | `project: str`、`target: str`（`local` 或别名）、`preflight: [{code, ok, message, hint?}]`（六项，05 §2）、`image_digest?: str`、`scope_key: str`（幂等 scope） | 批准即 `train.deploy` |
| code | `project: str`、`files: [{path, action: create\|modify}]`、`diff_ref: str`、`verify_before: bool` | `code.generate` 全量生成与 `code.apply` 增量落盘共用；verify 不过即回滚 |
| heal | `job_id: str`、`findings: [Finding]`、`plan: [{field, before, after}]`（白名单三参）、`reason: str`、`recovery_ref: str` | 批准即 `POST .../heal/decision`（05 §4） |

决策请求/响应：

```
POST /api/conversations/{cid}/approvals/{aid}
Idempotency-Key: <必填，1..64 字符>
{"decision": "approve" | "reject", "note": "<可选，≤500 字>"}
→ 200 {"approval_id": "apr-9f3c21ab", "status": "approved", "replayed": false}
```

幂等 scope=`approval:{aid}`；同键重放返回首次结果。前置不满足：审批不存在 → 404（码 30 同会话）；已决策 → 409（码 32）；pending 且通过但后续编译失败 → 422 且 approvals 行**不落 approved**（G-CHAT-002 状态不变）。

## 4 工具接口签名表（注册于 `agent/tools.py`；~~22 个命名工具~~ → 20 个已注册 + 2 个后续，2026-11-15）

约定：参数一律 Pydantic `BaseModel(extra="forbid")`；返回 Pydantic 模型 `model_dump(mode="json")`；工具内抛 `FtwError(code, hint)`，API/CLI 层按 §7 映射。`CID`=会话 id 正则、`NAME`=复用 `workspace.PROJECT_NAME_PATTERN`（`^[a-z][a-z0-9-]{1,38}$`，与 CLI 工程名同一常量）、`KEY`=幂等键 1..64。L1 只读天然幂等；L2 写提案目录可重入（版本递增不覆盖）；执行类幂等 scope 见表。

| 工具 | 参数模型（字段： 类型 约束） | 返回 | 错误 / 幂等 | 里程碑 |
| --- | --- | --- | --- | --- |
| `task.analyze` | `{conversation_id: CID, user_input: str 1..8000, project: NAME\|None, max_questions: int 1..3=3, include_jobs: bool=True}` | `{gaps: [{key: 五项枚举, question, priority}], brief_draft: Brief\|None, evidence_refs: [str]}` | 30；读态可重放 | ⭐ M1 |
| `spec.draft`（规划，未注册；当前草稿走 `planner.draft_spec_mapping()`） | `{conversation_id: CID, brief: Brief\|None, patch: dict, project: NAME\|None}` | `{draft_ref, diff: str, validate_errors: [{loc, message}]}` | brief/patch 至少一项否则 422；草稿同内容哈希覆盖写 | 后续（未注册） |
| `spec.validate` | `{project: NAME\|None, spec_mapping: dict\|None, patch: dict\|None}` | `{valid: bool, errors: [{loc: JSON Pointer, message}]}` | 三参同缺 422；纯函数 | ⭐ M1 |
| `code.generate` | `{project: NAME, spec: dict, idempotency_key: KEY, force: bool=False}` | `{created: bool, added: [str], changed: [str], unchanged: [str], diff_ref}` | L3（kind=code）；**M1 例外：由 kind=brief 审批覆盖执行**（08 R1，简报批准即含工程创建，M1 无独立 code 卡片）；重生成出 `.ftflow-new` 不覆盖（G 契约）；scope=`codegen:{name}` | ⭐ M1 |
| `train.deploy` | `{project: NAME, target: str="local", container: bool=True, idempotency_key: KEY, preflight_only: bool=False}` | `{job_id, command, argv, preflight: [Check], target, replayed: bool}` | 预检 10（带 checks）、并发 17、指纹 18；scope=`deploy:{name}:{target}` | ⭐ M1 |
| `job.status` | `{job_id: str, project: NAME\|None, with_metrics: bool=True}` | `jobs.Job.to_dict()` + `metrics` | job 不存在 → 404（沿既有 FtwError，不用 30）；只读 | ⭐ M1 |
| `job.logs` | `{job_id: str, tail_lines: int 1..5000=50, follow: bool=False, since_bytes: int\|None}` | `{text, position: int, status: str}` | 复用 `core/logs.py` 字节游标；只读 | ⭐ M1 |
| `train.stop` | `{job_id: str, grace_s: int 0..30=5, idempotency_key: KEY}` | `{job_id, status, signalled: bool, forced: bool}` | R1 唯一杀进程出口；重放不二次发信号；scope=`stop:{job_id}` | ⭐ M1 |
| `train.diagnose` | `{job_id: str, error: str\|None, attempt: int 0..2=0, auto_heal: bool=True}` | `{findings: [Finding], heal_plan: [{field,before,after}]\|None, requires_approval: bool, retried: bool}` | 白名单外/用尽 → `requires_approval=true`（码 6 语义，出 heal 卡片）；findings 必带日志行号证据（§3.5 #5）；重试 ≤2（30s/120s）由 planner 驱动 | ⭐ M1（只读部分） |
| `plan.create` | `{conversation_id: CID, project: NAME\|None, brief: Brief, constraints: {vram_mib?: int, deadline_hours?: float>0}}` | `{plan_id, path, steps: [str], diff: str\|None}` | 写 `agent/<name>/plans/plan-vNNN.yaml` 版本递增 | 后续里程碑 |
| `plan.revise` | `{plan_id: str, instruction: str 1..2000, scope: [str]\|None}` | `{new_plan_id, diff: str}` | 同上，旧版不动 | 后续里程碑 |
| `plan.confirm` | `{plan_id: str, idempotency_key: KEY}` | `{plan_id, active: true}` | 31（会话状态不允许）；scope=`plan:{cid}:{plan_id}` | 后续里程碑 |
| `data.search` | `{query: str 1..200, source: local\|workspace\|modelscope="modelscope", limit: int 1..50=20, license_allow: [str]\|None}` | `{search_id, candidates: [{id, name, rows?, license?, est_bytes?}]}` | 上游失败 13/502；只读元数据 | 后续里程碑 |
| `data.select` | `{search_id: str, candidate_ids: [str] 1..20, project: NAME\|None}` | `{collect_ref, total_est_bytes, requires_approval: bool, reason: str\|None}` | 写 collect.yaml（L2） | 后续里程碑 |
| `data.collect` | `{project: NAME, manifest_ref: str, idempotency_key: KEY, yes: bool=False, max_bytes: int\|None}` | `{job_id\|None, collected: [str], requires_approval: bool, exit_code: int}` | 阈值触发 → 码 6；scope=`collect:{name}` | 后续里程碑 |
| `data.profile` | `{project: NAME, source_path: str\|None, max_depth: int 1..3=3, sample_rows: int 1..10000=1000}` | `{path: "reports/profile.json", rows: int, fields: [str]}` | 画像跟源数据走，重跑覆盖（幂等） | 后续里程碑 |
| `data.split.propose` | `{project: NAME, strategy: 四值枚举, ratios: {train, valid, test}, key_field: str\|None}` | `{proposal_id, path, preview_counts: {train, valid, test}}` | ratios 和≠1 → 422；只写提案 | 后续里程碑 |
| `data.apply` | `{proposal_id: str, project: NAME, yes: bool=False, idempotency_key: KEY}` | `{audit_ref, snapshot_ref, version: "vNNN", job_id, leakage: {ok, overlaps}}` | 未确认 → 码 6；重叠≠0 → 码 11（fail-closed，R2）；scope=`apply:{name}:{proposal_id}` | 后续里程碑 |
| `audit.run` | `{project: NAME, require_splits: bool=True, threshold: float 0..1}` | `{ok, checked: {train, valid, test}, overlaps: [str], report_ref}` | 缺分片且 require → 码 11；只读+写 reports/leakage.json | 后续里程碑 |
| `selector.recommend` | `{project: NAME\|None, brief: Brief\|None, method_prefs: [full\|lora\|qlora]\|None, target: str\|None, precision_pref: bf16\|fp16\|None}` | `{candidates: [{model, method, precision, vram_est_mib, formula, rule_id, reasons[]}], recommended_index}` | project/brief 二选一；纯函数 | **未注册**（2026-11-15 复核：`agent/tools.py` 无对应 `TOOL_*`）；后续里程碑 |
| `code.propose` | `{project: NAME, instruction: str 1..2000, files: [str]\|None, base_rev: str\|None}` | `{proposal_id, files: [{path, action}], diff_ref, preflight: {verify_ok: bool}}` | 预检 verify 只读跑；不落盘 | 后续里程碑 |
| `code.apply` | `{proposal_id: str, project: NAME, yes: bool=False, idempotency_key: KEY}` | `{applied: [{path, action}], verify: {ok}, rolled_back: bool}` | verify 不过整体回滚；scope=`apply_code:{name}:{proposal_id}` | 后续里程碑 |

## 5 API 请求/响应示例（格式对齐 `api/app.py` 既有写法；路由清单以现状为准，§5 末有未实现标记）

**会话域**（五条路由，总览 §4.3）：

```http
POST /api/conversations HTTP/1.1
Idempotency-Key: chat-new-20261112-01
Content-Type: application/json

{"input": "把客服工单分类从 Qwen2.5-0.5B 微调到 exact-match 0.6 以上", "title": "工单分类"}
```

```json
// 201
{"conversation": {"id": "conv-20261112-100001-0a3f", "state": "drafting",
                  "stage": "clarify", "project": null, "job_id": null},
 "message": {"seq": 1, "role": "user", "type": "text",
             "content": {"text": "把客服工单分类…"}, "refs": [],
             "ts": "2026-11-12T10:00:01+08:00"}}
```

```http
POST /api/conversations/conv-20261112-100001-0a3f/messages HTTP/1.1
Idempotency-Key: chat-0a3f-msg-3

{"content": "数据在 datasets/source/tickets.jsonl，约 2 万行；验收 exact-match ≥ 0.6"}
```

```json
// 202（M1 请求内同步执行后返回即含 planner 产物；同键重放 seq 不变）
{"accepted": true, "seq": 8, "replayed": false}
```

```http
POST /api/conversations/conv-20261112-100001-0a3f/approvals/apr-9f3c21ab HTTP/1.1
Idempotency-Key: apr-9f3c21ab-decide

{"decision": "approve", "note": "验收就按这个"}
```

```json
// 200
{"approval_id": "apr-9f3c21ab", "status": "approved", "replayed": false}

// 409：审批已决（码 32）
{"type": "urn:ftflow:error:approval-decided", "title": "请求冲突", "status": 409,
 "detail": "审批 apr-9f3c21ab 已 rejected，不能再决策",
 "instance": "/api/conversations/conv-20261112-100001-0a3f/approvals/apr-9f3c21ab"}

// 422：简报缺 goal，状态不变（G-CHAT-002）
{"type": "urn:ftflow:error:validation", "title": "参数校验失败", "status": 422,
 "detail": "/task/brief/goal: 目标必填",
 "instance": "/api/conversations/conv-20261112-100001-0a3f/approvals/apr-9f3c21ab"}
```

SSE 订阅见 §6。**deploy 幂等 —— 未实现 / 11d 接线批**：以下整段 `POST /api/projects/{name}/deploy` 请求/响应示例是**待实现口径，不是现行 API 契约**（2026-11-15 复核：`api/app.py` 44 条路由中无该路由；`GET .../jobs/{job_id}/events` 与 `POST .../heal/decision` 同样未接线，见 `10-plan-m1.md` §5 的 11d backlog 第 2/5/6 条）。`deploy/orchestrate.py` 的六项预检与幂等派发是 `05-ops.md` §2 已声明的分期交付「11d 接线批」，生产零接线；唯一含 deploy 的现存路由是 `POST /api/targets/{alias}/deploy`（装 agent），语义不同。本节不新建路由、不改既有路由字符串。

```http
POST /api/projects/cls-addr/deploy HTTP/1.1
Idempotency-Key: deploy-cls-addr-local-01

{"target": "local", "container": true}
```

```json
// 202 首次
{"job": {"id": "job-20261112-100500-77c1", "status": "queued"}, "replayed": false,
 "command": "…", "preflight": [{"code": "ENGINE", "ok": true, "message": "llamafactory 0.9.5"}],
 "cli": "ftflow train cls-addr --detach"}

// 200 同键重放（REQ-OPS-005：replayed=true 且同一 job_id，不起第二个训练）
{"job": {"id": "job-20261112-100500-77c1"}, "replayed": true,
 "cli": "ftflow train cls-addr --detach"}

// 409 同键在处理中（沿 start_run 原文）
{"type": "urn:ftflow:error:conflict", "title": "请求冲突", "status": 409,
 "detail": "同一 Idempotency-Key 的请求正在处理，稍后重试",
 "instance": "/api/projects/cls-addr/deploy"}

// 409 同工程已有 running/lost Job（码 17，R6）
{"type": "urn:ftflow:error:conflict", "title": "请求冲突", "status": 409,
 "detail": "工程 cls-addr 已有在跑任务 job-20261112-100500-77c1（running），GPU 训练独占",
 "instance": "/api/projects/cls-addr/deploy"}
```

> 以上 202/200/409 响应均为「未实现 / 11d 接线批」的待实现口径；现行 `api/app.py` 无可调用的 `/projects/{name}/deploy` 路由。

## 6 SSE 事件帧

**会话流** `GET /api/conversations/{cid}/events`：帧格式 `event:` + `id:` + `data:`（修订 #3），`id` = `chat_events.seq`。响应头同日志流：`Content-Type: text/event-stream`、`Cache-Control: no-store`、`X-Accel-Buffering: no`。

| event | data（chat_events 行字段 + detail 合成；`stage` 取自 conversations 行；非迁移事件 from/to 填当前态） |
| --- | --- |
| `chat.state.changed` | `{conversation_id, seq, from_state, to_state, stage, actor, at}` |
| `chat.message.appended` | 完整消息协议对象 `{seq, role, type, content, refs, ts}` |
| `chat.approval.requested` | 消息对象（type=approval，含 approval_id/kind/expires_at） |
| `chat.stage.entered` | `{conversation_id, seq, stage, from_state, to_state, at}` |

```text
event: chat.message.appended
id: 23
data: {"seq": 7, "role": "assistant", "type": "text", "content": {"text": "还差两件事…"}, "refs": [], "ts": "2026-11-12T10:02:11+08:00"}

event: chat.approval.requested
id: 24
data: {"seq": 12, "role": "approval", "type": "approval", "content": {"approval_id": "apr-9f3c21ab", "kind": "brief", "summary": "…", "expires_at": "…"}, "refs": ["…"], "ts": "…"}
```

注意：SSE 帧 `id`（chat_events.seq）与消息 `data.seq`（messages.seq）是**两个独立计数器**，数值无对应关系，勿混用。

**执行流** `GET /api/projects/{name}/jobs/{job_id}/events`（05 §3.2）：读 `state/signals/{job_id}.jsonl`，`id` = 行号（1 起）。九个事件：

| event | data |
| --- | --- |
| `train.milestone.epoch_done` | `{job_id, project, epoch, total_epochs, loss?, eval_loss?, at}` |
| `train.milestone.progress` | `{job_id, project, pct: 25\|50\|75, at}`（仅三档） |
| `train.alert.metric` | `{job_id, signal, severity, evidence: [{path, line, text}], suggestion, dedup_key}`（对话侧 10 分钟抑制） |
| `train.heal.applied` | `{job_id, plan: [{field, before, after}], recovery_ref, at}` |
| `train.heal.approval_required` | `{job_id, findings: [Finding], reason, approval_id}` |
| `train.retry.scheduled` | `{job_id, attempt, delay_s: 10\|30\|60, reason}` |
| `job.finished` | `{job_id, project, exit_code: 0, summary_ref}` |
| `job.failed` | `{job_id, project, exit_code, error_ref}` |
| `job.lost` | `{job_id, project, reason}` |

**Last-Event-ID 补发语义**（两条流同规）：重连带 `Last-Event-ID: <id>`，服务端重放该会话/任务中 `id > Last-Event-ID` 的全部事件（升序、不重复），补完转增量轮询（0.5s，节奏同 `_stream_log`）；无头或 0 → 全量重放。事件**先落库/落 jsonl 后推流**，SSE 只是文件的投影，断线不丢。心跳 `: ping` 注释帧 15s；终态帧（`chat.state.changed`→done/failed/cancelled，或 job 三终态之一）发出即收流。

## 7 错误码表（CLI 信封 `{ok, code, message, hint, data}`；HTTP 走 Problem Details）

| 码 | 语义 | HTTP | type URN | CLI 信封示例（message / hint） |
| --- | --- | --- | --- | --- |
| 0 | 成功 | 200/201/202 | — | ok=true |
| 3 | 审计解析失败 | 422 | validation | 「无法核查重叠」/「先跑 ftflow run 建数据」 |
| 5 | 质量门未过 | 422 | validation | 「质量门未过」/「看 reports/data_quality.json」 |
| 6 | 需审批（R4） | 409 | `urn:ftflow:error:approval-required`（新增专用 URN） | 「需人工批准」/「在对话卡片批准或 --yes」 |
| 9 | 内部错误 | 500 | internal | 「内部错误」/ — |
| 10 | 起跑/部署预检不过 | 422（deploy 域，扩展字段 `checks[]`；远端环境预检沿既有 507，修订 #6） | validation | 「预检未过」/「按 checks 逐项修复」 |
| 11 | 泄漏审计不过（R2，fail-closed） | 409 | conflict | 「评测集泄漏」/「修数据后重跑」 |
| 12 | verify 契约破坏 | 422 | validation | 「验收未过」/「ftflow verify <name>」 |
| 13 | 远端不可达 | 502 | upstream | 「远端不可达」/「ftflow target status」 |
| 14 | 预算超限 | 422 | validation | 「预算超限」/「调 Spec 预算」 |
| 15 | 教师失败 | 502 | upstream | 「教师调用失败」/「看 distill traces」 |
| 17 | 同工程并发（R6） | 409 | conflict | 「已有在跑任务」/「先 stop 或等终态」 |
| 18 | 指纹/版本不符 | 502 | upstream（host-key 类用既有 `ERROR_HOST_KEY_*` URN） | 「指纹不符」/「人工核对后 --accept-new-host-key」 |
| **30** | 会话不存在 | 404 | `urn:ftflow:error:conversation-not-found` | ok=false，「会话不存在：{cid}」/「ftflow chat list 查看」 |
| **31** | 会话状态不允许该动作 | 409 | `urn:ftflow:error:invalid-state` | 「当前状态 {state} 不允许 {action}」/「按状态机推进」 |
| **32** | 审批已决策/已过期 | 409 | `urn:ftflow:error:approval-decided` | 「审批已 {status}」/「不可重复决策」 |

会话域三码仅用于会话资源（conversations/messages/approvals）；job 不存在仍沿既有 FtwError → 404，不占用 30。

## 8 会话状态机迁移表（只有 `ChatManager` 能迁移；条件 UPDATE + rowcount，非法迁移抛 31）

| # | from → to | 触发 | 前置条件 | 副作用（审计 / 事件 / 消息） | 异常路径 |
| --- | --- | --- | --- | --- | --- |
| 1 | ∅ → drafting | `POST /conversations` | workspace 已 init，input 合法 | 插 conversations + user 消息 + chat_events(seq=1) | 422 不建任何行 |
| 2 | drafting → clarifying | `task.analyze` 出缺口 | state=drafting | assistant 消息 + `chat.message.appended` + `chat.stage.entered(clarify)` | 工具失败 → error 消息，状态不变可重试 |
| 2b | drafting → briefing | 一次给全五项（08 §2 边界情况） | state=drafting；槽位齐 | 简报草稿落 brief_json + approval(brief) + `chat.approval.requested` | 同 #3 异常路径 |
| 3 | clarifying → briefing | 必填五项齐（01 §3.4） | state=clarifying | 简报草稿落 brief_json + approval(brief) + `chat.approval.requested` | 连续两轮未闭合 → error 消息转人工，停留 clarifying |
| 4 | briefing → clarifying | 审批 reject / 改需求 | approval pending 且 kind=brief | approvals.status=rejected + `chat.state.changed` | — |
| 5 | briefing → approved | 审批 approve | approval pending 未过期；编译 brief 后 `spec.validate` 0 错误 | approvals.status=approved + 写 `/task/brief` + `chat.state.changed` | validate 失败 → 422，approvals 不落 approved，仍 briefing（G-CHAT-002） |
| 6 | approved → staging | 简报审批（kind=brief）通过并落工程（M1 口径，08 R1——`code.generate` 由 brief 审批覆盖；11c 增量改码起用独立 kind=code 卡片） | 工程 create/接管就绪 | conversations.project 填入 + `chat.state.changed` + stage=codegen | generate/verify 失败 → error 消息，回 briefing（阶段产物被拒） |
| 7 | staging → briefing | 阶段产物被拒（生成物验收不过） | verify 退出码 12 | error 消息 + `chat.state.changed` | — |
| 8 | staging → running | `train.deploy` 起 Job 成功 | 部署审批 approved + 预检过 + 幂等键绑定 job_id | conversations.job_id + `chat.state.changed` + stage=ops | 预检 10 / 并发 17 → error 消息，停留 staging |
| 9 | running → done | Job succeeded（supervisor 事件驱动） | job_id 终态 succeeded | train_report(成功) 消息 + `chat.state.changed`（终态收流） | — |
| 10 | running → failed | Job failed 且诊断结论已回话 | `train.diagnose` 结论消息已落（≤150s，G-CHAT-005） | train_report(失败， findings) + `chat.state.changed` | 重试 ≤2 仍无结论 → error 消息照常落 failed |
| 11 | running → cancelled | `train.stop`（人工显式，R1 唯一出口） | stop 成功 | Job cancelled + `chat.state.changed`；**不自动 stop 已起 Job 之外的进程** | stop 失败 → error，状态不变 |
| 12 | clarifying → cancelled | 用户显式放弃 | state ∈ {clarifying} | `chat.state.changed`；已起 Job 不连带 stop（总览开放 #5） | — |
| 13 | failed → clarifying | 用户补充输入 | state=failed | user 消息 + `chat.stage.entered(clarify)` | — |

配套规则：审批 `expires_at` 过期由 ChatManager 扫描置 `expired`（不改会话状态，卡片可重新发起）；同一会话内 planner 串行处理；会话 `running` 不拥有进程，进程归 Job 状态机；每次迁移写 `chat_events` 一行（actor/reason/detail），与 job_events 同审计口径。
