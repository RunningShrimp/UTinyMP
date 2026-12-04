# 对话闭环真机实测记录（2026-11-17）

M1 对话主入口（D1）的端到端实测：`ftflow chat` 全回合驱动，Qwen2.5-0.5B
+ alpaca-zh 300 条真实数据，本机 MPS LoRA。工作区 `~/ftflow-chat-test/`。

## 1 实测通过的回合链

```bash
ftflow chat send --new "用 raw.jsonl 微调 Qwen/Qwen2.5-0.5B-Instruct，验收：eval loss < 2.5，非目标：多语言"
ftflow chat send <cid> "跳过"        # 约束落默认「本机 MPS + Spec 默认超参」
ftflow chat send <cid> "确认"        # 简报批准 → staging 自动链
# staging：工程生成 16 文件 → 数据导入 300 行 → 画像 → 重叠审计 → 构建 Job（detached）
ftflow chat send <cid> "好了就按这个来"   # 回合路径终态对账 → 起训卡片落库
printf '/approve <aid>\n/quit\n' | ftflow chat --cid <cid>   # 批准（L3 人工）
ftflow chat send <cid> "开始训练"         # staging→running
ftflow chat send <cid> "好了吗"           # 终态对账 → train_report → done
```

实测（会话 conv-20261117-092602-6705 / 工程 …-in-2 / job-…-aaa1）：训练
succeeded，34 步，final_loss **1.496**，137.5s；报告证据齐（summary.json
+ 日志）；vram 为 None 是 MPS 无 nvidia-smi 的正确语义（缺就标缺）。

## 2 实测抓出并修复的三个 bug

1. **非目标提取死锁**（a818979）：澄清问题引导「非目标：X」的说法，触发词表
   却只有不做/不要/不涉及/不改——澄清循环过不去。修：触发词补「非目标」，
   skip 词不收（避免抢跳过语义）。
2. **回合路径缺终态对账**（cb332cd）：detached 构建任务完成后卡片靠
   on_job_terminal 落库，但 chat send 回合不做对账——纯 CLI 流死等卡片。
   修：_chat_turn 先兜底再跑回合；pending 卡片在回复里报 id 与批准入口。
3. **模型 id 截断**（a818979）：「Qwen/Qwen2.5-0.5B-Instruct」被截成裸 id，
   本地快照解析不到、引擎去 HF 拉 401（训练败于 tokenizer 加载）。修：
   正则补可选组织前缀。

修复后同一会话完成 revise 重走：新工程（模型 id 完整）→ 数据构建 → 卡片
→ 批准 → 起训成功 → done。

## 3 按设计工作的环节（真机验证）

- 预检链诚实报错：qlora 缺 bitsandbytes → 预检 10 + 提示；引擎缺失 →
  NO_ENGINE + 安装提示。改 Spec（D5 用户可改）后重发即过。
- 失败处理链：训练失败 → needs_diagnose → 自动只读诊断 → train_report
  （findings 引用日志）→ 状态迁移。
- 连续两条未识别消息 → 转人工建议（REQ-M1-004  escalate）。
- macOS 本地部署把 Spec 的 qlora 改 lora 是预期操作（bitsandbytes 无
  CUDA 轮子）；chat 起训走生成的 Spec，改完即可过预检。

## 4 UX 缺口（已修，2026-11-17）

- ~~running/done 态问「训练完了吗 / 结果如何」被当 off-topic~~ → 已修：
  结果类问句（结果/完了吗/好了吗）归 status 动作，回话跑 job.status 工具
  对给单行摘要（「任务 …：succeeded（exit=0），loss 1.496」）；泛化的
  「怎么样」不收（会吞掉合法 off-topic）。
- ~~简报约束行重复前缀（「约束：约束：本机冒烟」）~~ → 已修：约束提取剥
  子句自身的「约束：」前缀，简报行渲染不再重复。
