# 页面设计覆盖：数据与报告（reports）

> 本文件覆盖 `docs/design-system/ftflow-console/MASTER.md` 的页面级规则；
> 未覆盖处以 MASTER 为准。数据源：`GET /datasets/versions`、
> `POST /audits`（触发重跑）、`GET /files/reports/leakage.json`、
> `GET /files/reports/evaluation.json`、`GET /files/reports/profile.json`。

## 布局

- 三块摘要卡横排（≥1024px），窄屏纵排：**数据版本** / **重叠审计** /
  **评测对比**。
- 摘要卡首行是结论字（版本号 / 「无重叠」或「重叠 N 处」 /
  「loss −2.03」delta），次行才是元数据——扫读先见结论。

## 数据版本卡

- 表列：版本 / current 徽标 / split 策略与比例（chips）。
- current 版本用 Master 的 `.badge.ok`；非 current 弱化。
- split 缺失（蒸馏版本无 split）显示「—」，不造数字。

## 重叠审计卡

- 展示 `reports/leakage.json` 的结论：重叠条数 + 检查口径（exact /
  8-gram）；文件缺失显示「未审计」+「运行审计」按钮（POST /audits）。
- 重叠 ≠ 0 时整卡走 `--bad` tint（R2 fail-closed 的可视等价）。

## 评测对比卡

- evaluation.json 存在时：两行对比（base / finetuned）× 三列
  （loss / ppl / char_f1），delta 行用 `--accent`；文件缺失显示
  「未评测」+ 等价 CLI 提示（与 Master 的 CLI 预览惯例一致）。
- 数字右对齐、等宽字体（JetBrains Mono），便于竖向比较。

## 禁止

- ❌ 报告缺失时造占位数字（显示「未评测/未审计」，不猜）
- ❌ 把审计按钮做成无反馈的静默 POST（成功后立即重读报告）
- ❌ 三卡各自独立刷新定时器（跟随工作台统一刷新）
