REQ: US-DEPLOY-002、US-DEPLOY-003

# ADR-0010 agent 代码指纹：版本号不变也要发现代码漂移

- 状态：已接受（2026-11-06）
- 决策者：rs + AI 审查
- 影响范围：`agent/service.py`、`deploy/remote.py`、`deploy/dispatch.py`、模块 09、AGENTS §1.1

## 背景

PRD 要「远端已有旧版 agent，When deploy，Then 版本握手后升级」。原来的握手只比 `ftflow.__version__`——而版本号在开发周期里一直不变（都还是 0.1.0）。于是 `deploy` 认为远端 agent 是新的，拷完新源码就返回 `unchanged`，**不重启**：远端继续跑着上一轮的旧代码。

真机实测踩到了：远端 agent 停在切片 5 之前的版本，没有任务接口。`ftflow train --target` 派发过去，老 agent 对 `POST /jobs` 直接回 501，错误正文是 `BaseHTTPRequestHandler` 的 HTML 错误页，控制面只看到「agent 调用输出不是 JSON：<!DOCTYPE html>」。协议错配被伪装成了 JSON 解析失败，排查方向完全跑偏。

## 决策

- **agent 自报代码指纹**：启动时对 `ftflow/agent/` 子树里的 `*.py` 算一次指纹（相对路径 + 文件内容，sha256 取前 16 位），写进状态文件。盘上的源码后来被换掉，跑着的这份指纹不变——这正是要量出来的东西。
- **控制面用同一个函数算本地那份**：`deploy/remote.py` 调 `agent/service.py` 的 `build_hash`，两边同一把尺子，值可以直接比。
- **deploy 的「不动它」条件加上指纹一致**：版本号一致但指纹不一致 → 远端跑的是旧代码 → 照常重启升级（退 18 的版本不匹配检查仍在前面）。
- **派发前也挡一道**：远端指纹与本机不一致就拒派并指路 `ftflow target deploy <alias>`，不再把协议错配伪装成 JSON 解析错误。
- **单元归谁管要问 systemd 本人**：登记里可能压根没写 `unit`；照登记判断会把 systemd 管的 agent 当成 nohup 杀掉再降级。`status()` 现在直接问 `systemctl --user is-active`，`auto` 也不再把 systemd 管的 agent 降级成 nohup。

## 后果

- 改任何 `ftflow/agent/` 下的代码后，远端 agent 会在下一次 `deploy` 时被重启升级——这是对的：协议变了就得起新的。
- 指纹只覆盖 `ftflow/agent/` 子树：改 `core/` 不会把远端 agent 拖着重启。`ftflow/__init__.py` 的版本变化由版本握手管。
- 已知上限：远端 `ftflow/agent/` 里若残留本地已删的文件，指纹会一直对不上，表现为「每次 deploy 都重启」。当前仓库没删过 `src/ftflow/agent/` 下的模块（`git log --diff-filter=D` 为空），暂不处理；真撞上时删掉远端那行即可。
- 仍没做：PRD US-DEPLOY-002 要求的「旧进程保留到新进程就绪」——现在是先停旧的再起新的。
