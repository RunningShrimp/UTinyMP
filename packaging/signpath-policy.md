# SignPath Foundation Code Signing Policy — `ftflow`

> 本策略用于满足 [SignPath Foundation](https://signpath.org/) 免费开源代码签名合规要求，仅覆盖 `ftflow` 官方开源发布构建（参见 `ADR-0037` 与 `PRD REQ-XPLAT-002` / `OQ-05`）。

## 1. 项目信息

- **项目名称**：`ftflow`（`model_train_framework`）
- **源代码仓库**：<https://github.com/RunningShrimp/UTinyMP>
- **开源协议**：Apache-2.0（详见根目录 `LICENSE`）
- **桌面壳架构**：Tauri 2 + `python-build-standalone` + `uv`（严禁 PyInstaller `--onefile`）

## 2. 团队角色与职责分离

| 角色 | 成员 / 范围 | 权限 |
| --- | --- | --- |
| **Authors（提交者）** | 仓库维护者与已审核 PR 贡献者 | 提交源代码与文档变更；无签名批准权限 |
| **Reviewers（审查者）** | 维护者（rs）与独立只读审查流程 | 审查变更范围、安全红线（R1–R6）与 CI 证据 |
| **Approvers（批准者）** | 项目负责人（rs） | 仅在 `ci.yml` 全绿且核对 `v*` tag 后人工批准 SignPath 签名请求 |

正式发布由 GitHub Actions `desktop-release.yml` 自动构建，禁止个人开发机手工上传待签二进制。

## 3. 签名产物范围

- **纳入签名**：由受控工作流 `.github/workflows/desktop-release.yml` 从已审查 `v*` tag 构建的 Windows 安装包：
  - NSIS 安装器（`desktop/src-tauri/target/release/bundle/nsis/*.exe`）
  - WiX 安装器（`desktop/src-tauri/target/release/bundle/msi/*.msi`）
  - 随安装包分发的 `ftflow` Tauri 2 壳体主程序
- **明确排除**：用户本地生成物（`projects/`）、第三方模型权重、数据集、未审核脚本以及开发分支临时产物。

## 4. 隐私政策

本软件严格遵守开源可审计与本地优先原则：

- 控制面默认仅监听本机回环地址（`127.0.0.1`），**无遥测、无埋点、无自动数据外传、无广告或捆绑软件**。
- 仅在用户显式配置并触发相应功能时，才会向目标地址发起出站请求（如 SSH 远端主机、ModelScope / HuggingFace 模型源、用户配置的云卡 FinOps API 或教师蒸馏端点）。
- 桌面壳启动令牌 `FTFLOW_WEB_TOKEN` 仅通过环境变量传入子进程，WebView 通过一次性 `desktopBridge.consumeToken()` 读取并仅驻留内存，不写入浏览器持久化存储。

## 5. 发布与签名流程

1. 全部变更经 PR 审查并满足 `.github/workflows/ci.yml` 全绿（含 `backend-static`、`backend-test`、`web`、`cross-platform`、`desktop-core`）。
2. 维护者推送语义化版本标签 `v*`，触发 `.github/workflows/desktop-release.yml`（`permissions: contents: read`）。
3. `build-desktop` 在官方 GitHub 托管 runner（`ubuntu-latest` / `macos-latest` / `windows-latest`）构建安装包并上传构件。
4. 仅当仓库变量 `SIGNPATH_ENABLED == 'true'` 时，`sign-windows` 通过 `signpath/github-action-submit-signing-request@v1` 提交签名请求（凭据仅存 GitHub Secrets，零硬编码）。
5. Approver（rs）核对源 commit、构建日志与产物摘要后人工批准签名；发布说明附带安装包 SHA-256 校验和。

## 6. 安全联系

- **漏洞报告**：请通过 GitHub 仓库 Private Vulnerability Reporting（Security Advisories）私密提交，请勿在公开 Issue 粘贴密钥、令牌或可利用载荷。
- **维护者响应**：项目负责人（rs，GitHub `@RunningShrimp`）在收到报告后按 `AGENTS.md §2.1` 安全底线处置并跟进修复与证书吊销（如需）。
