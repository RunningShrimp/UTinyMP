REQ: US-DEPLOY-001

# ADR-0009 主机指纹钉死与确认：平台自己管 known_hosts

- 状态：已接受（2026-11-05）
- 决策者：rs + AI 审查
- 影响范围：`deploy/remote.py`、`cli/main.py`、模块 09、AGENTS §2.4/§1.1

## 背景

PRD 要求「首次连接展示主机指纹要求确认，通过后指纹写进目标记录；主机指纹变了就拒绝，提示 `--accept-new-host-key`，退出码 18」。原来的实现是 ssh 的 `StrictHostKeyChecking=accept-new`：第一次见到的主机密钥直接接受，不记录、不比对。

那等于第一次连接可以连到任意主机（中间人只要应答 ssh 就能拿到后续所有流量），而且密钥换了也没人知道——正是 PRD 要堵的那类风险。GUI 的「远程目标」页也要在这里让人确认指纹（PRD §9.6），所以这条得先落地。

## 决策

- **平台自己管 known_hosts**：放在 `~/.ftflow/known_hosts`，不写用户的 `~/.ssh/known_hosts`；ssh 与 scp 用同一份选项（`StrictHostKeyChecking=yes` + `UserKnownHostsFile=`），不能一个严一个松。
- **抓公钥与确认分开**：抓公钥只跑一次 `true`（无副作用），拿到指纹后**不连**；人确认过（`--accept-new-host-key`）才把指纹写进目标记录并继续。
- **指纹格式跟 ssh-keygen 对齐**：`SHA256:` + base64(sha256(公钥本体)) 去尾部填充，与 `ssh-keygen -lf` 输出一致，方便人拿系统工具核对。
- **指纹变了就拒**：记录与实际不一致时退 18，并把两个指纹都打出来；换机器是人的决定，平台不自己改记录（要改就显式 `--accept-new-host-key`）。
- **没确认过就连不上**：其他命令（status/派发）不静默接受陌生主机，直接退 18 并指路去 `target test --accept-new-host-key`。

## 后果

- 第一次接一台新机器多两步：先 `target test <alias>` 看指纹，核对后加 `--accept-new-host-key` 重试。
- 目标记录里多一个 `fingerprint` 字段；它不是凭据，但登记表已经是 0600，顺带一起收紧。
- 指纹钉死后换机器（重装系统、换 key）必须显式重录，否则一律拒——这是有意的摩擦。
- 仍没做：密码进系统 keyring、ProxyJump 跳板、端到端延迟显示（同属 US-DEPLOY-001 的其余几条）。
