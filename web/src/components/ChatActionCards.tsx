import { useState } from "react";
import type { ApprovalDetail, ChatDecision, ChatTarget } from "../lib/api";
import { chatStateLabel, isTrainDeployApproval } from "../lib/domain_ui";
import { formatTargetOption } from "../lib/format";
import type { ChatCardAction, ChatCardSpec, DeepLinkSpec } from "../lib/validation";
import {
  AlertTriangleIcon,
  ArrowRightIcon,
  CheckCircleIcon,
  DatabaseIcon,
  ShieldCheckIcon,
  XCircleIcon,
} from "./Icons";

export type ChatContextBarProps = {
  project: string | null;
  jobId: string | null;
  state: string;
  stage: string;
  onNavigateDeepLink: (link: DeepLinkSpec) => void;
  onOpenUpload?: () => void;
};

export type DeployTargetApprovalCardProps = {
  approvalId: string;
  kind: string;
  summary: string;
  status: string;
  detail?: ApprovalDetail | null;
  targets?: readonly ChatTarget[];
  busy?: boolean;
  disabled?: boolean;
  onDecide: (approvalId: string, decision: ChatDecision, target?: string) => void;
  onNavigateDeepLink?: (link: DeepLinkSpec) => void;
};

export type ChatEmbeddedCardsProps = {
  cards?: readonly ChatCardSpec[];
  links?: readonly DeepLinkSpec[];
  disabled?: boolean;
  onSendMessage?: (text: string) => void;
  onNavigateDeepLink?: (link: DeepLinkSpec) => void;
  onOpenUpload?: () => void;
  onReopen?: () => void;
};

type PreflightItem = { code: string; ok: boolean | null; message: string; hint: string };
type PayloadEntry = { key: string; value: string };

const LOCAL_FALLBACK_TARGET: ChatTarget = {
  alias: "local",
  label: "本机",
  kind: "local",
  host: null,
  user: null,
  port: null,
  gpu: null,
  vram_gb: null,
};

const ACTION_APPROVE_LABELS: Readonly<Record<string, string>> = {
  train: "批准并起训",
  eval: "批准并评测",
  export: "批准并导出",
  stop: "批准停止",
};

const APPROVAL_STATUS_LABELS: Readonly<Record<string, string>> = {
  pending: "待审批",
  approved: "已批准",
  rejected: "已拒绝",
  expired: "已过期",
};

const SUBVIEW_LABELS: Readonly<Record<string, string>> = {
  data_lab: "数据工作台",
  synth: "合成数据",
  public_hub: "公开数据集",
  model_config: "模型配置",
  recommend: "推荐配置",
  eval: "看评测",
  export: "去导出",
  code: "看代码",
  logs: "看日志",
  series: "看曲线",
};

const VIEW_LABELS: Readonly<Record<string, string>> = {
  home: "首页",
  workspace: "打开工作台",
  playground: "去试聊",
  chat: "对话",
  doctor: "环境体检",
};

const MAX_PAYLOAD_ENTRIES = 8;
const MAX_PAYLOAD_VALUE_LEN = 120;

function readNonEmptyString(obj: Readonly<Record<string, unknown>> | undefined, key: string): string {
  const value = obj ? obj[key] : undefined;
  return typeof value === "string" ? value.trim() : "";
}

function resolveApproveLabel(payload: Readonly<Record<string, unknown>> | undefined): string {
  const action = readNonEmptyString(payload, "action") || "train";
  if (Object.prototype.hasOwnProperty.call(ACTION_APPROVE_LABELS, action)) {
    return ACTION_APPROVE_LABELS[action];
  }
  return "批准执行";
}

function resolveApprovalStatusLabel(status: string): string {
  if (Object.prototype.hasOwnProperty.call(APPROVAL_STATUS_LABELS, status)) {
    return APPROVAL_STATUS_LABELS[status];
  }
  return status || "未知";
}

function resolveDeepLinkLabel(link: DeepLinkSpec): string {
  if (link.label && link.label.trim()) return link.label.trim();
  if (link.subview && Object.prototype.hasOwnProperty.call(SUBVIEW_LABELS, link.subview)) {
    return SUBVIEW_LABELS[link.subview];
  }
  if (link.step) return `前往 ${link.step}`;
  if (Object.prototype.hasOwnProperty.call(VIEW_LABELS, link.view)) return VIEW_LABELS[link.view];
  return "打开页面";
}

function buildOrderedTargets(rawTargets: readonly ChatTarget[] | undefined): ChatTarget[] {
  const seen = new Set<string>(["local"]);
  const localItem = rawTargets?.find((t) => t.alias === "local") ?? LOCAL_FALLBACK_TARGET;
  const out: ChatTarget[] = [localItem];
  for (const item of rawTargets ?? []) {
    const alias = item.alias.trim();
    if (!alias || seen.has(alias)) continue;
    seen.add(alias);
    out.push(item);
  }
  return out;
}

function parsePreflightItems(payload: Readonly<Record<string, unknown>> | undefined): PreflightItem[] {
  const raw = payload?.preflight;
  if (!Array.isArray(raw)) return [];
  const items: PreflightItem[] = [];
  for (const entry of raw) {
    if (typeof entry !== "object" || entry === null || Array.isArray(entry)) continue;
    const obj = entry as Record<string, unknown>;
    items.push({
      code: typeof obj.code === "string" ? obj.code : "CHECK",
      ok: obj.ok === true ? true : obj.ok === false ? false : null,
      message: typeof obj.message === "string" ? obj.message : "",
      hint: typeof obj.hint === "string" ? obj.hint : "",
    });
  }
  return items;
}

function formatPayloadValue(value: unknown): string {
  if (typeof value === "string") return value.slice(0, MAX_PAYLOAD_VALUE_LEN);
  if (typeof value === "number" || typeof value === "boolean") return String(value);
  if (value === null || value === undefined) return "-";
  try {
    const serialized = JSON.stringify(value);
    return serialized.length > MAX_PAYLOAD_VALUE_LEN
      ? `${serialized.slice(0, MAX_PAYLOAD_VALUE_LEN)}...`
      : serialized;
  } catch {
    return "[complex]";
  }
}

function extractPayloadEntries(payload: Readonly<Record<string, unknown>>): PayloadEntry[] {
  const out: PayloadEntry[] = [];
  for (const [key, value] of Object.entries(payload)) {
    if (value === undefined || value === null || value === "") continue;
    out.push({ key, value: formatPayloadValue(value) });
    if (out.length >= MAX_PAYLOAD_ENTRIES) break;
  }
  return out;
}

function buildContextLinks(project: string, jobId: string | null): DeepLinkSpec[] {
  return [
    { view: "workspace", project, label: "打开工作台" },
    { view: "workspace", project, ...(jobId ? { job_id: jobId } : {}), subview: "logs", label: "看日志" },
    { view: "workspace", project, step: "step-4", subview: "eval", label: "看评测" },
    { view: "playground", project, label: "去试聊" },
    { view: "workspace", project, step: "step-5", subview: "export", label: "去导出" },
  ];
}

function DeepLinkButtons(props: {
  links: readonly DeepLinkSpec[];
  disabled?: boolean;
  onNavigate?: (link: DeepLinkSpec) => void;
}) {
  if (props.links.length === 0) return null;
  return (
    <div className="chat-m2c-link-row">
      {props.links.map((link, idx) => (
        <button
          key={`${link.view}-${link.project ?? ""}-${link.step ?? ""}-${link.subview ?? ""}-${idx}`}
          type="button"
          className="chat-m2c-link-chip"
          disabled={props.disabled}
          onClick={() => props.onNavigate?.(link)}
        >
          <span>{resolveDeepLinkLabel(link)}</span>
          <ArrowRightIcon size={12} />
        </button>
      ))}
    </div>
  );
}

/** 会话顶部上下文栏：显示工程/任务/状态/阶段与一键站内跳转按钮。 */
export function ChatContextBar(props: ChatContextBarProps) {
  const { project, jobId, state, stage, onNavigateDeepLink, onOpenUpload } = props;
  const meta = chatStateLabel(state);
  const links = project ? buildContextLinks(project, jobId) : [];
  return (
    <header className="chat-m2c-context-bar" aria-label="会话上下文">
      <div className="chat-m2c-context-meta">
        <span className={`chat-m2c-state-badge chat-m2c-tone-${meta.tone}`}>{meta.label}</span>
        {stage ? <span className="chat-m2c-chip">阶段：{stage}</span> : null}
        {project ? <span className="chat-m2c-chip">工程：{project}</span> : null}
        {jobId ? <span className="chat-m2c-chip">任务：{jobId}</span> : null}
      </div>
      <div className="chat-m2c-context-actions">
        {onOpenUpload ? (
          <button type="button" className="chat-m2c-btn chat-m2c-btn-quiet" onClick={onOpenUpload}>
            <DatabaseIcon size={13} />
            <span>上传数据</span>
          </button>
        ) : null}
        <DeepLinkButtons links={links} onNavigate={onNavigateDeepLink} />
      </div>
    </header>
  );
}

function PreflightCheckList(props: { items: readonly PreflightItem[] }) {
  if (props.items.length === 0) return null;
  return (
    <ul className="chat-m2c-preflight-list">
      {props.items.map((item, idx) => (
        <li key={`${item.code}-${idx}`} className="chat-m2c-preflight-item">
          {item.ok === true ? (
            <CheckCircleIcon size={14} className="chat-m2c-tone-ok" />
          ) : item.ok === false ? (
            <XCircleIcon size={14} className="chat-m2c-tone-bad" />
          ) : (
            <AlertTriangleIcon size={14} className="chat-m2c-tone-warn" />
          )}
          <div className="chat-m2c-preflight-copy">
            <span className="chat-m2c-preflight-code">{item.code}</span>
            {item.message ? <span>{item.message}</span> : null}
            {item.hint ? <span className="chat-m2c-muted">{item.hint}</span> : null}
          </div>
        </li>
      ))}
    </ul>
  );
}

function TargetSelectField(props: {
  id: string;
  options: readonly ChatTarget[];
  value: string;
  disabled: boolean;
  onChange: (value: string) => void;
}) {
  return (
    <label className="chat-m2c-target-field" htmlFor={props.id}>
      <span className="chat-m2c-target-label">执行目标</span>
      <select
        id={props.id}
        className="chat-m2c-target-select"
        value={props.value}
        disabled={props.disabled}
        onChange={(event) => props.onChange(event.target.value)}
      >
        {props.options.map((target) => (
          <option key={target.alias} value={target.alias}>
            {formatTargetOption(target)}
          </option>
        ))}
      </select>
    </label>
  );
}

function DeployApprovalFooter(props: {
  status: string;
  approveLabel: string;
  selectedTarget: string;
  disabled: boolean;
  onApprove: () => void;
  onReject: () => void;
}) {
  if (props.status !== "pending") {
    return (
      <div className="chat-m2c-approval-decided">
        <span className="chat-m2c-chip">{resolveApprovalStatusLabel(props.status)}</span>
        {props.selectedTarget ? <span className="chat-m2c-muted">目标：{props.selectedTarget}</span> : null}
      </div>
    );
  }
  return (
    <div className="chat-m2c-approval-actions">
      <button type="button" className="chat-m2c-btn chat-m2c-btn-primary" disabled={props.disabled} onClick={props.onApprove}>
        {props.approveLabel}
      </button>
      <button type="button" className="chat-m2c-btn chat-m2c-btn-danger" disabled={props.disabled} onClick={props.onReject}>
        拒绝
      </button>
    </div>
  );
}

/** 部署审批卡片：支持起训前切换本机/远端目标并展示预检条目与动作文案。 */
export function DeployTargetApprovalCard(props: DeployTargetApprovalCardProps) {
  const { approvalId, kind, summary, status, detail, targets, busy = false, disabled = false, onDecide, onNavigateDeepLink } = props;
  const payload = detail?.payload;
  const detailLoading = status === "pending" && detail === undefined;
  const isTrain = isTrainDeployApproval(kind, payload);
  const options = buildOrderedTargets(targets);
  const payloadTarget = readNonEmptyString(payload, "target");
  const defaultTarget = options.some((item) => item.alias === payloadTarget) ? payloadTarget : "local";
  const [picked, setPicked] = useState<{ aid: string; alias: string } | null>(null);
  const pickedValid = picked !== null && picked.aid === approvalId && options.some((item) => item.alias === picked.alias);
  const selectedTarget = pickedValid ? picked.alias : defaultTarget;
  const project = readNonEmptyString(payload, "project");
  const controlsDisabled = busy || disabled || detailLoading;
  const approveLabel = detailLoading ? "加载审批详情…" : resolveApproveLabel(payload);
  return (
    <section className="chat-m2c-approval-card" aria-label="部署审批卡片">
      <div className="chat-m2c-card-head">
        <div className="chat-m2c-card-title-row">
          <ShieldCheckIcon size={15} />
          <h4 className="chat-m2c-card-title">{approveLabel}</h4>
        </div>
        <span className="chat-m2c-chip">{resolveApprovalStatusLabel(status)}</span>
      </div>
      <p className="chat-m2c-card-summary">{summary}</p>
      {status === "pending" && isTrain ? (
        <TargetSelectField
          id={`chat-target-${approvalId}`}
          options={options}
          value={selectedTarget}
          disabled={controlsDisabled}
          onChange={(alias) => setPicked({ aid: approvalId, alias })}
        />
      ) : null}
      <PreflightCheckList items={parsePreflightItems(payload)} />
      <DeployApprovalFooter
        status={status}
        approveLabel={approveLabel}
        selectedTarget={payloadTarget}
        disabled={controlsDisabled}
        onApprove={() => onDecide(approvalId, "approve", isTrain ? selectedTarget : undefined)}
        onReject={() => onDecide(approvalId, "reject")}
      />
      {project && onNavigateDeepLink ? (
        <DeepLinkButtons links={[{ view: "workspace", project, label: "查看工程" }]} onNavigate={onNavigateDeepLink} />
      ) : null}
    </section>
  );
}

function dispatchCardAction(
  action: ChatCardAction,
  handlers: Pick<ChatEmbeddedCardsProps, "onSendMessage" | "onNavigateDeepLink" | "onOpenUpload" | "onReopen">,
): void {
  if (action.kind === "send_message" && action.text) handlers.onSendMessage?.(action.text);
  else if (action.kind === "deep_link" && action.link) handlers.onNavigateDeepLink?.(action.link);
  else if (action.kind === "open_upload") handlers.onOpenUpload?.();
  else if (action.kind === "reopen") handlers.onReopen?.();
}

function EmbeddedCardItem(props: {
  card: ChatCardSpec;
  disabled: boolean;
  handlers: Pick<ChatEmbeddedCardsProps, "onSendMessage" | "onNavigateDeepLink" | "onOpenUpload" | "onReopen">;
}) {
  const { card, disabled, handlers } = props;
  const entries = extractPayloadEntries(card.payload);
  return (
    <section className={`chat-m2c-card chat-m2c-card-${card.kind}`}>
      <h4 className="chat-m2c-card-title">{card.title}</h4>
      {card.summary ? <p className="chat-m2c-card-summary">{card.summary}</p> : null}
      {entries.length > 0 ? (
        <dl className="chat-m2c-payload-grid">
          {entries.map((entry) => (
            <div key={entry.key} className="chat-m2c-payload-row">
              <dt>{entry.key}</dt>
              <dd>{entry.value}</dd>
            </div>
          ))}
        </dl>
      ) : null}
      {card.actions.length > 0 ? (
        <div className="chat-m2c-card-actions">
          {card.actions.map((action) => (
            <button
              key={action.id}
              type="button"
              className="chat-m2c-btn"
              disabled={disabled}
              onClick={() => dispatchCardAction(action, handlers)}
            >
              {action.label}
            </button>
          ))}
        </div>
      ) : null}
      <DeepLinkButtons links={card.links} disabled={disabled} onNavigate={handlers.onNavigateDeepLink} />
    </section>
  );
}

/** 渲染消息体挂载的结构化卡片与站内深链（纯文本安全渲染，全按钮无外链）。 */
export function ChatEmbeddedCards(props: ChatEmbeddedCardsProps) {
  const cards = props.cards ?? [];
  const links = props.links ?? [];
  if (cards.length === 0 && links.length === 0) return null;
  const disabled = props.disabled ?? false;
  const handlers = {
    onSendMessage: props.onSendMessage,
    onNavigateDeepLink: props.onNavigateDeepLink,
    onOpenUpload: props.onOpenUpload,
    onReopen: props.onReopen,
  };
  return (
    <div className="chat-m2c-embedded-group">
      {cards.map((card, idx) => (
        <EmbeddedCardItem
          key={`${card.kind}-${card.title}-${idx}`}
          card={card}
          disabled={disabled}
          handlers={handlers}
        />
      ))}
      <DeepLinkButtons links={links} disabled={disabled} onNavigate={handlers.onNavigateDeepLink} />
    </div>
  );
}
