import { useRef, useState } from "react";
import { ApiError, errorText, newIdempotencyKey } from "../lib/api/client";
import {
  CLOUD_PROVIDER_IDS,
  CLOUD_PROVIDER_META,
  DEFAULT_MIN_RELIABILITY,
  fetchCloudOffers,
  planCloudProvision,
  provisionCloudInstance,
  stopCloudInstance,
  type CloudCurrency,
  type CloudMutationResponse,
  type CloudOffer,
  type CloudOfferQuery,
  type CloudProviderId,
  type ProvisionPlan,
  type ProvisionPlanRequest,
} from "../lib/api/v2_cloud";

export type CloudFinopsPanelProps = {
  token: string;
  onAuthError?: (caught: unknown) => void;
};

type OfferFilterState = {
  min_vram_gb: string;
  max_price_per_hour: string;
  min_reliability: string;
};

type PlanFormState = {
  offer_id: string;
  gpu_name: string;
  price_per_hour: string;
  max_runtime_minutes: string;
  idle_grace_minutes: string;
  disk_gb: string;
  network_volume_gb: string;
  network_volume_id: string;
  image: string;
  budget_cap: string;
};

type BusyKind = "offers" | "plan" | "provision" | "stop" | null;

type ParseResult<T> = { value?: T; error?: string };

const DEFAULT_MIN_RELIABILITY_TEXT = String(DEFAULT_MIN_RELIABILITY);
const DEFAULT_MAX_RUNTIME_MINUTES = "120";
const DEFAULT_IDLE_GRACE_MINUTES = "15";
const DEFAULT_DISK_GB = "50";
const DEFAULT_NETWORK_VOLUME_GB = "0";
const MIN_RUNTIME_MINUTES = 15;
const MAX_RUNTIME_MINUTES = 1440;
const MIN_IDLE_GRACE_MINUTES = 0;
const MAX_IDLE_GRACE_MINUTES = 240;
const MIN_DISK_GB = 10;
const MAX_DISK_GB = 2000;
const MIN_NETWORK_VOLUME_GB = 0;
const MAX_NETWORK_VOLUME_GB = 2000;
const MAX_OFFER_ID_LEN = 128;
const INSTANCE_ID_RE = /^[A-Za-z0-9._-]{1,128}$/;
const NON_NEG_DECIMAL_RE = /^(?:\d+\.?\d*|\.\d+)$/;

function isProviderId(value: string): value is CloudProviderId {
  return CLOUD_PROVIDER_IDS.some((id) => id === value);
}

function emptyFilters(): OfferFilterState {
  return {
    min_vram_gb: "",
    max_price_per_hour: "",
    min_reliability: DEFAULT_MIN_RELIABILITY_TEXT,
  };
}

function emptyPlanForm(): PlanFormState {
  return {
    offer_id: "",
    gpu_name: "",
    price_per_hour: "",
    max_runtime_minutes: DEFAULT_MAX_RUNTIME_MINUTES,
    idle_grace_minutes: DEFAULT_IDLE_GRACE_MINUTES,
    disk_gb: DEFAULT_DISK_GB,
    network_volume_gb: DEFAULT_NETWORK_VOLUME_GB,
    network_volume_id: "",
    image: "",
    budget_cap: "",
  };
}

function forwardAuthError(caught: unknown, onAuthError?: (caught: unknown) => void): void {
  if (caught instanceof ApiError && caught.status === 401) {
    onAuthError?.(caught);
  }
}

function parseOptionalPositive(raw: string, label: string): ParseResult<number> {
  const trimmed = raw.trim();
  if (!trimmed) return {};
  const num = Number(trimmed);
  if (!Number.isFinite(num) || num <= 0) return { error: `${label} 必须是大于 0 的数字。` };
  return { value: num };
}

function parseOptionalDecimal(raw: string, label: string): ParseResult<string> {
  const trimmed = raw.trim();
  if (!trimmed) return {};
  if (!NON_NEG_DECIMAL_RE.test(trimmed)) return { error: `${label} 必须是非负数字。` };
  const num = Number(trimmed);
  if (!Number.isFinite(num) || num < 0) return { error: `${label} 必须是非负有限数字。` };
  return { value: trimmed };
}

function parseOptionalUnitRatio(raw: string, label: string): ParseResult<number> {
  const trimmed = raw.trim();
  if (!trimmed) return {};
  const num = Number(trimmed);
  if (!Number.isFinite(num) || num < 0 || num > 1) {
    return { error: `${label} 必须在 0 到 1 之间。` };
  }
  return { value: num };
}

function parseIntInRange(
  raw: string,
  label: string,
  bounds: readonly [number, number],
): ParseResult<number> {
  const [min, max] = bounds;
  const trimmed = raw.trim();
  const num = Number(trimmed);
  if (!trimmed || !Number.isInteger(num) || num < min || num > max) {
    return { error: `${label} 必须是 ${min} 到 ${max} 之间的整数。` };
  }
  return { value: num };
}

function buildOfferQuery(filters: OfferFilterState): ParseResult<CloudOfferQuery> {
  const vram = parseOptionalPositive(filters.min_vram_gb, "最低显存");
  if (vram.error) return { error: vram.error };
  const price = parseOptionalDecimal(filters.max_price_per_hour, "最高单价");
  if (price.error) return { error: price.error };
  const rel = parseOptionalUnitRatio(filters.min_reliability, "最低可靠性");
  if (rel.error) return { error: rel.error };
  return {
    value: {
      min_vram_gb: vram.value,
      max_price_per_hour: price.value,
      min_reliability: rel.value,
    },
  };
}

function buildPlanRequest(form: PlanFormState, currency: CloudCurrency): ParseResult<ProvisionPlanRequest> {
  const offerId = form.offer_id.trim();
  if (!offerId || offerId.length > MAX_OFFER_ID_LEN) {
    return { error: `报价 ID 长度需在 1 到 ${MAX_OFFER_ID_LEN} 个字符之间。` };
  }
  const price = parseOptionalDecimal(form.price_per_hour, "每小时单价");
  if (price.error || !price.value) return { error: price.error ?? "请填写每小时单价。" };
  const runtime = parseIntInRange(form.max_runtime_minutes, "最长运行时长", [
    MIN_RUNTIME_MINUTES,
    MAX_RUNTIME_MINUTES,
  ]);
  if (runtime.error || runtime.value === undefined) return { error: runtime.error };
  const grace = parseIntInRange(form.idle_grace_minutes, "空闲宽限", [
    MIN_IDLE_GRACE_MINUTES,
    MAX_IDLE_GRACE_MINUTES,
  ]);
  if (grace.error || grace.value === undefined) return { error: grace.error };
  const disk = parseIntInRange(form.disk_gb, "系统盘容量", [MIN_DISK_GB, MAX_DISK_GB]);
  if (disk.error || disk.value === undefined) return { error: disk.error };
  const netVol = parseIntInRange(form.network_volume_gb, "网络卷容量", [
    MIN_NETWORK_VOLUME_GB,
    MAX_NETWORK_VOLUME_GB,
  ]);
  if (netVol.error || netVol.value === undefined) return { error: netVol.error };
  const req: ProvisionPlanRequest = {
    offer_id: offerId,
    price_per_hour: price.value,
    currency,
    max_runtime_minutes: runtime.value,
    idle_grace_minutes: grace.value,
    disk_gb: disk.value,
    network_volume_gb: netVol.value,
  };
  if (form.gpu_name.trim()) req.gpu_name = form.gpu_name.trim();
  if (form.network_volume_id.trim()) req.network_volume_id = form.network_volume_id.trim();
  if (form.image.trim()) req.image = form.image.trim();
  return { value: req };
}

function validateInstanceId(raw: string): ParseResult<string> {
  const trimmed = raw.trim();
  if (!INSTANCE_ID_RE.test(trimmed) || trimmed === "." || trimmed === ".." || trimmed.includes("..")) {
    return { error: "实例 ID 仅允许 1–128 位字母、数字、点、下划线或连字符，且不能包含 ..。" };
  }
  return { value: trimmed };
}

function isBudgetExceeded(estimatedCost: string, budgetCapRaw: string): boolean {
  const trimmed = budgetCapRaw.trim();
  if (!trimmed || !NON_NEG_DECIMAL_RE.test(trimmed)) return false;
  const cost = Number(estimatedCost);
  const cap = Number(trimmed);
  return Number.isFinite(cost) && Number.isFinite(cap) && cost > cap;
}

function formatPolicyEntries(policy: Record<string, unknown>): Array<{ key: string; value: string }> {
  return Object.entries(policy).map(([key, value]) => ({
    key,
    value: typeof value === "string" || typeof value === "number" || typeof value === "boolean"
      ? String(value)
      : value === null
        ? "null"
        : JSON.stringify(value),
  }));
}

function OffersFilterSection(props: {
  provider: CloudProviderId;
  filters: OfferFilterState;
  busy: BusyKind;
  onProviderChange: (next: CloudProviderId) => void;
  onFilterChange: (patch: Partial<OfferFilterState>) => void;
  onLoadOffers: () => void;
}) {
  const { provider, filters, busy, onProviderChange, onFilterChange, onLoadOffers } = props;
  const meta = CLOUD_PROVIDER_META[provider];
  return (
    <div className="target-form">
      <label className="small muted">
        云供应商{" "}
        <select
          aria-label="云供应商"
          value={provider}
          disabled={busy !== null}
          onChange={(ev) => {
            if (isProviderId(ev.target.value)) onProviderChange(ev.target.value);
          }}
        >
          {CLOUD_PROVIDER_IDS.map((id) => (
            <option key={id} value={id}>
              {CLOUD_PROVIDER_META[id].label}（{CLOUD_PROVIDER_META[id].currency}）
            </option>
          ))}
        </select>
      </label>
      <label className="small muted">
        最低显存 (GB){" "}
        <input
          type="number"
          min="1"
          step="any"
          className="short"
          aria-label="最低显存 (GB)"
          placeholder="如 24"
          value={filters.min_vram_gb}
          onChange={(ev) => onFilterChange({ min_vram_gb: ev.target.value })}
        />
      </label>
      <label className="small muted">
        最高单价 ({meta.currency}/h){" "}
        <input
          type="number"
          min="0"
          step="any"
          className="short"
          aria-label="最高单价"
          placeholder="如 1.5"
          value={filters.max_price_per_hour}
          onChange={(ev) => onFilterChange({ max_price_per_hour: ev.target.value })}
        />
      </label>
      <label className="small muted">
        最低可靠性 (0–1){" "}
        <input
          type="number"
          min="0"
          max="1"
          step="0.01"
          className="short"
          aria-label="最低可靠性"
          value={filters.min_reliability}
          onChange={(ev) => onFilterChange({ min_reliability: ev.target.value })}
        />
      </label>
      <button type="button" disabled={busy !== null} onClick={onLoadOffers}>
        {busy === "offers" ? "加载中…" : "加载报价"}
      </button>
    </div>
  );
}

function OffersTableSection(props: {
  offers: CloudOffer[];
  loaded: boolean;
  selectedOfferId: string | null;
  onSelect: (offer: CloudOffer) => void;
}) {
  const { offers, loaded, selectedOfferId, onSelect } = props;
  if (!loaded) {
    return <p className="muted small">点击「加载报价」后从当前供应商拉取实时 GPU 报价。</p>;
  }
  if (offers.length === 0) {
    return <p className="muted small">未找到符合条件的报价。</p>;
  }
  return (
    <div className="table-scroll">
      <table>
        <thead>
          <tr>
            <th>型号</th>
            <th className="num">显存</th>
            <th className="num">单价</th>
            <th className="num">可靠性</th>
            <th>区域 / 磁盘</th>
            <th>操作</th>
          </tr>
        </thead>
        <tbody>
          {offers.map((offer) => {
            const selected = selectedOfferId === offer.offer_id;
            const reliabilityText =
              offer.reliability !== null ? `${(offer.reliability * 100).toFixed(1)}%` : "未提供";
            const diskText = offer.disk_gb !== null ? ` · ${offer.disk_gb} GB` : "";
            return (
              <tr key={`${offer.provider}:${offer.offer_id}`}>
                <td>
                  <span className="mono">{offer.gpu_name}</span>
                  {offer.gpu_count > 1 ? <span className="muted small"> ×{offer.gpu_count}</span> : null}
                  {offer.interruptible ? <span className="badge warn"> 可抢占</span> : null}
                </td>
                <td className="num mono">{offer.vram_gb} GB</td>
                <td className="num mono">
                  {offer.price_per_hour} {offer.currency}/h
                </td>
                <td className="num mono">{reliabilityText}</td>
                <td className="small muted">
                  {offer.region || "global"}
                  {diskText}
                </td>
                <td>
                  <button type="button" onClick={() => onSelect(offer)}>
                    {selected ? "已选定" : "选择报价"}
                  </button>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function PlanFormSection(props: {
  currency: CloudCurrency;
  form: PlanFormState;
  busy: BusyKind;
  onChange: (patch: Partial<PlanFormState>) => void;
  onPreview: () => void;
}) {
  const { currency, form, busy, onChange, onPreview } = props;
  return (
    <div>
      <h4>开机预算预估（干跑）</h4>
      <div className="target-form">
        <label className="small muted">
          报价 ID{" "}
          <input
            aria-label="报价 ID"
            className="mono"
            value={form.offer_id}
            onChange={(ev) => onChange({ offer_id: ev.target.value })}
          />
        </label>
        <label className="small muted">
          GPU 型号{" "}
          <input
            aria-label="GPU 型号"
            value={form.gpu_name}
            onChange={(ev) => onChange({ gpu_name: ev.target.value })}
          />
        </label>
        <label className="small muted">
          每小时单价 ({currency}){" "}
          <input
            aria-label="每小时单价"
            className="short mono"
            value={form.price_per_hour}
            onChange={(ev) => onChange({ price_per_hour: ev.target.value })}
          />
        </label>
        <label className="small muted">
          最长运行 (分钟){" "}
          <input
            type="number"
            min={MIN_RUNTIME_MINUTES}
            max={MAX_RUNTIME_MINUTES}
            className="short"
            aria-label="最长运行 (分钟)"
            value={form.max_runtime_minutes}
            onChange={(ev) => onChange({ max_runtime_minutes: ev.target.value })}
          />
        </label>
        <label className="small muted">
          空闲宽限 (分钟){" "}
          <input
            type="number"
            min={MIN_IDLE_GRACE_MINUTES}
            max={MAX_IDLE_GRACE_MINUTES}
            className="short"
            aria-label="空闲宽限 (分钟)"
            value={form.idle_grace_minutes}
            onChange={(ev) => onChange({ idle_grace_minutes: ev.target.value })}
          />
        </label>
        <label className="small muted">
          系统盘 (GB){" "}
          <input
            type="number"
            min={MIN_DISK_GB}
            max={MAX_DISK_GB}
            className="short"
            aria-label="系统盘 (GB)"
            value={form.disk_gb}
            onChange={(ev) => onChange({ disk_gb: ev.target.value })}
          />
        </label>
        <label className="small muted">
          网络卷 (GB){" "}
          <input
            type="number"
            min={MIN_NETWORK_VOLUME_GB}
            max={MAX_NETWORK_VOLUME_GB}
            className="short"
            aria-label="网络卷 (GB)"
            value={form.network_volume_gb}
            onChange={(ev) => onChange({ network_volume_gb: ev.target.value })}
          />
        </label>
        <label className="small muted">
          网络卷 ID（可选）{" "}
          <input
            aria-label="网络卷 ID"
            className="mono"
            value={form.network_volume_id}
            onChange={(ev) => onChange({ network_volume_id: ev.target.value })}
          />
        </label>
        <label className="small muted">
          容器镜像（可选）{" "}
          <input
            aria-label="容器镜像"
            className="mono"
            value={form.image}
            onChange={(ev) => onChange({ image: ev.target.value })}
          />
        </label>
        <label className="small muted">
          本地预算上限 ({currency}，仅前端预警){" "}
          <input
            aria-label="本地预算上限"
            className="short mono"
            placeholder="可选"
            value={form.budget_cap}
            onChange={(ev) => onChange({ budget_cap: ev.target.value })}
          />
        </label>
      </div>
      <div className="row-actions">
        <button type="button" disabled={busy !== null} onClick={onPreview}>
          {busy === "plan" ? "测算中…" : "生成预估单（干跑）"}
        </button>
      </div>
    </div>
  );
}

function PlanPreviewSection(props: {
  plan: ProvisionPlan;
  budgetCap: string;
  approvedProvision: boolean;
  busy: BusyKind;
  onToggleApproved: (checked: boolean) => void;
  onProvision: () => void;
}) {
  const { plan, budgetCap, approvedProvision, busy, onToggleApproved, onProvision } = props;
  const overBudget = isBudgetExceeded(plan.estimated_cost, budgetCap);
  const policyEntries = formatPolicyEntries(plan.remote_shutdown_policy);
  return (
    <div className="notice" role="region" aria-label="开机费用与自动关机预估">
      <div className="row-actions">
        <span className="badge warn">{plan.requires_approval ? "需 R4 人工确认" : "可执行"}</span>
        {overBudget ? (
          <span className="badge bad">超出本地预算上限 {budgetCap.trim()} {plan.currency}</span>
        ) : null}
      </div>
      <dl className="kv small">
        <dt>预估时长</dt>
        <dd className="mono">{plan.estimated_hours} 小时（{plan.max_runtime_minutes} 分钟）</dd>
        <dt>预估费用</dt>
        <dd className="mono">{plan.estimated_cost} {plan.currency}</dd>
        {plan.estimated_storage_monthly_usd !== null ? (
          <>
            <dt>网络卷月费</dt>
            <dd className="mono">{plan.estimated_storage_monthly_usd} USD / 月</dd>
          </>
        ) : null}
        <dt>TTL 自动停机</dt>
        <dd className="mono">{plan.stop_at_iso ?? "未返回"}</dd>
        <dt>关机保障策略</dt>
        <dd className="mono">
          {policyEntries.length > 0
            ? policyEntries.map((item) => `${item.key}=${item.value}`).join(" · ")
            : "无"}
        </dd>
      </dl>
      {plan.warnings.length > 0 ? (
        <ul className="warn-list small">
          {plan.warnings.map((warning, idx) => (
            <li key={`${idx}-${warning}`}>{warning}</li>
          ))}
        </ul>
      ) : null}
      <div className="actions">
        <label className="small">
          <input
            type="checkbox"
            checked={approvedProvision}
            disabled={busy !== null}
            onChange={(ev) => onToggleApproved(ev.target.checked)}
          />{" "}
          我已核对上方预估费用、自动关机时间与供应商策略，同意开机计费（R4）
        </label>
        <div className="row-actions">
          <button
            type="button"
            className="danger"
            disabled={busy !== null || !approvedProvision}
            onClick={onProvision}
          >
            {busy === "provision" ? "开机中…" : "确认开机（计费）"}
          </button>
        </div>
      </div>
    </div>
  );
}

function StopInstanceSection(props: {
  instanceId: string;
  approvedStop: boolean;
  busy: BusyKind;
  onInstanceIdChange: (next: string) => void;
  onToggleApproved: (checked: boolean) => void;
  onStop: () => void;
}) {
  const { instanceId, approvedStop, busy, onInstanceIdChange, onToggleApproved, onStop } = props;
  return (
    <div>
      <h4>停止云实例（R4）</h4>
      <div className="target-form">
        <label className="small muted">
          实例 ID{" "}
          <input
            aria-label="实例 ID"
            className="mono"
            placeholder="例如 pod-777"
            value={instanceId}
            onChange={(ev) => onInstanceIdChange(ev.target.value)}
          />
        </label>
      </div>
      <div className="actions">
        <label className="small">
          <input
            type="checkbox"
            checked={approvedStop}
            disabled={busy !== null}
            onChange={(ev) => onToggleApproved(ev.target.checked)}
          />{" "}
          我已确认停止目标实例（R4，停机后请核对供应商计费状态）
        </label>
        <div className="row-actions">
          <button
            type="button"
            className="danger"
            disabled={busy !== null || !instanceId.trim() || !approvedStop}
            onClick={onStop}
          >
            {busy === "stop" ? "停机中…" : "确认停止实例"}
          </button>
        </div>
      </div>
    </div>
  );
}

function MutationResultBanner(props: { label: string; result: CloudMutationResponse }) {
  const { label, result } = props;
  const { instance, audit_ref: auditRef, replayed } = result;
  const sshText =
    instance.ssh_host !== null
      ? `${instance.ssh_user}@${instance.ssh_host}${instance.ssh_port ? `:${instance.ssh_port}` : ""}`
      : null;
  return (
    <div className="banner banner-ok" role="status">
      <strong>{label}</strong>
      {replayed ? <span className="badge warn"> 幂等重放</span> : null}{" "}
      <span className="mono">
        {instance.instance_id} · {instance.status}
        {sshText ? ` · ${sshText}` : ""}
        {instance.stop_at ? ` · stop_at=${instance.stop_at}` : ""}
      </span>{" "}
      <span className="muted small">审计：{auditRef}</span>
    </div>
  );
}

/** 云 GPU FinOps 管控面板：挂载不自动请求，变更型动作严格经 R4 勾选与 Idempotency-Key 保护。 */
export function CloudFinopsPanel(props: CloudFinopsPanelProps) {
  const { token, onAuthError } = props;
  const [provider, setProvider] = useState<CloudProviderId>("runpod");
  const [filters, setFilters] = useState<OfferFilterState>(emptyFilters);
  const [offers, setOffers] = useState<CloudOffer[]>([]);
  const [offersLoaded, setOffersLoaded] = useState(false);
  const [selectedOfferId, setSelectedOfferId] = useState<string | null>(null);
  const [planForm, setPlanForm] = useState<PlanFormState>(emptyPlanForm);
  const [plan, setPlan] = useState<ProvisionPlan | null>(null);
  const [planRequest, setPlanRequest] = useState<ProvisionPlanRequest | null>(null);
  const [approvedProvision, setApprovedProvision] = useState(false);
  const [stopInstanceId, setStopInstanceId] = useState("");
  const [approvedStop, setApprovedStop] = useState(false);
  const [busy, setBusy] = useState<BusyKind>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [lastResult, setLastResult] = useState<{ label: string; data: CloudMutationResponse } | null>(
    null,
  );
  const reqGenRef = useRef(0);
  const provisionKeyRef = useRef<string | null>(null);
  const stopKeyRef = useRef<string | null>(null);
  const meta = CLOUD_PROVIDER_META[provider];

  const resetProvisionState = () => {
    setPlan(null);
    setPlanRequest(null);
    setApprovedProvision(false);
    provisionKeyRef.current = null;
  };

  const handleProviderChange = (next: CloudProviderId) => {
    reqGenRef.current += 1;
    setProvider(next);
    setOffers([]);
    setOffersLoaded(false);
    setSelectedOfferId(null);
    setPlanForm(emptyPlanForm());
    resetProvisionState();
    setApprovedStop(false);
    setStopInstanceId("");
    stopKeyRef.current = null;
    setErrorMsg(null);
    setLastResult(null);
  };

  const handleLoadOffers = async () => {
    const parsed = buildOfferQuery(filters);
    if (parsed.error) {
      setErrorMsg(parsed.error);
      return;
    }
    const gen = ++reqGenRef.current;
    setBusy("offers");
    setErrorMsg(null);
    try {
      const res = await fetchCloudOffers(token, provider, parsed.value);
      if (gen !== reqGenRef.current) return;
      setOffers(res.offers);
      setOffersLoaded(true);
    } catch (caught: unknown) {
      if (gen !== reqGenRef.current) return;
      forwardAuthError(caught, onAuthError);
      setErrorMsg(errorText(caught));
    } finally {
      if (gen === reqGenRef.current) setBusy(null);
    }
  };

  const handleSelectOffer = (offer: CloudOffer) => {
    setSelectedOfferId(offer.offer_id);
    setPlanForm((prev) => ({
      ...prev,
      offer_id: offer.offer_id,
      gpu_name: offer.gpu_name,
      price_per_hour: offer.price_per_hour,
      disk_gb: offer.disk_gb !== null && offer.disk_gb >= MIN_DISK_GB ? String(offer.disk_gb) : prev.disk_gb,
    }));
    resetProvisionState();
    setErrorMsg(null);
  };

  const handlePreviewPlan = async () => {
    const parsed = buildPlanRequest(planForm, meta.currency);
    if (parsed.error || !parsed.value) {
      setErrorMsg(parsed.error ?? "预估参数不合法。");
      return;
    }
    const gen = ++reqGenRef.current;
    setBusy("plan");
    setErrorMsg(null);
    try {
      const preview = await planCloudProvision(token, provider, parsed.value);
      if (gen !== reqGenRef.current) return;
      setPlan(preview);
      setPlanRequest(parsed.value);
      setApprovedProvision(false);
      provisionKeyRef.current = null;
    } catch (caught: unknown) {
      if (gen !== reqGenRef.current) return;
      forwardAuthError(caught, onAuthError);
      setErrorMsg(errorText(caught));
    } finally {
      if (gen === reqGenRef.current) setBusy(null);
    }
  };

  const handleProvision = async () => {
    if (!plan || !planRequest || !approvedProvision) return;
    // 同一预估单失败重试时复用幂等键，避免网络抖动导致重复开机扣费。
    if (!provisionKeyRef.current) provisionKeyRef.current = newIdempotencyKey();
    const gen = ++reqGenRef.current;
    setBusy("provision");
    setErrorMsg(null);
    try {
      const data = await provisionCloudInstance(
        token,
        provider,
        { ...planRequest, confirm: true },
        provisionKeyRef.current,
      );
      if (gen !== reqGenRef.current) return;
      setLastResult({ label: "已提交开机请求", data });
      setStopInstanceId(data.instance.instance_id);
      setApprovedProvision(false);
      setApprovedStop(false);
      provisionKeyRef.current = null;
      stopKeyRef.current = null;
    } catch (caught: unknown) {
      if (gen !== reqGenRef.current) return;
      forwardAuthError(caught, onAuthError);
      setErrorMsg(errorText(caught));
    } finally {
      if (gen === reqGenRef.current) setBusy(null);
    }
  };

  const handleStop = async () => {
    if (!approvedStop) return;
    const parsedId = validateInstanceId(stopInstanceId);
    if (parsedId.error || !parsedId.value) {
      setErrorMsg(parsedId.error ?? "实例 ID 不合法。");
      return;
    }
    if (!stopKeyRef.current) stopKeyRef.current = newIdempotencyKey();
    const gen = ++reqGenRef.current;
    setBusy("stop");
    setErrorMsg(null);
    try {
      const data = await stopCloudInstance(
        token,
        provider,
        parsedId.value,
        { confirm: true },
        stopKeyRef.current,
      );
      if (gen !== reqGenRef.current) return;
      setLastResult({ label: "已提交停机请求", data });
      setApprovedStop(false);
      stopKeyRef.current = null;
    } catch (caught: unknown) {
      if (gen !== reqGenRef.current) return;
      forwardAuthError(caught, onAuthError);
      setErrorMsg(errorText(caught));
    } finally {
      if (gen === reqGenRef.current) setBusy(null);
    }
  };

  const handlePlanFormChange = (patch: Partial<PlanFormState>) => {
    const nextForm = { ...planForm, ...patch };
    setPlanForm(nextForm);
    if (!("budget_cap" in patch) || Object.keys(patch).length > 1) {
      resetProvisionState();
      return;
    }
    if (
      plan &&
      !isBudgetExceeded(plan.estimated_cost, planForm.budget_cap) &&
      isBudgetExceeded(plan.estimated_cost, nextForm.budget_cap)
    ) {
      setApprovedProvision(false);
      provisionKeyRef.current = null;
    }
  };

  return (
    <section className="card" aria-label="云 GPU FinOps 管控">
      <div className="row-actions">
        <h3>云 GPU FinOps 管控</h3>
        <span className="badge">{meta.label} · {meta.currency}</span>
        <span className="muted small">凭据环境变量：<span className="mono">{meta.apiKeyEnv}</span></span>
      </div>
      {errorMsg ? (
        <div className="notice error" role="alert">
          <p className="errors small">{errorMsg}</p>
        </div>
      ) : null}
      {lastResult ? <MutationResultBanner label={lastResult.label} result={lastResult.data} /> : null}
      <OffersFilterSection
        provider={provider}
        filters={filters}
        busy={busy}
        onProviderChange={handleProviderChange}
        onFilterChange={(patch) => setFilters((prev) => ({ ...prev, ...patch }))}
        onLoadOffers={() => void handleLoadOffers()}
      />
      <OffersTableSection
        offers={offers}
        loaded={offersLoaded}
        selectedOfferId={selectedOfferId}
        onSelect={handleSelectOffer}
      />
      <PlanFormSection
        currency={meta.currency}
        form={planForm}
        busy={busy}
        onChange={handlePlanFormChange}
        onPreview={() => void handlePreviewPlan()}
      />
      {plan ? (
        <PlanPreviewSection
          plan={plan}
          budgetCap={planForm.budget_cap}
          approvedProvision={approvedProvision}
          busy={busy}
          onToggleApproved={setApprovedProvision}
          onProvision={() => void handleProvision()}
        />
      ) : null}
      <StopInstanceSection
        instanceId={stopInstanceId}
        approvedStop={approvedStop}
        busy={busy}
        onInstanceIdChange={(next) => {
          setStopInstanceId(next);
          setApprovedStop(false);
          stopKeyRef.current = null;
        }}
        onToggleApproved={setApprovedStop}
        onStop={() => void handleStop()}
      />
    </section>
  );
}
