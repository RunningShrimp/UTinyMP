import {
  asObject,
  buildQuery,
  getJson,
  postJson,
  postJsonWithoutIdempotency,
  readArray,
  readFinite,
  readObject,
  readString,
  stringRows,
  type JsonObject,
} from "./client";

// ---------------------------------------------------------------- 云 GPU FinOps（Runpod / AutoDL / Vast.ai）

export type CloudProviderId = "runpod" | "autodl" | "vastai";
export type CloudCurrency = "USD" | "CNY";

export type CloudProviderMeta = {
  label: string;
  currency: CloudCurrency;
  apiKeyEnv: string;
};

export const CLOUD_PROVIDER_IDS: readonly CloudProviderId[] = ["runpod", "autodl", "vastai"];

// 与 src/ftflow/deploy/cloud_providers.py 中 PROVIDER_SPECS 保持同步；仅作前端展示与币种默认值。
export const CLOUD_PROVIDER_META: Record<CloudProviderId, CloudProviderMeta> = {
  runpod: { label: "Runpod", currency: "USD", apiKeyEnv: "RUNPOD_API_KEY" },
  autodl: { label: "AutoDL", currency: "CNY", apiKeyEnv: "AUTODL_API_TOKEN" },
  vastai: { label: "Vast.ai", currency: "USD", apiKeyEnv: "VASTAI_API_KEY" },
};

export const DEFAULT_MIN_RELIABILITY = 0.98;

export type CloudOfferQuery = {
  min_vram_gb?: number | null;
  min_reliability?: number | null;
  max_price_per_hour?: string | number | null;
};

export type CloudOffer = {
  provider: string;
  offer_id: string;
  gpu_name: string;
  gpu_count: number;
  vram_gb: number;
  price_per_hour: string;
  currency: CloudCurrency;
  region: string;
  reliability: number | null;
  interruptible: boolean;
  disk_gb: number | null;
};

export type CloudOffersResponse = {
  provider: string;
  offers: CloudOffer[];
};

export type ProvisionPlanRequest = {
  offer_id: string;
  gpu_name?: string;
  price_per_hour: string | number;
  currency: CloudCurrency;
  max_runtime_minutes?: number;
  disk_gb?: number;
  network_volume_id?: string | null;
  network_volume_gb?: number;
  idle_grace_minutes?: number;
  image?: string;
};

export type ProvisionPlan = {
  provider: string;
  offer_id: string;
  gpu_name: string;
  max_runtime_minutes: number;
  estimated_hours: string;
  estimated_cost: string;
  estimated_storage_monthly_usd: string | null;
  currency: CloudCurrency;
  stop_at_iso: string | null;
  remote_shutdown_policy: JsonObject;
  network_volume_id: string | null;
  requires_approval: boolean;
  warnings: string[];
};

export type CloudProvisionRequest = ProvisionPlanRequest & {
  confirm: boolean;
};

export type CloudStopRequest = {
  confirm: boolean;
};

export type CloudInstance = {
  provider: string;
  instance_id: string;
  status: string;
  ssh_host: string | null;
  ssh_port: number | null;
  ssh_user: string;
  stop_at: string | null;
  currency: CloudCurrency;
  price_per_hour: string | null;
};

export type CloudMutationResponse = {
  ok: boolean;
  replayed: boolean;
  instance: CloudInstance;
  audit_ref: string;
};

function readCurrency(source: JsonObject, key: string): CloudCurrency | null {
  const value = source[key];
  return value === "USD" || value === "CNY" ? value : null;
}

function readDecimalString(source: JsonObject, key: string): string | null {
  const raw = source[key];
  if (typeof raw === "string") {
    const trimmed = raw.trim();
    return trimmed ? trimmed : null;
  }
  if (typeof raw === "number" && Number.isFinite(raw)) {
    return String(raw);
  }
  return null;
}

function parseCloudOffer(raw: unknown): CloudOffer | null {
  const obj = asObject(raw);
  if (!obj) return null;
  const provider = readString(obj, "provider");
  const offerId = readString(obj, "offer_id");
  const gpuName = readString(obj, "gpu_name");
  const gpuCount = readFinite(obj, "gpu_count");
  const vramGb = readFinite(obj, "vram_gb");
  const pricePerHour = readDecimalString(obj, "price_per_hour");
  const currency = readCurrency(obj, "currency");
  if (
    !provider ||
    !offerId ||
    !gpuName ||
    gpuCount === null ||
    vramGb === null ||
    !pricePerHour ||
    !currency
  ) {
    return null;
  }
  return {
    provider,
    offer_id: offerId,
    gpu_name: gpuName,
    gpu_count: gpuCount,
    vram_gb: vramGb,
    price_per_hour: pricePerHour,
    currency,
    region: readString(obj, "region") ?? "",
    reliability: readFinite(obj, "reliability"),
    interruptible: obj.interruptible === true,
    disk_gb: readFinite(obj, "disk_gb"),
  };
}

function parseProvisionPlan(raw: unknown): ProvisionPlan {
  const obj = asObject(raw);
  const provider = obj ? readString(obj, "provider") : null;
  const offerId = obj ? readString(obj, "offer_id") : null;
  const maxRuntime = obj ? readFinite(obj, "max_runtime_minutes") : null;
  const estimatedHours = obj ? readDecimalString(obj, "estimated_hours") : null;
  const estimatedCost = obj ? readDecimalString(obj, "estimated_cost") : null;
  const currency = obj ? readCurrency(obj, "currency") : null;
  if (
    !obj ||
    !provider ||
    !offerId ||
    maxRuntime === null ||
    !estimatedHours ||
    !estimatedCost ||
    !currency
  ) {
    throw new Error("开机预估响应不合法");
  }
  return {
    provider,
    offer_id: offerId,
    gpu_name: readString(obj, "gpu_name") ?? "",
    max_runtime_minutes: maxRuntime,
    estimated_hours: estimatedHours,
    estimated_cost: estimatedCost,
    estimated_storage_monthly_usd: readDecimalString(obj, "estimated_storage_monthly_usd"),
    currency,
    stop_at_iso: readString(obj, "stop_at_iso"),
    remote_shutdown_policy: readObject(obj, "remote_shutdown_policy") ?? {},
    network_volume_id: readString(obj, "network_volume_id"),
    requires_approval: obj.requires_approval !== false,
    warnings: stringRows(obj, "warnings"),
  };
}

function parseCloudInstance(raw: unknown): CloudInstance | null {
  const obj = asObject(raw);
  if (!obj) return null;
  const provider = readString(obj, "provider");
  const instanceId = readString(obj, "instance_id");
  const status = readString(obj, "status");
  const currency = readCurrency(obj, "currency");
  if (!provider || !instanceId || !status || !currency) return null;
  return {
    provider,
    instance_id: instanceId,
    status,
    ssh_host: readString(obj, "ssh_host"),
    ssh_port: readFinite(obj, "ssh_port"),
    ssh_user: readString(obj, "ssh_user") ?? "root",
    stop_at: readString(obj, "stop_at"),
    currency,
    price_per_hour: readDecimalString(obj, "price_per_hour"),
  };
}

function parseCloudMutationResponse(raw: unknown): CloudMutationResponse {
  const obj = asObject(raw);
  const instance = obj ? parseCloudInstance(obj.instance) : null;
  const auditRef = obj ? readString(obj, "audit_ref") : null;
  if (!obj || !instance || !auditRef) {
    throw new Error("云实例变更响应不合法");
  }
  return {
    ok: obj.ok === true,
    replayed: obj.replayed === true,
    instance,
    audit_ref: auditRef,
  };
}

function buildPlanPayload(payload: ProvisionPlanRequest): JsonObject {
  // 后端 ProvisionPlanRequest 使用 Strict (extra="forbid")，仅允许显式白名单字段进入请求体。
  const priceText =
    typeof payload.price_per_hour === "string"
      ? payload.price_per_hour.trim()
      : String(payload.price_per_hour);
  const body: JsonObject = {
    offer_id: payload.offer_id.trim(),
    price_per_hour: priceText,
    currency: payload.currency,
  };
  if (payload.gpu_name !== undefined) body.gpu_name = payload.gpu_name.trim();
  if (payload.max_runtime_minutes !== undefined) {
    body.max_runtime_minutes = payload.max_runtime_minutes;
  }
  if (payload.disk_gb !== undefined) body.disk_gb = payload.disk_gb;
  if (payload.network_volume_id !== undefined) {
    const volId = payload.network_volume_id?.trim() ?? "";
    body.network_volume_id = volId || null;
  }
  if (payload.network_volume_gb !== undefined) {
    body.network_volume_gb = payload.network_volume_gb;
  }
  if (payload.idle_grace_minutes !== undefined) {
    body.idle_grace_minutes = payload.idle_grace_minutes;
  }
  if (payload.image !== undefined) body.image = payload.image.trim();
  return body;
}

function providerPath(provider: CloudProviderId): string {
  return `/cloud/providers/${encodeURIComponent(provider.trim())}`;
}

/** 按供应商与可选筛选条件拉取标准化云 GPU 市场报价。 */
export async function fetchCloudOffers(
  token: string,
  provider: CloudProviderId,
  query?: CloudOfferQuery,
): Promise<CloudOffersResponse> {
  const qs = buildQuery(
    {
      min_vram_gb: query?.min_vram_gb,
      min_reliability: query?.min_reliability,
      max_price_per_hour: query?.max_price_per_hour,
    },
    { trim: true },
  );
  const raw = await getJson(`${providerPath(provider)}/offers${qs}`, token);
  const obj = asObject(raw);
  if (!obj) throw new Error("云报价响应不合法");
  const offers = readArray(obj, "offers").flatMap((item) => {
    const offer = parseCloudOffer(item);
    return offer ? [offer] : [];
  });
  return {
    provider: readString(obj, "provider") ?? provider,
    offers,
  };
}

/** 干跑计算开机预估费用、TTL 自动停机时间与供应商关机策略（不触发远端变更）。 */
export async function planCloudProvision(
  token: string,
  provider: CloudProviderId,
  payload: ProvisionPlanRequest,
): Promise<ProvisionPlan> {
  const raw = await postJsonWithoutIdempotency(
    `${providerPath(provider)}/plan`,
    token,
    buildPlanPayload(payload),
  );
  return parseProvisionPlan(raw);
}

/** R4 付费开机接口：强制携带 Idempotency-Key，且后端校验 confirm=true。 */
export async function provisionCloudInstance(
  token: string,
  provider: CloudProviderId,
  payload: CloudProvisionRequest,
  idemKey?: string,
): Promise<CloudMutationResponse> {
  const body: JsonObject = {
    ...buildPlanPayload(payload),
    confirm: payload.confirm === true,
  };
  const raw = await postJson(`${providerPath(provider)}/provision`, token, body, idemKey);
  return parseCloudMutationResponse(raw);
}

/** R4 停机接口：强制携带 Idempotency-Key，且后端校验 confirm=true。 */
export async function stopCloudInstance(
  token: string,
  provider: CloudProviderId,
  instanceId: string,
  payload: CloudStopRequest,
  idemKey?: string,
): Promise<CloudMutationResponse> {
  const safeId = encodeURIComponent(instanceId.trim());
  const body: JsonObject = { confirm: payload.confirm === true };
  const raw = await postJson(
    `${providerPath(provider)}/instances/${safeId}/stop`,
    token,
    body,
    idemKey,
  );
  return parseCloudMutationResponse(raw);
}
