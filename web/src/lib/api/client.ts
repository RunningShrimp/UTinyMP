import { asPlainObject, hasControlChars } from "../validation";

export const BASE = "/api";

const LOOPBACK_ORIGIN_RE = /^http:\/\/(\[::1\]|127\.0\.0\.1|localhost):([1-9]\d{0,4})\/?$/i;
const LOOPBACK_HOSTNAMES = new Set(["127.0.0.1", "localhost", "[::1]", "::1"]);
const MIN_PORT = 1;
const MAX_PORT = 65535;
let apiOrigin = "";

/** 严格校验并规范化回环 HTTP origin；空字符串表示沿用同源相对路径。 */
export function normalizeLoopbackOrigin(origin: string): string {
  if (origin === "") return "";
  if (origin.trim() !== origin || /\s/.test(origin) || hasControlChars(origin)) {
    throw new Error("API origin 不能包含空白或控制字符");
  }
  const matched = LOOPBACK_ORIGIN_RE.exec(origin);
  if (!matched) {
    throw new Error("API origin 仅允许带显式端口的本机 http:// 回环地址");
  }
  const port = Number(matched[2]);
  if (!Number.isInteger(port) || port < MIN_PORT || port > MAX_PORT) {
    throw new Error("API origin 端口必须在 1–65535 范围内");
  }
  let parsed: URL;
  try {
    parsed = new URL(origin);
  } catch {
    throw new Error("API origin 不是合法 URL");
  }
  if (
    parsed.protocol !== "http:" ||
    !LOOPBACK_HOSTNAMES.has(parsed.hostname.toLowerCase()) ||
    parsed.username !== "" ||
    parsed.password !== "" ||
    (parsed.pathname !== "/" && parsed.pathname !== "") ||
    parsed.search !== "" ||
    parsed.hash !== ""
  ) {
    throw new Error("API origin 仅允许无凭据、无路径与查询串的本机 http:// 回环地址");
  }
  return `http://${matched[1]!.toLowerCase()}:${port}`;
}

/** 设定桌面壳本机回环 API origin（空字符串恢复浏览器同源模式）。 */
export function setApiOrigin(origin: string): void {
  apiOrigin = normalizeLoopbackOrigin(origin);
}

/** 将相对 API 路径解析为当前生效的请求地址（浏览器模式下原样返回）。 */
export function resolveApiUrl(path: string): string {
  if (!apiOrigin) return path;
  if (path.startsWith("/") && !path.startsWith("//")) return `${apiOrigin}${path}`;
  return path;
}

// 列表翻页上限：后端游标异常时前端不能无限拉下去。
const MAX_LIST_PAGES = 20;
const BLOB_REVOKE_DELAY_MS = 1000;

// 后端公共退出码（ADR-0021）：前端按码给出明确引导，不靠中文子串猜。
export const EXIT_CODE_APPROVAL = 6;
export const EXIT_CODE_LEAK = 11;
export const EXIT_CODE_CONCURRENT = 17;

/** 将 OpenAPI schema 中因 Pydantic 默认值而被标为必填的字段还原为可选。 */
export type OptionalKeys<T, K extends keyof T> = Omit<T, K> & Partial<Pick<T, K>>;

export class ApiError extends Error {
  readonly status: number;
  /** Problem Details 的 detail 原文；不要带状态码前缀，界面自己决定怎么显示。 */
  readonly detail: string;
  /** Problem Details 的 type（如 urn:ftflow:error:host-key-unconfirmed）；老接口没有时为 null。 */
  readonly type: string | null;
  /** 后端附加的操作提示；界面直接展示，不再自己写一份。 */
  readonly hint: string | null;
  /** 服务端领域退出码（ADR-0021/0022，如 11=数据泄漏、17=并发占卡）；缺失时为 null。 */
  readonly code: number | null;
  /** Problem Details 扩展字段（如 409 漂移冲突中的 hand_edited_files / drifts）。 */
  readonly extra: JsonObject | null;

  constructor(
    status: number,
    detail: string,
    type: string | null = null,
    hint: string | null = null,
    code: number | null = null,
    extra: JsonObject | null = null,
  ) {
    super(detail);
    this.status = status;
    this.detail = detail;
    this.type = type;
    this.hint = hint;
    this.code = code;
    this.extra = extra;
    this.name = "ApiError";
  }
}

export type JsonObject = Record<string, unknown>;

/** 统一错误文案：ApiError 带状态码、Problem detail 与后端 hint，其余取 message。 */
export function errorText(error: unknown): string {
  if (error instanceof ApiError) {
    const text = `${error.status} ${error.detail}`;
    return error.hint ? `${text}\n提示：${error.hint}` : text;
  }
  return error instanceof Error ? error.message : String(error);
}

export const asObject: (value: unknown) => JsonObject | null = asPlainObject;

export function readString(source: JsonObject, key: string): string | null {
  const value = source[key];
  return typeof value === "string" ? value : null;
}

export function readNumber(source: JsonObject, key: string): number | null {
  const value = source[key];
  return typeof value === "number" ? value : null;
}

export function readFinite(obj: JsonObject, key: string): number | null {
  const value = readNumber(obj, key);
  return value !== null && Number.isFinite(value) ? value : null;
}

export function readObject(source: JsonObject, key: string): JsonObject | null {
  return asObject(source[key]);
}

export function readArray(source: JsonObject, key: string): unknown[] {
  const value = source[key];
  return Array.isArray(value) ? value : [];
}

export function stringRows(obj: JsonObject, key: string): string[] {
  return readArray(obj, key).filter((item): item is string => typeof item === "string");
}

export function numberRows(source: JsonObject, key: string): number[] {
  return readArray(source, key).filter(
    (item): item is number => typeof item === "number" && Number.isFinite(item),
  );
}

export function parseObjectList(source: JsonObject, key: string): JsonObject[] {
  return readArray(source, key).flatMap((item) => {
    const row = asObject(item);
    return row ? [row] : [];
  });
}

export function parseStringRecord(value: unknown): Record<string, string> {
  const obj = asObject(value);
  if (!obj) return {};
  const result: Record<string, string> = {};
  for (const [key, item] of Object.entries(obj)) {
    if (typeof item === "string") result[key] = item;
  }
  return result;
}

export function readStringRecord(source: JsonObject, key: string): Record<string, string> {
  return parseStringRecord(source[key]);
}

export function readNumberRecord(source: JsonObject, key: string): Record<string, number> | undefined {
  const obj = readObject(source, key);
  if (!obj) return undefined;
  const out: Record<string, number> = {};
  for (const [entryKey, entryVal] of Object.entries(obj)) {
    if (typeof entryVal === "number" && Number.isFinite(entryVal)) {
      out[entryKey] = entryVal;
    }
  }
  return out;
}

export function readStringListOptional(source: JsonObject, key: string): string[] | undefined {
  if (!Array.isArray(source[key])) return undefined;
  return (source[key] as unknown[]).filter((item): item is string => typeof item === "string");
}

export function readOptionalFiniteNumber(source: JsonObject, key: string): number | undefined {
  return readFinite(source, key) ?? undefined;
}

export function readOptionalBoolean(source: JsonObject, key: string): boolean | undefined {
  const value = source[key];
  return typeof value === "boolean" ? value : undefined;
}

export function setNonEmptyField(target: JsonObject, key: string, value: string | undefined): void {
  const trimmed = value?.trim();
  if (trimmed) target[key] = trimmed;
}

export type QueryParamValue = string | number | boolean | null | undefined;

export function buildQuery(
  params: Record<string, QueryParamValue>,
  options?: { trim?: boolean },
): string {
  const search = new URLSearchParams();
  for (const [key, raw] of Object.entries(params)) {
    if (raw === undefined || raw === null) continue;
    if (typeof raw === "string") {
      const value = options?.trim ? raw.trim() : raw;
      if (value) search.set(key, value);
    } else {
      search.set(key, String(raw));
    }
  }
  const qs = search.toString();
  return qs ? `?${qs}` : "";
}

/** RFC 9457 Problem Details；老接口只回 {detail} 时按同样方式兜底。 */
export type ProblemDetails = {
  type: string | null;
  title: string | null;
  status: number | null;
  detail: string | null;
  instance: string | null;
  hint?: string | null;
  code?: number | null;
};

export function parseProblem(value: unknown): ProblemDetails | null {
  const obj = asObject(value);
  if (!obj) return null;
  return {
    type: readString(obj, "type"),
    title: readString(obj, "title"),
    status: readNumber(obj, "status"),
    detail: readString(obj, "detail"),
    instance: readString(obj, "instance"),
    hint: readString(obj, "hint"),
    code: readNumber(obj, "code"),
  };
}

export function apiErrorFromBody(status: number, body: unknown, detail: string): ApiError {
  const problem = parseProblem(body);
  return new ApiError(
    status,
    detail,
    problem?.type ?? null,
    problem?.hint ?? null,
    problem?.code ?? null,
    asObject(body),
  );
}

export function authHeaders(token: string): Record<string, string> {
  return token ? { Authorization: `Bearer ${token}` } : {};
}

export async function throwFromResponse(response: Response): Promise<never> {
  let body: unknown = null;
  try {
    body = await response.json();
  } catch {
    body = null;
  }
  const problem = parseProblem(body);
  const fallbackDetail =
    response.status === 413
      ? "文件体积超过上限（最大 100 MiB）"
      : response.statusText || "请求失败";
  const detail = problem?.detail ?? problem?.title ?? fallbackDetail;
  throw apiErrorFromBody(response.status, body, detail || "请求失败");
}

export async function readJson(response: Response): Promise<unknown> {
  if (!response.ok) {
    await throwFromResponse(response);
  }
  return (await response.json()) as unknown;
}

export async function getJson(path: string, token: string, signal?: AbortSignal): Promise<unknown> {
  const response = await fetch(resolveApiUrl(`${BASE}${path}`), { headers: authHeaders(token), signal });
  return readJson(response);
}

export type FetchAllPagesOptions<T> = {
  itemsKey: string;
  parseItem: (raw: unknown) => T | null;
  limit?: number;
  maxPages?: number;
  cursorKey?: string;
};

export async function fetchAllPages<T>(
  path: string,
  token: string,
  options: FetchAllPagesOptions<T>,
): Promise<T[]> {
  const collected: T[] = [];
  let cursor: string | null = null;
  const maxPages = options.maxPages ?? MAX_LIST_PAGES;
  const cursorKey = options.cursorKey ?? "next_cursor";
  const limit = options.limit ?? 100;
  for (let page = 0; page < maxPages; page += 1) {
    const query = buildQuery({ limit, cursor });
    const obj = asObject(await getJson(`${path}${query}`, token));
    if (!obj) break;
    for (const item of readArray(obj, options.itemsKey)) {
      const parsed = options.parseItem(item);
      if (parsed !== null) collected.push(parsed);
    }
    const next = readString(obj, cursorKey);
    if (!next) break;
    cursor = next;
  }
  return collected;
}

/** 写操作一律带 Idempotency-Key：重试不会多起一个训练。
 *  既有页面用缺省生成；会话域（conversations/messages/approvals）由调用方显式传键。 */
export function newIdempotencyKey(): string {
  const cryptoApi = globalThis.crypto;
  if (cryptoApi && typeof cryptoApi.randomUUID === "function") return cryptoApi.randomUUID();
  return `ft-${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

async function requestJson(
  method: "POST" | "PUT" | "PATCH" | "DELETE",
  path: string,
  token: string,
  options: { body?: unknown; key?: string; includeIdempotency?: boolean; signal?: AbortSignal },
): Promise<unknown> {
  const headers: Record<string, string> = { ...authHeaders(token) };
  if (options.includeIdempotency !== false) {
    headers["Idempotency-Key"] = options.key || newIdempotencyKey();
  }
  if (options.body !== undefined) headers["content-type"] = "application/json";
  const response = await fetch(resolveApiUrl(`${BASE}${path}`), {
    method,
    headers,
    body: options.body === undefined ? undefined : JSON.stringify(options.body),
    signal: options.signal,
  });
  return readJson(response);
}

export async function sendJson(
  method: "POST" | "PUT" | "PATCH" | "DELETE",
  path: string,
  token: string,
  body?: unknown,
  key?: string,
  signal?: AbortSignal,
): Promise<unknown> {
  return requestJson(method, path, token, { body, key, includeIdempotency: true, signal });
}

export async function deleteJson(
  path: string,
  token: string,
  body?: unknown,
  key?: string,
  signal?: AbortSignal,
): Promise<unknown> {
  return sendJson("DELETE", path, token, body, key, signal);
}

export async function postJson(
  path: string,
  token: string,
  body?: unknown,
  key?: string,
  signal?: AbortSignal,
): Promise<unknown> {
  return sendJson("POST", path, token, body, key, signal);
}

export async function putJson(
  path: string,
  token: string,
  body?: unknown,
  key?: string,
  signal?: AbortSignal,
): Promise<unknown> {
  return sendJson("PUT", path, token, body, key, signal);
}

export async function patchJson(
  path: string,
  token: string,
  body?: unknown,
  key?: string,
  signal?: AbortSignal,
): Promise<unknown> {
  return sendJson("PATCH", path, token, body, key, signal);
}

export async function postJsonWithoutIdempotency(
  path: string,
  token: string,
  body: unknown,
): Promise<unknown> {
  return requestJson("POST", path, token, { body, includeIdempotency: false });
}

export function isSafeDownloadFilename(name: string): boolean {
  if (!name || !name.trim() || /^[. ]+$/.test(name)) return false;
  if (
    name.includes("/") ||
    name.includes("\\") ||
    name.includes('"') ||
    name.includes("'") ||
    name.includes("..")
  ) {
    return false;
  }
  return !hasControlChars(name);
}

function parsePlainFilename(header: string): string | null {
  const match = header.match(/(?:^|;)[ \t]*filename[ \t]*=[ \t]*/i);
  if (!match || match.index === undefined) return null;
  const rest = header.slice(match.index + match[0].length);
  if (rest.startsWith('"')) {
    const quoted = rest.match(/^"([^"]*)"[ \t]*(?:;|$)/);
    if (!quoted) return null;
    return isSafeDownloadFilename(quoted[1]) ? quoted[1] : null;
  }
  const semi = rest.indexOf(";");
  const raw = (semi === -1 ? rest : rest.slice(0, semi)).replace(/[ \t]+$/, "");
  if (raw.includes('"') || raw.includes("'")) return null;
  return isSafeDownloadFilename(raw) ? raw : null;
}

export function parseContentDispositionFilename(header: string | null, fallback: string): string {
  if (!header) return fallback;
  const utf8Match = header.match(/(?:^|;)[ \t]*filename\*[ \t]*=[ \t]*UTF-8''([^;]*)/i);
  if (utf8Match) {
    const encoded = utf8Match[1].replace(/[ \t]+$/, "");
    try {
      const decoded = decodeURIComponent(encoded);
      return isSafeDownloadFilename(decoded) ? decoded : fallback;
    } catch {
      return fallback;
    }
  }
  return parsePlainFilename(header) ?? fallback;
}

function triggerBlobDownload(blob: Blob, filename: string): void {
  const objectUrl = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = objectUrl;
  anchor.download = filename;
  anchor.rel = "noopener";
  try {
    document.body.appendChild(anchor);
    anchor.click();
  } finally {
    if (anchor.parentNode) anchor.remove();
    window.setTimeout(() => URL.revokeObjectURL(objectUrl), BLOB_REVOKE_DELAY_MS);
  }
}

/** 统一鉴权下载：fetch → 校验状态 → 解析 Content-Disposition → Blob 触发下载。 */
export async function downloadBlob(
  path: string,
  token: string,
  fallback: string,
  signal?: AbortSignal,
): Promise<string> {
  const response = await fetch(resolveApiUrl(`${BASE}${path}`), {
    headers: authHeaders(token),
    signal,
  });
  if (!response.ok) {
    await throwFromResponse(response);
  }
  const blob = await response.blob();
  const filename = parseContentDispositionFilename(
    response.headers.get("content-disposition"),
    fallback,
  );
  triggerBlobDownload(blob, filename);
  return filename;
}
