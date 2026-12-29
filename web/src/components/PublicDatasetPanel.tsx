import { useCallback, useEffect, useRef, useState, type RefObject } from "react";
import {
  ApiError,
  fetchDatasetHubAdapters,
  importDatasetHub,
  newIdempotencyKey,
  previewDatasetHub,
  searchDatasets,
  type DatasetHubAdapterInfo,
  type DatasetHubImportResult,
  type DatasetHubPreviewResult,
  type DatasetSearchCandidate,
  type DatasetSearchResult,
  type DatasetSearchSource,
  type LeakageReport,
} from "../lib/api";
import { hubSourceLabel } from "../lib/domain_ui";
import { formatBytes } from "../lib/format";
import { isLicenseDeniedClient, normalizeLicenseClient } from "../lib/validation";
import { FriendlyErrorBanner } from "./FriendlyErrorBanner";
import {
  AlertTriangleIcon,
  CheckCircleIcon,
  CopyIcon,
  DatabaseIcon,
  DownloadIcon,
  InfoIcon,
  RefreshIcon,
  XIcon,
} from "./Icons";

export type PublicDatasetPanelProps = {
  name: string;
  token: string;
  onDataChanged?: () => void;
  onAuthError?: (caught: unknown) => void;
};

type ScopedKey = { fingerprint: string; key: string };
type BusyFlags = { search: boolean; importing: boolean };

type PanelRefs = {
  mountedRef: RefObject<boolean>;
  onDataChangedRef: RefObject<(() => void) | undefined>;
  onAuthErrorRef: RefObject<((caught: unknown) => void) | undefined>;
  adapterEpochRef: RefObject<number>;
  searchEpochRef: RefObject<number>;
  previewEpochRef: RefObject<number>;
  importEpochRef: RefObject<number>;
  busyRef: RefObject<BusyFlags>;
  searchKeyRef: RefObject<ScopedKey | null>;
  importKeyRef: RefObject<ScopedKey | null>;
};

type ImportModalTarget = { source: DatasetSearchSource; datasetId: string; license: string };
type ImportOptionsDraft = { config: string; split: string; revision: string };
type CopyFeedback = { key: string; status: "ok" | "fail" };

type SearchParams = {
  name: string;
  token: string;
  activeSource: DatasetSearchSource | null;
  query: string;
  selectedLicenses: string[];
  refs: PanelRefs;
};

type AdapterSelectorProps = {
  adapters: DatasetHubAdapterInfo[];
  loading: boolean;
  error: unknown;
  activeSource: DatasetSearchSource | null;
  onSelect: (source: DatasetSearchSource) => void;
  onRetry: () => void;
};

type SearchFormProps = {
  query: string;
  selectedLicenses: string[];
  activeSource: DatasetSearchSource | null;
  searching: boolean;
  onQueryChange: (next: string) => void;
  onToggleLicense: (lic: string) => void;
  onClearLicenses: () => void;
  onSearch: () => void;
};

type CandidateCardProps = {
  candidate: DatasetSearchCandidate;
  source: DatasetSearchSource;
  preview: DatasetHubPreviewResult | null;
  previewLoadingKey: string | null;
  importing: boolean;
  copyFeedback: CopyFeedback | null;
  onCopy: (key: string, text: string) => void;
  onPreview: (source: DatasetSearchSource, datasetId: string, cardKey: string) => void;
  onOpenImport: (target: ImportModalTarget) => void;
};

type SearchResultsProps = {
  result: DatasetSearchResult | null;
  error: unknown;
  fallbackSource: DatasetSearchSource | null;
  preview: DatasetHubPreviewResult | null;
  previewLoadingKey: string | null;
  importing: boolean;
  copyFeedback: CopyFeedback | null;
  onCopy: (key: string, text: string) => void;
  onPreview: (source: DatasetSearchSource, datasetId: string, cardKey: string) => void;
  onOpenImport: (target: ImportModalTarget) => void;
};

type ImportModalProps = {
  target: ImportModalTarget;
  options: ImportOptionsDraft;
  importing: boolean;
  error: unknown;
  blocked: boolean;
  onOptionsChange: (next: ImportOptionsDraft) => void;
  onClose: () => void;
  onSubmitImport: () => void;
};

const DEFAULT_HUB_SOURCE: DatasetSearchSource = "modelscope";
const PREVIEW_ROW_LIMIT = 20;
const CELL_MAX_CHARS = 160;
const CELL_TITLE_MAX_CHARS = 500;
const COPY_FEEDBACK_MS = 2000;
const EMPTY_IMPORT_OPTIONS: ImportOptionsDraft = { config: "", split: "", revision: "" };

const LICENSE_ALLOW_OPTIONS = [
  "mit",
  "apache-2.0",
  "bsd-2-clause",
  "bsd-3-clause",
  "cc-by-4.0",
  "cc-by-sa-4.0",
  "cdla-permissive-1.0",
  "cc0-1.0",
  "wtfpl",
  "opl-1.0",
] as const;

function shouldResetIdempotencyKey(caught: unknown): boolean {
  return (
    caught instanceof ApiError &&
    caught.status >= 400 &&
    caught.status < 500 &&
    caught.status !== 408 &&
    caught.status !== 409
  );
}

function isSearchSource(value: string): value is DatasetSearchSource {
  return value === "modelscope" || value === "hf";
}

function isSelectableAdapter(adapter: DatasetHubAdapterInfo): boolean {
  return adapter.available && isSearchSource(adapter.id);
}

function pickDefaultSource(adapters: DatasetHubAdapterInfo[]): DatasetSearchSource | null {
  const preferred = adapters.find(
    (item) => item.id === DEFAULT_HUB_SOURCE && isSelectableAdapter(item),
  );
  if (preferred && isSearchSource(preferred.id)) return preferred.id;
  const fallback = adapters.find((item) => isSelectableAdapter(item));
  return fallback && isSearchSource(fallback.id) ? fallback.id : null;
}

function resolveActiveSource(
  prev: DatasetSearchSource | null,
  list: DatasetHubAdapterInfo[],
  next: DatasetSearchSource | null,
): DatasetSearchSource | null {
  if (prev && list.some((item) => item.id === prev && isSelectableAdapter(item))) return prev;
  return next;
}

function getCandidateDatasetId(candidate: DatasetSearchCandidate): string {
  const preferred = candidate.dataset_id?.trim();
  return preferred || candidate.name.trim() || candidate.id;
}

function getCandidateCardKey(
  source: DatasetSearchSource,
  candidate: DatasetSearchCandidate,
  datasetId: string,
): string {
  return `${source}:${candidate.id.trim() || datasetId}`;
}

function resolveCandidateSource(
  candidate: DatasetSearchCandidate,
  fallback: DatasetSearchSource,
): DatasetSearchSource {
  return isSearchSource(candidate.source) ? candidate.source : fallback;
}

function formatLicense(license: string): string {
  return license.trim() || "unknown";
}

function licenseBadgeTone(license: string, denied: boolean): string {
  if (denied) return "bad";
  if (normalizeLicenseClient(license).includes("unknown")) return "";
  return "ok-soft";
}

function normalizeLicenses(licenses: string[]): string[] {
  return [...new Set(licenses)].sort();
}

function formatCell(value: unknown): { display: string; title: string } {
  let full = "-";
  if (typeof value === "string") full = value;
  else if (value !== null && value !== undefined) {
    if (typeof value === "object") {
      try {
        full = JSON.stringify(value) ?? "-";
      } catch {
        full = "[对象]";
      }
    } else {
      full = String(value);
    }
  }
  const display = full.length > CELL_MAX_CHARS ? `${full.slice(0, CELL_MAX_CHARS)}…` : full;
  const title =
    full.length > CELL_TITLE_MAX_CHARS ? `${full.slice(0, CELL_TITLE_MAX_CHARS - 1)}…` : full;
  return { display, title };
}

function resolveScopedKey(ref: RefObject<ScopedKey | null>, fingerprint: string): string {
  if (ref.current?.fingerprint === fingerprint) return ref.current.key;
  const nextKey = newIdempotencyKey();
  ref.current = { fingerprint, key: nextKey };
  return nextKey;
}

function buildSearchFingerprint(
  source: DatasetSearchSource,
  query: string,
  licenses: string[],
): string {
  return JSON.stringify({ source, query: query.trim(), license_allow: normalizeLicenses(licenses) });
}

function buildImportFingerprint(target: ImportModalTarget, options: ImportOptionsDraft): string {
  return JSON.stringify({
    source: target.source,
    dataset_id: target.datasetId,
    confirm: true,
    config: options.config.trim(),
    split: options.split.trim(),
    revision: options.revision.trim(),
  });
}

function forwardAuthError(caught: unknown, onAuthError?: (err: unknown) => void): void {
  if (caught instanceof ApiError && caught.status === 401) onAuthError?.(caught);
}

function isDeniedByPreview(
  preview: DatasetHubPreviewResult | null,
  source: DatasetSearchSource,
  datasetId: string,
): boolean {
  return (
    preview !== null &&
    preview.source === source &&
    preview.dataset_id === datasetId &&
    preview.license_denied
  );
}

function formatLeakageSummary(leakage: LeakageReport): string {
  if (leakage.ok) return "通过（无泄漏）";
  const parts: string[] = [];
  if (leakage.overlaps.length > 0) parts.push(`重叠 ${leakage.overlaps.length} 条`);
  if (leakage.missing_splits.length > 0) parts.push(`缺分片：${leakage.missing_splits.join("、")}`);
  if (leakage.reasons.length > 0) parts.push(leakage.reasons.join("；"));
  return parts.length > 0 ? `未通过（${parts.join("，")}）` : "未通过";
}

function usePanelRefs(props: PublicDatasetPanelProps): PanelRefs {
  const mountedRef = useRef(true);
  const onDataChangedRef = useRef(props.onDataChanged);
  const onAuthErrorRef = useRef(props.onAuthError);
  const adapterEpochRef = useRef(0);
  const searchEpochRef = useRef(0);
  const previewEpochRef = useRef(0);
  const importEpochRef = useRef(0);
  const busyRef = useRef<BusyFlags>({ search: false, importing: false });
  const searchKeyRef = useRef<ScopedKey | null>(null);
  const importKeyRef = useRef<ScopedKey | null>(null);

  useEffect(() => { onDataChangedRef.current = props.onDataChanged; }, [props.onDataChanged]);
  useEffect(() => { onAuthErrorRef.current = props.onAuthError; }, [props.onAuthError]);
  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      busyRef.current.search = false;
      busyRef.current.importing = false;
    };
  }, []);

  const bundleRef = useRef<PanelRefs | null>(null);
  if (!bundleRef.current) {
    bundleRef.current = {
      mountedRef, onDataChangedRef, onAuthErrorRef, adapterEpochRef,
      searchEpochRef, previewEpochRef, importEpochRef, busyRef, searchKeyRef, importKeyRef,
    };
  }
  return bundleRef.current;
}

function useClipboardFeedback(mountedRef: RefObject<boolean>) {
  const [feedback, setFeedback] = useState<CopyFeedback | null>(null);
  const timerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => () => {
    if (timerRef.current !== null) clearTimeout(timerRef.current);
  }, []);

  const copyText = useCallback(async (key: string, text: string) => {
    if (timerRef.current !== null) clearTimeout(timerRef.current);
    let ok = false;
    try {
      const clipboard = typeof navigator !== "undefined" ? navigator.clipboard : undefined;
      if (clipboard && typeof clipboard.writeText === "function") {
        await clipboard.writeText(text);
        ok = true;
      }
    } catch {
      ok = false;
    }
    if (!mountedRef.current) return;
    setFeedback({ key, status: ok ? "ok" : "fail" });
    timerRef.current = setTimeout(() => {
      if (mountedRef.current) setFeedback(null);
    }, COPY_FEEDBACK_MS);
  }, [mountedRef]);

  return { feedback, copyText };
}

function useAdapterLoader(
  token: string,
  refs: PanelRefs,
  onDefaultSource: (next: DatasetSearchSource | null, list: DatasetHubAdapterInfo[]) => void,
) {
  const onDefaultRef = useRef(onDefaultSource);
  const [adapters, setAdapters] = useState<DatasetHubAdapterInfo[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<unknown>(null);

  useEffect(() => { onDefaultRef.current = onDefaultSource; }, [onDefaultSource]);

  const reload = useCallback(async () => {
    const epoch = (refs.adapterEpochRef.current += 1);
    setLoading(true);
    setError(null);
    try {
      const list = await fetchDatasetHubAdapters(token);
      if (!refs.mountedRef.current || refs.adapterEpochRef.current !== epoch) return;
      setAdapters(list);
      onDefaultRef.current(pickDefaultSource(list), list);
    } catch (caught) {
      if (refs.adapterEpochRef.current === epoch) {
        forwardAuthError(caught, refs.onAuthErrorRef.current);
      }
      if (refs.mountedRef.current && refs.adapterEpochRef.current === epoch) setError(caught);
    } finally {
      if (refs.mountedRef.current && refs.adapterEpochRef.current === epoch) setLoading(false);
    }
  }, [token, refs]);

  useEffect(() => { void reload(); }, [reload]);
  return { adapters, loading, error, reload };
}

function handleIdempotentFailure(params: {
  caught: unknown;
  isCurrent: boolean;
  keyRef: RefObject<ScopedKey | null>;
  refs: PanelRefs;
  setError: (err: unknown) => void;
}): void {
  const { caught, isCurrent, keyRef, refs, setError } = params;
  if (!isCurrent) return;
  if (shouldResetIdempotencyKey(caught)) keyRef.current = null;
  forwardAuthError(caught, refs.onAuthErrorRef.current);
  if (refs.mountedRef.current) setError(caught);
}

function useSearchAction(params: SearchParams) {
  const { name, token, activeSource, query, selectedLicenses, refs } = params;
  const [searching, setSearching] = useState(false);
  const [searchResult, setSearchResult] = useState<DatasetSearchResult | null>(null);
  const [searchError, setSearchError] = useState<unknown>(null);

  const runSearch = useCallback(async () => {
    const trimmed = query.trim();
    if (!activeSource || !trimmed || refs.busyRef.current.search) return;
    refs.busyRef.current.search = true;
    const epoch = (refs.searchEpochRef.current += 1);
    const normalizedLicenses = normalizeLicenses(selectedLicenses);
    const key = resolveScopedKey(
      refs.searchKeyRef,
      buildSearchFingerprint(activeSource, trimmed, normalizedLicenses),
    );
    setSearching(true);
    setSearchError(null);
    try {
      const next = await searchDatasets(name, token, {
        query: trimmed,
        source: activeSource,
        license_allow: normalizedLicenses.length > 0 ? normalizedLicenses : undefined,
        idempotencyKey: key,
      });
      if (!refs.mountedRef.current || refs.searchEpochRef.current !== epoch) return;
      refs.searchKeyRef.current = null;
      setSearchResult(next);
    } catch (caught) {
      handleIdempotentFailure({
        caught, isCurrent: refs.searchEpochRef.current === epoch,
        keyRef: refs.searchKeyRef, refs, setError: setSearchError,
      });
    } finally {
      if (refs.searchEpochRef.current === epoch) refs.busyRef.current.search = false;
      if (refs.mountedRef.current && refs.searchEpochRef.current === epoch) setSearching(false);
    }
  }, [name, token, activeSource, query, selectedLicenses, refs]);

  const resetSearch = useCallback(() => {
    refs.searchEpochRef.current += 1;
    refs.busyRef.current.search = false;
    setSearching(false);
    setSearchResult(null);
    setSearchError(null);
  }, [refs]);

  return { searching, searchResult, searchError, runSearch, resetSearch };
}

function usePreviewAction(name: string, token: string, refs: PanelRefs) {
  const [preview, setPreview] = useState<DatasetHubPreviewResult | null>(null);
  const [previewKey, setPreviewKey] = useState<string | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [previewError, setPreviewError] = useState<unknown>(null);

  const loadPreview = useCallback(async (source: DatasetSearchSource, datasetId: string, cardKey?: string) => {
    const epoch = (refs.previewEpochRef.current += 1);
    setPreviewKey(cardKey ?? `${source}:${datasetId}`);
    setPreviewLoading(true);
    setPreviewError(null);
    setPreview(null);
    try {
      const next = await previewDatasetHub(name, token, {
        source, dataset_id: datasetId, limit: PREVIEW_ROW_LIMIT,
      });
      if (!refs.mountedRef.current || refs.previewEpochRef.current !== epoch) return;
      setPreview(next);
    } catch (caught) {
      if (refs.previewEpochRef.current === epoch) {
        forwardAuthError(caught, refs.onAuthErrorRef.current);
      }
      if (refs.mountedRef.current && refs.previewEpochRef.current === epoch) {
        setPreviewError(caught);
      }
    } finally {
      if (refs.mountedRef.current && refs.previewEpochRef.current === epoch) {
        setPreviewLoading(false);
      }
    }
  }, [name, token, refs]);

  const resetPreview = useCallback(() => {
    refs.previewEpochRef.current += 1;
    setPreview(null);
    setPreviewKey(null);
    setPreviewLoading(false);
    setPreviewError(null);
  }, [refs]);

  return { preview, previewKey, previewLoading, previewError, loadPreview, resetPreview };
}

function useImportAction(name: string, token: string, refs: PanelRefs) {
  const [importing, setImporting] = useState(false);
  const [importError, setImportError] = useState<unknown>(null);
  const [importResult, setImportResult] = useState<DatasetHubImportResult | null>(null);

  const submitImport = useCallback(async (
    target: ImportModalTarget,
    options: ImportOptionsDraft,
  ): Promise<boolean> => {
    if (refs.busyRef.current.importing) return false;
    refs.busyRef.current.importing = true;
    const epoch = (refs.importEpochRef.current += 1);
    const key = resolveScopedKey(refs.importKeyRef, buildImportFingerprint(target, options));
    setImporting(true);
    setImportError(null);
    try {
      const result = await importDatasetHub(name, token, {
        source: target.source,
        dataset_id: target.datasetId,
        confirm: true,
        config: options.config.trim() || undefined,
        split: options.split.trim() || undefined,
        revision: options.revision.trim() || undefined,
        idempotencyKey: key,
      });
      if (!refs.mountedRef.current || refs.importEpochRef.current !== epoch) return false;
      refs.importKeyRef.current = null;
      setImportResult(result);
      refs.onDataChangedRef.current?.();
      return true;
    } catch (caught) {
      handleIdempotentFailure({
        caught, isCurrent: refs.importEpochRef.current === epoch,
        keyRef: refs.importKeyRef, refs, setError: setImportError,
      });
      return false;
    } finally {
      if (refs.importEpochRef.current === epoch) refs.busyRef.current.importing = false;
      if (refs.mountedRef.current && refs.importEpochRef.current === epoch) setImporting(false);
    }
  }, [name, token, refs]);

  const clearImportError = useCallback(() => setImportError(null), []);
  return { importing, importError, importResult, submitImport, clearImportError };
}

function AdapterTile(props: {
  adapter: DatasetHubAdapterInfo;
  activeSource: DatasetSearchSource | null;
  onSelect: (source: DatasetSearchSource) => void;
}) {
  const { adapter, activeSource, onSelect } = props;
  const selectable = isSelectableAdapter(adapter);
  const active = selectable && activeSource === adapter.id;
  const cls = `hub-adapter${active ? " is-active" : ""}${selectable ? "" : " is-disabled"}`;
  return (
    <button
      type="button"
      className={cls}
      disabled={!selectable}
      aria-pressed={active}
      onClick={() => { if (isSearchSource(adapter.id) && selectable) onSelect(adapter.id); }}
    >
      <div className="hub-adapter-top">
        <span className="hub-adapter-name">{hubSourceLabel(adapter.id)}</span>
        <span className={selectable ? "badge ok-soft" : "badge warn"}>
          {selectable ? "已接入" : "规划中 / 未接入"}
        </span>
      </div>
      <span className="small muted">{adapter.display_name}</span>
      {adapter.note ? <span className="hub-adapter-note">{adapter.note}</span> : null}
    </button>
  );
}

function AdapterSelectorSection(props: AdapterSelectorProps) {
  const { adapters, loading, error, activeSource, onSelect, onRetry } = props;
  return (
    <div className="hub-section">
      <div className="hub-section-head">
        <span className="small muted">选择公开数据源</span>
        <button type="button" disabled={loading} onClick={onRetry}>
          <RefreshIcon size={14} /> {loading ? "加载中…" : "刷新数据源"}
        </button>
      </div>
      {error ? <FriendlyErrorBanner error={error} actionLabel="重试" onAction={onRetry} /> : null}
      {!loading && !error && adapters.length === 0 ? (
        <div className="hub-empty">暂未返回可用数据源适配器。</div>
      ) : (
        <div className="hub-adapter-grid">
          {adapters.map((adapter) => (
            <AdapterTile key={adapter.id} adapter={adapter} activeSource={activeSource} onSelect={onSelect} />
          ))}
        </div>
      )}
    </div>
  );
}

function LicenseFilterBar(props: {
  selectedLicenses: string[];
  onToggleLicense: (lic: string) => void;
  onClearLicenses: () => void;
}) {
  const { selectedLicenses, onToggleLicense, onClearLicenses } = props;
  return (
    <div className="hub-license-bar" role="group" aria-label="许可证白名单筛选">
      <span className="small muted">许可证筛选（不选则不限，后端仍强制拦截禁止许可证）：</span>
      {LICENSE_ALLOW_OPTIONS.map((lic) => {
        const active = selectedLicenses.includes(lic);
        return (
          <button
            key={lic}
            type="button"
            className={`hub-license-chip${active ? " is-active" : ""}`}
            aria-pressed={active}
            onClick={() => onToggleLicense(lic)}
          >
            {lic}
          </button>
        );
      })}
      {selectedLicenses.length > 0 ? (
        <button type="button" className="hub-license-chip" onClick={onClearLicenses}>清空</button>
      ) : null}
    </div>
  );
}

function SearchFormSection(props: SearchFormProps) {
  const disabled = props.searching || !props.activeSource || !props.query.trim();
  return (
    <div className="hub-section">
      <div className="hub-search-row">
        <input
          type="search"
          value={props.query}
          placeholder="输入关键词检索公开微调数据集（例如：中文客服、代码指令）"
          aria-label="公开数据集检索关键词"
          onChange={(ev) => props.onQueryChange(ev.target.value)}
          onKeyDown={(ev) => {
            if (ev.key === "Enter" && !ev.nativeEvent.isComposing && !disabled) {
              ev.preventDefault();
              props.onSearch();
            }
          }}
        />
        <button type="button" className="primary-btn" disabled={disabled} onClick={props.onSearch}>
          {props.searching ? "检索中…" : "搜索公开数据集"}
        </button>
      </div>
      <LicenseFilterBar
        selectedLicenses={props.selectedLicenses}
        onToggleLicense={props.onToggleLicense}
        onClearLicenses={props.onClearLicenses}
      />
    </div>
  );
}

function CopyFeedbackText(props: { feedback: CopyFeedback | null; targetKey: string }) {
  if (!props.feedback || props.feedback.key !== props.targetKey) return null;
  const ok = props.feedback.status === "ok";
  return (
    <span className={`hub-copy-status${ok ? " is-ok" : " is-warn"}`} role="status">
      {ok ? "已复制" : "请手动复制"}
    </span>
  );
}

function CandidateEvidenceRow(props: {
  evidence: string;
  copyKey: string;
  copyFeedback: CopyFeedback | null;
  onCopy: (key: string, text: string) => void;
}) {
  return (
    <div className="hub-candidate-evidence">
      <span className="small muted">来源链接：</span>
      <code className="hub-inline-code">{props.evidence}</code>
      <button type="button" onClick={() => props.onCopy(props.copyKey, props.evidence)}>
        <CopyIcon size={14} /> 复制来源链接
      </button>
      <CopyFeedbackText feedback={props.copyFeedback} targetKey={props.copyKey} />
    </div>
  );
}

function CandidateHeader(props: {
  datasetId: string;
  idCopyKey: string;
  license: string;
  source: DatasetSearchSource;
  requiresConfirm: boolean;
  denied: boolean;
  copyFeedback: CopyFeedback | null;
  onCopy: (key: string, text: string) => void;
}) {
  const tone = licenseBadgeTone(props.license, props.denied);
  return (
    <div className="hub-candidate-head">
      <div className="hub-candidate-id-row">
        <code className="hub-inline-code">{props.datasetId}</code>
        <button type="button" onClick={() => props.onCopy(props.idCopyKey, props.datasetId)}>
          <CopyIcon size={14} /> 复制 ID
        </button>
        <CopyFeedbackText feedback={props.copyFeedback} targetKey={props.idCopyKey} />
      </div>
      <div className="hub-candidate-badges">
        <span className={tone ? `badge ${tone}` : "badge"}>{props.license}</span>
        {props.requiresConfirm ? <span className="badge warn">需确认</span> : null}
        <span className="chip">{hubSourceLabel(props.source)}</span>
      </div>
    </div>
  );
}

function CandidateActions(props: {
  previewBusy: boolean;
  importDisabled: boolean;
  onPreview: () => void;
  onOpenImport: () => void;
}) {
  return (
    <div className="hub-candidate-actions">
      <button type="button" disabled={props.previewBusy} onClick={props.onPreview}>
        {props.previewBusy ? "预览中…" : "预览前 20 行"}
      </button>
      <button type="button" className="primary-btn" disabled={props.importDisabled} onClick={props.onOpenImport}>
        <DownloadIcon size={14} /> 一键导入
      </button>
    </div>
  );
}

function CandidateCard(props: CandidateCardProps) {
  const { candidate, source, preview, previewLoadingKey, importing, copyFeedback } = props;
  const datasetId = getCandidateDatasetId(candidate);
  const license = formatLicense(candidate.license);
  const clientDenied = isLicenseDeniedClient(candidate.license);
  const previewMatch = preview !== null && preview.source === source && preview.dataset_id === datasetId;
  const previewDenied = isDeniedByPreview(preview, source, datasetId);
  const cardKey = getCandidateCardKey(source, candidate, datasetId);
  const modalLicense = previewMatch && preview ? formatLicense(preview.license) : license;

  return (
    <article className="hub-candidate-card">
      <CandidateHeader
        datasetId={datasetId} idCopyKey={`id:${cardKey}`} license={license} source={source}
        requiresConfirm={candidate.requires_confirm} denied={clientDenied || previewDenied}
        copyFeedback={copyFeedback} onCopy={props.onCopy}
      />
      <div className="hub-candidate-meta">
        <span>行数：{candidate.rows ?? "-"}</span>
        <span>大小：{formatBytes(candidate.est_bytes)}</span>
        <span>下载：{candidate.downloads ?? "-"}</span>
        {candidate.updated_at ? <span>更新：{candidate.updated_at}</span> : null}
      </div>
      {candidate.description ? <p className="hub-candidate-desc">{candidate.description}</p> : null}
      {candidate.evidence ? (
        <CandidateEvidenceRow
          evidence={candidate.evidence} copyKey={`ev:${cardKey}`}
          copyFeedback={copyFeedback} onCopy={props.onCopy}
        />
      ) : null}
      {clientDenied ? (
        <div className="hub-banner is-bad" role="status">
          <AlertTriangleIcon size={14} />
          <span>前端预检提示该许可证（{license}）疑似命中禁止策略，最终准入以后端为准。</span>
        </div>
      ) : null}
      <CandidateActions
        previewBusy={previewLoadingKey === cardKey}
        importDisabled={clientDenied || previewDenied || importing}
        onPreview={() => props.onPreview(source, datasetId, cardKey)}
        onOpenImport={() => props.onOpenImport({ source, datasetId, license: modalLicense })}
      />
    </article>
  );
}

function PreviewTable(props: { preview: DatasetHubPreviewResult }) {
  const { preview } = props;
  if (preview.columns.length === 0 || preview.rows.length === 0) {
    return <div className="hub-empty">该数据集预览为空或未返回表格行。</div>;
  }
  return (
    <div className="hub-preview-table-wrap">
      <table className="hub-preview-table">
        <thead>
          <tr>{preview.columns.map((col) => <th key={col}>{col}</th>)}</tr>
        </thead>
        <tbody>
          {preview.rows.slice(0, PREVIEW_ROW_LIMIT).map((row, rowIdx) => (
            <tr key={rowIdx}>
              {preview.columns.map((col) => {
                const value = Object.prototype.hasOwnProperty.call(row, col) ? row[col] : undefined;
                const cell = formatCell(value);
                return <td key={col} title={cell.title}>{cell.display}</td>;
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function PreviewSection(props: {
  preview: DatasetHubPreviewResult | null;
  loading: boolean;
  error: unknown;
}) {
  const { preview, loading, error } = props;
  if (!loading && !error && !preview) return null;
  const reasons = preview?.denied_reasons.length
    ? preview.denied_reasons.join("；")
    : "命中禁止许可证策略";
  const licenseTone = preview ? licenseBadgeTone(preview.license, preview.license_denied) : "";
  return (
    <div className="hub-preview-card" aria-label="公开数据集预览">
      <div className="hub-section-head">
        <strong>前 20 行预览</strong>
        {preview ? (
          <div className="hub-candidate-badges">
            <code className="hub-inline-code">{preview.dataset_id}</code>
            <span className={licenseTone ? `badge ${licenseTone}` : "badge"}>
              {formatLicense(preview.license)}
            </span>
            <span className="chip">{preview.row_count} 行</span>
            {preview.truncated ? <span className="badge warn">已截断</span> : null}
          </div>
        ) : null}
      </div>
      {loading ? <div className="small muted">正在加载前 20 行数据预览…</div> : null}
      {error ? <FriendlyErrorBanner error={error} /> : null}
      {preview?.license_denied ? (
        <div className="hub-banner is-bad" role="alert">
          <AlertTriangleIcon size={14} />
          <span>许可证校验未通过，已禁用一键导入：{reasons}</span>
        </div>
      ) : null}
      {preview ? <PreviewTable preview={preview} /> : null}
    </div>
  );
}

function ImportSummaryNotices(props: { result: DatasetHubImportResult }) {
  const { result } = props;
  return (
    <>
      {result.replayed ? (
        <div className="hub-banner is-info">
          <InfoIcon size={14} />
          <span>本次命中幂等重放记录，未重复覆盖数据集。</span>
        </div>
      ) : null}
      {result.leakage ? (
        <div className={`hub-banner ${result.leakage.ok ? "is-ok" : "is-warn"}`}>
          <span>泄漏审计：{formatLeakageSummary(result.leakage)}</span>
        </div>
      ) : null}
      {result.rebuild_error ? (
        <div className="hub-banner is-warn">
          <AlertTriangleIcon size={14} />
          <span>
            重建失败（码 {result.rebuild_error.code}）：{result.rebuild_error.message}
            {result.rebuild_error.hint ? `（提示：${result.rebuild_error.hint}）` : ""}
          </span>
        </div>
      ) : null}
      {result.warnings.length > 0 ? (
        <ul className="hub-summary-list">
          {result.warnings.map((warn, idx) => <li key={idx}>{warn}</li>)}
        </ul>
      ) : null}
    </>
  );
}

function ImportSummaryCard(props: { result: DatasetHubImportResult }) {
  const { result } = props;
  const license = formatLicense(result.license);
  const licenseTone = licenseBadgeTone(license, isLicenseDeniedClient(result.license));
  return (
    <div className="hub-summary-card" role="status">
      <div className="hub-section-head">
        <div className="hub-title">
          <CheckCircleIcon size={14} />
          <strong>导入完成：{result.dataset_id}</strong>
          <span className={licenseTone ? `badge ${licenseTone}` : "badge"}>{license}</span>
          {result.replayed ? <span className="chip">幂等重放</span> : null}
        </div>
        <span className="chip">{hubSourceLabel(result.source)}</span>
      </div>
      <div className="hub-summary-grid">
        <span>导入行数：{result.rows}</span>
        <span>坏行：{result.bad_rows}</span>
        <span>已重建训练分片：{result.rebuilt ? "是" : "否"}</span>
        <span>快照：{result.snapshot ?? "-"}</span>
        <span>文件：{result.imported_file ?? "-"}</span>
        <span>审计号：{result.audit_ref || "-"}</span>
        {result.revision ? <span>版本：{result.revision}</span> : null}
        {result.readiness ? <span>就绪度：{result.readiness.status}</span> : null}
      </div>
      <ImportSummaryNotices result={result} />
    </div>
  );
}

function ImportModalFields(props: {
  options: ImportOptionsDraft;
  importing: boolean;
  onOptionsChange: (next: ImportOptionsDraft) => void;
}) {
  const { options, importing, onOptionsChange } = props;
  return (
    <div className="hub-modal-grid">
      <label className="hub-modal-field">
        <span>Config（可选，留空默认）</span>
        <input
          type="text"
          value={options.config}
          disabled={importing}
          onChange={(ev) => onOptionsChange({ ...options, config: ev.target.value })}
        />
      </label>
      <label className="hub-modal-field">
        <span>Split（可选，留空默认）</span>
        <input
          type="text"
          value={options.split}
          disabled={importing}
          onChange={(ev) => onOptionsChange({ ...options, split: ev.target.value })}
        />
      </label>
      <label className="hub-modal-field">
        <span>Revision（可选，留空默认）</span>
        <input
          type="text"
          value={options.revision}
          disabled={importing}
          onChange={(ev) => onOptionsChange({ ...options, revision: ev.target.value })}
        />
      </label>
    </div>
  );
}

function ImportConfirmModal(props: ImportModalProps) {
  const { target, options, importing, error, blocked, onClose } = props;

  useEffect(() => {
    const onKeyDown = (ev: KeyboardEvent) => {
      if (ev.key === "Escape" && !importing) onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [importing, onClose]);

  return (
    <div
      className="modal-backdrop"
      onClick={(ev) => { if (ev.target === ev.currentTarget && !importing) onClose(); }}
    >
      <div className="modal-dialog" role="dialog" aria-modal="true" aria-labelledby="hub-import-modal-title">
        <div className="modal-head">
          <h2 id="hub-import-modal-title">确认导入公开数据集</h2>
          <button type="button" disabled={importing} aria-label="关闭弹窗" onClick={onClose}>
            <XIcon size={14} />
          </button>
        </div>
        <div className="modal-body">
          <div className="hub-modal-warn">
            <AlertTriangleIcon size={14} />
            <span>导入前将自动快照备份现有 raw.jsonl，并用该公开数据集替换当前训练数据源（R4 人工确认）。</span>
          </div>
          <div className="hub-summary-grid">
            <span>来源：{hubSourceLabel(target.source)}</span>
            <span>数据集：<code className="hub-inline-code">{target.datasetId}</code></span>
            <span>许可证：{target.license}</span>
          </div>
          <ImportModalFields options={options} importing={importing} onOptionsChange={props.onOptionsChange} />
          {error ? <FriendlyErrorBanner error={error} /> : null}
        </div>
        <div className="modal-foot hub-modal-actions">
          <button type="button" disabled={importing} onClick={onClose}>取消</button>
          <button type="button" className="primary-btn" disabled={importing || blocked} onClick={props.onSubmitImport}>
            {importing ? "导入中…" : "确认导入"}
          </button>
        </div>
      </div>
    </div>
  );
}

function SearchResultsSection(props: SearchResultsProps) {
  const { result, error, fallbackSource } = props;
  return (
    <>
      {error ? <FriendlyErrorBanner error={error} /> : null}
      {result && result.excluded_deny.length > 0 ? (
        <div className="hub-banner is-warn" role="status">
          <AlertTriangleIcon size={14} />
          <span>已自动排除 {result.excluded_deny.length} 个禁止许可证数据集</span>
        </div>
      ) : null}
      {result && result.candidates.length === 0 ? (
        <div className="hub-empty">未检索到符合条件的公开数据集，请更换关键词或放宽许可证筛选。</div>
      ) : null}
      {result && result.candidates.length > 0 ? (
        <div className="hub-candidate-list">
          {result.candidates.map((candidate) => {
            const source = resolveCandidateSource(candidate, fallbackSource ?? DEFAULT_HUB_SOURCE);
            const cardKey = getCandidateCardKey(source, candidate, getCandidateDatasetId(candidate));
            return (
              <CandidateCard
                key={cardKey}
                candidate={candidate}
                source={source}
                preview={props.preview}
                previewLoadingKey={props.previewLoadingKey}
                importing={props.importing}
                copyFeedback={props.copyFeedback}
                onCopy={props.onCopy}
                onPreview={props.onPreview}
                onOpenImport={props.onOpenImport}
              />
            );
          })}
        </div>
      ) : null}
    </>
  );
}

function useActiveSource() {
  const [activeSource, setActiveSource] = useState<DatasetSearchSource | null>(null);
  const activeSourceRef = useRef<DatasetSearchSource | null>(null);
  const resetRef = useRef<() => void>(() => {});
  useEffect(() => { activeSourceRef.current = activeSource; }, [activeSource]);
  const bindReset = useCallback((fn: () => void) => { resetRef.current = fn; }, []);
  const handleDefaultSource = useCallback(
    (next: DatasetSearchSource | null, list: DatasetHubAdapterInfo[]) => {
      const prev = activeSourceRef.current;
      const resolved = resolveActiveSource(prev, list, next);
      activeSourceRef.current = resolved;
      setActiveSource(resolved);
      if (resolved !== prev) resetRef.current();
    },
    [],
  );
  const selectSource = useCallback((next: DatasetSearchSource) => {
    activeSourceRef.current = next;
    setActiveSource(next);
    resetRef.current();
  }, []);
  return { activeSource, handleDefaultSource, selectSource, bindReset };
}

function useHubController(props: PublicDatasetPanelProps) {
  const refs = usePanelRefs(props);
  const { activeSource, handleDefaultSource, selectSource, bindReset } = useActiveSource();
  const [query, setQuery] = useState("");
  const [selectedLicenses, setSelectedLicenses] = useState<string[]>([]);
  const [modalTarget, setModalTarget] = useState<ImportModalTarget | null>(null);
  const [importOptions, setImportOptions] = useState<ImportOptionsDraft>(EMPTY_IMPORT_OPTIONS);
  const clipboard = useClipboardFeedback(refs.mountedRef);
  const adapterState = useAdapterLoader(props.token, refs, handleDefaultSource);
  const searchState = useSearchAction({
    name: props.name, token: props.token, activeSource, query, selectedLicenses, refs,
  });
  const previewState = usePreviewAction(props.name, props.token, refs);
  const importState = useImportAction(props.name, props.token, refs);

  useEffect(() => {
    bindReset(() => {
      searchState.resetSearch();
      previewState.resetPreview();
    });
  }, [bindReset, searchState.resetSearch, previewState.resetPreview]);

  const toggleLicense = useCallback((lic: string) => {
    setSelectedLicenses((prev) =>
      normalizeLicenses(prev.includes(lic) ? prev.filter((item) => item !== lic) : [...prev, lic]),
    );
  }, []);

  const openImportModal = useCallback((target: ImportModalTarget) => {
    importState.clearImportError();
    setImportOptions(EMPTY_IMPORT_OPTIONS);
    setModalTarget(target);
  }, [importState.clearImportError]);

  const submitModalImport = useCallback(async () => {
    if (!modalTarget) return;
    const ok = await importState.submitImport(modalTarget, importOptions);
    if (ok && refs.mountedRef.current) setModalTarget(null);
  }, [modalTarget, importOptions, importState.submitImport, refs.mountedRef]);

  return {
    activeSource, query, setQuery, selectedLicenses, setSelectedLicenses,
    modalTarget, setModalTarget, importOptions, setImportOptions,
    clipboard, adapterState, searchState, previewState, importState,
    selectSource, toggleLicense, openImportModal, submitModalImport,
  };
}

function HubPanelBody(props: { ctrl: ReturnType<typeof useHubController> }) {
  const { ctrl } = props;
  const previewLoadingKey = ctrl.previewState.previewLoading ? ctrl.previewState.previewKey : null;
  return (
    <>
      <AdapterSelectorSection
        adapters={ctrl.adapterState.adapters}
        loading={ctrl.adapterState.loading}
        error={ctrl.adapterState.error}
        activeSource={ctrl.activeSource}
        onSelect={ctrl.selectSource}
        onRetry={() => void ctrl.adapterState.reload()}
      />
      <SearchFormSection
        query={ctrl.query}
        selectedLicenses={ctrl.selectedLicenses}
        activeSource={ctrl.activeSource}
        searching={ctrl.searchState.searching}
        onQueryChange={ctrl.setQuery}
        onToggleLicense={ctrl.toggleLicense}
        onClearLicenses={() => ctrl.setSelectedLicenses([])}
        onSearch={() => void ctrl.searchState.runSearch()}
      />
      {ctrl.importState.importResult ? <ImportSummaryCard result={ctrl.importState.importResult} /> : null}
      <SearchResultsSection
        result={ctrl.searchState.searchResult}
        error={ctrl.searchState.searchError}
        fallbackSource={ctrl.activeSource}
        preview={ctrl.previewState.preview}
        previewLoadingKey={previewLoadingKey}
        importing={ctrl.importState.importing}
        copyFeedback={ctrl.clipboard.feedback}
        onCopy={(key, text) => void ctrl.clipboard.copyText(key, text)}
        onPreview={(source, id, cardKey) => void ctrl.previewState.loadPreview(source, id, cardKey)}
        onOpenImport={ctrl.openImportModal}
      />
      <PreviewSection
        preview={ctrl.previewState.preview}
        loading={ctrl.previewState.previewLoading}
        error={ctrl.previewState.previewError}
      />
    </>
  );
}

function PublicDatasetPanelInner(props: PublicDatasetPanelProps) {
  const ctrl = useHubController(props);
  const modalBlocked = ctrl.modalTarget
    ? isLicenseDeniedClient(ctrl.modalTarget.license) ||
      isDeniedByPreview(ctrl.previewState.preview, ctrl.modalTarget.source, ctrl.modalTarget.datasetId)
    : false;
  return (
    <div className="hub-panel" aria-label="公开数据集检索与导入">
      <div className="hub-panel-head">
        <div className="hub-title">
          <DatabaseIcon size={16} />
          <strong>公开数据集工作台</strong>
        </div>
        <span className="small muted">先预览与审查许可证，再确认快照导入</span>
      </div>
      <HubPanelBody ctrl={ctrl} />
      {ctrl.modalTarget ? (
        <ImportConfirmModal
          target={ctrl.modalTarget}
          options={ctrl.importOptions}
          importing={ctrl.importState.importing}
          error={ctrl.importState.importError}
          blocked={modalBlocked}
          onOptionsChange={ctrl.setImportOptions}
          onClose={() => ctrl.setModalTarget(null)}
          onSubmitImport={() => void ctrl.submitModalImport()}
        />
      ) : null}
    </div>
  );
}

/** 公开数据集双源检索、前 20 行预览与 R4 确认导入工作台（ModelScope / HuggingFace）。 */
export function PublicDatasetPanel(props: PublicDatasetPanelProps) {
  return <PublicDatasetPanelInner key={props.name} {...props} />;
}
