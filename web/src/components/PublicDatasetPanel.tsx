import { useCallback, useEffect, useRef, useState, type RefObject } from "react";
import {
  fetchDatasetHubAdapters,
  importDatasetHub,
  previewDatasetHub,
  searchDatasets,
  type DatasetHubAdapterInfo,
  type DatasetHubImportResult,
  type DatasetHubPreviewResult,
  type DatasetSearchResult,
  type DatasetSearchSource,
} from "../lib/api";
import { isLicenseDeniedClient } from "../lib/validation";
import { DatabaseIcon } from "./Icons";
import {
  AdapterSelectorSection,
  ImportConfirmModal,
  ImportSummaryCard,
  PreviewSection,
  SearchFormSection,
  SearchResultsSection,
} from "./PublicDatasetCards";
import {
  COPY_FEEDBACK_MS,
  EMPTY_IMPORT_OPTIONS,
  PREVIEW_ROW_LIMIT,
  buildImportFingerprint,
  buildSearchFingerprint,
  forwardAuthError,
  isDeniedByPreview,
  normalizeLicenses,
  pickDefaultSource,
  resolveActiveSource,
  resolveScopedKey,
  shouldResetIdempotencyKey,
  type BusyFlags,
  type CopyFeedback,
  type ImportModalTarget,
  type ImportOptionsDraft,
  type ScopedKey,
} from "./publicDatasetHelpers";

export type PublicDatasetPanelProps = {
  name: string;
  token: string;
  onDataChanged?: () => void;
  onAuthError?: (caught: unknown) => void;
};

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

type SearchParams = {
  name: string;
  token: string;
  activeSource: DatasetSearchSource | null;
  query: string;
  selectedLicenses: string[];
  refs: PanelRefs;
};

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
