/** 交互式数据工作台（M1-C / ADR-0026）：画像、模板/示例加载、分片样本编辑、坏行排查与 R2 去重。 */

import { useCallback, useEffect, useMemo, useRef, useState, type RefObject } from "react";
import {
  ApiError,
  dedupeData,
  deleteDataSamples,
  downloadDataTemplate,
  editDataSample,
  fetchDataOverlaps,
  fetchDataRejects,
  fetchDataSamples,
  fetchReports,
  loadTutorialIntoProject,
  newIdempotencyKey,
  type DataDedupeResult,
  type DataDeleteResult,
  type DataOverlapsReport,
  type DataRejectsReport,
  type DataSampleItem,
  type DataSampleMessage,
  type DataSampleSplit,
  type DataSamplesPage,
  type DataTemplateFormat,
  type Reports,
} from "../lib/api";
import {
  buildDedupeNotice,
  buildMutationNotice,
  buildTutorialNotice,
  collectOverlapRawRows,
  computeNextOffsetAfterMutation,
  computeProfileSummary,
  draftsFromSample,
  MIN_SPLIT_ROWS,
  OVERLAPS_LIMIT,
  PAGE_LIMIT,
  REJECTS_LIMIT,
  resolveRawTotalRows,
  validateEditorMessages,
  normalizeMessages,
  type ConfirmTarget,
  type EditorMessageDraft,
  type MutationNoticeState,
  type ProfileSummary,
  type SampleTabHandlers,
  type WorkbenchTab,
} from "./dataLabHelpers";
import {
  DataLabHeaderStrip,
  DataLabTabs,
  isDeleteAllBlocked,
  MutationNoticeBanner,
  OverlapsSection,
  ProfileOverview,
  RejectsSection,
  SamplesTabView,
} from "./DataLabCards";
import { FriendlyErrorBanner } from "./FriendlyErrorBanner";

export type DataLabPanelProps = {
  name: string;
  token: string;
  tick: number;
  simpleMode?: boolean;
  onDataChanged?: () => void;
  onError?: (caught: unknown) => void;
};

function useKeyRef() {
  const ref = useRef<{ sig: string; key: string } | null>(null);
  const obtain = useCallback((sig: string): string => {
    if (!ref.current || ref.current.sig !== sig) {
      ref.current = { sig, key: newIdempotencyKey() };
    }
    return ref.current.key;
  }, []);
  const clear = useCallback((): void => {
    ref.current = null;
  }, []);
  return useMemo(() => ({ obtain, clear }), [obtain, clear]);
}

type EpochLoaderParams<T> = {
  enabled: boolean;
  trigger: string;
  fetcher: () => Promise<T>;
  onErrorRef: RefObject<((caught: unknown) => void) | undefined>;
  mountedRef: RefObject<boolean>;
};

function useEpochLoader<T>(params: EpochLoaderParams<T>) {
  const { enabled, trigger, fetcher, onErrorRef, mountedRef } = params;
  const epochRef = useRef(0);
  const [data, setData] = useState<T | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<unknown>(null);

  const reload = useCallback(async () => {
    if (!enabled) return;
    const epoch = (epochRef.current += 1);
    setLoading(true);
    setError(null);
    try {
      const next = await fetcher();
      if (!mountedRef.current || epochRef.current !== epoch) return;
      setData(next);
    } catch (caught) {
      if (!mountedRef.current || epochRef.current !== epoch) return;
      setError(caught);
      onErrorRef.current?.(caught);
    } finally {
      if (mountedRef.current && epochRef.current === epoch) setLoading(false);
    }
  }, [enabled, fetcher, mountedRef, onErrorRef]);

  useEffect(() => {
    void reload();
  }, [reload, trigger]);

  return useMemo(() => ({ data, loading, error }), [data, loading, error]);
}

type OverviewPayload = {
  reports: Reports;
  rejects: DataRejectsReport;
  overlaps: DataOverlapsReport;
};

function useWorkbenchOverview(params: {
  name: string;
  token: string;
  trigger: string;
  onErrorRef: RefObject<((caught: unknown) => void) | undefined>;
  mountedRef: RefObject<boolean>;
}) {
  const { name, token, trigger, onErrorRef, mountedRef } = params;
  const fetcher = useCallback(async (): Promise<OverviewPayload> => {
    const [reports, rejects, overlaps] = await Promise.all([
      fetchReports(name, token),
      fetchDataRejects(name, token, REJECTS_LIMIT),
      fetchDataOverlaps(name, token, OVERLAPS_LIMIT),
    ]);
    return { reports, rejects, overlaps };
  }, [name, token]);
  const state = useEpochLoader({ enabled: Boolean(name), trigger, fetcher, onErrorRef, mountedRef });
  return useMemo(() => ({
    reports: state.data?.reports ?? null,
    rejects: state.data?.rejects ?? null,
    overlaps: state.data?.overlaps ?? null,
    loading: state.loading,
    error: state.error,
  }), [state]);
}

function useSamplesLoader(params: {
  name: string;
  token: string;
  trigger: string;
  split: DataSampleSplit;
  offset: number;
  query: string;
  onErrorRef: RefObject<((caught: unknown) => void) | undefined>;
  mountedRef: RefObject<boolean>;
}) {
  const { name, token, trigger, split, offset, query, onErrorRef, mountedRef } = params;
  const fetcher = useCallback(
    () => fetchDataSamples(name, token, { split, offset, limit: PAGE_LIMIT, query }),
    [name, token, split, offset, query],
  );
  return useEpochLoader({ enabled: Boolean(name), trigger, fetcher, onErrorRef, mountedRef });
}

function forwardActionError(
  caught: unknown,
  mounted: boolean,
  onError: ((err: unknown) => void) | undefined,
): void {
  if (mounted || (caught instanceof ApiError && caught.status === 401)) {
    onError?.(caught);
  }
}

function useActionRunner(params: {
  name: string;
  mountedRef: RefObject<boolean>;
  onErrorRef: RefObject<((caught: unknown) => void) | undefined>;
}) {
  const { name, mountedRef, onErrorRef } = params;
  const busyRef = useRef(false);
  const [busy, setBusy] = useState(false);
  const [actionError, setActionError] = useState<unknown>(null);

  const clearActionError = useCallback(() => {
    setActionError(null);
  }, []);

  const runAction = useCallback(
    async <T,>(task: () => Promise<T>, onOk: (result: T) => Promise<void>): Promise<boolean> => {
      if (!name || busyRef.current) return false;
      busyRef.current = true;
      setBusy(true);
      setActionError(null);
      try {
        const result = await task();
        if (!mountedRef.current) return true;
        await onOk(result);
        return true;
      } catch (caught) {
        if (mountedRef.current) setActionError(caught);
        forwardActionError(caught, mountedRef.current, onErrorRef.current);
        return false;
      } finally {
        busyRef.current = false;
        if (mountedRef.current) setBusy(false);
      }
    },
    [name, mountedRef, onErrorRef],
  );

  return useMemo(
    () => ({ busy, actionError, setActionError, clearActionError, runAction }),
    [busy, actionError, clearActionError, runAction],
  );
}

function useTemplateDownloader(params: {
  token: string;
  mountedRef: RefObject<boolean>;
  onErrorRef: RefObject<((caught: unknown) => void) | undefined>;
  setActionError: (err: unknown) => void;
}) {
  const { token, mountedRef, onErrorRef, setActionError } = params;
  const busyRef = useRef(false);
  const [downloadingFmt, setDownloadingFmt] = useState<DataTemplateFormat | null>(null);
  const downloadTemplate = useCallback(
    async (fmt: DataTemplateFormat) => {
      if (busyRef.current) return;
      busyRef.current = true;
      setDownloadingFmt(fmt);
      setActionError(null);
      try {
        await downloadDataTemplate(fmt, token);
      } catch (caught) {
        if (mountedRef.current) setActionError(caught);
        forwardActionError(caught, mountedRef.current, onErrorRef.current);
      } finally {
        busyRef.current = false;
        if (mountedRef.current) setDownloadingFmt(null);
      }
    },
    [token, mountedRef, onErrorRef, setActionError],
  );
  return useMemo(() => ({ downloadingFmt, downloadTemplate }), [downloadingFmt, downloadTemplate]);
}

function useRowMutations(ctx: {
  name: string;
  token: string;
  runAction: ReturnType<typeof useActionRunner>["runAction"];
  onSuccess: (notice: MutationNoticeState, nextRows?: number) => Promise<void>;
}) {
  const { name, token, runAction, onSuccess } = ctx;
  const editKey = useKeyRef();
  const deleteKey = useKeyRef();
  const saveEdit = useCallback(async (rowIndex: number, messages: DataSampleMessage[]) => {
    const cleaned = normalizeMessages(messages);
    const key = editKey.obtain(`${name}:${rowIndex}:${JSON.stringify(cleaned)}`);
    await runAction(
      () => editDataSample(name, token, rowIndex, { messages: cleaned, rebuild: true }, key),
      async (res) => {
        editKey.clear();
        await onSuccess(buildMutationNotice(`已更新第 ${rowIndex} 行样本`, res, `当前 raw.jsonl 共 ${res.rows} 条。`));
      },
    );
  }, [name, token, editKey, runAction, onSuccess]);
  const confirmDelete = useCallback(async (rows: number[]) => {
    const sorted = [...rows].sort((a, b) => a - b);
    const key = deleteKey.obtain(`${name}:${sorted.join(",")}`);
    await runAction(
      () => deleteDataSamples(name, token, { row_indices: sorted, confirm: true, rebuild: true }, key),
      async (res: DataDeleteResult) => {
        deleteKey.clear();
        await onSuccess(buildMutationNotice(`已删除 ${res.removed_count} 条样本`, res, `当前 raw.jsonl 剩余 ${res.rows} 条。`), res.rows);
      },
    );
  }, [name, token, deleteKey, runAction, onSuccess]);
  return useMemo(() => ({ saveEdit, confirmDelete }), [saveEdit, confirmDelete]);
}

function useDataLabMutations(params: {
  name: string;
  token: string;
  mountedRef: RefObject<boolean>;
  onErrorRef: RefObject<((caught: unknown) => void) | undefined>;
  onSuccess: (notice: MutationNoticeState, nextRows?: number) => Promise<void>;
}) {
  const { name, token, mountedRef, onErrorRef, onSuccess } = params;
  const runner = useActionRunner({ name, mountedRef, onErrorRef });
  const downloader = useTemplateDownloader({ token, mountedRef, onErrorRef, setActionError: runner.setActionError });
  const rowOps = useRowMutations({ name, token, runAction: runner.runAction, onSuccess });
  const tutorialKey = useKeyRef();
  const dedupeKey = useKeyRef();

  const loadTutorial = useCallback(async () => {
    const key = tutorialKey.obtain(name);
    await runner.runAction(
      () => loadTutorialIntoProject(name, token, key),
      async (res) => { tutorialKey.clear(); await onSuccess(buildTutorialNotice(res)); },
    );
  }, [name, token, tutorialKey, runner, onSuccess]);

  const confirmDedupe = useCallback(async () => {
    const key = dedupeKey.obtain(name);
    await runner.runAction(
      () => dedupeData(name, token, { confirm: true, rebuild: true }, key),
      async (res: DataDedupeResult) => { dedupeKey.clear(); await onSuccess(buildDedupeNotice(res), res.rows); },
    );
  }, [name, token, dedupeKey, runner, onSuccess]);

  return {
    busy: runner.busy,
    actionError: runner.actionError,
    clearActionError: runner.clearActionError,
    downloadingFmt: downloader.downloadingFmt,
    downloadTemplate: downloader.downloadTemplate,
    loadTutorial,
    saveEdit: rowOps.saveEdit,
    confirmDelete: rowOps.confirmDelete,
    confirmDedupe,
  };
}

function useEditorState() {
  const nextMsgKeyRef = useRef(1);
  const [selectedRows, setSelectedRows] = useState<number[]>([]);
  const [highlightRow, setHighlightRow] = useState<number | null>(null);
  const [editingRow, setEditingRow] = useState<number | null>(null);
  const [editingMessages, setEditingMessages] = useState<EditorMessageDraft[]>([]);
  const [editorError, setEditorError] = useState<string | null>(null);
  const [confirmTarget, setConfirmTarget] = useState<ConfirmTarget>(null);

  const allocKey = useCallback((): number => {
    const id = nextMsgKeyRef.current;
    nextMsgKeyRef.current += 1;
    return id;
  }, []);
  const resetTransient = useCallback(() => {
    setSelectedRows([]);
    setEditingRow(null);
    setEditingMessages([]);
    setEditorError(null);
    setConfirmTarget(null);
  }, []);
  const toggleRow = useCallback((rowIndex: number) => {
    setSelectedRows((prev) =>
      prev.includes(rowIndex) ? prev.filter((id) => id !== rowIndex) : [...prev, rowIndex],
    );
  }, []);
  const startEdit = useCallback((item: DataSampleItem) => {
    setConfirmTarget(null);
    setEditorError(null);
    setEditingRow(item.row_index);
    setEditingMessages(draftsFromSample(item, allocKey));
  }, [allocKey]);
  const addMessage = useCallback(() => {
    setEditingMessages((prev) => [...prev, { key: allocKey(), role: "user", content: "" }]);
  }, [allocKey]);

  return {
    selectedRows, highlightRow, editingRow, editingMessages, editorError, confirmTarget,
    setHighlightRow, setEditingMessages, setEditorError, setConfirmTarget,
    resetTransient, toggleRow, startEdit, addMessage,
  };
}

function isDedupeBlocked(rows: number | null): boolean {
  return rows !== null && rows < MIN_SPLIT_ROWS;
}

function useControllerRefs(
  onError: DataLabPanelProps["onError"],
  onDataChanged: DataLabPanelProps["onDataChanged"],
) {
  const mountedRef = useRef(true);
  const onErrorRef = useRef(onError);
  const onDataChangedRef = useRef(onDataChanged);
  useEffect(() => {
    mountedRef.current = true;
    return () => { mountedRef.current = false; };
  }, []);
  useEffect(() => { onErrorRef.current = onError; }, [onError]);
  useEffect(() => { onDataChangedRef.current = onDataChanged; }, [onDataChanged]);
  return { mountedRef, onErrorRef, onDataChangedRef };
}

function useDataLabController({ name, token, tick, onDataChanged, onError }: DataLabPanelProps) {
  const { mountedRef, onErrorRef, onDataChangedRef } = useControllerRefs(onError, onDataChanged);
  const [localTick, setLocalTick] = useState(0);
  const [activeTab, setActiveTab] = useState<WorkbenchTab>("samples");
  const [split, setSplit] = useState<DataSampleSplit>("raw");
  const [offset, setOffset] = useState(0);
  const [queryInput, setQueryInput] = useState("");
  const [query, setQuery] = useState("");
  const [notice, setNotice] = useState<MutationNoticeState | null>(null);
  const editor = useEditorState();
  const { resetTransient } = editor;

  useEffect(() => { resetTransient(); }, [split, offset, query, resetTransient]);
  const trigger = `${tick}:${localTick}`;
  const overview = useWorkbenchOverview({ name, token, trigger, onErrorRef, mountedRef });
  const samples = useSamplesLoader({ name, token, trigger, split, offset, query, onErrorRef, mountedRef });
  const bumpLocalTick = useCallback(() => { setLocalTick((prev) => prev + 1); }, []);

  useEffect(() => {
    const pg = samples.data;
    if (!pg || samples.loading || pg.split !== split || pg.query !== query || pg.offset !== offset) return;
    if (pg.items.length === 0 && pg.total > 0 && offset > 0) {
      setOffset(Math.floor((pg.total - 1) / PAGE_LIMIT) * PAGE_LIMIT);
    }
  }, [samples.data, samples.loading, split, query, offset]);

  const onSuccess = useCallback(async (nextNotice: MutationNoticeState, nextRows?: number) => {
    setNotice(nextNotice);
    resetTransient();
    const nextOffset = computeNextOffsetAfterMutation({ offset, query, page: samples.data, nextRows });
    if (nextOffset !== offset) setOffset(nextOffset);
    setLocalTick((prev) => prev + 1);
    // DataLabPanel self-refreshes via localTick so offset changes never trigger stale imperative reloads;
    // when parent onDataChanged synchronously bumps tick, React batches both into one fetch per loader.
    onDataChangedRef.current?.();
  }, [offset, query, samples.data, resetTransient, onDataChangedRef]);

  const mutations = useDataLabMutations({ name, token, mountedRef, onErrorRef, onSuccess });
  return {
    activeTab, setActiveTab, split, setSplit, offset, setOffset,
    queryInput, setQueryInput, query, setQuery, notice, setNotice,
    bumpLocalTick, editor, overview, samples, mutations,
  };
}

function buildSampleHandlers(
  ctrl: ReturnType<typeof useDataLabController>,
  rawTotalRows: number | null,
): SampleTabHandlers {
  const { split, setSplit, setOffset, queryInput, setQueryInput, setQuery, editor, mutations, samples } = ctrl;
  const writeBlocked = split !== "raw" || (samples.data?.split === split && samples.data.readonly);
  const handleSaveEdit = () => {
    if (editor.editingRow === null || writeBlocked) return;
    const err = validateEditorMessages(editor.editingMessages);
    if (err) { editor.setEditorError(err); return; }
    editor.setEditorError(null);
    void mutations.saveEdit(editor.editingRow, editor.editingMessages);
  };
  const handleConfirm = () => {
    if (!editor.confirmTarget) return;
    if (editor.confirmTarget.kind === "delete") {
      if (!writeBlocked && !isDeleteAllBlocked(rawTotalRows, editor.confirmTarget.rows.length)) {
        void mutations.confirmDelete(editor.confirmTarget.rows);
      }
      return;
    }
    if (isDedupeBlocked(rawTotalRows)) return;
    void mutations.confirmDedupe();
  };
  return {
    onSplitChange: (next) => { mutations.clearActionError(); setSplit(next); setOffset(0); editor.setHighlightRow(null); },
    onQueryInputChange: setQueryInput,
    onSearchSubmit: () => { mutations.clearActionError(); setOffset(0); setQuery(queryInput.trim()); editor.setHighlightRow(null); },
    onSearchClear: () => { mutations.clearActionError(); setQueryInput(""); setQuery(""); setOffset(0); editor.setHighlightRow(null); },
    onBatchDelete: () => {
      if (writeBlocked || editor.selectedRows.length === 0 || isDeleteAllBlocked(rawTotalRows, editor.selectedRows.length)) return;
      editor.setConfirmTarget({ kind: "delete", rows: [...editor.selectedRows].sort((a, b) => a - b) });
    },
    onToggleRow: (rowNo) => { if (!writeBlocked) editor.toggleRow(rowNo); },
    onStartEdit: (item) => { if (!writeBlocked) editor.startEdit(item); },
    onRequestDelete: (rowNo) => {
      if (!writeBlocked && !(rawTotalRows !== null && rawTotalRows <= 1)) {
        editor.setConfirmTarget({ kind: "delete", rows: [rowNo] });
      }
    },
    onPageChange: (nextOffset) => { setOffset(nextOffset); editor.setHighlightRow(null); },
    onEditorChange: editor.setEditingMessages,
    onEditorAdd: editor.addMessage,
    onEditorSave: handleSaveEdit,
    onEditorCancel: editor.resetTransient,
    onConfirmAction: handleConfirm,
    onCancelConfirm: () => editor.setConfirmTarget(null),
  };
}

function DataLabTabBody(props: {
  ctrl: ReturnType<typeof useDataLabController>;
  summary: ProfileSummary;
  rawTotalRows: number | null;
  visiblePage: DataSamplesPage | null;
  overlapRows: Set<number>;
  onJumpRawRow: (rowNo: number) => void;
}) {
  const { ctrl, summary, rawTotalRows, visiblePage, overlapRows } = props;
  const content = ctrl.activeTab === "samples" ? (
    <SamplesTabView
      samplesState={{ page: visiblePage, loading: ctrl.samples.loading, error: ctrl.samples.error }}
      view={{ split: ctrl.split, queryInput: ctrl.queryInput, selectedRows: ctrl.editor.selectedRows, highlightRow: ctrl.editor.highlightRow, editingRow: ctrl.editor.editingRow, editingMessages: ctrl.editor.editingMessages, editorError: ctrl.editor.editorError, confirmTarget: ctrl.editor.confirmTarget, busy: ctrl.mutations.busy }}
      summary={summary}
      rawTotalRows={rawTotalRows}
      overlapRows={overlapRows}
      handlers={buildSampleHandlers(ctrl, rawTotalRows)}
    />
  ) : ctrl.activeTab === "rejects" ? (
    <RejectsSection rejects={ctrl.overview.rejects} reports={ctrl.overview.reports} loading={ctrl.overview.loading} />
  ) : (
    <OverlapsSection
      overlaps={ctrl.overview.overlaps}
      liveRows={rawTotalRows}
      loading={ctrl.overview.loading}
      busy={ctrl.mutations.busy}
      confirmTarget={ctrl.editor.confirmTarget}
      onOpenDedupeConfirm={() => ctrl.editor.setConfirmTarget({ kind: "dedupe" })}
      onConfirmDedupe={() => {
        if (isDedupeBlocked(rawTotalRows)) return;
        void ctrl.mutations.confirmDedupe();
      }}
      onCancelConfirm={() => ctrl.editor.setConfirmTarget(null)}
      onJumpRawRow={props.onJumpRawRow}
    />
  );
  return (
    <div role="tabpanel" id={`datalab-panel-${ctrl.activeTab}`} aria-labelledby={`datalab-tab-${ctrl.activeTab}`}>
      {content}
    </div>
  );
}

function performJumpRawRow(
  ctrl: ReturnType<typeof useDataLabController>,
  rowNo: number,
  rawTotalRows: number | null,
): void {
  if (rowNo < 1) return;
  if (rawTotalRows !== null && rowNo > rawTotalRows) {
    ctrl.setNotice({
      kind: "warn",
      title: `无法定位第 ${rowNo} 行样本`,
      detail: `当前原始数据集共 ${rawTotalRows} 行，冲突记录引用的行号已超出范围，请先刷新数据后再查看。`,
    });
    return;
  }
  ctrl.setActiveTab("samples");
  ctrl.editor.resetTransient();
  ctrl.mutations.clearActionError();
  ctrl.setSplit("raw");
  ctrl.setQueryInput("");
  ctrl.setQuery("");
  ctrl.setOffset(Math.floor((rowNo - 1) / PAGE_LIMIT) * PAGE_LIMIT);
  ctrl.editor.setHighlightRow(rowNo);
}

function DataLabPanelInner(props: DataLabPanelProps) {
  const ctrl = useDataLabController(props);
  const summary = useMemo(() => computeProfileSummary(ctrl.overview.reports), [ctrl.overview.reports]);
  const overlapRows = useMemo(() => collectOverlapRawRows(ctrl.overview.overlaps), [ctrl.overview.overlaps]);
  const visiblePage = ctrl.samples.data && ctrl.samples.data.split === ctrl.split ? ctrl.samples.data : null;
  const rawTotalRows = useMemo(
    () => resolveRawTotalRows(ctrl.overview.reports, visiblePage, { split: ctrl.split, query: ctrl.query }),
    [ctrl.overview.reports, visiblePage, ctrl.split, ctrl.query],
  );
  const totalRejects = ctrl.overview.rejects
    ? ctrl.overview.rejects.import_rejected_count + ctrl.overview.rejects.build_rejects_count
    : summary.rejectsCount;
  const selectTab = (tab: WorkbenchTab) => {
    ctrl.setActiveTab(tab);
    ctrl.editor.resetTransient();
    ctrl.mutations.clearActionError();
  };
  const jumpRawRow = (rowNo: number) => { performJumpRawRow(ctrl, rowNo, rawTotalRows); };
  return (
    <section className="datalab-panel" aria-label="交互式数据工作台">
      <DataLabHeaderStrip
        readiness={ctrl.overview.reports?.readiness ?? null}
        downloadingFmt={ctrl.mutations.downloadingFmt}
        busy={ctrl.mutations.busy || ctrl.overview.loading}
        onDownload={(fmt) => { void ctrl.mutations.downloadTemplate(fmt); }}
        onLoadTutorial={() => { void ctrl.mutations.loadTutorial(); }}
        onRefresh={() => { ctrl.mutations.clearActionError(); ctrl.bumpLocalTick(); }}
      />
      {ctrl.mutations.actionError ? <FriendlyErrorBanner error={ctrl.mutations.actionError} /> : null}
      {ctrl.overview.error ? <FriendlyErrorBanner error={ctrl.overview.error} /> : null}
      {ctrl.notice ? <MutationNoticeBanner notice={ctrl.notice} onDismiss={() => ctrl.setNotice(null)} /> : null}
      <ProfileOverview summary={summary} />
      <DataLabTabs activeTab={ctrl.activeTab} rejectsCount={totalRejects} overlapsCount={ctrl.overview.overlaps?.total ?? 0} onSelect={selectTab} />
      <DataLabTabBody ctrl={ctrl} summary={summary} rawTotalRows={rawTotalRows} visiblePage={visiblePage} overlapRows={overlapRows} onJumpRawRow={jumpRawRow} />
    </section>
  );
}

export function DataLabPanel(props: DataLabPanelProps) {
  return <DataLabPanelInner key={props.name} {...props} />;
}
