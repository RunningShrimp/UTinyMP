/** 两阶段 AI 合成数据与蒸馏工作台（M2-A / REQ-ECO-001 / ADR-0029）。 */

import { useCallback, useEffect, useId, useRef, useState } from "react";
import {
  deleteDistillSample, editDistillSample, errorText, fetchDistill, fetchDistillReport,
  fetchDistillSamples, fetchDistillSeeds, fetchJobs, generateDistillSeeds,
  packageDistillDataset, planDistill, saveDistillSeeds, startDistill, streamJobLogs,
  type DistillPlan, type DistillReportResponse, type DistillSample,
  type DistillSampleEditPatch, type DistillSamplesResponse, type DistillStatus, type Job,
  type PackageDistillResponse, type SeedGeneratePlanResponse,
} from "../lib/api";
import { extractLatestProgress, parseSeedLines, type DistillProgress } from "../lib/validation";
import { PackageSection } from "./synth/PackageSection";
import { SampleWorkbenchSection } from "./synth/SampleWorkbench";
import { NoticeBanner, Stage1Section } from "./synth/Stage1Seeds";
import { Stage2RunSection } from "./synth/Stage2Distill";
import {
  ACTIVE_JOB_STATUSES, DEFAULT_CONCURRENCY, DEFAULT_PLAN_TOKENS, DEFAULT_SEED_GEN_COUNT,
  EMPTY_FILTERS, MAX_CONCURRENCY, MAX_PROGRESS_LOG_CHARS, MAX_SEED_GEN_COUNT, MIN_CONCURRENCY,
  MIN_SEED_GEN_COUNT, SAMPLES_PAGE_LIMIT, VERDICT_VALUES, VERSION_PATTERN, buildSeedsPayload,
  findDistillJobs, isAuthError, isLocalProvider, needsPlanApproval, nextIdempotencyKey,
  parseBoundedInt, parsePositiveInt, releaseIdempotencyKey, sameFilters, toSeedRowDrafts,
  toVerdictDraft, type BannerNotice, type IdempotentActionOptions, type KeyEntry,
  type SampleEditDraft, type SampleFilters, type SeedGenEstimateSnapshot, type SeedRowDraft,
  type WizardStage,
} from "./synth/synthShared";

export interface SynthDataWizardProps {
  name: string;
  token: string;
  tick?: number;
  simpleMode?: boolean;
  onPackaged?: () => void;
  onOpenLog?: (jobId: string) => void;
  onAuthError?: (caught: unknown) => void;
}

function SynthDataWizardInner(props: SynthDataWizardProps) {
  const { name, token, tick = 0, simpleMode = false, onPackaged, onOpenLog, onAuthError } = props;
  const uid = useId().replace(/:/g, "");

  const onAuthErrorRef = useRef(onAuthError);
  const onPackagedRef = useRef(onPackaged);
  const sampleFiltersRef = useRef<SampleFilters>(EMPTY_FILTERS);
  const sampleOffsetRef = useRef(0);
  const projectEpochRef = useRef(0);
  const seedSeqRef = useRef(0);
  const seedEstimateReqRef = useRef(0);
  const seedsReqRef = useRef(0);
  const statusReqRef = useRef(0);
  const samplesReqRef = useRef(0);
  const logAbortRef = useRef<AbortController | null>(null);
  const keyStoreRef = useRef<Map<string, KeyEntry>>(new Map());

  const [stage, setStage] = useState<WizardStage>("stage1");
  const [notice, setNotice] = useState<BannerNotice | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [goal, setGoal] = useState("");
  const [countText, setCountText] = useState(String(DEFAULT_SEED_GEN_COUNT));
  const [styleHint, setStyleHint] = useState("");
  const [appendMode, setAppendMode] = useState(true);
  const [seedGenPlan, setSeedGenPlan] = useState<SeedGeneratePlanResponse | null>(null);
  const [seedGenSnapshot, setSeedGenSnapshot] = useState<SeedGenEstimateSnapshot | null>(null);
  const [estimatingSeeds, setEstimatingSeeds] = useState(false);
  const [generatingSeeds, setGeneratingSeeds] = useState(false);

  const [seedRows, setSeedRows] = useState<SeedRowDraft[]>([]);
  const [snapshotsCount, setSnapshotsCount] = useState(0);
  const [loadingSeeds, setLoadingSeeds] = useState(false);
  const [savingSeeds, setSavingSeeds] = useState(false);
  const [bulkText, setBulkText] = useState("");
  const [bulkAppend, setBulkAppend] = useState(true);
  const [seedValidationErrors, setSeedValidationErrors] = useState<string[]>([]);

  const [limitText, setLimitText] = useState("");
  const [concurrencyText, setConcurrencyText] = useState(String(DEFAULT_CONCURRENCY));
  const [tokensText, setTokensText] = useState(String(DEFAULT_PLAN_TOKENS));
  const [approve, setApprove] = useState(false);
  const [distillPlan, setDistillPlan] = useState<DistillPlan | null>(null);
  const [distillStatus, setDistillStatus] = useState<DistillStatus | null>(null);
  const [reportResp, setReportResp] = useState<DistillReportResponse | null>(null);
  const [planning, setPlanning] = useState(false);
  const [starting, setStarting] = useState(false);

  const [runningJob, setRunningJob] = useState<Job | null>(null);
  const [lastJob, setLastJob] = useState<Job | null>(null);
  const [progress, setProgress] = useState<DistillProgress | null>(null);
  const [logStreamError, setLogStreamError] = useState<string | null>(null);

  const [sampleFilters, setSampleFilters] = useState<SampleFilters>(EMPTY_FILTERS);
  const [sampleOffset, setSampleOffset] = useState(0);
  const [samplePage, setSamplePage] = useState<DistillSamplesResponse | null>(null);
  const [loadingSamples, setLoadingSamples] = useState(false);
  const [expandedId, setExpandedId] = useState<string | null>(null);
  const [editDraft, setEditDraft] = useState<SampleEditDraft | null>(null);
  const [deleteTargetId, setDeleteTargetId] = useState<string | null>(null);
  const [mutatingSample, setMutatingSample] = useState(false);

  const [packageConfirmOpen, setPackageConfirmOpen] = useState(false);
  const [packageVersionText, setPackageVersionText] = useState("");
  const [packaging, setPackaging] = useState(false);
  const [packageResult, setPackageResult] = useState<PackageDistillResponse | null>(null);

  useEffect(() => {
    onAuthErrorRef.current = onAuthError;
  }, [onAuthError]);

  useEffect(() => {
    onPackagedRef.current = onPackaged;
  }, [onPackaged]);

  useEffect(() => {
    sampleFiltersRef.current = sampleFilters;
    sampleOffsetRef.current = sampleOffset;
  }, [sampleFilters, sampleOffset]);

  // 卸载（含 key 变化导致的跨项目切换）时递增 epoch 与请求序号并中断 SSE，防止在途响应串台。
  useEffect(() => {
    const keyStore = keyStoreRef.current;
    return () => {
      projectEpochRef.current += 1;
      seedEstimateReqRef.current += 1;
      seedsReqRef.current += 1;
      statusReqRef.current += 1;
      samplesReqRef.current += 1;
      logAbortRef.current?.abort();
      logAbortRef.current = null;
      keyStore.clear();
    };
  }, []);

  const handleFailure = useCallback((caught: unknown, prefix: string): void => {
    if (isAuthError(caught)) {
      onAuthErrorRef.current?.(caught);
      return;
    }
    setErrorMsg(`${prefix}：${errorText(caught)}`);
  }, []);

  const loadSeeds = useCallback(
    async (epoch: number): Promise<void> => {
      if (!name) return;
      const reqId = (seedsReqRef.current += 1);
      setLoadingSeeds(true);
      try {
        const res = await fetchDistillSeeds(name, token);
        if (projectEpochRef.current !== epoch || seedsReqRef.current !== reqId) return;
        setSeedRows(toSeedRowDrafts(res.seeds, seedSeqRef));
        setSnapshotsCount(res.snapshots.length);
      } catch (caught) {
        if (projectEpochRef.current !== epoch || seedsReqRef.current !== reqId) return;
        handleFailure(caught, "读取种子列表失败");
      } finally {
        if (projectEpochRef.current === epoch && seedsReqRef.current === reqId) {
          setLoadingSeeds(false);
        }
      }
    },
    [name, token, handleFailure],
  );

  const loadStatusAndJobs = useCallback(
    async (epoch: number): Promise<void> => {
      if (!name) return;
      const reqId = (statusReqRef.current += 1);
      try {
        const [nextStatus, nextReport, jobsList] = await Promise.all([
          fetchDistill(name, token),
          fetchDistillReport(name, token),
          fetchJobs(name, token),
        ]);
        if (projectEpochRef.current !== epoch || statusReqRef.current !== reqId) return;
        setDistillStatus(nextStatus);
        setReportResp(nextReport);
        const found = findDistillJobs(jobsList);
        setRunningJob(found.running);
        setLastJob((prev) => found.running ?? found.latest ?? prev);
      } catch (caught) {
        if (projectEpochRef.current !== epoch || statusReqRef.current !== reqId) return;
        handleFailure(caught, "刷新合成状态失败");
      }
    },
    [name, token, handleFailure],
  );

  const loadSamples = useCallback(
    async (epoch: number, filters: SampleFilters, offset: number): Promise<void> => {
      if (!name) return;
      const reqId = (samplesReqRef.current += 1);
      setLoadingSamples(true);
      try {
        const res = await fetchDistillSamples(name, token, {
          status: filters.status,
          source: filters.source,
          verdict: filters.verdict,
          offset,
          limit: SAMPLES_PAGE_LIMIT,
        });
        if (projectEpochRef.current !== epoch || samplesReqRef.current !== reqId) return;
        setSamplePage(res);
      } catch (caught) {
        if (projectEpochRef.current !== epoch || samplesReqRef.current !== reqId) return;
        handleFailure(caught, "读取合成样本失败");
      } finally {
        if (projectEpochRef.current === epoch && samplesReqRef.current === reqId) {
          setLoadingSamples(false);
        }
      }
    },
    [name, token, handleFailure],
  );

  async function runIdempotentAction<T>(opts: IdempotentActionOptions<T>): Promise<void> {
    const scope = opts.scope ?? opts.action;
    const epoch = projectEpochRef.current;
    const idempotencyKey = nextIdempotencyKey(
      keyStoreRef.current,
      scope,
      opts.action,
      opts.payload,
    );
    opts.setBusy(true);
    setErrorMsg(null);
    setNotice(null);
    try {
      const result = await opts.execute(idempotencyKey);
      if (projectEpochRef.current !== epoch) return;
      releaseIdempotencyKey(keyStoreRef.current, scope, idempotencyKey);
      opts.onSuccess(result, epoch);
    } catch (caught) {
      if (projectEpochRef.current !== epoch) return;
      handleFailure(caught, opts.errorPrefix);
    } finally {
      if (projectEpochRef.current === epoch) opts.setBusy(false);
    }
  }

  useEffect(() => {
    void loadSeeds(projectEpochRef.current);
  }, [loadSeeds]);

  useEffect(() => {
    void loadStatusAndJobs(projectEpochRef.current);
  }, [loadStatusAndJobs, tick]);

  useEffect(() => {
    void loadSamples(projectEpochRef.current, sampleFilters, sampleOffset);
  }, [loadSamples, sampleFilters, sampleOffset, tick]);

  const runningJobId = runningJob?.id ?? null;

  useEffect(() => {
    if (!name || !runningJobId) return undefined;
    const epoch = projectEpochRef.current;
    const controller = new AbortController();
    logAbortRef.current?.abort();
    logAbortRef.current = controller;
    let tail = "";
    let sawDone = false;
    setLogStreamError(null);

    void (async () => {
      try {
        await streamJobLogs(
          name,
          runningJobId,
          token,
          {
            onText: (chunk) => {
              if (controller.signal.aborted || projectEpochRef.current !== epoch) return;
              tail = (tail + chunk).slice(-MAX_PROGRESS_LOG_CHARS);
              const parsed = extractLatestProgress(tail);
              if (parsed) setProgress(parsed);
            },
            onNote: () => {
              if (controller.signal.aborted || projectEpochRef.current !== epoch) return;
              tail = "";
            },
            onDone: () => {
              if (controller.signal.aborted || projectEpochRef.current !== epoch) return;
              sawDone = true;
              void loadStatusAndJobs(epoch);
              void loadSamples(epoch, sampleFiltersRef.current, sampleOffsetRef.current);
            },
            onError: (msg) => {
              if (controller.signal.aborted || projectEpochRef.current !== epoch) return;
              setLogStreamError(`进度日志流中断：${msg}`);
            },
          },
          controller.signal,
        );
        if (!sawDone && !controller.signal.aborted && projectEpochRef.current === epoch) {
          void loadStatusAndJobs(epoch);
        }
      } catch (caught) {
        if (controller.signal.aborted || projectEpochRef.current !== epoch) return;
        if (isAuthError(caught)) {
          onAuthErrorRef.current?.(caught);
        } else {
          setLogStreamError(`读取合成进度失败：${errorText(caught)}`);
        }
      }
    })();

    return () => {
      controller.abort();
      if (logAbortRef.current === controller) logAbortRef.current = null;
    };
  }, [name, token, runningJobId, loadStatusAndJobs, loadSamples]);

  function clearSeedGenEstimate(): void {
    seedEstimateReqRef.current += 1;
    setSeedGenPlan(null);
    setSeedGenSnapshot(null);
  }

  function clearDistillPlan(): void {
    setDistillPlan(null);
    setApprove(false);
  }

  async function handleEstimateSeeds(): Promise<void> {
    if (estimatingSeeds || generatingSeeds) return;
    const cleanGoal = goal.trim();
    if (!cleanGoal) {
      clearSeedGenEstimate();
      setErrorMsg("请先填写目标描述。");
      return;
    }
    const count = parseBoundedInt(countText, MIN_SEED_GEN_COUNT, MAX_SEED_GEN_COUNT);
    if (count === null) {
      clearSeedGenEstimate();
      setErrorMsg(`生成条数必须是 ${MIN_SEED_GEN_COUNT}..${MAX_SEED_GEN_COUNT} 的整数。`);
      return;
    }
    const snapshot: SeedGenEstimateSnapshot = {
      goal: cleanGoal,
      count,
      style: styleHint.trim(),
      append: appendMode,
    };
    clearSeedGenEstimate();
    const epoch = projectEpochRef.current;
    const reqId = (seedEstimateReqRef.current += 1);
    setEstimatingSeeds(true);
    setErrorMsg(null);
    setNotice(null);
    try {
      const plan = await generateDistillSeeds(name, token, { ...snapshot, dryRun: true });
      if (projectEpochRef.current !== epoch || seedEstimateReqRef.current !== reqId) return;
      setSeedGenPlan(plan);
      setSeedGenSnapshot(snapshot);
    } catch (caught) {
      if (projectEpochRef.current !== epoch || seedEstimateReqRef.current !== reqId) return;
      handleFailure(caught, "预估种子生成失败");
    } finally {
      if (projectEpochRef.current === epoch && seedEstimateReqRef.current === reqId) {
        setEstimatingSeeds(false);
      }
    }
  }

  async function handleConfirmGenerateSeeds(): Promise<void> {
    if (generatingSeeds || !seedGenPlan || !seedGenSnapshot) return;
    if (!seedGenPlan.configured || (!seedGenPlan.hasApiKey && !isLocalProvider(seedGenPlan.provider))) {
      setErrorMsg("当前尚未完成模型或 API 密钥配置，无法生成种子。");
      return;
    }
    const payload = { ...seedGenSnapshot, dryRun: false as const, confirm: true };
    await runIdempotentAction({
      action: "generateDistillSeeds",
      payload,
      errorPrefix: "生成种子失败",
      setBusy: setGeneratingSeeds,
      execute: (idempotencyKey) => generateDistillSeeds(name, token, payload, idempotencyKey),
      onSuccess: (result, epoch) => {
        clearSeedGenEstimate();
        setSeedRows(toSeedRowDrafts(result.seeds, seedSeqRef));
        setSeedValidationErrors([]);
        setNotice({
          tone: "ok",
          text: `已生成 ${result.generated} 条候选种子，当前共 ${result.count} 条${result.snapshot ? `（已保存快照）` : ""}。`,
        });
        void loadSeeds(epoch);
      },
    });
  }

  function handleAddSeedRow(): void {
    seedSeqRef.current += 1;
    setSeedRows((prev) => [
      ...prev,
      { localKey: seedSeqRef.current, id: "", input: "", extra: {} },
    ]);
    setSeedValidationErrors([]);
  }

  function handleUpdateSeedInput(localKey: number, nextInput: string): void {
    setSeedRows((prev) =>
      prev.map((row) => (row.localKey === localKey ? { ...row, input: nextInput } : row)),
    );
    setSeedValidationErrors([]);
  }

  function handleDeleteSeedRow(localKey: number): void {
    setSeedRows((prev) => prev.filter((row) => row.localKey !== localKey));
    setSeedValidationErrors([]);
  }

  function handleApplyBulk(): void {
    const parsed = parseSeedLines(bulkText);
    if (parsed.errors.length > 0 || parsed.seeds.length === 0) return;
    if (bulkAppend) {
      const existingIds = new Set(
        seedRows.map((row) => row.id.trim()).filter((id) => id.length > 0),
      );
      const duplicates = Array.from(
        new Set(
          parsed.seeds
            .map((item) => item.id?.trim() ?? "")
            .filter((id) => id.length > 0 && existingIds.has(id)),
        ),
      );
      if (duplicates.length > 0) {
        setSeedValidationErrors([
          `批量追加失败：以下种子 ID 与现有列表重复（${duplicates.join("、")}），请修改后重试。`,
        ]);
        setNotice(null);
        return;
      }
    }
    const incoming = toSeedRowDrafts(
      parsed.seeds.map((item) => ({
        input: item.input,
        ...(item.id ? { id: item.id } : {}),
      })),
      seedSeqRef,
    );
    setSeedRows((prev) => (bulkAppend ? [...prev, ...incoming] : incoming));
    setBulkText("");
    setSeedValidationErrors([]);
    setNotice({ tone: "info", text: `已载入 ${incoming.length} 条草稿种子，请点击「保存种子版本」持久化。` });
  }

  async function handleSaveSeeds(): Promise<void> {
    if (savingSeeds || loadingSeeds || generatingSeeds) return;
    const { seeds, errors } = buildSeedsPayload(seedRows);
    if (errors.length > 0) {
      setSeedValidationErrors(errors);
      return;
    }
    setSeedValidationErrors([]);
    await runIdempotentAction({
      action: "saveDistillSeeds",
      payload: { seeds },
      errorPrefix: "保存种子版本失败",
      setBusy: setSavingSeeds,
      execute: (idempotencyKey) => saveDistillSeeds(name, token, seeds, idempotencyKey),
      onSuccess: (result, epoch) => {
        setNotice({
          tone: "ok",
          text: `已保存 ${result.count} 条种子${result.snapshot ? `（快照：${result.snapshot}）` : ""}。`,
        });
        void loadSeeds(epoch);
      },
    });
  }

  async function handleEstimateCost(): Promise<void> {
    if (planning || starting) return;
    const tokensPerSample = parsePositiveInt(tokensText);
    clearDistillPlan();
    if (tokensPerSample === null) {
      setErrorMsg("预估单条 Token 必须是正整数。");
      return;
    }
    const epoch = projectEpochRef.current;
    setPlanning(true);
    setErrorMsg(null);
    setNotice(null);
    try {
      const nextPlan = await planDistill(name, token, tokensPerSample);
      if (projectEpochRef.current !== epoch) return;
      setDistillPlan(nextPlan);
      setApprove(false);
    } catch (caught) {
      if (projectEpochRef.current !== epoch) return;
      handleFailure(caught, "预估成本失败");
    } finally {
      if (projectEpochRef.current === epoch) setPlanning(false);
    }
  }

  async function handleStartDistill(): Promise<void> {
    if (starting) return;
    if (needsPlanApproval(distillPlan) && !approve) {
      setErrorMsg("当前预估存在费用或预算风险，请先勾选 R4 显式批准。");
      return;
    }
    const parsedLimit = limitText.trim() ? parsePositiveInt(limitText) : null;
    if (limitText.trim() && parsedLimit === null) {
      setErrorMsg("目标条数留空或填正整数。");
      return;
    }
    const concurrency = parseBoundedInt(concurrencyText, MIN_CONCURRENCY, MAX_CONCURRENCY);
    if (concurrency === null) {
      setErrorMsg(`并发数必须是 ${MIN_CONCURRENCY}..${MAX_CONCURRENCY} 的整数。`);
      return;
    }
    const payload = { limit: parsedLimit, concurrency, approve };
    await runIdempotentAction({
      action: "startDistill",
      payload,
      errorPrefix: "启动合成任务失败",
      setBusy: setStarting,
      execute: (idempotencyKey) =>
        startDistill(name, token, parsedLimit, { concurrency, approve, idempotencyKey }),
      onSuccess: (result, epoch) => {
        setApprove(false);
        setProgress(null);
        setLogStreamError(null);
        setLastJob(result.job);
        if (ACTIVE_JOB_STATUSES.has(result.job.status)) {
          setRunningJob(result.job);
        }
        setNotice({
          tone: "ok",
          text: `${result.replayed ? "已复用合成任务" : "已启动合成任务"} ${result.job.id}（${result.job.status}）。`,
        });
        void loadStatusAndJobs(epoch);
      },
    });
  }

  function handleStartEditSample(sample: DistillSample): void {
    setDeleteTargetId(null);
    setExpandedId(sample.id);
    setEditDraft({
      sampleId: sample.id,
      content: sample.content,
      reasoningContent: sample.reasoningContent,
      verdict: toVerdictDraft(sample.verdict),
    });
  }

  async function handleSaveSampleEdit(): Promise<void> {
    if (!editDraft || mutatingSample) return;
    const targetSampleId = editDraft.sampleId;
    const patch: DistillSampleEditPatch = {
      content: editDraft.content,
      reasoningContent: editDraft.reasoningContent,
    };
    if (editDraft.verdict && VERDICT_VALUES.has(editDraft.verdict)) {
      patch.verdict = editDraft.verdict;
    }
    await runIdempotentAction({
      action: "editDistillSample",
      scope: `editDistillSample:${targetSampleId}`,
      payload: { sampleId: targetSampleId, patch },
      errorPrefix: "保存样本修改失败",
      setBusy: setMutatingSample,
      execute: (idempotencyKey) =>
        editDistillSample(name, token, targetSampleId, patch, idempotencyKey),
      onSuccess: (result, epoch) => {
        setEditDraft((prev) => (prev?.sampleId === targetSampleId ? null : prev));
        setNotice({
          tone: "ok",
          text: `样本 ${result.sampleId} 已保存至新版本 ${result.traceFile}（原版本 ${result.editedFrom} 未覆盖）。`,
        });
        void loadSamples(epoch, sampleFiltersRef.current, sampleOffsetRef.current);
        void loadStatusAndJobs(epoch);
      },
    });
  }

  async function handleConfirmDeleteSample(sampleId: string): Promise<void> {
    if (mutatingSample) return;
    const deletedFilters = sampleFiltersRef.current;
    const deletedOffset = sampleOffsetRef.current;
    const deletedPageCount = samplePage?.samples.length ?? 0;
    const deletedPageLimit = samplePage?.limit ?? SAMPLES_PAGE_LIMIT;
    await runIdempotentAction({
      action: "deleteDistillSample",
      scope: `deleteDistillSample:${sampleId}`,
      payload: { sampleId },
      errorPrefix: "删除样本失败",
      setBusy: setMutatingSample,
      execute: (idempotencyKey) => deleteDistillSample(name, token, sampleId, idempotencyKey),
      onSuccess: (result, epoch) => {
        setDeleteTargetId((prev) => (prev === sampleId ? null : prev));
        setExpandedId((prev) => (prev === sampleId ? null : prev));
        setEditDraft((prev) => (prev?.sampleId === sampleId ? null : prev));
        const curFilters = sampleFiltersRef.current;
        const curOffset = sampleOffsetRef.current;
        const onDeletedPage =
          curOffset === deletedOffset && sameFilters(curFilters, deletedFilters);
        const nextOffset =
          onDeletedPage && deletedPageCount <= 1 && deletedOffset > 0
            ? Math.max(0, deletedOffset - deletedPageLimit)
            : curOffset;
        if (nextOffset !== curOffset) {
          sampleOffsetRef.current = nextOffset;
          setSampleOffset(nextOffset);
        }
        setNotice({
          tone: "ok",
          text: `已删除样本 ${result.sampleId} 并生成新版本 ${result.traceFile}（剩余 ${result.remaining} 条）。`,
        });
        void loadSamples(epoch, curFilters, nextOffset);
        void loadStatusAndJobs(epoch);
      },
    });
  }

  async function handleConfirmPackage(): Promise<void> {
    if (packaging) return;
    const trimmed = packageVersionText.trim();
    if (trimmed && !VERSION_PATTERN.test(trimmed)) {
      setErrorMsg("版本号格式须为 v001 或纯数字（1..6 位）。");
      return;
    }
    const requestPayload = {
      ...(trimmed ? { version: trimmed } : {}),
      toTraining: true,
      confirm: true,
    };
    await runIdempotentAction({
      action: "packageDistillDataset",
      payload: requestPayload,
      errorPrefix: "打包蒸馏数据失败",
      setBusy: setPackaging,
      execute: (idempotencyKey) =>
        packageDistillDataset(name, token, requestPayload, idempotencyKey),
      onSuccess: (result) => {
        setPackageConfirmOpen(false);
        setPackageVersionText("");
        setPackageResult(result);
        setNotice({
          tone: result.warnings.length > 0 ? "warn" : "ok",
          text: `已打包版本 ${result.version}（${result.rows} 条）并同步至训练目录。`,
        });
        onPackagedRef.current?.();
      },
    });
  }

  const displayJob = runningJob ?? lastJob;

  return (
    <div className="synth-wizard">
      <div className="synth-header">
        <div>
          <h3>两阶段 AI 合成数据向导</h3>
          <p className="synth-muted-note">
            先定稿可编辑种子，再预估成本、执行合成、逐条精修并安全打包入训。
          </p>
        </div>
        <div className="synth-stage-tabs" role="tablist" aria-label="合成数据阶段切换">
          <button
            type="button"
            role="tab"
            aria-selected={stage === "stage1"}
            className={stage === "stage1" ? "synth-stage-tab is-active" : "synth-stage-tab"}
            onClick={() => setStage("stage1")}
          >
            阶段 1 · 种子（{seedRows.length}）
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={stage === "stage2"}
            className={stage === "stage2" ? "synth-stage-tab is-active" : "synth-stage-tab"}
            onClick={() => setStage("stage2")}
          >
            阶段 2 · 合成精修与打包（{distillStatus?.done ?? 0}）
          </button>
        </div>
      </div>

      {errorMsg ? (
        <div className="synth-error-banner" role="alert">
          {errorMsg}
        </div>
      ) : null}

      {notice ? <NoticeBanner notice={notice} /> : null}

      {stage === "stage1" ? (
        <Stage1Section
          uid={uid}
          simpleMode={simpleMode}
          goal={goal}
          countText={countText}
          styleHint={styleHint}
          appendMode={appendMode}
          seedGenPlan={seedGenPlan}
          estimatingSeeds={estimatingSeeds}
          generatingSeeds={generatingSeeds}
          seedRows={seedRows}
          snapshotsCount={snapshotsCount}
          loadingSeeds={loadingSeeds}
          savingSeeds={savingSeeds}
          bulkText={bulkText}
          bulkAppend={bulkAppend}
          seedValidationErrors={seedValidationErrors}
          onGoalChange={(next) => {
            setGoal(next);
            clearSeedGenEstimate();
          }}
          onCountChange={(next) => {
            setCountText(next);
            clearSeedGenEstimate();
          }}
          onStyleChange={(next) => {
            setStyleHint(next);
            clearSeedGenEstimate();
          }}
          onAppendModeChange={(next) => {
            setAppendMode(next);
            clearSeedGenEstimate();
          }}
          onEstimateSeeds={() => void handleEstimateSeeds()}
          onConfirmGenerateSeeds={() => void handleConfirmGenerateSeeds()}
          onCancelGeneratePlan={clearSeedGenEstimate}
          onAddSeedRow={handleAddSeedRow}
          onUpdateSeedInput={handleUpdateSeedInput}
          onDeleteSeedRow={handleDeleteSeedRow}
          onBulkTextChange={setBulkText}
          onBulkAppendChange={setBulkAppend}
          onApplyBulk={handleApplyBulk}
          onSaveSeeds={() => void handleSaveSeeds()}
          onReloadSeeds={() => void loadSeeds(projectEpochRef.current)}
          onGoStage2={() => setStage("stage2")}
        />
      ) : (
        <>
          <Stage2RunSection
            uid={uid}
            simpleMode={simpleMode}
            limitText={limitText}
            concurrencyText={concurrencyText}
            tokensText={tokensText}
            approve={approve}
            plan={distillPlan}
            status={distillStatus}
            reportResp={reportResp}
            planning={planning}
            starting={starting}
            displayJob={displayJob}
            progress={progress}
            logStreamError={logStreamError}
            onLimitChange={setLimitText}
            onConcurrencyChange={setConcurrencyText}
            onTokensChange={(next) => {
              setTokensText(next);
              clearDistillPlan();
            }}
            onApproveChange={setApprove}
            onEstimateCost={() => void handleEstimateCost()}
            onStartDistill={() => void handleStartDistill()}
            onOpenLog={onOpenLog}
          />
          <SampleWorkbenchSection
            uid={uid}
            filters={sampleFilters}
            page={samplePage}
            loading={loadingSamples}
            mutating={mutatingSample}
            expandedId={expandedId}
            editDraft={editDraft}
            deleteTargetId={deleteTargetId}
            onFilterChange={(patch) => {
              const next = { ...sampleFiltersRef.current, ...patch };
              sampleFiltersRef.current = next;
              sampleOffsetRef.current = 0;
              setSampleFilters(next);
              setSampleOffset(0);
              setExpandedId(null);
              setEditDraft(null);
              setDeleteTargetId(null);
            }}
            onRefresh={() =>
              void loadSamples(
                projectEpochRef.current,
                sampleFiltersRef.current,
                sampleOffsetRef.current,
              )
            }
            onPageChange={(nextOffset) => {
              sampleOffsetRef.current = nextOffset;
              setSampleOffset(nextOffset);
              setExpandedId(null);
              setEditDraft(null);
              setDeleteTargetId(null);
            }}
            onToggleExpand={(sampleId) =>
              setExpandedId((prev) => (prev === sampleId ? null : sampleId))
            }
            onStartEdit={handleStartEditSample}
            onEditDraftChange={(patch) =>
              setEditDraft((prev) => (prev ? { ...prev, ...patch } : prev))
            }
            onSaveEdit={() => void handleSaveSampleEdit()}
            onCancelEdit={() => setEditDraft(null)}
            onRequestDelete={(sampleId) => {
              setEditDraft(null);
              setExpandedId(sampleId);
              setDeleteTargetId(sampleId);
            }}
            onConfirmDelete={(sampleId) => void handleConfirmDeleteSample(sampleId)}
            onCancelDelete={() => setDeleteTargetId(null)}
          />
          <PackageSection
            uid={uid}
            confirmOpen={packageConfirmOpen}
            versionText={packageVersionText}
            packaging={packaging}
            result={packageResult}
            onOpenConfirm={() => setPackageConfirmOpen(true)}
            onCloseConfirm={() => setPackageConfirmOpen(false)}
            onVersionChange={setPackageVersionText}
            onConfirmPackage={() => void handleConfirmPackage()}
          />
        </>
      )}
    </div>
  );
}

export function SynthDataWizard(props: SynthDataWizardProps) {
  return <SynthDataWizardInner key={props.name} {...props} />;
}
