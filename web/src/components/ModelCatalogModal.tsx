import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ApiError,
  fetchModelCatalog,
  type CatalogModelItem,
  type ModelCatalogResponse,
} from "../lib/api";
import { CATALOG_SERIES, CATALOG_TIERS, catalogTierLabel, filterCatalogModels } from "../lib/domain_ui";
import { validateConfigDraft } from "../lib/validation";
import { FriendlyErrorBanner } from "./FriendlyErrorBanner";
import { RefreshIcon, XIcon } from "./Icons";

export type ModelCatalogSelection = {
  model_id: string;
  model_source: "modelscope" | "hf";
};

export type ModelCatalogModalProps = {
  open: boolean;
  token: string;
  target?: string;
  currentModelId?: string;
  currentSource?: string;
  onSelectModel: (choice: ModelCatalogSelection) => void;
  onClose: () => void;
  onError?: (caught: unknown) => void;
};

type CatalogFilterState = {
  series: string;
  tier: string;
  query: string;
};

function forwardCatalogError(
  caught: unknown,
  mounted: boolean,
  onError: ((err: unknown) => void) | undefined,
): void {
  if (mounted || (caught instanceof ApiError && caught.status === 401)) {
    onError?.(caught);
  }
}

function useCatalogLoader(token: string, target?: string, onError?: (caught: unknown) => void) {
  const mountedRef = useRef(true);
  const epochRef = useRef(0);
  const onErrorRef = useRef(onError);
  const [catalog, setCatalog] = useState<ModelCatalogResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<unknown>(null);

  useEffect(() => { onErrorRef.current = onError; }, [onError]);
  useEffect(() => {
    mountedRef.current = true;
    return () => { mountedRef.current = false; };
  }, []);

  const load = useCallback(async () => {
    const epoch = (epochRef.current += 1);
    setLoading(true);
    setError(null);
    try {
      const next = await fetchModelCatalog(token, { target });
      if (!mountedRef.current || epochRef.current !== epoch) return;
      setCatalog(next);
    } catch (caught) {
      if (mountedRef.current && epochRef.current === epoch) setError(caught);
      if (epochRef.current === epoch) {
        forwardCatalogError(caught, mountedRef.current, onErrorRef.current);
      }
    } finally {
      if (mountedRef.current && epochRef.current === epoch) setLoading(false);
    }
  }, [token, target]);

  useEffect(() => { void load(); }, [load]);
  return { catalog, loading, error, reload: load };
}

function SeriesTabs(props: {
  series: string;
  availableSeries: readonly string[];
  onPick: (next: string) => void;
}) {
  return (
    <div className="catalog-series-tabs" role="tablist" aria-label="模型系列筛选">
      {["all", ...props.availableSeries].map((seriesName) => {
        const active = props.series === seriesName;
        return (
          <button
            key={seriesName}
            type="button"
            role="tab"
            aria-selected={active}
            className={`datalab-tab ${active ? "active" : ""}`}
            onClick={() => props.onPick(seriesName)}
          >
            {seriesName === "all" ? "全部" : seriesName}
          </button>
        );
      })}
    </div>
  );
}

function CatalogFilters(props: {
  filter: CatalogFilterState;
  availableSeries: readonly string[];
  onChange: (next: CatalogFilterState) => void;
}) {
  const { filter, availableSeries, onChange } = props;
  return (
    <div className="catalog-filters">
      <SeriesTabs
        series={filter.series}
        availableSeries={availableSeries}
        onPick={(next) => onChange({ ...filter, series: next })}
      />
      <div className="catalog-filter-row">
        <select
          aria-label="按参数量档位筛选"
          value={filter.tier}
          onChange={(event) => onChange({ ...filter, tier: event.target.value })}
        >
          <option value="all">全部档位</option>
          {CATALOG_TIERS.map((tier) => (
            <option key={tier} value={tier}>{catalogTierLabel(tier)}</option>
          ))}
        </select>
        <input
          type="search"
          maxLength={128}
          aria-label="搜索模型名称或简介"
          placeholder="搜索模型 ID、家族或简介（最多 128 字）"
          value={filter.query}
          onChange={(event) => onChange({ ...filter, query: event.target.value })}
        />
      </div>
    </div>
  );
}

function CatalogModelCard(props: {
  item: CatalogModelItem;
  accelerator: string;
  selected: boolean;
  onSelect: (choice: ModelCatalogSelection) => void;
}) {
  const { item, accelerator, selected, onSelect } = props;
  const classes = ["catalog-card", selected ? "selected" : "", item.feasible ? "" : "infeasible"]
    .filter(Boolean)
    .join(" ");
  const feasibilityLabel = item.feasible ? `可运行 · ${item.recommended_method ?? "lora"}` : "显存不足";

  return (
    <article className={classes}>
      <div className="catalog-card-head">
        <div>
          <div className="catalog-card-title">{item.id}</div>
          <div className="muted small">{item.series} · {item.family}</div>
        </div>
        <span className={`badge ${item.feasible ? "ok" : "bad"}`}>{feasibilityLabel}</span>
      </div>
      <div className="catalog-card-badges">
        <span className="chip">{catalogTierLabel(item.tier)}</span>
        <span className="chip">中文 {item.chinese_score}</span>
        {item.cached ? <span className="badge ok-soft">已缓存</span> : <span className="chip">未缓存</span>}
        {item.liger_supported ? <span className="chip">支持 Liger</span> : null}
      </div>
      <div className="catalog-card-metrics">
        <span>参数量：{item.params_b}B</span>
        <span>下载体积：约 {item.download_gb} GB</span>
        <span>LoRA 显存：约 {item.vram_lora_gb} GB</span>
        <span>{accelerator === "mps" ? "QLoRA：MPS 不支持" : `QLoRA 显存：约 ${item.vram_qlora_gb} GB`}</span>
      </div>
      <p className="muted small">{item.summary}</p>
      <div className="muted small">
        {item.cached ? "本机已缓存，可直接选用" : "未缓存，选用后可一键拉取"}
      </div>
      <div className="catalog-card-actions">
        <button type="button" className="primary-btn" onClick={() => onSelect({ model_id: item.id, model_source: "modelscope" })}>
          选用此模型
        </button>
        {item.hf_id ? (
          <button type="button" onClick={() => onSelect({ model_id: item.hf_id ?? item.id, model_source: "hf" })}>
            使用 HF 源
          </button>
        ) : null}
      </div>
    </article>
  );
}

function CustomModelEntry(props: {
  initialSource: string | undefined;
  onSelect: (choice: ModelCatalogSelection) => void;
}) {
  const [source, setSource] = useState<"modelscope" | "hf">(
    props.initialSource === "hf" ? "hf" : "modelscope",
  );
  const [modelId, setModelId] = useState("");
  const [err, setErr] = useState<string | null>(null);

  function handleApply(): void {
    const check = validateConfigDraft({ model_id: modelId, model_source: source });
    if (check !== null) {
      setErr(check);
      return;
    }
    setErr(null);
    props.onSelect({ model_id: modelId.trim(), model_source: source });
  }

  return (
    <div className="catalog-custom-box">
      <h4>自定义 ModelScope / HuggingFace 模型 ID</h4>
      <div className="catalog-custom-row">
        <select
          aria-label="自定义模型来源"
          value={source}
          onChange={(event) => { setSource(event.target.value === "hf" ? "hf" : "modelscope"); setErr(null); }}
        >
          <option value="modelscope">ModelScope</option>
          <option value="hf">HuggingFace</option>
        </select>
        <input
          type="text"
          maxLength={256}
          aria-label="自定义模型 ID"
          placeholder={source === "hf" ? "例如：Qwen/Qwen2.5-7B-Instruct" : "例如：Qwen/Qwen3-4B"}
          value={modelId}
          onChange={(event) => { setModelId(event.target.value); setErr(null); }}
        />
        <button type="button" onClick={handleApply}>使用自定义模型</button>
      </div>
      {err ? <span className="field-error">{err}</span> : null}
    </div>
  );
}

function CatalogGridContent(props: {
  loading: boolean;
  hasCatalog: boolean;
  items: CatalogModelItem[];
  accelerator: string;
  currentModelId?: string;
  onSelect: (choice: ModelCatalogSelection) => void;
}) {
  if (props.loading && !props.hasCatalog) {
    return <div className="catalog-empty">正在读取五系列模型目录与本机缓存状态…</div>;
  }
  if (props.items.length === 0) {
    return <div className="catalog-empty">未找到匹配当前筛选条件的模型，可尝试清空搜索或使用下方自定义模型 ID。</div>;
  }
  return (
    <div className="catalog-grid">
      {props.items.map((item) => (
        <CatalogModelCard
          key={item.id}
          item={item}
          accelerator={props.accelerator}
          selected={props.currentModelId === item.id || (item.hf_id !== null && props.currentModelId === item.hf_id)}
          onSelect={props.onSelect}
        />
      ))}
    </div>
  );
}

function CatalogModalHeader(props: {
  target: string;
  accelerator: string;
  budgetGb: number | null | undefined;
  loading: boolean;
  onReload: () => void;
  onClose: () => void;
}) {
  const budgetText = props.budgetGb !== null && props.budgetGb !== undefined
    ? ` · 可用显存预算约 ${props.budgetGb} GB`
    : " · 显存预算暂不可估";
  return (
    <div className="modal-head">
      <div>
        <h2 id="catalog-modal-title">五系列基座模型目录</h2>
        <p className="muted small">
          目标 {props.target} · 加速器 {props.accelerator.toUpperCase()}{budgetText}
        </p>
      </div>
      <div className="row-actions">
        <button type="button" onClick={props.onReload} disabled={props.loading}>
          <RefreshIcon size={14} /> 刷新目录
        </button>
        <button type="button" className="icon-btn" aria-label="关闭模型目录" onClick={props.onClose}>
          <XIcon size={16} />
        </button>
      </div>
    </div>
  );
}

function ModelCatalogModalInner(props: Omit<ModelCatalogModalProps, "open">) {
  const { token, target, currentModelId, currentSource, onSelectModel, onClose, onError } = props;
  const loader = useCatalogLoader(token, target, onError);
  const [filter, setFilter] = useState<CatalogFilterState>({ series: "all", tier: "all", query: "" });

  useEffect(() => {
    const handleKey = (event: KeyboardEvent) => { if (event.key === "Escape") onClose(); };
    window.addEventListener("keydown", handleKey);
    return () => window.removeEventListener("keydown", handleKey);
  }, [onClose]);

  const seriesList = useMemo(
    () => (loader.catalog && loader.catalog.series.length > 0 ? loader.catalog.series : CATALOG_SERIES),
    [loader.catalog],
  );
  const filtered = useMemo(
    () => filterCatalogModels(loader.catalog?.models ?? [], filter.series, filter.tier, filter.query),
    [loader.catalog, filter],
  );
  const accelerator = loader.catalog?.accelerator ?? "cpu";

  return (
    <div className="modal-backdrop" role="presentation" onClick={(e) => { if (e.target === e.currentTarget) onClose(); }}>
      <div className="modal-dialog modal-dialog-wide" role="dialog" aria-modal="true" aria-labelledby="catalog-modal-title">
        <CatalogModalHeader
          target={loader.catalog?.target ?? target ?? "local"}
          accelerator={accelerator}
          budgetGb={loader.catalog?.budget_gb}
          loading={loader.loading}
          onReload={() => void loader.reload()}
          onClose={onClose}
        />
        <div className="modal-body">
          <CatalogFilters filter={filter} availableSeries={seriesList} onChange={setFilter} />
          {loader.error ? <FriendlyErrorBanner error={loader.error} /> : null}
          <CatalogGridContent
            loading={loader.loading}
            hasCatalog={loader.catalog !== null}
            items={filtered}
            accelerator={accelerator}
            currentModelId={currentModelId}
            onSelect={onSelectModel}
          />
          <CustomModelEntry initialSource={currentSource} onSelect={onSelectModel} />
        </div>
      </div>
    </div>
  );
}

/** 五系列模型目录弹窗：按系列/档位/关键字筛选并展示显存与缓存状态，支持自定义 ModelScope/HF 模型 ID。 */
export function ModelCatalogModal(props: ModelCatalogModalProps) {
  if (!props.open) return null;
  return (
    <ModelCatalogModalInner
      key={props.target ?? "local"}
      token={props.token}
      target={props.target}
      currentModelId={props.currentModelId}
      currentSource={props.currentSource}
      onSelectModel={props.onSelectModel}
      onClose={props.onClose}
      onError={props.onError}
    />
  );
}
