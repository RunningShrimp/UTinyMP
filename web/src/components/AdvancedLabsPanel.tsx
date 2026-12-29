import { lazy, Suspense, useRef, useState, type KeyboardEvent } from "react";
import { LabErrorBoundary } from "./LabErrorBoundary";

const AutoResearchPanel = lazy(() =>
  import("./AutoResearchPanel").then((m) => ({ default: m.AutoResearchPanel })),
);
const CloudFinopsPanel = lazy(() =>
  import("./CloudFinopsPanel").then((m) => ({ default: m.CloudFinopsPanel })),
);
const DistillV2Panel = lazy(() =>
  import("./DistillV2Panel").then((m) => ({ default: m.DistillV2Panel })),
);
const DocIngestPanel = lazy(() =>
  import("./DocIngestPanel").then((m) => ({ default: m.DocIngestPanel })),
);
const RftGraderPanel = lazy(() =>
  import("./RftGraderPanel").then((m) => ({ default: m.RftGraderPanel })),
);
const RoiEstimatorPanel = lazy(() =>
  import("./RoiEstimatorPanel").then((m) => ({ default: m.RoiEstimatorPanel })),
);
const TraceImportPanel = lazy(() =>
  import("./TraceImportPanel").then((m) => ({ default: m.TraceImportPanel })),
);
const UpgradeRegressionPanel = lazy(() =>
  import("./UpgradeRegressionPanel").then((m) => ({ default: m.UpgradeRegressionPanel })),
);

export type AdvancedLabsPanelProps = {
  name: string;
  token: string;
  onDataChanged?: () => void;
  onAuthError?: (caught: unknown) => void;
};

type LabTabId =
  | "doc-ingest"
  | "trace-import"
  | "distill-v2"
  | "autoresearch"
  | "upgrade-regression"
  | "rft-grader"
  | "cloud-finops"
  | "roi-estimator";

type LabTabDef = {
  id: LabTabId;
  label: string;
};

const LAB_TABS: readonly LabTabDef[] = [
  { id: "doc-ingest", label: "文档造数" },
  { id: "trace-import", label: "Trace 导入" },
  { id: "distill-v2", label: "Distill 2.0" },
  { id: "autoresearch", label: "AutoResearch" },
  { id: "upgrade-regression", label: "基座换代回归" },
  { id: "rft-grader", label: "RFT 评分器" },
  { id: "cloud-finops", label: "云卡 FinOps" },
  { id: "roi-estimator", label: "ROI 测算" },
];

const PANEL_BODY_ID = "advanced-labs-body";

function renderActiveLabPanel(tab: LabTabId, props: AdvancedLabsPanelProps) {
  const { name, token, onDataChanged, onAuthError } = props;
  const projectProps = { name, token, onDataChanged, onAuthError };
  switch (tab) {
    case "doc-ingest":
      return <DocIngestPanel key={name} {...projectProps} />;
    case "trace-import":
      return <TraceImportPanel key={name} {...projectProps} />;
    case "distill-v2":
      return <DistillV2Panel key={name} {...projectProps} />;
    case "autoresearch":
      return <AutoResearchPanel key={name} {...projectProps} />;
    case "upgrade-regression":
      return <UpgradeRegressionPanel key={name} {...projectProps} />;
    case "rft-grader":
      return <RftGraderPanel token={token} onAuthError={onAuthError} />;
    case "cloud-finops":
      return <CloudFinopsPanel token={token} onAuthError={onAuthError} />;
    case "roi-estimator":
      return <RoiEstimatorPanel token={token} onAuthError={onAuthError} />;
  }
}

/** 开发者工作台进阶实验室容器（默认折叠，子面板均按需触发，避免挂载期自动发请求）。 */
export function AdvancedLabsPanel(props: AdvancedLabsPanelProps) {
  const [expanded, setExpanded] = useState(false);
  const [activeTab, setActiveTab] = useState<LabTabId>("doc-ingest");
  const tabRefs = useRef<Partial<Record<LabTabId, HTMLButtonElement | null>>>({});
  const activeTabButtonId = `advanced-lab-tab-${activeTab}`;

  const handleTabKeyDown = (event: KeyboardEvent<HTMLButtonElement>, currentIndex: number) => {
    let nextIndex: number | null = null;
    if (event.key === "ArrowRight") {
      nextIndex = (currentIndex + 1) % LAB_TABS.length;
    } else if (event.key === "ArrowLeft") {
      nextIndex = (currentIndex - 1 + LAB_TABS.length) % LAB_TABS.length;
    } else if (event.key === "Home") {
      nextIndex = 0;
    } else if (event.key === "End") {
      nextIndex = LAB_TABS.length - 1;
    }
    if (nextIndex === null) return;
    event.preventDefault();
    const nextTab = LAB_TABS[nextIndex];
    if (!nextTab) return;
    setActiveTab(nextTab.id);
    tabRefs.current[nextTab.id]?.focus();
  };

  return (
    <section className="card" aria-label="进阶实验室（M4-A / M5 / v2.0）">
      <div className="row-actions">
        <h3>进阶实验室（M4-A / M5 / v2.0）</h3>
        <button
          type="button"
          aria-expanded={expanded}
          aria-controls={expanded ? PANEL_BODY_ID : undefined}
          onClick={() => setExpanded((prev) => !prev)}
        >
          {expanded ? "收起实验室" : "展开实验室"}
        </button>
      </div>
      <p className="muted small">
        按需展开文档造数、生产 Trace 导入、Distill 2.0、Safe-AutoResearch、基座换代回归、RFT
        评分器、云卡 FinOps 与 ROI 测算工具；默认折叠且不会自动发起网络请求。
      </p>

      {expanded ? (
        <div id={PANEL_BODY_ID} style={{ marginTop: "var(--space-4)" }}>
          <div className="chips" role="tablist" aria-label="进阶实验室功能页签">
            {LAB_TABS.map((tab, index) => {
              const selected = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  ref={(el) => {
                    tabRefs.current[tab.id] = el;
                  }}
                  id={`advanced-lab-tab-${tab.id}`}
                  type="button"
                  role="tab"
                  tabIndex={selected ? 0 : -1}
                  aria-selected={selected}
                  aria-controls={`advanced-lab-panel-${tab.id}`}
                  className={selected ? "chip active" : "chip"}
                  onClick={() => setActiveTab(tab.id)}
                  onKeyDown={(ev) => handleTabKeyDown(ev, index)}
                >
                  {tab.label}
                </button>
              );
            })}
          </div>
          <div
            id={`advanced-lab-panel-${activeTab}`}
            role="tabpanel"
            aria-labelledby={activeTabButtonId}
            style={{ marginTop: "var(--space-3)" }}
          >
            <LabErrorBoundary resetKey={`${activeTab}:${props.name}`}>
              <Suspense fallback={<p className="muted">加载实验室面板中…</p>}>
                {renderActiveLabPanel(activeTab, props)}
              </Suspense>
            </LabErrorBoundary>
          </div>
        </div>
      ) : null}
    </section>
  );
}
