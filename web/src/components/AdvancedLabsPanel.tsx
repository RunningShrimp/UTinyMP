import { useState } from "react";
import { AutoResearchPanel } from "./AutoResearchPanel";
import { CloudFinopsPanel } from "./CloudFinopsPanel";
import { DistillV2Panel } from "./DistillV2Panel";
import { DocIngestPanel } from "./DocIngestPanel";
import { RftGraderPanel } from "./RftGraderPanel";
import { TraceImportPanel } from "./TraceImportPanel";
import { UpgradeRegressionPanel } from "./UpgradeRegressionPanel";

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
  | "cloud-finops";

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
];

const PANEL_BODY_ID = "advanced-labs-body";

function renderActiveLabPanel(tab: LabTabId, props: AdvancedLabsPanelProps) {
  const { name, token, onDataChanged, onAuthError } = props;
  const projectProps = { name, token, onDataChanged, onAuthError };
  switch (tab) {
    case "doc-ingest":
      return <DocIngestPanel {...projectProps} />;
    case "trace-import":
      return <TraceImportPanel {...projectProps} />;
    case "distill-v2":
      return <DistillV2Panel {...projectProps} />;
    case "autoresearch":
      return <AutoResearchPanel {...projectProps} />;
    case "upgrade-regression":
      return <UpgradeRegressionPanel {...projectProps} />;
    case "rft-grader":
      return <RftGraderPanel token={token} onAuthError={onAuthError} />;
    case "cloud-finops":
      return <CloudFinopsPanel token={token} onAuthError={onAuthError} />;
  }
}

/** 开发者工作台进阶实验室容器（默认折叠，子面板均按需触发，避免挂载期自动发请求）。 */
export function AdvancedLabsPanel(props: AdvancedLabsPanelProps) {
  const [expanded, setExpanded] = useState(false);
  const [activeTab, setActiveTab] = useState<LabTabId>("doc-ingest");
  const activeTabButtonId = `advanced-lab-tab-${activeTab}`;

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
        评分器与云卡 FinOps 工具；默认折叠且不会自动发起网络请求。
      </p>

      {expanded ? (
        <div id={PANEL_BODY_ID} style={{ marginTop: "var(--space-4)" }}>
          <div className="chips" role="tablist" aria-label="进阶实验室功能页签">
            {LAB_TABS.map((tab) => {
              const selected = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  id={`advanced-lab-tab-${tab.id}`}
                  type="button"
                  role="tab"
                  aria-selected={selected}
                  aria-controls={`advanced-lab-panel-${tab.id}`}
                  className={selected ? "chip active" : "chip"}
                  onClick={() => setActiveTab(tab.id)}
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
            {renderActiveLabPanel(activeTab, props)}
          </div>
        </div>
      ) : null}
    </section>
  );
}
