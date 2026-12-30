import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError } from "../lib/api";
import { ChatEmbeddedCards, DeployTargetApprovalCard } from "./ChatActionCards";
import { DoctorPanel } from "./DoctorPanel";
import { FriendlyErrorBanner } from "./FriendlyErrorBanner";
import { MetricChart } from "./MetricChart";

afterEach(() => {
  vi.restoreAllMocks();
});

describe("FriendlyErrorBanner", () => {
  it("renders friendly message, suggestion, technical details, and triggers actions", () => {
    const onAction = vi.fn();
    const onDismiss = vi.fn();
    render(
      <FriendlyErrorBanner
        error={new ApiError(409, "duplicate name", "urn:ftflow:error:conflict", "换一个名字")}
        actionLabel="重试"
        onAction={onAction}
        onDismiss={onDismiss}
      />,
    );

    expect(screen.getByRole("alert")).toBeInTheDocument();
    expect(screen.getByText("换一个名字")).toBeInTheDocument();
    expect(screen.getByText(/409 duplicate name/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "重试" }));
    fireEvent.click(screen.getByRole("button", { name: "关闭错误提示" }));
    expect(onAction).toHaveBeenCalledTimes(1);
    expect(onDismiss).toHaveBeenCalledTimes(1);
  });
});

describe("MetricChart", () => {
  it("renders empty state when no points exist", () => {
    render(<MetricChart title="Loss" unit="" points={[]} xLabel="step" />);
    expect(screen.getByText("没有采样点")).toBeInTheDocument();
  });

  it("renders dual polylines, limit line, legend, and supports keyboard hover", () => {
    render(
      <MetricChart
        title="Loss"
        unit=""
        xLabel="step"
        points={[
          { x: 1, y: 1.5 },
          { x: 2, y: 1.1 },
        ]}
        secondaryPoints={[{ x: 1, y: 1.8 }]}
        secondaryLabel="Eval"
        yLimit={2}
        hoverable
      />,
    );

    const svg = screen.getByRole("img", { name: "Loss" });
    expect(svg.querySelectorAll("polyline")).toHaveLength(2);
    expect(svg.querySelector(".chart-limit-line")).not.toBeNull();
    expect(screen.getByText("Eval")).toBeInTheDocument();

    fireEvent.keyDown(svg, { key: "ArrowRight" });
    expect(screen.getByText(/step 1 · Loss 1\.500/)).toBeInTheDocument();
    fireEvent.keyDown(svg, { key: "Escape" });
    expect(screen.getByText(/最新 1\.100/)).toBeInTheDocument();
  });
});

describe("ChatActionCards", () => {
  it("renders embedded card actions and dispatches callbacks", () => {
    const onSendMessage = vi.fn();
    const onNavigateDeepLink = vi.fn();
    render(
      <ChatEmbeddedCards
        cards={[
          {
            kind: "eval_summary",
            title: "评测摘要",
            summary: "字符 F1 提升",
            payload: { char_f1: 0.85 },
            actions: [
              { id: "msg", label: "继续优化", kind: "send_message", text: "如何提升？" },
              {
                id: "link",
                label: "去导出",
                kind: "deep_link",
                link: { view: "workspace", project: "demo-app", subview: "export" },
              },
            ],
            links: [],
          },
        ]}
        onSendMessage={onSendMessage}
        onNavigateDeepLink={onNavigateDeepLink}
      />,
    );

    expect(screen.getByText("评测摘要")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "继续优化" }));
    fireEvent.click(screen.getByRole("button", { name: "去导出" }));
    expect(onSendMessage).toHaveBeenCalledWith("如何提升？");
    expect(onNavigateDeepLink).toHaveBeenCalledWith({
      view: "workspace",
      project: "demo-app",
      subview: "export",
    });
  });

  it("renders deploy approval target picker and approves selected target", () => {
    const onDecide = vi.fn();
    render(
      <DeployTargetApprovalCard
        approvalId="ap-1"
        kind="deploy"
        summary="启动训练"
        status="pending"
        detail={{
          approval_id: "ap-1",
          kind: "deploy",
          status: "pending",
          payload: { action: "train", target: "local" },
          expires_at: "2026-12-30T00:00:00Z",
          created_at: "2026-12-29T00:00:00Z",
          decided_at: null,
          decided_by: null,
        }}
        targets={[
          {
            alias: "local",
            label: "本机",
            kind: "local",
            host: null,
            user: null,
            port: null,
            gpu: null,
            vram_gb: null,
          },
          {
            alias: "gpu-box",
            label: "云卡",
            kind: "ssh",
            host: "10.0.0.1",
            user: "root",
            port: 22,
            gpu: "A100",
            vram_gb: 80,
          },
        ]}
        onDecide={onDecide}
      />,
    );

    fireEvent.change(screen.getByRole("combobox"), { target: { value: "gpu-box" } });
    fireEvent.click(screen.getByRole("button", { name: "批准并起训" }));
    expect(onDecide).toHaveBeenCalledWith("ap-1", "approve", "gpu-box");
  });
});

describe("DoctorPanel", () => {
  it("renders doctor report items and guards auto-fix while jobs are running", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        new Response(
          JSON.stringify({
            ok: false,
            checks: [
              {
                id: "python_version",
                ok: true,
                severity: "info",
                detail: "Python 3.12 ready",
                fix_cmd: "",
                auto_fixable: false,
              },
              {
                id: "workspace_ready",
                ok: false,
                severity: "error",
                detail: "Missing state dir",
                fix_cmd: "ftflow doctor --fix",
                auto_fixable: true,
              },
            ],
            plan: [
              {
                check_id: "workspace_ready",
                action: "mkdir",
                target: "state",
                relative: "state",
                description: "Create state dir",
              },
            ],
          }),
          { status: 200, headers: { "content-type": "application/json" } },
        ),
      ),
    );

    render(<DoctorPanel token="tok" runningJobsCount={1} />);
    await waitFor(() => {
      expect(screen.getByText("Missing state dir")).toBeInTheDocument();
    });
    expect(screen.getByText("Python 3.12 ready")).toBeInTheDocument();
    expect(screen.getByText("异常")).toBeInTheDocument();
    expect(screen.getByText("通过")).toBeInTheDocument();
    const fixButton = screen.getByRole("button", { name: "一键修复白名单项（1）" });
    expect(fixButton).toBeDisabled();
  });
});
