import { fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { AdvancedLabsPanel } from "./AdvancedLabsPanel";

const LAB_CASES = [
  { tabLabel: "文档造数", heading: "文档摄取与防泄漏切块" },
  { tabLabel: "Trace 导入", heading: "生产 Trace 解析与导入" },
  { tabLabel: "Distill 2.0", heading: "Distill v2.0 规划与组内评分" },
  { tabLabel: "AutoResearch", heading: "Safe-AutoResearch 预算循环" },
  { tabLabel: "基座换代回归", heading: "基座换代回归测试" },
  { tabLabel: "RFT 评分器", heading: "RFT 声明式评分器试算" },
  { tabLabel: "云卡 FinOps", heading: "云 GPU FinOps 管控" },
] as const;

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("AdvancedLabsPanel", () => {
  it("starts collapsed without calling fetch, expands to all 7 tabs, switches cleanly, and collapses back", () => {
    const fetchSpy = vi.fn(async () => new Response("{}", { status: 200 }));
    vi.stubGlobal("fetch", fetchSpy);

    render(<AdvancedLabsPanel name="demo-proj" token="tok-123" />);

    expect(screen.getByRole("heading", { name: "进阶实验室（M4-A / M5 / v2.0）" })).toBeVisible();
    const toggle = screen.getByRole("button", { name: "展开实验室" });
    expect(toggle).toHaveAttribute("aria-expanded", "false");
    expect(screen.queryByRole("tablist", { name: "进阶实验室功能页签" })).toBeNull();
    expect(fetchSpy).not.toHaveBeenCalled();

    fireEvent.click(toggle);

    const collapse = screen.getByRole("button", { name: "收起实验室" });
    expect(collapse).toHaveAttribute("aria-expanded", "true");
    const tablist = screen.getByRole("tablist", { name: "进阶实验室功能页签" });
    const tabs = within(tablist).getAllByRole("tab");
    expect(tabs.map((el) => el.textContent)).toEqual(LAB_CASES.map((item) => item.tabLabel));
    expect(fetchSpy).not.toHaveBeenCalled();

    for (const item of LAB_CASES) {
      const tab = within(tablist).getByRole("tab", { name: item.tabLabel });
      fireEvent.click(tab);
      expect(tab).toHaveAttribute("aria-selected", "true");
      const tabpanel = screen.getByRole("tabpanel", { name: item.tabLabel });
      expect(within(tabpanel).getByRole("heading", { name: item.heading })).toBeVisible();
    }
    expect(fetchSpy).not.toHaveBeenCalled();

    fireEvent.click(collapse);
    expect(screen.getByRole("button", { name: "展开实验室" })).toHaveAttribute(
      "aria-expanded",
      "false",
    );
    expect(screen.queryByRole("tablist", { name: "进阶实验室功能页签" })).toBeNull();
    expect(screen.queryByRole("tabpanel")).toBeNull();
    expect(fetchSpy).not.toHaveBeenCalled();
  });
});
