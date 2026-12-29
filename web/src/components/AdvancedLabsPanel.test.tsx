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
  it("starts collapsed without calling fetch, expands to all 7 tabs, switches cleanly, and collapses back", async () => {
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
      expect(await within(tabpanel).findByRole("heading", { name: item.heading })).toBeVisible();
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

  it("remounts project-scoped lab panel and resets local input state when name changes without calling fetch", async () => {
    const fetchSpy = vi.fn(async () => new Response("{}", { status: 200 }));
    vi.stubGlobal("fetch", fetchSpy);

    const { rerender } = render(<AdvancedLabsPanel name="proj-a" token="tok-123" />);
    fireEvent.click(screen.getByRole("button", { name: "展开实验室" }));

    const tabpanel = screen.getByRole("tabpanel", { name: "文档造数" });
    expect(
      await within(tabpanel).findByRole("heading", { name: "文档摄取与防泄漏切块" }),
    ).toBeVisible();
    const maxCharsInput = within(tabpanel).getByLabelText(
      "单块最大字符数（max_chars）",
    ) as HTMLInputElement;
    expect(maxCharsInput.value).toBe("1500");

    fireEvent.change(maxCharsInput, { target: { value: "2400" } });
    expect(maxCharsInput.value).toBe("2400");

    rerender(<AdvancedLabsPanel name="proj-b" token="tok-123" />);
    const nextPanel = screen.getByRole("tabpanel", { name: "文档造数" });
    expect(
      await within(nextPanel).findByRole("heading", { name: "文档摄取与防泄漏切块" }),
    ).toBeVisible();
    const resetInput = within(nextPanel).getByLabelText(
      "单块最大字符数（max_chars）",
    ) as HTMLInputElement;
    expect(resetInput).not.toBe(maxCharsInput);
    expect(resetInput.value).toBe("1500");
    expect(fetchSpy).not.toHaveBeenCalled();
  });

  it("supports roving tabIndex and ArrowRight / ArrowLeft / Home / End keyboard navigation", async () => {
    const fetchSpy = vi.fn(async () => new Response("{}", { status: 200 }));
    vi.stubGlobal("fetch", fetchSpy);

    render(<AdvancedLabsPanel name="demo-proj" token="tok-123" />);
    fireEvent.click(screen.getByRole("button", { name: "展开实验室" }));

    const tablist = screen.getByRole("tablist", { name: "进阶实验室功能页签" });
    const tabs = within(tablist).getAllByRole("tab");
    const firstTab = tabs[0]!;
    const secondTab = tabs[1]!;
    const secondLastTab = tabs[tabs.length - 2]!;
    const lastTab = tabs[tabs.length - 1]!;

    expect(firstTab).toHaveAttribute("tabIndex", "0");
    expect(secondTab).toHaveAttribute("tabIndex", "-1");
    firstTab.focus();
    expect(firstTab).toHaveFocus();

    fireEvent.keyDown(firstTab, { key: "ArrowRight" });
    expect(secondTab).toHaveAttribute("aria-selected", "true");
    expect(secondTab).toHaveAttribute("tabIndex", "0");
    expect(secondTab).toHaveFocus();
    expect(firstTab).toHaveAttribute("aria-selected", "false");
    expect(firstTab).toHaveAttribute("tabIndex", "-1");
    expect(
      await within(screen.getByRole("tabpanel", { name: "Trace 导入" })).findByRole("heading", {
        name: "生产 Trace 解析与导入",
      }),
    ).toBeVisible();

    fireEvent.keyDown(secondTab, { key: "End" });
    expect(lastTab).toHaveAttribute("aria-selected", "true");
    expect(lastTab).toHaveFocus();
    expect(
      await within(screen.getByRole("tabpanel", { name: "云卡 FinOps" })).findByRole("heading", {
        name: "云 GPU FinOps 管控",
      }),
    ).toBeVisible();

    fireEvent.keyDown(lastTab, { key: "ArrowLeft" });
    expect(secondLastTab).toHaveAttribute("aria-selected", "true");
    expect(secondLastTab).toHaveFocus();
    expect(
      await within(screen.getByRole("tabpanel", { name: "RFT 评分器" })).findByRole("heading", {
        name: "RFT 声明式评分器试算",
      }),
    ).toBeVisible();

    fireEvent.keyDown(secondLastTab, { key: "ArrowRight" });
    expect(lastTab).toHaveAttribute("aria-selected", "true");
    expect(lastTab).toHaveFocus();

    // Wrap around from last tab to first tab via ArrowRight, and back via ArrowLeft.
    fireEvent.keyDown(lastTab, { key: "ArrowRight" });
    expect(firstTab).toHaveAttribute("aria-selected", "true");
    expect(firstTab).toHaveFocus();

    fireEvent.keyDown(firstTab, { key: "ArrowLeft" });
    expect(lastTab).toHaveAttribute("aria-selected", "true");
    expect(lastTab).toHaveFocus();

    fireEvent.keyDown(lastTab, { key: "Home" });
    expect(firstTab).toHaveAttribute("aria-selected", "true");
    expect(firstTab).toHaveFocus();
    expect(fetchSpy).not.toHaveBeenCalled();
  });
});
