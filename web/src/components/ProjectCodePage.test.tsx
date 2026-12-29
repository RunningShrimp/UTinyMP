import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ProjectCodePage } from "./ProjectCodePage";

type RecordedRequest = {
  method: string;
  url: string;
  headers: Headers;
  body: string | null;
};

type FileFixture = {
  path: string;
  state: "generated_clean" | "generated_modified" | "spec_ahead" | "diverged" | "user_added" | null;
  editable: boolean;
  content: string;
  rendered: string | null;
};

type DriftFixture = {
  file: string;
  pointer: string;
  key: string;
  spec_value: unknown;
  code_value: unknown;
};

type FileTreeFixture = {
  project: string;
  files: Array<{
    path: string;
    state: FileFixture["state"];
    adopted: boolean;
    editable: boolean;
  }>;
  user_added: string[];
  user_added_total: number;
  ftflow_new: string[];
  adopted: string[];
};

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json" },
  });
}

function buildProjectDetail(name = "demo"): Record<string, unknown> {
  return {
    name,
    valid: true,
    errors: [],
    actions: [],
    spec: {
      apiVersion: "ftflow/v1",
      metadata: { name, version: "0.1.0", goal: "客服微调" },
      model: { id: "Qwen/Qwen2.5-0.5B" },
      training: {
        steps: [{ task: "sft", method: "lora", backend: "llamafactory" }],
        hyperparameters: { epochs: 3, lr: 0.0002 },
        backend_options: { cutoff_len: 2048 },
      },
      data: { pipeline: [] },
      evaluation: { metrics: ["char_f1", "exact_match"] },
      task: {
        brief: {
          background: "电商售后问答",
          goal: "提升回复准确率",
          non_goals: ["不处理退款打款"],
          acceptance: [{ criterion: "F1 >= 0.8", how_to_verify: "ftflow eval" }],
        },
      },
    },
  };
}

function buildFileTree(overrides?: Partial<FileTreeFixture>): FileTreeFixture {
  return {
    project: "demo",
    files: [
      { path: "train/train.py", state: "generated_modified", adopted: false, editable: true },
      { path: "train/recipe.yaml", state: "generated_clean", adopted: false, editable: false },
    ],
    user_added: ["notes.md"],
    user_added_total: 1,
    ftflow_new: [],
    adopted: [],
    ...overrides,
  };
}

function buildDriftReport(drifts: DriftFixture[] = []): Record<string, unknown> {
  return {
    project: "demo",
    count: drifts.length,
    drifts,
  };
}

function requestUrl(input: RequestInfo | URL): string {
  if (typeof input === "string") return input;
  if (input instanceof URL) return input.pathname + input.search;
  return input.url;
}

function requestBody(init?: RequestInit): string | null {
  return typeof init?.body === "string" ? init.body : null;
}

function installFetchRouter(
  handler: (req: RecordedRequest) => Response | Promise<Response>,
): RecordedRequest[] {
  const recorded: RecordedRequest[] = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
      const req: RecordedRequest = {
        method: (init?.method ?? "GET").toUpperCase(),
        url: requestUrl(input),
        headers: new Headers(init?.headers),
        body: requestBody(init),
      };
      recorded.push(req);
      return handler(req);
    }),
  );
  return recorded;
}

afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("ProjectCodePage", () => {
  it("loads project file tree, read-only config summary, and displays selected file content", async () => {
    const files: Record<string, FileFixture> = {
      "train/train.py": {
        path: "train/train.py",
        state: "generated_modified",
        editable: true,
        content: "epochs = 3\nprint('train')\n",
        rendered: null,
      },
      "notes.md": {
        path: "notes.md",
        state: "user_added",
        editable: false,
        content: "# local notes\n",
        rendered: null,
      },
    };
    const recorded = installFetchRouter((req) => {
      if (req.method === "GET" && req.url === "/api/projects/demo/files") {
        return jsonResponse(buildFileTree());
      }
      if (req.method === "GET" && req.url === "/api/projects/demo/drift") {
        return jsonResponse(buildDriftReport());
      }
      if (req.method === "GET" && req.url === "/api/projects/demo") {
        return jsonResponse(buildProjectDetail());
      }
      if (req.method === "GET" && req.url === "/api/projects/demo/files/train/train.py") {
        return jsonResponse({ project: "demo", ...files["train/train.py"] });
      }
      if (req.method === "GET" && req.url === "/api/projects/demo/files/notes.md") {
        return jsonResponse({ project: "demo", ...files["notes.md"] });
      }
      throw new Error(`Unexpected request: ${req.method} ${req.url}`);
    });

    render(<ProjectCodePage token="tok-1" name="demo" />);

    await waitFor(() => {
      expect(screen.getByText("train/train.py")).toBeInTheDocument();
    });
    expect(screen.getByText("手改")).toBeInTheDocument();
    expect(screen.getByText("clean")).toBeInTheDocument();
    expect(screen.getByText("用户新增")).toBeInTheDocument();
    expect(screen.getByText("一致，无漂移。")).toBeInTheDocument();
    expect(screen.getByText("Qwen/Qwen2.5-0.5B")).toBeInTheDocument();
    expect(screen.getByText("epochs=3 · lr=0.0002")).toBeInTheDocument();
    expect(screen.getByText("2048")).toBeInTheDocument();
    expect(screen.getByText("char_f1")).toBeInTheDocument();
    expect(recorded.every((req) => req.headers.get("Authorization") === "Bearer tok-1")).toBe(true);

    fireEvent.click(screen.getByRole("button", { name: /train\/train\.py/ }));
    await waitFor(() => {
      expect(screen.getByText(/print\('train'\)/)).toBeInTheDocument();
    });
    expect(screen.getByRole("button", { name: "编辑" })).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /notes\.md/ }));
    await waitFor(() => {
      expect(screen.getByText("# local notes")).toBeInTheDocument();
    });
    expect(screen.queryByRole("button", { name: "编辑" })).not.toBeInTheDocument();
    expect(screen.getByText(/只读（白名单外）/)).toBeInTheDocument();
  });

  it("renders unified diff when a selected file has a .ftflow-new sidecar", async () => {
    installFetchRouter((req) => {
      if (req.method === "GET" && req.url === "/api/projects/demo/files") {
        return jsonResponse(buildFileTree({ ftflow_new: ["train/train.py"] }));
      }
      if (req.method === "GET" && req.url === "/api/projects/demo/drift") {
        return jsonResponse(buildDriftReport());
      }
      if (req.method === "GET" && req.url === "/api/projects/demo") {
        return jsonResponse(buildProjectDetail());
      }
      if (req.method === "GET" && req.url === "/api/projects/demo/files/train/train.py") {
        return jsonResponse({
          project: "demo",
          path: "train/train.py",
          state: "diverged",
          editable: true,
          content: "epochs = 3\nmodel = 'qwen'\n",
          rendered: null,
        });
      }
      if (req.method === "GET" && req.url === "/api/projects/demo/files/train/train.py.ftflow-new") {
        return jsonResponse({
          project: "demo",
          path: "train/train.py.ftflow-new",
          state: "user_added",
          editable: false,
          content: "epochs = 5\nmodel = 'qwen'\n",
          rendered: null,
        });
      }
      throw new Error(`Unexpected request: ${req.method} ${req.url}`);
    });

    render(<ProjectCodePage token="tok-1" name="demo" />);
    await waitFor(() => {
      expect(screen.getByText("train/train.py.ftflow-new")).toBeInTheDocument();
    });
    expect(screen.getByText("暂存")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /^train\/train\.py(?!\.ftflow-new)/ }));
    await waitFor(() => {
      expect(screen.getByText(/有 \.ftflow-new 暂存（下方 diff）/)).toBeInTheDocument();
    });
    expect(screen.getByText(/--- train\/train\.py（磁盘）/)).toBeInTheDocument();
    expect(screen.getByText(/\+\+\+ train\/train\.py\.ftflow-new（新渲染）/)).toBeInTheDocument();
    expect(screen.getByText("-epochs = 3")).toBeInTheDocument();
    expect(screen.getByText("+epochs = 5")).toBeInTheDocument();
  });

  it("tracks dirty edits in EditConfirmCard and saves via POST /files/{path}", async () => {
    let diskContent = "epochs = 3\n";
    const recorded = installFetchRouter((req) => {
      if (req.method === "GET" && req.url === "/api/projects/demo/files") {
        return jsonResponse(buildFileTree());
      }
      if (req.method === "GET" && req.url === "/api/projects/demo/drift") {
        return jsonResponse(buildDriftReport());
      }
      if (req.method === "GET" && req.url === "/api/projects/demo") {
        return jsonResponse(buildProjectDetail());
      }
      if (req.method === "GET" && req.url === "/api/projects/demo/files/train/train.py") {
        return jsonResponse({
          project: "demo",
          path: "train/train.py",
          state: "generated_modified",
          editable: true,
          content: diskContent,
          rendered: null,
        });
      }
      if (req.method === "POST" && req.url === "/api/projects/demo/files/train/train.py") {
        const payload = JSON.parse(req.body ?? "{}") as { content: string };
        diskContent = payload.content;
        return jsonResponse({
          edit_id: "ed-1",
          file: "train/train.py",
          applied: true,
          rolled_back: false,
          commit: "abc1234",
          verify_report: "reports/verify.json",
        });
      }
      throw new Error(`Unexpected request: ${req.method} ${req.url}`);
    });

    render(<ProjectCodePage token="tok-1" name="demo" />);
    await waitFor(() => {
      expect(screen.getByText("train/train.py")).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: /train\/train\.py/ }));
    await waitFor(() => {
      expect(screen.getByRole("button", { name: "编辑" })).toBeInTheDocument();
    });
    fireEvent.click(screen.getByRole("button", { name: "编辑" }));

    const saveButton = screen.getByRole("button", { name: "确认并校验保存" });
    expect(saveButton).toBeDisabled();

    const editor = screen.getByRole("textbox");
    fireEvent.change(editor, { target: { value: "epochs = 5\n" } });
    expect(saveButton).toBeEnabled();

    fireEvent.click(saveButton);
    await waitFor(() => {
      expect(screen.getByText(/verify PASS · 已提交 abc1234/)).toBeInTheDocument();
    });
    expect(screen.getByText(/reports\/verify\.json/)).toBeInTheDocument();

    const saveCall = recorded.find(
      (req) => req.method === "POST" && req.url === "/api/projects/demo/files/train/train.py",
    );
    expect(saveCall).toBeDefined();
    expect(saveCall?.headers.get("Authorization")).toBe("Bearer tok-1");
    expect(saveCall?.headers.get("Idempotency-Key")).toBeTruthy();
    expect(JSON.parse(saveCall?.body ?? "{}")).toEqual({ content: "epochs = 5\n" });

    fireEvent.click(screen.getByRole("button", { name: "拒绝" }));
    expect(screen.queryByRole("heading", { name: /确认修改/ })).not.toBeInTheDocument();
  });

  it("opens inline alertdialog on accept_new regeneration and honors cancel vs confirm", async () => {
    const confirmSpy = vi.spyOn(window, "confirm");
    let hasStaged = false;
    const recorded = installFetchRouter((req) => {
      if (req.method === "GET" && req.url === "/api/projects/demo/files") {
        return jsonResponse(buildFileTree({ ftflow_new: hasStaged ? ["train/train.py"] : [] }));
      }
      if (req.method === "GET" && req.url === "/api/projects/demo/drift") {
        return jsonResponse(buildDriftReport());
      }
      if (req.method === "GET" && req.url === "/api/projects/demo") {
        return jsonResponse(buildProjectDetail());
      }
      if (req.method === "POST" && req.url === "/api/projects/demo/regenerate") {
        hasStaged = true;
        return jsonResponse({
          project: "demo",
          added: [],
          changed: [
            {
              path: "train/train.py",
              state: "diverged",
              new_ref: "train/train.py.ftflow-new",
            },
          ],
          unchanged: ["train/recipe.yaml"],
          adopted: [],
        });
      }
      if (req.method === "POST" && req.url === "/api/projects/demo/regenerate/resolve") {
        hasStaged = false;
        return jsonResponse({
          project: "demo",
          added: [],
          changed: [],
          unchanged: ["train/train.py", "train/recipe.yaml"],
          adopted: [],
        });
      }
      throw new Error(`Unexpected request: ${req.method} ${req.url}`);
    });

    render(<ProjectCodePage token="tok-1" name="demo" />);
    await waitFor(() => {
      expect(screen.getByText("train/train.py")).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: "再生成（出 diff）" }));
    await waitFor(() => {
      expect(screen.getByRole("button", { name: "采纳新渲染" })).toBeInTheDocument();
    });
    expect(screen.getByText(/1 个文件有差异，已写 \.ftflow-new，未覆盖原文件。/)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "采纳新渲染" }));
    const dialog = screen.getByRole("alertdialog", { name: "确认覆盖手改" });
    expect(within(dialog).getByText(/接受 train\/train\.py 的新渲染/)).toBeInTheDocument();
    expect(confirmSpy).not.toHaveBeenCalled();
    expect(
      recorded.filter((req) => req.url === "/api/projects/demo/regenerate/resolve"),
    ).toHaveLength(0);

    fireEvent.click(within(dialog).getByRole("button", { name: "取消" }));
    expect(screen.queryByRole("alertdialog")).not.toBeInTheDocument();
    expect(
      recorded.filter((req) => req.url === "/api/projects/demo/regenerate/resolve"),
    ).toHaveLength(0);

    fireEvent.click(screen.getByRole("button", { name: "采纳新渲染" }));
    const reopened = screen.getByRole("alertdialog", { name: "确认覆盖手改" });
    fireEvent.click(within(reopened).getByRole("button", { name: "确认覆盖" }));

    await waitFor(() => {
      expect(
        screen.getByText("已覆盖 train/train.py 并更新基线（手改丢弃）。"),
      ).toBeInTheDocument();
    });
    expect(confirmSpy).not.toHaveBeenCalled();
    const resolveCall = recorded.find(
      (req) => req.method === "POST" && req.url === "/api/projects/demo/regenerate/resolve",
    );
    expect(JSON.parse(resolveCall?.body ?? "{}")).toEqual({
      resolutions: { "train/train.py": "accept_new" },
      confirmed: true,
    });
  });

  it("requires inline alertdialog for drift spec_wins and calls onSpecChanged after resolve", async () => {
    const confirmSpy = vi.spyOn(window, "confirm");
    const onSpecChanged = vi.fn();
    let drifts: DriftFixture[] = [
      {
        file: "train/recipe.yaml",
        pointer: "/training/hyperparameters/epochs",
        key: "epochs",
        spec_value: 3,
        code_value: 5,
      },
    ];
    const recorded = installFetchRouter((req) => {
      if (req.method === "GET" && req.url === "/api/projects/demo/files") {
        return jsonResponse(buildFileTree());
      }
      if (req.method === "GET" && req.url === "/api/projects/demo/drift") {
        return jsonResponse(buildDriftReport(drifts));
      }
      if (req.method === "GET" && req.url === "/api/projects/demo") {
        return jsonResponse(buildProjectDetail());
      }
      if (req.method === "POST" && req.url === "/api/projects/demo/drift/resolve") {
        drifts = [];
        return jsonResponse({
          project: "demo",
          action: "spec_wins",
          edit_id: "ed-drift-1",
          verify_passed: true,
          rolled_back: false,
          commit: "def5678",
          verify_report: "reports/verify.json",
          written: ["train/recipe.yaml"],
          patched: [],
          unmigrated: [],
          overwritten: ["train/recipe.yaml"],
          added: [],
          dropped_edits: [],
        });
      }
      throw new Error(`Unexpected request: ${req.method} ${req.url}`);
    });

    render(<ProjectCodePage token="tok-1" name="demo" onSpecChanged={onSpecChanged} />);
    await waitFor(() => {
      expect(screen.getByText("/training/hyperparameters/epochs")).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: "按 Spec 再生成（spec_wins，丢弃手改）" }));
    const dialog = screen.getByRole("alertdialog", { name: "确认覆盖手改" });
    expect(within(dialog).getByText(/按当前 Spec 再生成/)).toBeInTheDocument();
    expect(confirmSpy).not.toHaveBeenCalled();

    fireEvent.click(within(dialog).getByRole("button", { name: "取消" }));
    expect(screen.queryByRole("alertdialog")).not.toBeInTheDocument();
    expect(onSpecChanged).not.toHaveBeenCalled();

    fireEvent.click(screen.getByRole("button", { name: "按 Spec 再生成（spec_wins，丢弃手改）" }));
    fireEvent.click(
      within(screen.getByRole("alertdialog", { name: "确认覆盖手改" })).getByRole("button", {
        name: "确认覆盖",
      }),
    );

    await waitFor(() => {
      expect(screen.getByText("已按 Spec 再生成：train/recipe.yaml")).toBeInTheDocument();
    });
    expect(onSpecChanged).toHaveBeenCalledTimes(1);
    expect(screen.getByText("一致，无漂移。")).toBeInTheDocument();
    expect(confirmSpy).not.toHaveBeenCalled();
    const resolveCall = recorded.find(
      (req) => req.method === "POST" && req.url === "/api/projects/demo/drift/resolve",
    );
    expect(JSON.parse(resolveCall?.body ?? "{}")).toEqual({ action: "spec_wins" });
  });

  it("displays API errors cleanly and recovers on retry for load and drift conflict failures", async () => {
    let failLoad = true;
    installFetchRouter((req) => {
      if (failLoad && req.url === "/api/projects/demo/files") {
        return jsonResponse(
          { status: 500, detail: "磁盘读取失败", hint: "请检查目录权限" },
          500,
        );
      }
      if (req.method === "GET" && req.url === "/api/projects/demo/files") {
        return jsonResponse(buildFileTree());
      }
      if (req.method === "GET" && req.url === "/api/projects/demo/drift") {
        return jsonResponse(
          buildDriftReport([
            {
              file: "train/recipe.yaml",
              pointer: "/training/hyperparameters/epochs",
              key: "epochs",
              spec_value: 3,
              code_value: 6,
            },
          ]),
        );
      }
      if (req.method === "GET" && req.url === "/api/projects/demo") {
        return jsonResponse(buildProjectDetail());
      }
      if (req.method === "POST" && req.url === "/api/projects/demo/drift/resolve") {
        return jsonResponse(
          { status: 409, detail: "存在并发修改", hint: "请刷新后重试" },
          409,
        );
      }
      throw new Error(`Unexpected request: ${req.method} ${req.url}`);
    });

    render(<ProjectCodePage token="tok-1" name="demo" />);
    await waitFor(() => {
      expect(screen.getByText(/500 磁盘读取失败/)).toBeInTheDocument();
    });
    expect(screen.getByText(/提示：请检查目录权限/)).toBeInTheDocument();
    expect(
      screen.getByText("读取工程配置失败，请检查控制面连接或稍后重试。"),
    ).toBeInTheDocument();

    failLoad = false;
    fireEvent.click(screen.getByRole("button", { name: "刷新" }));
    await waitFor(() => {
      expect(screen.getByText("/training/hyperparameters/epochs")).toBeInTheDocument();
    });
    expect(screen.queryByText(/500 磁盘读取失败/)).not.toBeInTheDocument();

    const codeWinsButton = screen.getByRole("button", { name: "手改进 Spec（code_wins）" });
    fireEvent.click(codeWinsButton);
    await waitFor(() => {
      expect(screen.getByText(/409 存在并发修改/)).toBeInTheDocument();
    });
    expect(screen.getByText(/提示：请刷新后重试/)).toBeInTheDocument();
    expect(codeWinsButton).toBeEnabled();
  });
});
