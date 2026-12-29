import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { PlaygroundPanel } from "./PlaygroundPanel";

type RecordedRequest = {
  method: string;
  url: string;
  headers: Headers;
  body: string | null;
};

type Deferred<T> = {
  promise: Promise<T>;
  resolve: (value: T) => void;
  reject: (reason: unknown) => void;
};

function createDeferred<T>(): Deferred<T> {
  let resolve!: (value: T) => void;
  let reject!: (reason: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json" },
  });
}

function buildAdapters(): Record<string, unknown> {
  return {
    adapters: [
      {
        name: "exp-001",
        exp_id: "exp-001",
        path: "artifacts/adapters/exp-001",
        has_config: true,
        created_at: "2026-12-01T00:00:00Z",
      },
      {
        name: "exp-002",
        exp_id: "exp-002",
        path: "artifacts/adapters/exp-002",
        has_config: true,
        created_at: "2026-12-02T00:00:00Z",
      },
    ],
    newest: "artifacts/adapters/exp-002",
  };
}

function stoppedStatus(): Record<string, unknown> {
  return {
    running: false,
    ready: false,
    job_id: null,
    port: null,
    model: null,
    adapter: false,
    adapter_path: null,
    device: null,
    idle_timeout_s: 0,
  };
}

function runningStatus(overrides?: Record<string, unknown>): Record<string, unknown> {
  return {
    running: true,
    ready: true,
    job_id: "pg-101",
    port: 8091,
    model: "Qwen/Qwen2.5-0.5B",
    adapter: true,
    adapter_path: "artifacts/adapters/exp-001",
    device: "cuda",
    idle_timeout_s: 900,
    ...overrides,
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

describe("PlaygroundPanel", () => {
  it("loads initial playground status and adapters and defaults to newest adapter", async () => {
    const onStatusChange = vi.fn();
    const recorded = installFetchRouter((req) => {
      if (req.method === "GET" && req.url === "/api/projects/demo/adapters") {
        return jsonResponse(buildAdapters());
      }
      if (req.method === "GET" && req.url === "/api/projects/demo/playground/status") {
        return jsonResponse(stoppedStatus());
      }
      throw new Error(`Unexpected request: ${req.method} ${req.url}`);
    });

    render(<PlaygroundPanel name="demo" token="tok-1" onStatusChange={onStatusChange} />);

    await waitFor(() => {
      expect(screen.getByText("未启动")).toBeInTheDocument();
    });
    const select = screen.getByLabelText("权重版本") as HTMLSelectElement;
    await waitFor(() => {
      expect(select.value).toBe("artifacts/adapters/exp-002");
    });
    expect(within(select).getByRole("option", { name: "exp-001" })).toBeInTheDocument();
    expect(within(select).getByRole("option", { name: "exp-002" })).toBeInTheDocument();
    expect(screen.getByLabelText(/输入业务问题/)).toBeDisabled();
    expect(screen.getByRole("button", { name: "发送并流式对比" })).toBeDisabled();
    expect(onStatusChange).toHaveBeenCalledWith(false);
    expect(recorded.every((req) => req.headers.get("Authorization") === "Bearer tok-1")).toBe(true);
  });

  it("enforces single-flight guard on idle status polling and resumes after resolution", async () => {
    vi.useFakeTimers();
    const onStatusChange = vi.fn();
    const firstIdlePoll = createDeferred<Response>();
    const secondIdlePoll = createDeferred<Response>();
    let statusCalls = 0;

    installFetchRouter((req) => {
      if (req.method === "GET" && req.url === "/api/projects/demo/adapters") {
        return jsonResponse(buildAdapters());
      }
      if (req.method === "GET" && req.url === "/api/projects/demo/playground/status") {
        statusCalls += 1;
        if (statusCalls === 1) {
          return jsonResponse(runningStatus({ idle_timeout_s: 5 }));
        }
        if (statusCalls === 2) return firstIdlePoll.promise;
        if (statusCalls === 3) return secondIdlePoll.promise;
      }
      throw new Error(`Unexpected request: ${req.method} ${req.url}`);
    });

    render(<PlaygroundPanel name="demo" token="tok-1" onStatusChange={onStatusChange} />);
    await act(async () => {
      await vi.advanceTimersByTimeAsync(0);
    });

    expect(screen.getByText("运行中")).toBeInTheDocument();
    expect(screen.getByText(/空闲自动回收/)).toBeInTheDocument();
    expect(statusCalls).toBe(1);

    await act(async () => {
      await vi.advanceTimersByTimeAsync(6000);
    });
    expect(statusCalls).toBe(1);

    await act(async () => {
      await vi.advanceTimersByTimeAsync(1000);
    });
    expect(statusCalls).toBe(2);

    // While the first idle status request is still pending, subsequent ticks must not stack polls.
    await act(async () => {
      await vi.advanceTimersByTimeAsync(3000);
    });
    expect(statusCalls).toBe(2);

    await act(async () => {
      firstIdlePoll.resolve(jsonResponse(runningStatus({ idle_timeout_s: 5 })));
      await firstIdlePoll.promise;
      await vi.advanceTimersByTimeAsync(0);
    });
    expect(screen.getByText("运行中")).toBeInTheDocument();

    // Once the in-flight poll resolves, the next tick is allowed to poll again.
    await act(async () => {
      await vi.advanceTimersByTimeAsync(1000);
    });
    expect(statusCalls).toBe(3);

    await act(async () => {
      secondIdlePoll.resolve(jsonResponse(stoppedStatus()));
      await secondIdlePoll.promise;
      await vi.advanceTimersByTimeAsync(0);
    });
    expect(screen.getByText("未启动")).toBeInTheDocument();
    expect(screen.getByText("试聊服务因长时间无请求已自动停止并释放显存。")).toBeInTheDocument();
    expect(onStatusChange).toHaveBeenLastCalledWith(false);

    await act(async () => {
      await vi.advanceTimersByTimeAsync(5000);
    });
    expect(statusCalls).toBe(3);
  });

  it("starts and stops playground service with expected requests and UI transitions", async () => {
    const onStatusChange = vi.fn();
    let isRunning = false;
    const recorded = installFetchRouter((req) => {
      if (req.method === "GET" && req.url === "/api/projects/demo/adapters") {
        return jsonResponse(buildAdapters());
      }
      if (req.method === "GET" && req.url === "/api/projects/demo/playground/status") {
        return jsonResponse(isRunning ? runningStatus() : stoppedStatus());
      }
      if (req.method === "POST" && req.url === "/api/projects/demo/playground/start") {
        isRunning = true;
        return jsonResponse({
          running: true,
          ready: true,
          job_id: "pg-101",
          port: 8091,
          adapter_path: "artifacts/adapters/exp-001",
          idle_timeout_s: 900,
          replayed: false,
          cli: "ftflow playground start",
        });
      }
      if (req.method === "POST" && req.url === "/api/projects/demo/playground/stop") {
        isRunning = false;
        return jsonResponse({
          stopped: true,
          job_id: "pg-101",
          cli: "ftflow playground stop",
        });
      }
      throw new Error(`Unexpected request: ${req.method} ${req.url}`);
    });

    render(<PlaygroundPanel name="demo" token="tok-1" onStatusChange={onStatusChange} />);
    await waitFor(() => {
      expect(screen.getByText("未启动")).toBeInTheDocument();
    });

    const select = screen.getByLabelText("权重版本");
    await waitFor(() => {
      expect((select as HTMLSelectElement).value).toBe("artifacts/adapters/exp-002");
    });
    fireEvent.change(select, { target: { value: "artifacts/adapters/exp-001" } });

    fireEvent.click(screen.getByRole("button", { name: "启动在线试聊" }));
    await waitFor(() => {
      expect(screen.getByText("运行中")).toBeInTheDocument();
    });
    expect(screen.getByText("在线试聊服务已启动（pg-101）")).toBeInTheDocument();
    expect(screen.getByText("Qwen/Qwen2.5-0.5B")).toBeInTheDocument();
    expect(screen.getByText(/已加载（artifacts\/adapters\/exp-001）/)).toBeInTheDocument();
    expect(screen.getByLabelText(/输入业务问题/)).toBeEnabled();
    expect(onStatusChange).toHaveBeenCalledWith(true);

    const startCall = recorded.find(
      (req) => req.method === "POST" && req.url === "/api/projects/demo/playground/start",
    );
    expect(startCall?.headers.get("Idempotency-Key")).toBeTruthy();
    expect(JSON.parse(startCall?.body ?? "{}")).toEqual({
      adapter: "artifacts/adapters/exp-001",
      idle_timeout_s: 900,
    });

    fireEvent.click(screen.getByRole("button", { name: "停止试聊释放显存" }));
    await waitFor(() => {
      expect(screen.getByText("未启动")).toBeInTheDocument();
    });
    expect(screen.getByText("在线试聊服务已停止，显存已释放。")).toBeInTheDocument();
    expect(screen.getByLabelText(/输入业务问题/)).toBeDisabled();
    expect(onStatusChange).toHaveBeenLastCalledWith(false);

    const stopCall = recorded.find(
      (req) => req.method === "POST" && req.url === "/api/projects/demo/playground/stop",
    );
    expect(stopCall?.headers.get("Idempotency-Key")).toBeTruthy();
    expect(JSON.parse(stopCall?.body ?? "{}")).toEqual({});
  });

  it("shows adapter mismatch conflict alert and switches adapters on confirmation", async () => {
    let mismatchOnce = true;
    let isRunning = false;
    const recorded = installFetchRouter((req) => {
      if (req.method === "GET" && req.url === "/api/projects/demo/adapters") {
        return jsonResponse(buildAdapters());
      }
      if (req.method === "GET" && req.url === "/api/projects/demo/playground/status") {
        return jsonResponse(
          isRunning
            ? runningStatus({ adapter_path: "artifacts/adapters/exp-002" })
            : stoppedStatus(),
        );
      }
      if (req.method === "POST" && req.url === "/api/projects/demo/playground/start") {
        if (mismatchOnce) {
          mismatchOnce = false;
          return jsonResponse(
            {
              status: 409,
              detail: "当前权重版本不同",
              current_adapter: "artifacts/adapters/exp-001",
              requested_adapter: "artifacts/adapters/exp-002",
              job_id: "pg-99",
            },
            409,
          );
        }
        isRunning = true;
        return jsonResponse({
          running: true,
          ready: true,
          job_id: "pg-102",
          port: 8092,
          adapter_path: "artifacts/adapters/exp-002",
          idle_timeout_s: 900,
          replayed: false,
          cli: "ftflow playground start",
        });
      }
      if (req.method === "POST" && req.url === "/api/projects/demo/playground/stop") {
        isRunning = false;
        return jsonResponse({ stopped: true, job_id: "pg-99", cli: "ftflow playground stop" });
      }
      throw new Error(`Unexpected request: ${req.method} ${req.url}`);
    });

    render(<PlaygroundPanel name="demo" token="tok-1" />);
    await waitFor(() => {
      expect(screen.getByText("未启动")).toBeInTheDocument();
    });
    await waitFor(() => {
      expect((screen.getByLabelText("权重版本") as HTMLSelectElement).value).toBe(
        "artifacts/adapters/exp-002",
      );
    });

    fireEvent.click(screen.getByRole("button", { name: "启动在线试聊" }));
    const alert = await screen.findByRole("alert");
    expect(within(alert).getByText(/artifacts\/adapters\/exp-001/)).toBeInTheDocument();
    expect(within(alert).getByText(/artifacts\/adapters\/exp-002/)).toBeInTheDocument();
    expect(within(alert).getByText(/当前权重版本不同/)).toBeInTheDocument();

    fireEvent.click(within(alert).getByRole("button", { name: "取消" }));
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(
      recorded.filter((req) => req.url === "/api/projects/demo/playground/stop"),
    ).toHaveLength(0);

    mismatchOnce = true;
    fireEvent.click(screen.getByRole("button", { name: "启动在线试聊" }));
    const reopenedAlert = await screen.findByRole("alert");
    fireEvent.click(within(reopenedAlert).getByRole("button", { name: "停止并切换到目标版本" }));

    await waitFor(() => {
      expect(screen.getByText("运行中")).toBeInTheDocument();
    });
    expect(screen.getByText("在线试聊服务已启动（pg-102）")).toBeInTheDocument();
    const mutationCalls = recorded
      .filter((req) => req.method === "POST")
      .map((req) => req.url);
    expect(mutationCalls).toEqual([
      "/api/projects/demo/playground/start",
      "/api/projects/demo/playground/start",
      "/api/projects/demo/playground/stop",
      "/api/projects/demo/playground/start",
    ]);
  });

  it("displays blocking job 409/17 conflict with log action and generic status errors cleanly", async () => {
    const onOpenLog = vi.fn();
    let failRefresh = false;

    installFetchRouter((req) => {
      if (req.method === "GET" && req.url === "/api/projects/demo/adapters") {
        return jsonResponse(buildAdapters());
      }
      if (req.method === "GET" && req.url === "/api/projects/demo/playground/status") {
        if (failRefresh) {
          return jsonResponse({ status: 500, detail: "状态查询失败" }, 500);
        }
        return jsonResponse(stoppedStatus());
      }
      if (req.method === "POST" && req.url === "/api/projects/demo/playground/start") {
        return jsonResponse(
          {
            status: 409,
            code: 17,
            detail: "GPU 正在训练",
            hint: "等待 train-9 完成",
            blocking_job: {
              id: "train-9",
              kind: "train",
              status: "running",
              project: "demo",
            },
          },
          409,
        );
      }
      throw new Error(`Unexpected request: ${req.method} ${req.url}`);
    });

    render(<PlaygroundPanel name="demo" token="tok-1" onOpenLog={onOpenLog} />);
    await waitFor(() => {
      expect(screen.getByText("未启动")).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: "启动在线试聊" }));
    await waitFor(() => {
      expect(
        screen.getByText(/当前有训练或评测任务正在占用 GPU\/工程锁（码 17）/),
      ).toBeInTheDocument();
    });
    expect(screen.getByText(/提示：等待 train-9 完成/)).toBeInTheDocument();
    expect(screen.getByText("train-9")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "查看阻塞任务日志" }));
    expect(onOpenLog).toHaveBeenCalledWith("train-9");

    failRefresh = true;
    fireEvent.click(screen.getByRole("button", { name: "刷新状态" }));
    await waitFor(() => {
      expect(screen.getByText("500 状态查询失败")).toBeInTheDocument();
    });
    expect(screen.getByText("未启动")).toBeInTheDocument();
  });
});
