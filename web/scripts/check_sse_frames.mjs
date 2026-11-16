// SSE error/note 帧自检：node web/scripts/check_sse_frames.mjs。
// handleFrame 未导出，通过导出的 streamJobLogs + mock fetch 驱动它（不改前端源码）。
import assert from "node:assert/strict";
import { streamJobLogs } from "../src/lib/api.ts";

const frames = [
  "data: " + JSON.stringify({ type: "log", text: "hello\n" }),
  ": ping", // 注释帧：必须被跳过，不能当 JSON 解析
  "data: " + JSON.stringify({ type: "note", message: "日志被截断，从头跟随" }),
  "data: " + JSON.stringify({ type: "error", message: "disk gone" }),
  "data: " + JSON.stringify({ type: "done", status: "succeeded" }),
];
const stream = frames.join("\n\n") + "\n\n";

let requested = "";
let authorization = "";
globalThis.fetch = async (url, init) => {
  requested = String(url);
  authorization = init.headers.Authorization;
  return {
    ok: true,
    body: new ReadableStream({
      start(controller) {
        controller.enqueue(new TextEncoder().encode(stream));
        controller.close();
      },
    }),
  };
};

const seen = { text: [], done: [], error: [], note: [] };
await streamJobLogs("demo", "job-1", "tok", {
  onText: (text) => seen.text.push(text),
  onDone: (status) => seen.done.push(status),
  onError: (message) => seen.error.push(message),
  onNote: (message) => seen.note.push(message),
});

assert.equal(requested, "/api/projects/demo/jobs/job-1/logs");
assert.equal(authorization, "Bearer tok");
assert.deepEqual(seen.text, ["hello\n"]);
// 这两条是 0898a4e 补的分支：回退后 handleFrame 不认识 note/error，两个数组会为空。
assert.deepEqual(seen.note, ["日志被截断，从头跟随"]);
assert.deepEqual(seen.error, ["disk gone"]);
assert.deepEqual(seen.done, ["succeeded"]);

console.log("SSE 帧自检通过：log/note/error/done 四类帧都分发，ping 注释帧跳过");
