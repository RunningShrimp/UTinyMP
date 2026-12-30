import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import {
  MAX_SOURCE_LINES,
  MAX_TS_LINES,
  SOURCE_LINE_ALLOWLIST,
  TS_LINE_ALLOWLIST,
  checkHygiene,
  countLines,
} from "./check_hygiene.mjs";

const scriptPath = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "check_hygiene.mjs");

function makeLines(count, { eol = "\n", trailingNewline = true } = {}) {
  const body = Array.from({ length: count }, (_, i) => `export const v${i} = ${i};`).join(eol);
  return trailingNewline ? `${body}${eol}` : body;
}

function writeRel(root, rel, content) {
  const full = path.join(root, rel);
  fs.mkdirSync(path.dirname(full), { recursive: true });
  fs.writeFileSync(full, content, "utf8");
  return full;
}

function withTempDir(fn) {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "ftflow-hygiene-"));
  try {
    fn(tmp);
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
}

test("real repo passes checkHygiene with MAX_TS_LINES = MAX_SOURCE_LINES = 1000 and exact allowlist", () => {
  assert.equal(MAX_TS_LINES, 1000);
  assert.equal(MAX_SOURCE_LINES, 1000);
  assert.equal(SOURCE_LINE_ALLOWLIST, TS_LINE_ALLOWLIST);
  assert.equal(TS_LINE_ALLOWLIST.has("lib/api.generated.ts"), true);
  assert.equal(TS_LINE_ALLOWLIST.size, 1);
  const { failures } = checkHygiene();
  assert.deepEqual(failures, []);
});

test("countLines handles empty, trailing newline, CRLF, and 999/1000 boundaries", () => {
  assert.equal(countLines(""), 0);
  assert.equal(countLines("a\n"), 1);
  assert.equal(countLines("a"), 1);
  assert.equal(countLines(makeLines(999, { eol: "\n", trailingNewline: true })), 999);
  assert.equal(countLines(makeLines(1000, { eol: "\n", trailingNewline: true })), 1000);
  assert.equal(countLines(makeLines(1000, { eol: "\n", trailingNewline: false })), 1000);
  assert.equal(countLines(makeLines(999, { eol: "\r\n", trailingNewline: true })), 999);
  assert.equal(countLines(makeLines(1000, { eol: "\r\n", trailingNewline: true })), 1000);
  assert.equal(countLines(makeLines(1000, { eol: "\r\n", trailingNewline: false })), 1000);
});

function makeCssLines(count, { trailingNewline = true } = {}) {
  const body = Array.from({ length: count }, (_, i) => `.c${i}{}`).join("\n");
  return trailingNewline ? `${body}\n` : body;
}

test("synthetic srcDir enforces < 1000 lines on source, tests, and CSS; exempts only exact allowlist", () => {
  withTempDir((tmp) => {
    const srcDir = path.join(tmp, "src");
    writeRel(srcDir, "ok.ts", makeLines(999));
    writeRel(srcDir, "lib/api.generated.ts", makeLines(1500));
    writeRel(srcDir, "styles/ok.css", makeCssLines(999));
    writeRel(srcDir, "test/ok.test.ts", "const x: any = 1;\n");

    const clean = checkHygiene({ webRoot: tmp, srcDir, indexHtml: null });
    assert.deepEqual(clean.failures, []);

    writeRel(srcDir, "over.ts", makeLines(1000));
    writeRel(srcDir, "components/MyComp.test.tsx", makeLines(1000));
    writeRel(srcDir, "test/helper.ts", makeLines(1000));
    writeRel(srcDir, "__tests__/case.ts", makeLines(1000));
    writeRel(srcDir, "components/api.generated.ts", makeLines(1000));
    writeRel(srcDir, "styles/big.css", makeCssLines(1000, { trailingNewline: true }));
    writeRel(srcDir, "styles/big_no_nl.css", makeCssLines(1000, { trailingNewline: false }));
    writeRel(srcDir, "bad_any.ts", "export const x: any = 1;\n");

    const { failures } = checkHygiene({ webRoot: tmp, srcDir, indexHtml: null });
    const expectedLineFailures = [
      "over.ts: 1000 lines (>= 1000)",
      "components/MyComp.test.tsx: 1000 lines (>= 1000)",
      "test/helper.ts: 1000 lines (>= 1000)",
      "__tests__/case.ts: 1000 lines (>= 1000)",
      "components/api.generated.ts: 1000 lines (>= 1000)",
      "styles/big.css: 1000 lines (>= 1000)",
      "styles/big_no_nl.css: 1000 lines (>= 1000)",
    ];
    for (const needle of expectedLineFailures) {
      assert.ok(
        failures.some((msg) => msg.includes("[max-lines]") && msg.includes(needle)),
        `Expected [max-lines] failure containing "${needle}", got:\n${failures.join("\n")}`,
      );
    }
    assert.ok(
      failures.some((msg) => msg.includes("[TS : any]") && msg.includes("bad_any.ts")),
      `Expected [TS : any] failure for bad_any.ts, got:\n${failures.join("\n")}`,
    );
    assert.ok(
      !failures.some((msg) => msg.includes("lib/api.generated.ts")),
      "lib/api.generated.ts should remain allowlisted",
    );
    assert.ok(
      !failures.some((msg) => msg.includes("styles/ok.css")),
      "999-line styles/ok.css should pass",
    );
    assert.ok(
      !failures.some((msg) => msg.includes("ok.ts")),
      "999-line ok.ts should pass",
    );
    assert.ok(
      !failures.some((msg) => msg.includes("test/ok.test.ts")),
      "test/ok.test.ts should remain exempt from TS : any rule",
    );
  });
});

test("CLI respects FTFLOW_WEB_HYGIENE_SRC_DIR and reports exit 0 / exit 1 with [max-lines]", () => {
  withTempDir((tmp) => {
    const srcDir = path.join(tmp, "src");
    writeRel(srcDir, "fine.ts", makeLines(999));

    const passRun = spawnSync(process.execPath, [scriptPath], {
      env: { ...process.env, FTFLOW_WEB_HYGIENE_SRC_DIR: srcDir },
      encoding: "utf8",
    });
    assert.equal(passRun.status, 0, passRun.stderr);
    assert.match(passRun.stdout, /Hygiene check passed\./);

    writeRel(srcDir, "too_big.tsx", makeLines(1000));
    const failRun = spawnSync(process.execPath, [scriptPath], {
      env: { ...process.env, FTFLOW_WEB_HYGIENE_SRC_DIR: srcDir },
      encoding: "utf8",
    });
    assert.equal(failRun.status, 1);
    assert.match(failRun.stderr, /\[max-lines\]/);
    assert.match(failRun.stderr, /too_big\.tsx: 1000 lines \(>= 1000\)/);

    writeRel(srcDir, "styles/too_big.css", makeCssLines(1000));
    const cssFailRun = spawnSync(process.execPath, [scriptPath], {
      env: { ...process.env, FTFLOW_WEB_HYGIENE_SRC_DIR: srcDir },
      encoding: "utf8",
    });
    assert.equal(cssFailRun.status, 1);
    assert.match(cssFailRun.stderr, /\[max-lines\] styles\/too_big\.css: 1000 lines \(>= 1000\)/);
  });
});

test("missing or non-directory srcDir fails with [missing-dir] in API and CLI", () => {
  withTempDir((tmp) => {
    const missingDir = path.join(tmp, "does-not-exist");
    const apiMissing = checkHygiene({ webRoot: tmp, srcDir: missingDir, indexHtml: null });
    assert.equal(apiMissing.failures.length, 1);
    assert.match(apiMissing.failures[0], /\[missing-dir\]/);
    assert.ok(apiMissing.failures[0].includes(missingDir));

    const fileAsDir = writeRel(tmp, "not-a-dir", "plain text\n");
    const apiFile = checkHygiene({ webRoot: tmp, srcDir: fileAsDir, indexHtml: null });
    assert.equal(apiFile.failures.length, 1);
    assert.match(apiFile.failures[0], /\[missing-dir\]/);

    const cliMissing = spawnSync(process.execPath, [scriptPath], {
      env: { ...process.env, FTFLOW_WEB_HYGIENE_SRC_DIR: missingDir },
      encoding: "utf8",
    });
    assert.equal(cliMissing.status, 1);
    assert.match(cliMissing.stderr, /\[missing-dir\]/);
    assert.ok(cliMissing.stderr.includes(missingDir));
  });
});

test("symlinks under srcDir (TS, CSS, external target, and dangling) fail once each with [symlink] without reading targets", () => {
  withTempDir((tmp) => {
    const srcDir = path.join(tmp, "src");
    fs.mkdirSync(srcDir, { recursive: true });
    const outsideBig = writeRel(tmp, "outside_big.ts", `${makeLines(1200)}export const bad: any = 1;\n`);
    const outsideCss = writeRel(
      tmp,
      "outside_big.css",
      `${makeCssLines(1200)}.ext{background:url(https://evil.example/x.png);}\n`,
    );
    fs.symlinkSync(outsideBig, path.join(srcDir, "linked.ts"));
    fs.symlinkSync(path.join(tmp, "nonexistent.ts"), path.join(srcDir, "dangling.ts"));
    fs.mkdirSync(path.join(srcDir, "styles"), { recursive: true });
    fs.symlinkSync(outsideCss, path.join(srcDir, "styles", "linked.css"));
    fs.mkdirSync(path.join(srcDir, "test"), { recursive: true });
    fs.symlinkSync(path.join(tmp, "missing_dir"), path.join(srcDir, "test", "linked_dir"));

    const { failures } = checkHygiene({ webRoot: tmp, srcDir, indexHtml: null });
    const linkedHits = failures.filter((msg) => msg.includes("linked.ts"));
    const linkedCssHits = failures.filter((msg) => msg.includes("styles/linked.css"));
    const danglingHits = failures.filter((msg) => msg.includes("dangling.ts"));
    const dirHits = failures.filter((msg) => msg.includes("test/linked_dir"));

    assert.equal(linkedHits.length, 1, `Expected 1 failure for linked.ts, got:\n${failures.join("\n")}`);
    assert.match(linkedHits[0], /^\[symlink\] linked\.ts: symbolic links are not allowed under src\/$/);
    assert.equal(linkedCssHits.length, 1, `Expected 1 failure for styles/linked.css, got:\n${failures.join("\n")}`);
    assert.match(linkedCssHits[0], /^\[symlink\] styles\/linked\.css: symbolic links are not allowed under src\/$/);
    assert.equal(danglingHits.length, 1, `Expected 1 failure for dangling.ts, got:\n${failures.join("\n")}`);
    assert.match(danglingHits[0], /^\[symlink\] dangling\.ts: symbolic links are not allowed under src\/$/);
    assert.equal(dirHits.length, 1, `Expected 1 failure for test/linked_dir, got:\n${failures.join("\n")}`);
    assert.match(dirHits[0], /^\[symlink\] test\/linked_dir: symbolic links are not allowed under src\/$/);
    assert.ok(
      !failures.some(
        (msg) =>
          msg.includes("[max-lines]") ||
          msg.includes("[TS : any]") ||
          msg.includes("External http(s) URL"),
      ),
    );
  });
});
