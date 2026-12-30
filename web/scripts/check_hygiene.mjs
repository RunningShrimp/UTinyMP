// Static frontend hygiene invariants across web/src/ (excluding api.generated.ts & tests) and web/index.html.
// Includes a permanent < 1,000-line ratchet for every .ts/.tsx/.css file under src/ (tests included),
// except exact POSIX-relative allowlisted generated files (lib/api.generated.ts).
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const thisFile = path.resolve(fileURLToPath(import.meta.url));
const defaultWebRoot = path.resolve(path.dirname(thisFile), "..");
const defaultSrcDir = path.join(defaultWebRoot, "src");
const defaultIndexHtml = path.join(defaultWebRoot, "index.html");

export const MAX_TS_LINES = 1000;
export const TS_LINE_ALLOWLIST = new Set(["lib/api.generated.ts"]);
export const MAX_SOURCE_LINES = MAX_TS_LINES;
export const SOURCE_LINE_ALLOWLIST = TS_LINE_ALLOWLIST;

const SOURCE_RULES = [
  { name: "dangerouslySetInnerHTML", re: /\bdangerouslySetInnerHTML\b/ },
  { name: "innerHTML / outerHTML", re: /\b(?:innerHTML|outerHTML)\b/ },
  { name: "new EventSource", re: /\bnew\s+EventSource\s*\(/ },
  { name: "window.confirm/alert/prompt", re: /\b(?:window\.)?(?:confirm|alert|prompt)\s*\(/ },
];
const TS_RULES = [
  { name: "TS : any", re: /:\s*any\b/ },
  { name: "TS as any", re: /\bas\s+any\b/ },
];
const EXTERNAL_URL_RULES = [{ name: "External http(s) URL in CSS/HTML", re: /https?:\/\/[^\s"'<>)]+/i }];

const stripComments = (text) =>
  text.replace(/\/\*[\s\S]*?\*\//g, "").replace(/(^|[^:])\/\/.*$/gm, "$1");

const toPosixRel = (base, file) => path.relative(base, file).split(path.sep).join("/");

export function countLines(text) {
  if (text === "") return 0;
  return text.replace(/\r?\n$/, "").split(/\r?\n/).length;
}

function walkSrc(
  dir,
  srcDir,
  skipRules = false,
  result = { allSourceFiles: [], ruleFiles: [], symlinkFailures: [] },
) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isSymbolicLink()) {
      result.symlinkFailures.push(
        `[symlink] ${toPosixRel(srcDir, full)}: symbolic links are not allowed under src/`,
      );
      continue;
    }
    if (entry.isDirectory()) {
      const nextSkipRules = skipRules || entry.name === "__tests__" || entry.name === "test";
      walkSrc(full, srcDir, nextSkipRules, result);
    } else if (entry.isFile()) {
      if (/\.(?:ts|tsx|css)$/.test(entry.name)) {
        result.allSourceFiles.push(full);
        if (!skipRules && entry.name !== "api.generated.ts" && !/\.test\.tsx?$/.test(entry.name)) {
          result.ruleFiles.push(full);
        }
      }
    }
  }
  return result;
}

function checkRules(baseRoot, file, text, rules, failures) {
  const rel = path.relative(baseRoot, file);
  text.split(/\r?\n/).forEach((line, i) => {
    for (const rule of rules) {
      if (rule.re.test(line)) failures.push(`${rel}:${i + 1} [${rule.name}] ${line.trim()}`);
    }
  });
}

export function checkHygiene({
  webRoot = defaultWebRoot,
  srcDir = path.join(webRoot, "src"),
  indexHtml = path.join(webRoot, "index.html"),
  maxTsLines = MAX_TS_LINES,
  maxLines = maxTsLines,
} = {}) {
  const failures = [];

  let srcIsDir = false;
  try {
    srcIsDir = fs.statSync(srcDir).isDirectory();
  } catch {
    srcIsDir = false;
  }

  if (!srcIsDir) {
    failures.push(`[missing-dir] srcDir does not exist or is not a directory: ${srcDir}`);
  } else {
    const { allSourceFiles, ruleFiles, symlinkFailures } = walkSrc(srcDir, srcDir);
    failures.push(...symlinkFailures);

    for (const file of allSourceFiles) {
      const rel = toPosixRel(srcDir, file);
      if (SOURCE_LINE_ALLOWLIST.has(rel)) continue;
      const lines = countLines(fs.readFileSync(file, "utf8"));
      if (lines >= maxLines) {
        failures.push(`[max-lines] ${rel}: ${lines} lines (>= ${maxLines})`);
      }
    }

    for (const file of ruleFiles) {
      const code = stripComments(fs.readFileSync(file, "utf8"));
      checkRules(
        webRoot,
        file,
        code,
        file.endsWith(".css") ? EXTERNAL_URL_RULES : [...SOURCE_RULES, ...TS_RULES],
        failures,
      );
    }
  }

  if (indexHtml && fs.existsSync(indexHtml)) {
    const html = fs
      .readFileSync(indexHtml, "utf8")
      .replace(/<!--[\s\S]*?-->/g, "")
      .replace(/xmlns=['"]http:\/\/www\.w3\.org\/2000\/svg['"]/gi, "");
    checkRules(webRoot, indexHtml, html, EXTERNAL_URL_RULES, failures);
  }

  return { failures };
}

const isMain = process.argv[1] !== undefined && path.resolve(process.argv[1]) === thisFile;

if (isMain) {
  const overrideSrcDir = process.env.FTFLOW_WEB_HYGIENE_SRC_DIR;
  const overrideIndexHtml = process.env.FTFLOW_WEB_HYGIENE_INDEX_HTML;
  const resolvedSrcDir = overrideSrcDir ? path.resolve(overrideSrcDir) : defaultSrcDir;
  const resolvedWebRoot = overrideSrcDir ? path.dirname(resolvedSrcDir) : defaultWebRoot;
  const resolvedIndexHtml = overrideIndexHtml
    ? path.resolve(overrideIndexHtml)
    : overrideSrcDir
      ? null
      : defaultIndexHtml;

  const { failures } = checkHygiene({
    webRoot: resolvedWebRoot,
    srcDir: resolvedSrcDir,
    indexHtml: resolvedIndexHtml,
  });

  if (failures.length > 0) {
    console.error("Hygiene check failed:\n" + failures.join("\n"));
    process.exit(1);
  }
  console.log("Hygiene check passed.");
}
