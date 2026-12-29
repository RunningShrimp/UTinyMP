// Static frontend hygiene invariants across web/src/ (excluding api.generated.ts & tests) and web/index.html.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const webRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const srcDir = path.join(webRoot, "src");
const indexHtml = path.join(webRoot, "index.html");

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

function collectFiles(dir, out = []) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      if (entry.name !== "__tests__" && entry.name !== "test") collectFiles(full, out);
    } else if (/\.(?:ts|tsx|css)$/.test(entry.name)) {
      if (entry.name !== "api.generated.ts" && !/\.test\.tsx?$/.test(entry.name)) out.push(full);
    }
  }
  return out;
}

const failures = [];
function checkRules(file, text, rules) {
  const rel = path.relative(webRoot, file);
  text.split(/\r?\n/).forEach((line, i) => {
    for (const rule of rules) {
      if (rule.re.test(line)) failures.push(`${rel}:${i + 1} [${rule.name}] ${line.trim()}`);
    }
  });
}

for (const file of collectFiles(srcDir)) {
  const code = stripComments(fs.readFileSync(file, "utf8"));
  checkRules(file, code, file.endsWith(".css") ? EXTERNAL_URL_RULES : [...SOURCE_RULES, ...TS_RULES]);
}

if (fs.existsSync(indexHtml)) {
  const html = fs
    .readFileSync(indexHtml, "utf8")
    .replace(/<!--[\s\S]*?-->/g, "")
    .replace(/xmlns=['"]http:\/\/www\.w3\.org\/2000\/svg['"]/gi, "");
  checkRules(indexHtml, html, EXTERNAL_URL_RULES);
}

if (failures.length > 0) {
  console.error("Hygiene check failed:\n" + failures.join("\n"));
  process.exit(1);
}
console.log("Hygiene check passed.");
