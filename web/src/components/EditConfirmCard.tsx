import { useEffect, useMemo, useState } from "react";
import type { EditOutcome } from "../lib/api";

// 确认卡片（04-codegen §6 / D5）：diff 正文 + verify 结论（PASS/FAIL 分组）+
// 确认 / 编辑后确认 / 拒绝。「编辑后确认」= 在文本域直接改目标内容再提交
// apply——落盘一律走后端 apply_edit（每次保存即完整 verify，verify 不过回滚）。
type EditConfirmCardProps = {
  path: string;
  /** 磁盘上的当前内容（diff 的 base；「确认」提交的是编辑后的 draft）。 */
  original: string;
  /** 上一次提交的回执；null = 尚未提交过。 */
  outcome: EditOutcome | null;
  busy: boolean;
  onConfirm: (content: string) => void;
  onReject: () => void;
};

/** 文本域防抖延迟：避免大脚本每次击键都同步重算整份 diff。 */
const DIFF_DEBOUNCE_MS = 180;

/** 行级 LCS diff：先裁剪首尾相同行，仅对真正变化的中间区间跑 DP（PERF-12）。 */
type DiffLine = { text: string; kind: "add" | "del" | "meta" | "ctx" };

function computeMiddleDiff(aMid: string[], bMid: string[]): DiffLine[] {
  const rows = aMid.length;
  const cols = bMid.length;
  if (rows === 0) return bMid.map((line) => ({ text: `+${line}`, kind: "add" }));
  if (cols === 0) return aMid.map((line) => ({ text: `-${line}`, kind: "del" }));

  const lcs: number[][] = Array.from({ length: rows + 1 }, () =>
    new Array<number>(cols + 1).fill(0),
  );
  for (let i = rows - 1; i >= 0; i -= 1) {
    for (let j = cols - 1; j >= 0; j -= 1) {
      lcs[i][j] =
        aMid[i] === bMid[j] ? lcs[i + 1][j + 1] + 1 : Math.max(lcs[i + 1][j], lcs[i][j + 1]);
    }
  }

  const out: DiffLine[] = [];
  let i = 0;
  let j = 0;
  while (i < rows && j < cols) {
    if (aMid[i] === bMid[j]) {
      out.push({ text: ` ${aMid[i]}`, kind: "ctx" });
      i += 1;
      j += 1;
    } else if (lcs[i + 1][j] >= lcs[i][j + 1]) {
      out.push({ text: `-${aMid[i]}`, kind: "del" });
      i += 1;
    } else {
      out.push({ text: `+${bMid[j]}`, kind: "add" });
      j += 1;
    }
  }
  while (i < rows) {
    out.push({ text: `-${aMid[i]}`, kind: "del" });
    i += 1;
  }
  while (j < cols) {
    out.push({ text: `+${bMid[j]}`, kind: "add" });
    j += 1;
  }
  return out;
}

export function unifiedLines(
  before: string,
  after: string,
  fromLabel: string,
  toLabel: string,
): DiffLine[] {
  const a = before.split("\n");
  const b = after.split("\n");
  const lines: DiffLine[] = [
    { text: `--- ${fromLabel}`, kind: "meta" },
    { text: `+++ ${toLabel}`, kind: "meta" },
  ];

  // 首尾相同行快速裁剪：局部编辑时把 DP 矩阵缩减 95%+。
  let prefix = 0;
  const minLen = Math.min(a.length, b.length);
  while (prefix < minLen && a[prefix] === b[prefix]) {
    prefix += 1;
  }

  let suffix = 0;
  while (
    suffix < a.length - prefix &&
    suffix < b.length - prefix &&
    a[a.length - 1 - suffix] === b[b.length - 1 - suffix]
  ) {
    suffix += 1;
  }

  for (let k = 0; k < prefix; k += 1) {
    lines.push({ text: ` ${a[k]}`, kind: "ctx" });
  }

  const aMid = a.slice(prefix, a.length - suffix);
  const bMid = b.slice(prefix, b.length - suffix);
  if (aMid.length > 0 || bMid.length > 0) {
    lines.push(...computeMiddleDiff(aMid, bMid));
  }

  for (let k = a.length - suffix; k < a.length; k += 1) {
    lines.push({ text: ` ${a[k]}`, kind: "ctx" });
  }
  return lines;
}

export function EditConfirmCard({
  path,
  original,
  outcome,
  busy,
  onConfirm,
  onReject,
}: EditConfirmCardProps) {
  const [draft, setDraft] = useState(original);
  const [debouncedDraft, setDebouncedDraft] = useState(original);

  useEffect(() => {
    const timer = window.setTimeout(() => {
      setDebouncedDraft(draft);
    }, DIFF_DEBOUNCE_MS);
    return () => window.clearTimeout(timer);
  }, [draft]);

  const diff = useMemo(
    () => unifiedLines(original, debouncedDraft, `${path}（当前）`, `${path}（提交）`),
    [original, debouncedDraft, path],
  );
  const edited = draft !== original;
  return (
    <section className="card edit-card">
      <h3>确认修改 · {path}</h3>
      {outcome === null ? (
        <p className="muted small">确认后走完整 verify：不过自动回滚并留审计。</p>
      ) : outcome.kind === "applied" ? (
        <p className="banner" style={{ color: "var(--ok)" }}>
          verify PASS · 已提交 {outcome.commit}
          {outcome.verify_report ? ` · 报告 ${outcome.verify_report}` : ""}
        </p>
      ) : outcome.kind === "rolled_back" ? (
        <p className="banner" style={{ color: "var(--bad)" }}>
          verify FAIL · 已回滚到改动前 · 报告 {outcome.verify_report}
        </p>
      ) : (
        <p className="banner">内容与现状一致：未写入，也没有新的 verify。</p>
      )}
      <pre className="code-view diff">
        {diff.map((line, index) => (
          <span key={index} className={`diff-line diff-${line.kind}`}>
            {line.text}
            {"\n"}
          </span>
        ))}
      </pre>
      <label className="muted small">
        编辑后确认：直接改下面的目标内容，再点「编辑后确认」提交。
        <textarea
          className="edit-editor"
          value={draft}
          onChange={(event) => setDraft(event.target.value)}
          spellCheck={false}
        />
      </label>
      <div className="chat-card-actions">
        <button onClick={() => onConfirm(draft)} disabled={busy || !edited}>
          确认（提交当前内容）
        </button>
        <button onClick={() => onConfirm(draft)} disabled={busy || !edited}>
          编辑后确认
        </button>
        <button className="danger" onClick={onReject} disabled={busy}>
          拒绝
        </button>
      </div>
    </section>
  );
}
