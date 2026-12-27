import { useState } from "react";
import { CheckCircleIcon, CopyIcon, TerminalIcon } from "./Icons";

export type PlaygroundSnippetsProps = {
  endpointUrl?: string | null;
  curlSnippet?: string | null;
  pythonSnippet?: string | null;
  simpleMode?: boolean;
};

type CopyFeedback = {
  label: string;
  ok: boolean;
  text: string;
};

function SnippetBlock({
  label,
  value,
  onCopy,
}: {
  label: string;
  value: string;
  onCopy: (label: string, text: string) => void;
}) {
  return (
    <div className="export-panel-field">
      <div className="eval-compare-header">
        <span className="small muted">
          <strong>{label}</strong>
        </span>
        <button type="button" onClick={() => onCopy(label, value)}>
          <CopyIcon size={13} /> 复制{label}
        </button>
      </div>
      <pre className="export-panel-cmd">{value}</pre>
    </div>
  );
}

/** 展示试聊服务就绪后的 OpenAI 兼容端点、curl 与 Python 调用片段（支持剪贴板复制与降级提示）。 */
export function PlaygroundSnippets({
  endpointUrl = null,
  curlSnippet = null,
  pythonSnippet = null,
  simpleMode = false,
}: PlaygroundSnippetsProps) {
  const [feedback, setFeedback] = useState<CopyFeedback | null>(null);

  const hasAny = Boolean(endpointUrl || curlSnippet || pythonSnippet);
  if (!hasAny) return null;

  function handleCopy(label: string, text: string): void {
    const clipboard = typeof navigator !== "undefined" ? navigator.clipboard : undefined;
    if (clipboard && typeof clipboard.writeText === "function") {
      void clipboard.writeText(text).then(
        () => setFeedback({ label, ok: true, text: `已复制 ${label}。` }),
        () =>
          setFeedback({
            label,
            ok: false,
            text: `无法自动写入剪贴板，请手动选中复制 ${label}。`,
          }),
      );
      return;
    }
    setFeedback({
      label,
      ok: false,
      text: `当前浏览器环境不支持剪贴板 API，请手动选中复制 ${label}。`,
    });
  }

  return (
    <details className="export-panel-preview" open={!simpleMode}>
      <summary>
        <TerminalIcon size={14} /> OpenAI 兼容 API 调用示例（本地服务已就绪）
      </summary>
      {feedback ? (
        <p className={feedback.ok ? "banner ok-banner small" : "export-panel-warning"}>
          {feedback.ok ? <CheckCircleIcon size={13} /> : null} {feedback.text}
        </p>
      ) : null}
      {endpointUrl ? (
        <SnippetBlock label="Endpoint URL" value={endpointUrl} onCopy={handleCopy} />
      ) : null}
      {curlSnippet ? (
        <SnippetBlock label="curl 命令" value={curlSnippet} onCopy={handleCopy} />
      ) : null}
      {pythonSnippet ? (
        <SnippetBlock label="Python 代码" value={pythonSnippet} onCopy={handleCopy} />
      ) : null}
    </details>
  );
}
