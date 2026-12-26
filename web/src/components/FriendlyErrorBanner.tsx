import { ApiError, errorText } from "../lib/api";
import { parseFriendlyError } from "../lib/m1b_helpers";
import { AlertTriangleIcon } from "./Icons";

export type FriendlyErrorBannerProps = {
  error: unknown;
  className?: string;
  actionLabel?: string;
  onAction?: () => void;
};

/** 三段式友好错误横幅：白话标题 + 可执行建议/快捷跳转 + 可折叠原始技术详情（errorText）。 */
export function FriendlyErrorBanner({
  error,
  className,
  actionLabel,
  onAction,
}: FriendlyErrorBannerProps) {
  const status = error instanceof ApiError ? error.status : null;
  const detail = error instanceof ApiError ? error.detail : errorText(error);
  const hint = error instanceof ApiError ? error.hint : null;
  const code = error instanceof ApiError ? error.code : null;
  const friendly = parseFriendlyError(status, detail, hint, code);
  const classes = className ? `friendly-error ${className}` : "friendly-error";

  return (
    <div className={classes} role="alert">
      <div className="friendly-error-head">
        <AlertTriangleIcon size={16} />
        <p className="friendly-error-title">{friendly.title}</p>
      </div>
      <p className="friendly-error-suggestion">{friendly.suggestion}</p>
      {actionLabel && onAction ? (
        <div className="friendly-error-actions">
          <button type="button" onClick={onAction}>
            {actionLabel}
          </button>
        </div>
      ) : null}
      <details className="friendly-error-details">
        <summary>查看技术详情</summary>
        <pre className="friendly-error-raw">{errorText(error)}</pre>
      </details>
    </div>
  );
}
