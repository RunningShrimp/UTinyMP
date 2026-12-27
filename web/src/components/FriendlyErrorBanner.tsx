import { ApiError, errorText } from "../lib/api";
import { parseFriendlyError } from "../lib/m1b_helpers";
import { AlertTriangleIcon, XIcon } from "./Icons";

export type FriendlyErrorBannerProps = {
  error: unknown;
  className?: string;
  actionLabel?: string;
  onAction?: () => void;
  secondaryActionLabel?: string;
  onSecondaryAction?: () => void;
  onDismiss?: () => void;
};

/** 三段式友好错误横幅：白话标题 + 可执行建议/快捷跳转/关闭按钮 + 可折叠原始技术详情（errorText）。 */
export function FriendlyErrorBanner(props: FriendlyErrorBannerProps) {
  const { error, className, actionLabel, onAction, secondaryActionLabel, onSecondaryAction, onDismiss } = props;
  const status = error instanceof ApiError ? error.status : null;
  const detail = error instanceof ApiError ? error.detail : errorText(error);
  const hint = error instanceof ApiError ? error.hint : null;
  const code = error instanceof ApiError ? error.code : null;
  const friendly = parseFriendlyError(status, detail, hint, code);
  const classes = className ? `friendly-error ${className}` : "friendly-error";
  const hasPrimary = Boolean(actionLabel && onAction);
  const hasSecondary = Boolean(secondaryActionLabel && onSecondaryAction);
  return (
    <div className={classes} role="alert">
      <div className="friendly-error-head">
        <AlertTriangleIcon size={16} />
        <p className="friendly-error-title">{friendly.title}</p>
        {onDismiss ? (
          <button type="button" className="friendly-error-dismiss" aria-label="关闭错误提示" onClick={onDismiss}>
            <XIcon size={14} />
          </button>
        ) : null}
      </div>
      <p className="friendly-error-suggestion">{friendly.suggestion}</p>
      {hasPrimary || hasSecondary ? (
        <div className="friendly-error-actions">
          {hasPrimary ? <button type="button" onClick={onAction}>{actionLabel}</button> : null}
          {hasSecondary ? <button type="button" className="friendly-error-secondary" onClick={onSecondaryAction}>{secondaryActionLabel}</button> : null}
        </div>
      ) : null}
      <details className="friendly-error-details">
        <summary>查看技术详情</summary>
        <pre className="friendly-error-raw">{errorText(error)}</pre>
      </details>
    </div>
  );
}
