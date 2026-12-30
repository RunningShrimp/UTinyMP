import { Component, type ErrorInfo, type ReactNode } from "react";

export const LAZY_FALLBACK = <div className="muted">加载模块中…</div>;

export type LabErrorBoundaryProps = {
  resetKey: string;
  message?: string;
  children: ReactNode;
};

type LabErrorBoundaryState = {
  hasError: boolean;
};

const DEFAULT_ERROR_MESSAGE = "实验面板加载失败，请重试";

/** 实验室子面板渲染与懒加载错误边界；按 resetKey 自动复位并支持手动重试。 */
export class LabErrorBoundary extends Component<LabErrorBoundaryProps, LabErrorBoundaryState> {
  state: LabErrorBoundaryState = { hasError: false };

  static getDerivedStateFromError(): LabErrorBoundaryState {
    return { hasError: true };
  }

  override componentDidUpdate(prevProps: LabErrorBoundaryProps): void {
    if (this.state.hasError && prevProps.resetKey !== this.props.resetKey) {
      this.setState({ hasError: false });
    }
  }

  override componentDidCatch(_error: Error, _info: ErrorInfo): void {
    // 屏蔽异常冒泡并保留统一回退文案，避免向页面暴露原始堆栈。
  }

  private readonly handleRetry = (): void => {
    this.setState({ hasError: false });
  };

  override render(): ReactNode {
    if (this.state.hasError) {
      return (
        <div className="card" role="alert">
          <div className="row-actions">
            <p className="errors small">{this.props.message ?? DEFAULT_ERROR_MESSAGE}</p>
            <button type="button" onClick={this.handleRetry}>
              重试加载
            </button>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}
