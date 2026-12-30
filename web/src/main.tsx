import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import App from "./App";
import { LabErrorBoundary } from "./components/LabErrorBoundary";
import "./styles.css";

const container = document.getElementById("root");
if (!container) throw new Error("缺少 #root 挂载点");

createRoot(container).render(
  <StrictMode>
    <LabErrorBoundary resetKey="app-root" message="界面加载异常，请重试或刷新页面">
      <App />
    </LabErrorBoundary>
  </StrictMode>,
);
