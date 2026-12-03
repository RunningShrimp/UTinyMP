import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// web/package.json 不引 @types/node，在此声明最小 process.env 形状以通过 strict tsc。
declare const process: { env: Record<string, string | undefined> };

const apiPort = process.env.FTFLOW_WEB_PORT || "8010";

// 开发期把 /api 代理到 `ftflow web`；生产由控制面挂载 dist（M7 后续）。
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": { target: `http://127.0.0.1:${apiPort}`, changeOrigin: false },
    },
  },
});
