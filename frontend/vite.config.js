import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";


const target = process.env.GRAFT_API ?? process.env.BACKEND_URL ?? "http://127.0.0.1:8001";

const proxy = {
  "/query": {
    target,
    changeOrigin: true,
  },
  "/api": {
    target,
    changeOrigin: true,
  },
  "/health": {
    target,
    changeOrigin: true,
  },
  "/index": {
    target,
    changeOrigin: true,
  },
};

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy,
  },
  preview: {
    port: 3000,
    proxy,
  },
  test: {
    environment: "jsdom",
    setupFiles: "./tests/setup.js",
  },
});
