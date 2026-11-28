import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The build goes into the Python package, so `pip install` ships the interface (ADR 0001).
// `npm run dev` proxies the API to a running `memento serve`.
export default defineConfig({
  plugins: [react()],
  build: { outDir: "../memento/static", emptyOutDir: true },
  server: { host: "127.0.0.1", proxy: { "/api": "http://127.0.0.1:8765" } },
});
