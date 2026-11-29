// Vite = the development server + bundler for the React app.
//   npm run dev    -> fast dev server on http://localhost:5173 with hot reload
//   npm run build  -> optimised static files in dist/ (Docker copies them into the Python image)
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    // In development the page is served from :5173 but the API lives on :8000.
    // The proxy forwards every "/api/..." request to FastAPI, so the React code can simply
    // call fetch("/api/ask") in dev AND in production (where FastAPI serves both).
    proxy: { "/api": "http://localhost:8000" },
  },
  test: {
    environment: "jsdom",           // a fake browser, so components can be rendered in tests
    setupFiles: "./src/setupTests.js",
  },
});
