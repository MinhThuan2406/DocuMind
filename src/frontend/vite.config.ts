import fs from "node:fs";
import path from "node:path";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig, loadEnv, type Plugin } from "vite";

function pdfjsAssetsPlugin(): Plugin {
  const pdfjsRoot = path.resolve(import.meta.dirname, "node_modules/pdfjs-dist");
  const mounts = [
    { prefix: "/pdfjs/cmaps/", dir: path.join(pdfjsRoot, "cmaps") },
    { prefix: "/pdfjs/standard_fonts/", dir: path.join(pdfjsRoot, "standard_fonts") },
    { prefix: "/pdfjs/wasm/", dir: path.join(pdfjsRoot, "wasm") },
    { prefix: "/pdfjs/iccs/", dir: path.join(pdfjsRoot, "iccs") },
  ];

  return {
    name: "pdfjs-assets",
    configureServer(server) {
      server.middlewares.use((req, res, next) => {
        const urlPath = (req.url || "").split("?")[0];
        const match = mounts.find((m) => urlPath.startsWith(m.prefix));
        if (!match) return next();
        const rel = path.basename(decodeURIComponent(urlPath.slice(match.prefix.length)));
        const filePath = path.join(match.dir, rel);
        if (!fs.existsSync(filePath) || !fs.statSync(filePath).isFile()) return next();
        const ext = path.extname(filePath).toLowerCase();
        const mime =
          ext === ".wasm"
            ? "application/wasm"
            : ext === ".js" || ext === ".mjs"
              ? "application/javascript"
              : "application/octet-stream";
        res.setHeader("Content-Type", mime);
        fs.createReadStream(filePath).pipe(res);
      });
    },
    closeBundle() {
      const outDir = path.resolve(import.meta.dirname, "dist/pdfjs");
      for (const m of mounts) {
        if (!fs.existsSync(m.dir)) continue;
        const target = path.join(outDir, path.basename(m.dir));
        fs.cpSync(m.dir, target, { recursive: true });
      }
    },
  };
}

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), "");
  const apiTarget = env.VITE_API_URL || "http://127.0.0.1:8000";

  return {
    plugins: [react(), tailwindcss(), pdfjsAssetsPlugin()],
    server: {
      host: "0.0.0.0",
      port: 5173,
      ...(process.env.CHOKIDAR_USEPOLLING === "true"
        ? { watch: { usePolling: true, interval: 500 } }
        : {}),
      proxy: {
        "/api": {
          target: apiTarget,
          changeOrigin: true,
        },
        "/files": {
          target: apiTarget,
          changeOrigin: true,
        },
        "/inputs": {
          target: apiTarget,
          changeOrigin: true,
        },
        "/health": {
          target: apiTarget,
          changeOrigin: true,
        },
      },
    },
  };
});
