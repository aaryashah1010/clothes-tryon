import { fileURLToPath } from "node:url";
import path from "node:path";
const here = path.dirname(fileURLToPath(import.meta.url));
export default {
  root: here, base: "./", publicDir: false,
  resolve: { alias: { "@mediapipe/tasks-vision": path.resolve(here, "../../../../site/node_modules/@mediapipe/tasks-vision") } },
  build: { outDir: "dist", emptyOutDir: true, target: "es2022", chunkSizeWarningLimit: 1200,
    rollupOptions: { input: { share: path.resolve(here, "share.html") } } }
};
