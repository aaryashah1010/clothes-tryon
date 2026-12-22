import { resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { existsSync, copyFileSync } from 'node:fs';
import { NET_GUARD } from './scripts/netGuard.mjs';
const root = dirname(fileURLToPath(import.meta.url));
const deps = [resolve(root, 'node_modules'), resolve(root, '../../../site/node_modules')].find(p => existsSync(resolve(p, 'vite')));
export default {
  root, base: './', publicDir: 'public',
  plugins: [{ name: 'existing-v2-root-alias', apply: 'build', closeBundle() { copyFileSync(resolve(root,'dist/index.html'),resolve(root,'dist/share.html')); } }],
  worker: { format: 'iife', plugins: () => [{ name: 'private-demo-worker-net-guard', renderChunk(code, chunk) { return /^assets\/poseWorker/.test(chunk.fileName) ? { code: NET_GUARD + code, map: null } : null; } }] },
  resolve: { alias: { '@mediapipe/tasks-vision': resolve(deps, '@mediapipe/tasks-vision'), 'vitest': resolve(deps, 'vitest') } },
  build: { target: 'es2022', chunkSizeWarningLimit: 1200, rollupOptions: { input: { index: resolve(root, 'index.html'), tryon: resolve(root, 'tryon.html') } } },
  test: { include: ['tests/**/*.test.ts'], pool: 'forks', maxWorkers: 1 }
};
