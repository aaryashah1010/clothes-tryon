import { fileURLToPath } from 'node:url';
export default {
  root: fileURLToPath(new URL('.', import.meta.url)),
  test: { environment: 'node', include: ['tests/**/*.test.ts'], maxWorkers: 1, minWorkers: 1,
    watch: false, cache: false },
};
