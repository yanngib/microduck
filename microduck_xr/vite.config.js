import fs from 'node:fs';
import path from 'node:path';
import { defineConfig } from 'vite';
import basicSsl from '@vitejs/plugin-basic-ssl';
import { POLICY_FILES } from './src/policies.js';

// The ONNX policies live in ../policies (git-ignored, shared with run.sh).
// Serve them at /policies/ in dev and copy them into the build.
const POLICY_DIR = path.resolve(import.meta.dirname, '../policies');

function policies() {
  return {
    name: 'microduck-policies',
    configureServer(server) {
      server.middlewares.use('/policies', (req, res, next) => {
        const file = path.join(POLICY_DIR, path.basename(decodeURIComponent(req.url.split('?')[0])));
        if (!fs.existsSync(file)) return next();
        res.setHeader('Content-Type', 'application/octet-stream');
        fs.createReadStream(file).pipe(res);
      });
    },
    generateBundle() {
      for (const f of Object.values(POLICY_FILES)) {
        const src = path.join(POLICY_DIR, f);
        if (fs.existsSync(src)) this.emitFile({ type: 'asset', fileName: `policies/${f}`, source: fs.readFileSync(src) });
      }
    },
  };
}

// HTTPS (self-signed) so the Quest Browser, reaching this Mac over the LAN,
// gets a secure context — WebXR refuses plain http except on localhost.
// `HTTP=1 npm run dev` serves plain http (use with `adb reverse`).
export default defineConfig({
  base: './',
  plugins: [policies(), ...(process.env.HTTP ? [] : [basicSsl()])],
  optimizeDeps: { exclude: ['@mujoco/mujoco', 'onnxruntime-web'] },
  build: { target: 'es2022', chunkSizeWarningLimit: 4000 },
  server: { port: 5173 },
});
