import { defineConfig, type Plugin } from 'vite';
import react from '@vitejs/plugin-react-swc';
import tailwindcss from '@tailwindcss/vite';
import fs from 'fs';
import path from 'path';

// `vite preview` sends `Cache-Control: no-cache` for every file. Built assets carry a content hash
// in their names, so browsers can keep the ones that exist without revalidating them.
const immutableAssets = (): Plugin => ({
  name: 'immutable-assets',
  configurePreviewServer({ config, middlewares }) {
    const dir = path.resolve(config.root, config.build.outDir, config.build.assetsDir);
    middlewares.use(`/${config.build.assetsDir}`, (req, res, next) => {
      const file = path.join(dir, (req.url ?? '').split('?')[0]);
      if (fs.statSync(file, { throwIfNoEntry: false })?.isFile()) {
        res.setHeader('Cache-Control', 'public, max-age=31536000, immutable');
      }
      next();
    });
  },
});

export default defineConfig({
  plugins: [react(), tailwindcss(), immutableAssets()],
  resolve: {
    alias: {
      '@': path.resolve(__dirname, './src'),
    },
  },
  server: {
    port: 5151,
    proxy: {
      '/api': {
        target: process.env.VITE_API_BASE_URL || 'http://localhost:8001',
        changeOrigin: true,
        rewrite: (p) => p.replace(/^\/api/, ''),
      },
      '/ws': {
        target: process.env.VITE_API_BASE_URL || 'http://localhost:8001',
        ws: true,
        changeOrigin: true,
      },
    },
  },
});
