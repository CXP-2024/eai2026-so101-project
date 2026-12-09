import { defineConfig } from 'astro/config';
import react from '@astrojs/react';

// Deployed to GitHub Pages as a project site:
//   https://cxp-2024.github.io/eai2026-so101-project/
// Override with SITE_URL / BASE_PATH for a custom domain or a fork.
const site = process.env.SITE_URL ?? 'https://cxp-2024.github.io';
const base = process.env.BASE_PATH ?? '/eai2026-so101-project';

export default defineConfig({
  site,
  base,
  trailingSlash: 'ignore',
  integrations: [react()],
  devToolbar: { enabled: false },
  build: { assets: '_assets' },
  vite: {
    build: { assetsInlineLimit: 2048 },
  },
});
