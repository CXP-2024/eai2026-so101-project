// Copy the static architecture SVGs produced by `astro build` into docs/figures,
// so the README shows the same diagram as the project page.
//
//   npm run export:svg        (builds first, then copies)
//
// Output: docs/figures/architecture_overview_{zh,en}_{light,dark}.svg
import { copyFileSync, existsSync, mkdirSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const dist = resolve(here, '../dist');
const outDir = resolve(here, '../../docs/figures');
mkdirSync(outDir, { recursive: true });

for (const lang of ['zh', 'en']) {
  for (const theme of ['light', 'dark']) {
    const src = resolve(dist, `architecture-${lang}-${theme}.svg`);
    if (!existsSync(src)) {
      console.error(`missing ${src}: run "npm run build" first`);
      process.exit(1);
    }
    const dst = resolve(outDir, `architecture_overview_${lang}_${theme}.svg`);
    copyFileSync(src, dst);
    console.log(`wrote ${dst}`);
  }
}
