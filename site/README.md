# Project page

Static site for the project, built with [Astro](https://astro.build) and a single React island for the
interactive architecture diagram. Deployed to GitHub Pages by `.github/workflows/pages.yml` on every push to
`main` that touches `site/`.

```bash
cd site
npm install
npm run dev          # http://localhost:4321/eai2026-so101-project/  (English)
                     # http://localhost:4321/eai2026-so101-project/zh/ (中文)
npm run build        # static output in site/dist
npm run export:svg   # rebuild + copy the diagram to docs/figures/architecture_overview_{zh,en}_{light,dark}.svg
```

## Languages

The page is bilingual: English at the root, Chinese at `/zh/`, with a switch in the nav that keeps the current
section. Shared data holds both languages side by side as `{ en, zh }` values (`L10n` in `src/i18n/index.ts`);
section-specific copy lives in a small `{ en, zh }` dictionary at the top of each component. Adding a string means
adding it in both places of the same object.

## Where things live

| Path | What |
|---|---|
| `src/data/results.ts` | **Every number on the page.** Transcribed from `docs/ARCHITECTURE_AND_RESULTS.md`; Wilson intervals are computed, not typed. |
| `src/data/architecture.ts` | Diagram nodes, edges, coordinates for the wide and mobile layouts, and the playback traces, in both languages. |
| `src/data/content.ts` | Title, authors, benchmark descriptions, demo list, reproduce commands, BibTeX. |
| `src/i18n/index.ts` | Language list, `tr()` helper, CJK-aware text width for diagram labels. |
| `src/components/arch/` | `ArchSVG.tsx` (pure renderer, also used for the static README export) and `ArchitectureDiagram.tsx` (hover, pinning, playback). |
| `src/components/charts/` | Results charts as plain HTML/SVG, no chart library. |
| `src/styles/global.css` | Design tokens (light + dark) and shared primitives. |
| `public/media/` | Encoded rollout clips, posters and hero/highlight crops. |

## Adding rollout videos

Encode evaluation GIFs into small MP4 + WebM loops with a poster frame (existing outputs are never overwritten
unless `--force`):

```bash
python site/scripts/encode_media.py --out site/public/media \
  outputs/videos/<rollout>.gif:longsort_l2_ood
```

Then set `media: 'media/longsort_l2_ood'` (and `result`) on the matching entry in `demos` in
`src/data/content.ts`; both language pages pick it up. Entries without `media` show a "coming soon" placeholder.

## Deploying

In the repository settings, set **Pages → Build and deployment → Source** to **GitHub Actions** once. For a fork or
a custom domain, set `SITE_URL` / `BASE_PATH` when building (see `astro.config.mjs`).
