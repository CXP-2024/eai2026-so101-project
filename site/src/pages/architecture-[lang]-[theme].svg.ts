import type { APIRoute, GetStaticPaths } from 'astro';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import ArchSVG, { type StaticTheme } from '../components/arch/ArchSVG';
import { LANGS, type Lang } from '../i18n';

// Static, self-themed copies of the architecture diagram for the README, one per
// language and theme: /architecture-{en,zh}-{light,dark}.svg
export const getStaticPaths: GetStaticPaths = () =>
  LANGS.flatMap((lang) => (['light', 'dark'] as const).map((theme) => ({ params: { lang, theme } })));

export const GET: APIRoute = ({ params }) => {
  const lang = params.lang as Lang;
  const theme = params.theme as StaticTheme;
  const svg = renderToStaticMarkup(
    createElement(ArchSVG, { layout: 'wide', lang, idPrefix: `arch-${lang}-${theme}`, staticTheme: theme }),
  );
  return new Response(`<?xml version="1.0" encoding="UTF-8"?>\n${svg}\n`, {
    headers: { 'Content-Type': 'image/svg+xml; charset=utf-8' },
  });
};
