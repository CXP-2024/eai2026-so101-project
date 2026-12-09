const BASE: string = import.meta.env.BASE_URL;
const BASE_TRIMMED = BASE.replace(/\/+$/, '');

/** Prefix a public asset path with the configured base (GitHub Pages serves under /<repo>/). */
export function asset(path: string): string {
  return `${BASE_TRIMMED}/${path.replace(/^\/+/, '')}`;
}
