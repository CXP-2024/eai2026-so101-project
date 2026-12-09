export type Lang = 'en' | 'zh';
export const LANGS: Lang[] = ['en', 'zh'];

/** A string (or any value) in both languages, kept side by side in the data files. */
export type L10n<T = string> = { en: T; zh: T };

function isL10n<T>(v: unknown): v is L10n<T> {
  return typeof v === 'object' && v !== null && 'en' in v && 'zh' in v;
}

/** Pick the value for `lang`; plain values pass through unchanged. */
export function tr<T>(v: L10n<T> | T, lang: Lang): T {
  return isL10n<T>(v) ? v[lang] : v;
}

export const htmlLang: Record<Lang, string> = { en: 'en', zh: 'zh-CN' };
export const langName: Record<Lang, string> = { en: 'English', zh: '中文' };

/** Page path (relative to the site base) for a language. English lives at the root. */
export const langPath: Record<Lang, string> = { en: '', zh: 'zh/' };

/** Rough rendered width of a string: CJK glyphs are full-width, others use `latinEm`. */
export function textWidth(s: string, fontSize: number, latinEm = 0.6): number {
  let w = 0;
  for (const ch of s) {
    const cp = ch.codePointAt(0) ?? 0;
    const wide =
      (cp >= 0x2e80 && cp <= 0x9fff) || (cp >= 0xf900 && cp <= 0xfaff) || (cp >= 0xff00 && cp <= 0xffef);
    w += wide ? fontSize : fontSize * latinEm;
  }
  return w;
}
