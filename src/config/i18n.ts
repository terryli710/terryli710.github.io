// i18n.ts - the two languages. Each language is its own set of pages:
// English at the root, Chinese under /zh/. A page only ever shows one of them.

export type Lang = "en" | "zh";

/** A string in both languages. */
export interface L {
  en: string;
  zh: string;
}

export const t = (en: string, zh: string): L => ({ en, zh });
/** The same in both: a proper noun, a journal, a number. */
export const both = (s: string): L => ({ en: s, zh: s });

/** `getStaticPaths` of every page under src/pages/[...lang]/. */
export const langPaths = () => [{ params: { lang: undefined } }, { params: { lang: "zh" } }];
export const langOf = (param?: string): Lang => (param === "zh" ? "zh" : "en");
export const other = (lang: Lang): Lang => (lang === "zh" ? "en" : "zh");

/** A site path in one language: at("zh", "/blog/") is "/zh/blog/". */
export const at = (lang: Lang, path: string): string => (lang === "zh" ? `/zh${path}` : path);

/** `<html lang>` and hreflang values. */
export const tag = (lang: Lang): string => (lang === "zh" ? "zh-CN" : "en");

/** A title that does not break inside "X-ray" or "COVID-19" (U+2011 hyphens). */
export const whole = (title: string): string => title.replace(/\b(X)-(ray)|\b(COVID)-(19)/g, (m) => m.replace("-", "\u2011"));
