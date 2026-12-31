// post.ts - which posts there are, and in which language.
//
// A Chinese post is the file `<slug>-zh.md`. It is published at
// /zh/posts/<slug>/, the same address as its English twin with /zh in front.
import { getCollection, type CollectionEntry } from "astro:content";
import { at, type Lang } from "../config/i18n";

export type Post = CollectionEntry<"posts">;

export const langOfPost = (p: Post): Lang => (p.slug.endsWith("-zh") ? "zh" : "en");
export const slugOf = (p: Post): string => p.slug.replace(/-zh$/, "");
export const postPath = (p: Post): string => at(langOfPost(p), `/posts/${slugOf(p)}/`);

/** "2026.10.01" */
export const day = (d: Date): string => d.toISOString().slice(0, 10).replaceAll("-", ".");

/** Course notes from before this site was about research; listed apart. */
export const isEarly = (p: Post): boolean => p.data.date.getUTCFullYear() < 2022;

/** Published posts in one language, newest first. */
export async function postsIn(lang: Lang): Promise<Post[]> {
  const posts = await getCollection("posts", (p) => !p.data.draft && langOfPost(p) === lang);
  return posts.sort((a, b) => b.data.date.valueOf() - a.data.date.valueOf());
}
