import { defineConfig } from "astro/config";
import mdx from "@astrojs/mdx";
import sitemap from "@astrojs/sitemap";
import remarkMath from "remark-math";
import rehypeMathjaxTex from "./src/plugins/rehype-mathjax-tex.mjs";
import rehypeFootnotePopovers from "./src/plugins/rehype-footnote-popovers.mjs";
import rehypeInlineFigures from "./src/plugins/rehype-inline-figures.mjs";

// https://astro.build/config
// Addresses the site used before 2027. Each still opens, as a page that sends
// the reader on; keep them, links to them are out in the world.
const moved = {
  "/writing": "/blog/",
  "/photographs": "/photos/",
  "/profile": "/cv/",
  "/posts/covid-ct-triage-zh": "/zh/posts/covid-ct-triage/",
  "/posts/cxr-benchmark-zh": "/zh/posts/cxr-benchmark/",
  "/posts/lung-lesion-vae-zh": "/zh/posts/lung-lesion-vae/",
  "/posts/research-workflow-with-ai-zh": "/zh/posts/research-workflow-with-ai/",
};
const url = "https://terryli710.github.io";

export default defineConfig({
  site: url,
  redirects: moved,
  integrations: [
    mdx(),
    sitemap({
      customPages: ["bay-72", "seeds", "xuanji", "suzhou-numerals", "ten-bamboo"].map((page) => `${url}/${page}/`),
      filter: (page) => !page.includes("/404"),
    }),
  ],
  markdown: {
    remarkPlugins: [remarkMath],
    rehypePlugins: [rehypeMathjaxTex, rehypeFootnotePopovers, rehypeInlineFigures],
    // Code takes its colours from --astro-code-* in global.css, for day and night.
    shikiConfig: {
      theme: "css-variables",
      langs: ["r", "python", "bash", "yaml", "ts", "js"],
      langAlias: { R: "r" },
    },
  },
  image: {
    // No image transforms are used anywhere in this site (plain <img> tags
    // referencing /public assets) — avoid a hard dependency on the `sharp`
    // native binary, which isn't installed and isn't guaranteed to build in
    // every environment.
    service: { entrypoint: "astro/assets/services/noop" },
  },
});
