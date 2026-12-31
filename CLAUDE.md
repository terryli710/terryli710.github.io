# CLAUDE.md

Personal site, terryli710.github.io. Astro 4, static, English at the root and
Chinese under `/zh/`. **Read `AUTHORING.md` first**: where each text lives, how to
add a post, project or photograph, and the design rules.

- `npm run build` is the only check; run it before a commit.
- A push to `main` publishes the site. Never push there without Yiheng's yes.
- Every text on a page exists in both languages, and a page shows only one.
- Published addresses keep working. When one moves, add it to `redirects` in
  `astro.config.mjs`.
- `public/bay-72/`, `seeds/`, `xuanji/`, `suzhou-numerals/`, `tromso-window/` and `ten-bamboo/`
  are built elsewhere; do not edit them here.
- The Hugo files (`config.yml`, `content/`, `layouts/`, `assets/`, `themes/`) are
  left from the previous site and are not used.
