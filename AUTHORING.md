# Authoring - terryli710.github.io

How to change the site. This file is not published.

```bash
npm install      # once; Node 18.17 or newer
npm run dev      # http://localhost:4321
```

**`main` is the live site.** A push to `main` publishes it
(`.github/workflows/astro-deploy.yml`); nothing else does. Work on a branch.

## The two languages

English is at the root, Chinese under `/zh/`: `/blog/` and `/zh/blog/`. A page
shows one language only, and its language button goes to the same page in the
other. Every page is one file in `src/pages/[...lang]/`, built twice.

| Text | Where |
| --- | --- |
| introduction, projects, papers, CV, buttons | `src/config/site.ts`, as `t("English", "中文")` |
| links and email address | `src/config/me.ts` |
| photo places | `src/data/frames.json`, `place` and `placeZh` |
| posts | `src/content/posts/` |

## A post

```bash
npm run post -- "The title"              # --math, --draft, --tags "a, b"
```

This writes `src/content/posts/<slug>.md`. The Chinese version is a second file,
`<slug>-zh.md`; it is published at `/zh/posts/<slug>/`. The pages find each
other by name, so do not write a "中文版" line into the text.

| Front matter | |
| --- | --- |
| `title`, `date` | the date sets the order; before 2022 goes under "Early notes" |
| `description` | the line under the title |
| `summary` | a shorter line for the blog page; the description is used without it |
| `math: true` | the post has `$...$` or `$$...$$` |
| `draft: true` | not published |

- Pictures go in `public/img/<slug>/` and are written `![what it shows](/img/<slug>/a.png)`.
  A line in `*italics*` right under a picture is its caption.
- A PDF inside a post needs the file to be `.mdx`; see `cs229.mdx`.
- Drawn figures that follow day and night: `figures/build.py`.

## A project

Add an entry to `projects` in `src/config/site.ts`; `home: true` also puts it on
the home page. Its picture is the whole window, 1400x1063 WebP, in
`public/img/projects/`. With a dark look of its own, add `<name>-night.webp` and
`night: true`; without one, the light picture stays as it is at night.

Some projects are whole pages inside this site. Each is the output of its own
folder on Yiheng's Mac: change it there and copy the output here. The build adds
the link back to this site at their top left (`public/way-home.js`) to every
folder under `public/` that has an `index.html`, so keep that corner free.

| Here, under `public/` | From `~/Developer/` | Language in the address |
| --- | --- | --- |
| `bay-72/`, `seeds/` | their own projects | `?lang=`; without it they read this site's `ink-mode` and `ink-lang` from localStorage |
| `xuanji/index.html` | `xuanji/site/xuanji.html` | `?lang=en&tour=1`, `?lang=zh` (the tour opens by itself) |
| `suzhou-numerals/` | `money-line`, by `python3 tools/site.py <this folder>` | `?lang=en`, `?lang=zh`; without it `ink-lang`; always light |
| `ten-bamboo/` | `one-print/site/` | `?lang=en`, `?lang=zh` |
| `tromso/` | `tromso-window`, by `python3 town/site.py <this folder>` | `?lang=en`, `?lang=zh`; without it `ink-lang`; always the light of the moment in Tromsø |

## A photograph

1. Put the originals in `photos-inbox/` (ignored by git) and run `npm run photos`.
   It writes 2800 px and 1200 px copies without EXIF, so without GPS, and adds
   rows to `src/data/frames.json`. Do not copy originals into `public/` by hand.
2. Fill in `place` and `placeZh` in the new rows.
3. The photo now shows at the end of its place. To set it beside others, put its
   frame number into `ROWS` in `src/data/photos.ts`. A photograph is never
   cropped, and a row shares one height.

## The résumé

`public/resume.pdf` is a copy of the current one-page version in the notes vault,
`30_Areas/Career/Resume/Versions/`. Change it there.

## Design rules

At the top of `src/styles/global.css`. In short: the content gets the attention;
one accent colour, for links only; four type sizes; a project's picture is its
window with nothing behind it; only the photos page has a style of its own.

Old addresses (`/writing/`, `/profile/`, `/photographs/`, `/posts/<slug>-zh/`)
still work through `redirects` in `astro.config.mjs`. Keep them.

The files of the Hugo site before this one (`config.yml`, `content/`, `layouts/`,
`assets/`, `themes/`) are not used by the build.
