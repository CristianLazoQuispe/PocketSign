# Project page: PocketSign

Static project page for *PocketSign: A Lightweight and Interpretable Sign Language Recognition for
Low-Resource Languages* (VISAPP 2027), served by GitHub Pages at
<https://cristianlazoquispe.github.io/PocketSign/>. Plain HTML/CSS/vanilla JS: no build step, no framework,
no trackers and no external requests. Fonts (Noto Sans, Source Serif 4, JetBrains Mono, SIL Open Font
License) are self-hosted in `static/fonts/`, and the equations are native MathML. Every asset path is
relative, so the page works from any sub-path. Light theme only, one centred column, responsive down to
phone width.

## Preview and check

```bash
cd website
python -m http.server 8000          # open http://localhost:8000
cd ..
python scripts/check_website.py     # links, assets, anchors, no external requests, release mode, size
```

`.github/workflows/pages.yml` runs the same check on pull requests and, on every push to `main` that touches
the site, checks and then deploys this folder (Settings > Pages > Source: GitHub Actions).

## Layout

| Path | What it is |
|---|---|
| `index.html` | header and links, TL;DR, abstract and key numbers, method (Figure 1 redrawn as inline SVG, Eq. 1), results (Tables 2 and 3, Figure 2 redrawn as inline SVG from the Table 2/3 values, Table 4 in a collapsible block), latency (interactive bars and Table 5), interpretability (Figures 3 and 4), LSP-132 (Table 1), demo link, resources, related work (WholeBodyPose), BibTeX, acknowledgements |
| `static/css/style.css` | the page style |
| `static/css/fonts.css`, `static/fonts/` | self-hosted font subsets (latin, latin-ext) and their licence, `OFL.txt` |
| `static/js/main.js` | Figure 2 tooltips, latency bars (Table 5 values), BibTeX copy buttons |
| `static/figures/fig3_gate_candy_paint.png` | Figure 3 of the paper |
| `static/figures/fig4_handedness_regression.png` | Figure 4 of the paper |
| `static/images/` | `og.png` (1200x630 social card), favicons |
| `robots.txt`, `.nojekyll` | no indexing before the release; serve the folder as-is on GitHub Pages |

## Licence constraints

No dataset video frame appears on the page. Figure 3 shows skeletons drawn from keypoints only.

## Pre-release mode and release day

Until the release, the page is public by URL but hidden from search engines and labelled as pre-release:

- `<html data-release="pre">`: every element with class `prerelease-only` is shown (the "under review"
  label next to the venue, the notes and "private" labels on code, models, dataset and demo);
- links with class `gated` (code, models, dataset, demo) are greyed out and not clickable (`style.css`,
  `main.js`); they become normal links when `data-release="public"`;
- `<meta name="robots" content="noindex, nofollow">` in `index.html`;
- `robots.txt` with `Disallow: /`.

On release day, flip all three together (`scripts/check_website.py` fails if they disagree):

1. In `index.html`, set `data-release="public"` on `<html>`: this hides every `.prerelease-only` element.
2. Delete the `<meta name="robots" ...>` line, and change `robots.txt` to `User-agent: *` / `Allow: /`.
3. Add the camera-ready PDF as `static/paper.pdf` and turn the Paper button into a link
   (see the `TODO(camera-ready)` comment); same for arXiv (`TODO(arXiv)`).
4. Complete the BibTeX (`pages`, `doi`) where the `TODO(camera-ready)` comment says, and keep it identical to
   the one in the repository `README.md` and `CITATION.cff`.
5. If you wish, regenerate `static/images/og.png` without the "Under review" line.
6. Run `python scripts/check_website.py`, commit and push to `main`.
