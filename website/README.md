# Project page: PocketSign

Static project page for *PocketSign: A Lightweight and Interpretable Sign Language Recognition for
Low-Resource Languages* (VISAPP 2027, under review), served by GitHub Pages at
<https://cristianlazoquispe.github.io/PocketSign/>. Plain HTML/CSS/vanilla JS: no build step, no
framework. External resources: Google Fonts and KaTeX 0.16.9 from cdnjs (pinned, with SRI). Every
asset path is relative, so the page works from any sub-path. Light theme only, one centred column.

The page is not meant to be indexed before the review decision: `index.html` carries
`<meta name="robots" content="noindex, nofollow">` and `robots.txt` disallows every path.
`.github/workflows/pages.yml` deploys this folder on every push to `main` that touches it.

## Preview

```bash
cd website
python -m http.server 8000
# open http://localhost:8000
```

## Layout

| Path | What it is |
|---|---|
| `index.html` | header and links, TL;DR, abstract and key numbers, method (Figure 1 redrawn as inline SVG, Eq. 1), results (Tables 2 and 3, Figure 2 redrawn as inline SVG from the Table 2/3 values, Table 4 in a collapsible block), latency (interactive bars and Table 5), interpretability (Figures 3 and 4), LSP-132 (Table 1), demo link, resources, BibTeX, acknowledgements |
| `static/css/style.css` | the page style (derived from the Play It Backward page) |
| `static/js/main.js` | KaTeX rendering, Figure 2 tooltips, latency bars (Table 5 values), BibTeX copy |
| `static/figures/fig3_gate_candy_paint.png` | paper Figure 3, extracted losslessly from the submitted PDF (`pdfimages -png`) |
| `static/figures/fig4_handedness_regression.png` | paper Figure 4, same extraction |
| `static/images/` | `og.png` (1200x630 social card, rendered from SVG with `rsvg-convert`), favicons |
| `robots.txt`, `.nojekyll` | no indexing; serve the folder as-is on GitHub Pages |

## Licence constraints

No dataset video frame appears on the page. Figure 3 shows skeletons drawn from keypoints only.

## Release day

1. In `index.html`, set `data-release="public"` on `<html>`: this hides every `.prerelease-only` element.
2. Replace "Under review" with the venue (header, `og:description`, `twitter:description`, `og.png`).
3. Add the camera-ready PDF as `static/paper.pdf` and turn the Paper button into a link
   (see the `TODO(camera-ready)` comment); same for arXiv.
4. Complete the BibTeX (`pages`, `doi`) where the `TODO(camera-ready)` comment says.
5. If the page should be indexed, remove the robots meta and `robots.txt`.
