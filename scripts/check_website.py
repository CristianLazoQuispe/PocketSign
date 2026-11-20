"""Static checks for the project page in website/ (standard library only).

Run before deploying (the Pages workflow does) or locally:

    python scripts/check_website.py            # checks website/
    python scripts/check_website.py --root path/to/site

It fails (exit code 1) when:
  - a local href/src/srcset or CSS url() does not resolve to a file inside the site;
  - an in-page anchor (#id) has no matching id;
  - the page would make an external request (stylesheet, script, font, image or iframe from another origin);
    plain outbound links (<a href="https://...">) are allowed;
  - the release mode is inconsistent: data-release="pre" requires <meta name="robots" content="noindex...">
    and a robots.txt that disallows "/"; data-release="public" requires both to be gone;
  - the site is 15 MB or larger, or contains a machine-specific path.
"""

from __future__ import annotations

import argparse
import re
import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

MAX_BYTES = 15 * 1024 * 1024
TEXT_SUFFIXES = {".html", ".css", ".js", ".txt", ".md", ".svg", ".json"}
FORBIDDEN = [re.compile(p) for p in (r"/(?:home|data)/[A-Za-z0-9_]", r"file://")]  # machine-specific paths


class _PageParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.ids: set[str] = set()
        self.links: list[tuple[str, str, str]] = []  # (tag, attribute, value)
        self.release: str | None = None
        self.robots: str | None = None

    def handle_starttag(self, tag, attrs):
        a = {k: (v or "") for k, v in attrs}
        if tag == "html":
            self.release = a.get("data-release")
        if "id" in a:
            self.ids.add(a["id"])
        if tag == "meta" and a.get("name", "").lower() == "robots":
            self.robots = a.get("content", "")
        for attr in ("href", "src"):
            if attr in a:
                self.links.append((tag, attr, a[attr]))
        if "srcset" in a:
            for part in a["srcset"].split(","):
                if part.strip():
                    self.links.append((tag, "srcset", part.strip().split()[0]))
        if tag == "use" and "xlink:href" in a:
            self.links.append((tag, "href", a["xlink:href"]))


def _is_external(value: str) -> bool:
    return bool(urlsplit(value).scheme) or value.startswith("//")


def _resolve(root: Path, base: Path, value: str) -> Path | None:
    path = unquote(urlsplit(value).path)
    if not path:
        return None
    target = (root / path.lstrip("/")) if path.startswith("/") else (base.parent / path)
    return target.resolve()


def check(root: Path) -> list[str]:
    errors: list[str] = []
    root = root.resolve()
    index = root / "index.html"
    if not index.is_file():
        return [f"missing {index}"]

    page = _PageParser()
    page.feed(index.read_text(encoding="utf-8"))

    # Links and assets of the page.
    for tag, attr, value in page.links:
        if value.startswith(("mailto:", "data:", "javascript:")):
            continue
        if value.startswith("#"):
            if value != "#" and value[1:] not in page.ids:
                errors.append(f"index.html: <{tag} {attr}> points to missing anchor {value}")
            continue
        if _is_external(value):
            # Only navigation links may leave the site; anything the browser would fetch may not.
            if tag not in ("a",) and not (tag == "link" and attr == "href" and _is_canonical(index, value)):
                errors.append(f"index.html: external request <{tag} {attr}={value}>")
            continue
        target = _resolve(root, index, value)
        if target is None or not target.is_file() or root not in target.parents:
            errors.append(f"index.html: <{tag} {attr}={value}> does not resolve to a file in the site")

    # CSS url() references.
    for css in root.rglob("*.css"):
        for value in re.findall(r"url\(\s*['\"]?([^'\")]+)['\"]?\s*\)", css.read_text(encoding="utf-8")):
            if value.startswith("data:"):
                continue
            if _is_external(value):
                errors.append(f"{css.relative_to(root)}: external url({value})")
                continue
            target = _resolve(root, css, value)
            if target is None or not target.is_file():
                errors.append(f"{css.relative_to(root)}: url({value}) does not resolve")
        for value in re.findall(r"@import\s+['\"]?([^'\";]+)", css.read_text(encoding="utf-8")):
            if _is_external(value):
                errors.append(f"{css.relative_to(root)}: external @import {value}")

    # Release mode.
    robots_txt = root / "robots.txt"
    disallow_all = robots_txt.is_file() and re.search(r"(?im)^\s*disallow:\s*/\s*$", robots_txt.read_text())
    noindex = page.robots is not None and "noindex" in page.robots.lower()
    if page.release == "pre":
        if not noindex:
            errors.append('data-release="pre" but index.html has no <meta name="robots" content="noindex">')
        if not disallow_all:
            errors.append('data-release="pre" but robots.txt does not disallow "/"')
    elif page.release == "public":
        if noindex:
            errors.append('data-release="public" but the robots noindex meta is still present')
        if disallow_all:
            errors.append('data-release="public" but robots.txt still disallows "/"')
    else:
        errors.append(f'<html data-release> must be "pre" or "public", found {page.release!r}')

    # Size and machine-specific strings.
    total = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    if total >= MAX_BYTES:
        errors.append(f"site is {total / 1e6:.1f} MB, limit {MAX_BYTES / 1e6:.0f} MB")
    for path in root.rglob("*"):
        if path.is_file() and path.suffix in TEXT_SUFFIXES:
            text = path.read_text(encoding="utf-8", errors="replace")
            for pat in FORBIDDEN:
                if pat.search(text):
                    errors.append(f"{path.relative_to(root)}: contains {pat.pattern!r}")
    return errors


def _is_canonical(index: Path, value: str) -> bool:
    text = index.read_text(encoding="utf-8")
    return bool(re.search(r'<link[^>]+rel="canonical"[^>]+href="' + re.escape(value) + '"', text))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1] / "website")
    args = ap.parse_args(argv)
    errors = check(args.root)
    for e in errors:
        print(f"ERROR {e}")
    if not errors:
        size = sum(p.stat().st_size for p in args.root.rglob("*") if p.is_file())
        print(f"website OK ({size / 1e6:.2f} MB)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
