import importlib.util
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("check_website", ROOT / "scripts" / "check_website.py")
check_website = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check_website)


def test_project_page_passes_static_checks():
    assert check_website.check(ROOT / "website") == []


def test_release_flip_is_detected(tmp_path):
    site = tmp_path / "site"
    shutil.copytree(ROOT / "website", site)
    index = site / "index.html"
    html = index.read_text(encoding="utf-8")
    assert 'data-release="pre"' in html

    # Flipping only the attribute is incomplete: the robots meta and robots.txt still block indexing.
    index.write_text(html.replace('data-release="pre"', 'data-release="public"', 1), encoding="utf-8")
    errors = check_website.check(site)
    assert any("noindex" in e for e in errors) and any("robots.txt" in e for e in errors)

    # The full release-day flip (README.md, "Release day") passes.
    flipped = html.replace('data-release="pre"', 'data-release="public"', 1)
    flipped = flipped.replace('  <meta name="robots" content="noindex, nofollow">\n', "", 1)
    index.write_text(flipped, encoding="utf-8")
    (site / "robots.txt").write_text("User-agent: *\nAllow: /\n")
    assert check_website.check(site) == []


def test_broken_asset_and_external_request_are_reported(tmp_path):
    site = tmp_path / "site"
    shutil.copytree(ROOT / "website", site)
    index = site / "index.html"
    html = index.read_text(encoding="utf-8")
    html = html.replace("static/figures/fig3_gate_candy_paint.png", "static/figures/missing.png")
    html = html.replace("</head>", '<script src="https://example.org/x.js"></script></head>', 1)
    index.write_text(html, encoding="utf-8")
    errors = check_website.check(site)
    assert any("missing.png" in e for e in errors)
    assert any("external request" in e for e in errors)
