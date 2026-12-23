"""Write the data files of the live page (site/, published on GitHub Pages) for this package.

    pip wheel . --no-deps -w site/wheels && python scripts/make_site.py

The page files (index.html, app.js, style.css, worker.js, fonts/) and this script are byte-identical in the three
repositories of the suite; scripts/site_config.py holds what differs: the page texts, the tabs and their controls.
Two files are written. site/panels.json is that configuration. site/defaults.json holds every tab computed at its
starting values by the package itself, so the page is complete before its Python runtime has loaded.
"""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import site_config  # noqa: E402

RUNTIME = "Runs on Pyodide 0.29.5 in a worker thread; the browser caches it after the first visit."


def starting_values(tab: dict) -> dict:
    return {**tab.get("start", {}), **{c["name"]: c["value"] for c in tab["controls"]}}


def config(wheel: str) -> dict:
    page = site_config.PAGE
    links = [{"label": "Code", "href": page["repo"]}, {"label": "Notebooks", "href": page["repo"] + "/tree/main/examples/notebooks"},
             {"label": "Limitations", "href": page["repo"] + "/blob/main/LIMITATIONS.md"}, *page["links"]]
    return {**{k: v for k, v in page.items() if k != "links"}, "wheel": wheel, "links": links, "runtime": RUNTIME,
            "provenance": page["repo"] + "/blob/main/PROVENANCE.md", "module": page["package"] + ".views",
            "cite": citation(page), "tabs": site_config.TABS}


def citation(page: dict) -> dict:
    """Text and BibTeX from CITATION.cff (its flat top-level keys only)."""
    cff = {}
    for row in (ROOT / "CITATION.cff").read_text(encoding="utf-8").splitlines():
        if row[:1].isalpha() and ": " in row:
            key, value = row.split(": ", 1)
            cff.setdefault(key, value.strip().strip('"'))
    year = cff["date-released"][:4]
    who = page["author"]
    return {"text": f"{who}, {cff['title']}, version {cff['version']} ({year}). {page['repo']}",
            "bibtex": f"@software{{{page['package']}_{cff['version'].replace('.', '_')},\n  author  = {{{who}}},\n"
                      f"  title   = {{{cff['title']}}},\n  version = {{{cff['version']}}},\n  year    = {{{year}}},\n"
                      f"  url     = {{{page['repo']}}}\n}}"}


def defaults() -> dict:
    views = importlib.import_module(site_config.PAGE["package"] + ".views")
    out = {}
    for tab in site_config.TABS:
        view = getattr(views, tab["view"])(**starting_values(tab))
        if "refusal" in view:
            sys.exit(f"tab {tab['id']} starts at conditions the package refuses: {view['refusal']}")
        out[tab["id"]] = view
    return out


def main() -> None:
    wheels = sorted((SITE / "wheels").glob("*.whl"))
    if len(wheels) != 1:
        sys.exit(f"expected one wheel in site/wheels/, found {len(wheels)}; run: pip wheel . --no-deps -w site/wheels")
    for name, data in (("panels.json", config(f"wheels/{wheels[0].name}")), ("defaults.json", defaults())):
        (SITE / name).write_text(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(f"wrote site/panels.json and site/defaults.json ({len(site_config.TABS)} tabs, wheel {wheels[0].name})")


if __name__ == "__main__":
    main()
