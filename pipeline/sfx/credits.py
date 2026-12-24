"""Writes docs/credits/sfx.md for the sources the recipes use, reading each licence off the source's own page."""
import re

from paths import CREDITS, WORK
from recipes import LOOPS, SHOTS
from search import get
from shortlist import index

LICENCE_LINK = re.compile(r"https?://creativecommons\.org/((?:publicdomain|licenses)/[a-z-]+/[\d.]+)")
NAMES = {
    "publicdomain/zero/1.0": "CC0 1.0",
    "licenses/by/3.0": "CC BY 3.0",
    "licenses/by/4.0": "CC BY 4.0",
}
HEADER = """# Sound effect sources

Files are in `public/audio/sfx/`. All sources are Freesound recordings, taken as their HQ previews.
Every file is modified: trimmed, filtered, sometimes denoised, re-pitched, layered, looped or convolved, then level
matched. CC BY licence texts are at https://creativecommons.org/licenses/by/4.0/ and /by/3.0/.

| Files | Title | Author | URL | Licence |
|---|---|---|---|---|
"""


def uses():
    """{source id: output names that contain it}, impulse responses included."""
    found = {}
    takes = [(name, spec["layers"]) for name, spec in LOOPS.items()]
    takes += [(f"{name}_{i}", v) for name, spec in SHOTS.items() for i, v in enumerate(spec["variants"], 1)]
    for output, layers in takes:
        for layer in layers:
            for sid in (layer["id"], layer.get("ir")):
                if sid is not None:
                    found.setdefault(sid, {})[output] = None
    return found


def licence(hit):
    page = WORK / "pages" / f"{hit['id']}.html"
    if not page.exists():
        page.write_text(get(hit["url"]).text, "utf8")
    links = set(LICENCE_LINK.findall(page.read_text("utf8")))
    if len(links) != 1 or not links <= NAMES.keys():
        raise SystemExit(f"{hit['url']}: cannot accept licence {sorted(links)}")
    return NAMES[links.pop()]


def cell(text):
    return " ".join(text.split()).replace("|", "/")


def main():
    (WORK / "pages").mkdir(exist_ok=True)
    known = index()
    rows = []
    for sid, outputs in uses().items():
        hit = known[sid]
        rows.append(f"| {', '.join(outputs)} | {cell(hit['title'])} | {cell(hit['user'])} | {hit['url']} "
                    f"| {licence(hit)} |")
    CREDITS.parent.mkdir(parents=True, exist_ok=True)
    CREDITS.write_text(HEADER + "\n".join(rows) + "\n", "utf8")
    print(len(rows), "sources,", sum("CC BY" in r for r in rows), "need attribution")


if __name__ == "__main__":
    main()
