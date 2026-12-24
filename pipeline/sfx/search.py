"""Freesound search (public HTML, CC0 and CC BY filters only). Writes candidates.json."""
import html
import json
import re
import sys
import time

import requests

from paths import WORK
from queries import NEEDS

LICENCES = {"CC0": "Creative Commons 0", "CC BY": "Attribution"}
AGENT = {"User-Agent": "game-sfx-sourcing/1.0"}
session = requests.Session()


def get(url, headers={}, **kw):
    for attempt in range(4):
        r = session.get(url, headers={**AGENT, **headers}, timeout=120, **kw)
        if r.status_code in (200, 206):
            time.sleep(0.8)
            return r
        print("retry", r.status_code, url, file=sys.stderr)
        time.sleep(20 * (attempt + 1))
    r.raise_for_status()


def search(text, licence, lo, hi):
    params = {"q": text, "f": f'license:"{LICENCES[licence]}" duration:[{lo} TO {hi}]'}
    page = get("https://freesound.org/search/", params=params).text
    for block in page.split('class="bw-player"')[1:]:
        attr = dict(re.findall(r'data-([a-z-]+)="([^"]*)"', block[:2500]))
        if "sound-id" not in attr:
            continue
        sid = int(attr["sound-id"])
        yield {
            "id": sid,
            "user": html.unescape(attr["username"]),
            "uid": int(attr["user-id"]),
            "title": html.unescape(attr["title"]),
            "duration": float(attr["duration"]),
            "downloads": int(attr.get("num-downloads", 0)),
            "licence": licence,
            "url": f"https://freesound.org/people/{attr['username']}/sounds/{sid}/",
            "preview": f"https://cdn.freesound.org/previews/{sid // 1000}/{sid}_{attr['user-id']}-hq.ogg",
        }


def main(names):
    path = WORK / "candidates.json"
    out = json.loads(path.read_text("utf8")) if path.exists() else {}
    for name in names:
        lo, hi = NEEDS[name][2]
        found = {}
        for text in NEEDS[name][3]:
            for licence in LICENCES:
                for rank, hit in enumerate(search(text, licence, lo, hi)):
                    found.setdefault(hit["id"], {**hit, "query": text, "rank": rank})
        out[name] = list(found.values())
        print(name, len(found), flush=True)
        path.write_text(json.dumps(out, indent=1), "utf8")


if __name__ == "__main__":
    main(sys.argv[1:] or list(NEEDS))
