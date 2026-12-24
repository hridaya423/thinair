"""Download every source sample and impulse response. Usage: python fetch.py <source dir>"""

import json
import re
import sys
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

VOCALSET = "https://zenodo.org/api/records/1193957/files/VocalSet.zip/content"
OPENAIR = "https://webfiles.york.ac.uk/OPENAIR/IRs/york-minster/stereo/minster1_000_ortf_48k.wav"

KNIGHT = "Chordophones/Zithers/Upright Piano, Knight"
MEMBRANE = "Membranophones/Struck Membranophones"
IDIO = "Idiophones/Struck Idiophones"

PACKS = {
    "sgossner/VSCO-2-CE": [
        r"Strings/(Violin|Viola|Cello) Section/(susVib|susvib|Spic|spic|pizzT)/",
        r"Strings/Solo Contrabass/(SusNV|Pizz)/",
        r"Strings/Solo Violin/Arco Vib/",
        r"Brass/(F Horn|Tuba|Tenor Trombone)/sus/",
    ],
    "sgossner/VCSL": [
        r"Chordophones/Composite Chordophones/Concert Harp/",
        re.escape(KNIGHT) + r"/Sustains/Player_vl[12]_rr1_[A-G]#?[1-6]\.wav",
        re.escape(KNIGHT) + r"/Releases/",
        MEMBRANE + r"/Frame Drum/",
        MEMBRANE + r"/Bass Drum 2/bassdrum_hit_",
        IDIO + r"/(Glockenspiel|Tubular Bells 1)/",
        r"Idiophones/Friction Idiophones/Wine Glasses/Sustains/",
    ],
    "sfzinstruments/karoryfer-bigcat.cello": [
        r"Samples/sus/.*_(p|mp|mf)_[dg]\.wav",
    ],
}


def get(url, path):
    if path.exists() and path.stat().st_size:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "sample-fetch"})
    with urllib.request.urlopen(request, timeout=120) as response, part.open("wb") as out:
        while block := response.read(1 << 20):
            out.write(block)
    part.replace(path)


def pack_files(repo, patterns, root):
    listing = root / "trees" / (repo.split("/")[1] + ".json")
    get(f"https://api.github.com/repos/{repo}/git/trees/master?recursive=1", listing)
    paths = [t["path"] for t in json.loads(listing.read_text(encoding="utf-8"))["tree"] if t["type"] == "blob"]
    wanted = [p for p in paths if p.endswith(".wav") and any(re.match(x, p) for x in patterns)]
    base = f"https://raw.githubusercontent.com/{repo}/master/"
    return [(base + urllib.parse.quote(p), root / repo.split("/")[1] / p) for p in wanted]


def main():
    root = Path(sys.argv[1])
    jobs = [job for repo, patterns in PACKS.items() for job in pack_files(repo, patterns, root)]
    jobs.append((OPENAIR, root / "ir" / "york-minster.wav"))
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda job: get(*job), jobs))
    print(len(jobs), "sample files ready")
    archive = root / "VocalSet.zip"
    get(VOCALSET, archive)
    target = root / "vocalset"
    if not target.exists():
        with zipfile.ZipFile(archive) as z:
            z.extractall(target, [n for n in z.namelist() if n.startswith("FULL/") and n.endswith(".wav")])
    print("VocalSet ready")


if __name__ == "__main__":
    main()
