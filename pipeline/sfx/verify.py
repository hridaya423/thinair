"""earshot reading of every delivered file: match to its brief, AudioSet tags, off-target classes, realness."""
import json
import sys
import warnings

import dsp
from paths import OUT, WORK
from queries import NEEDS
from screen import Ears, normalised

warnings.filterwarnings("ignore")


def main(names):
    from earshot.realness import realness
    table = json.loads((OUT / "sfx.json").read_text("utf8"))
    path = WORK / "verify.json"
    report = json.loads(path.read_text("utf8")) if path.exists() else {}
    ears = Ears()
    for name in names or table:
        files = table[name]["files"]
        clips = [normalised(dsp.load(OUT / f, 1)) for f in files]
        rows = list(ears.judge(name, clips))
        for file, row in zip(files, rows):
            judged = realness(str(OUT / file), cache=False)
            row["file"], row["p_real"], row["verdict"] = file, round(judged["p_real"], 2), judged["verdict"]
        report[name] = rows
        path.write_text(json.dumps(report, indent=1), "utf8")
        print(name, flush=True)
        for r in rows:
            print(f"   {r['file']:22} z{r['z']:5.2f} real {r['p_real']:.2f} {r['verdict'][:9]:9} "
                  f"{', '.join(f'{t} {p:.2f}' for t, p in r['tags'][:3])} | {r['off']}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
