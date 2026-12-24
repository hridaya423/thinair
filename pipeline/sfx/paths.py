import os
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
WORK = Path(os.environ.get(
    "SFX_WORK",
    Path(tempfile.gettempdir()) / "claude/09e3c3ffbb111061/5f2c9868-71ce-4c92-ab5d-13d1c94b19cf/scratchpad/sfx",
))
RAW = WORK / "raw"
OUT = REPO / "public/audio/sfx"
CREDITS = REPO / "docs/credits/sfx.md"
RATE = 48000
