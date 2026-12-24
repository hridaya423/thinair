#!/bin/sh
# Rebuild every tree asset. Usage: rebuild.sh <work_dir> <python with numpy, pillow, scipy>
set -e
cd "$(dirname "$0")"
BLENDER="${BLENDER:-/c/Program Files/Blender Foundation/Blender 4.2/blender.exe}"
work=$1
python=$2
[ -f "$work/cards/fan_full_albedo.png" ] || "$BLENDER" --background --python-exit-code 1 --python twigs.py -- "$(cygpath -w "$work/cards")" >/dev/null
"$python" atlas.py "$(cygpath -w "$work/cards")" "$(cygpath -w "$work/atlas")" >/dev/null
"$python" build.py "$(cygpath -w "$work/atlas")" ../../public/models/trees.glb
node bake.mjs "$(cygpath -w "$work/impostors")" "$(cygpath -w "$work/atlas/bake")"
"$python" impostors.py "$(cygpath -w "$work/impostors")" ../../public/textures
