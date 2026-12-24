import sys, pathlib
sys.dont_write_bytecode = True
sys.path[:0] = [str(p) for p in pathlib.Path(__file__).resolve().parents[:2]]
from loom import bpy,bake
from mask import mask
from coat import coat

bpy.ops.wm.read_factory_settings(use_empty=True)
mask()
coat()
bake()
