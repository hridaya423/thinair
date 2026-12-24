import sys,shutil
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

here = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0,str(here.parent/'ice'))
import surfaces

out = here.parents[2]/'.cache/front'
tmp = out/'cloth'
(tmp/'ice').mkdir(exist_ok=True)
shutil.copyfile(out/'fuzz.bin',tmp/'fuzz.bin')
surfaces.scatter(surfaces.load(out),tmp)
rows = np.fromfile(tmp/'ice/stage.bin','<f4').reshape(-1,10)
shapes = surfaces.read(out/'ice.glb')
tri = []
for k in range(12):
    crystals = rows[(rows[:,8]==k)&(rows[:,1]<.077)]
    crystals = crystals[crystals[:,9]>.56]
    mesh = shapes[f'crystal_{k:02}'][0].reshape(-1,3)
    q = crystals[:,[3,5,4,6]]*[1,-1,1,1]
    p = crystals[:,[0,2,1]]*[1,-1,1]
    points = (mesh@Rotation.from_quat(q).as_matrix().transpose(0,2,1))*crystals[:,None,7:8]+p[:,None]
    tri.append(points.astype('f').reshape(-1,3))
np.save(tmp/'crystals.npy',np.concatenate(tri))
