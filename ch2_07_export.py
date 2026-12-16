"""WO-013 entry point. Run using the prescribed system Python with -B."""
import os
import subprocess
import sys
import tempfile
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0,str(Path(__file__).resolve().parent))

import numpy as np
from PIL import Image, ImageDraw
from ch2_07_common import PYTHON, ROOT, DATA, REVIEW, RAW, N, TERRAIN, blender_command


def terrain_images(surfaces):
    h = np.fromfile(RAW, "<u2").reshape(N,N)
    Image.fromarray(np.ascontiguousarray(h[::-1])).save(TERRAIN/"ch2_heightmap_preview.png")
    size = 1024
    with Image.open(DATA/"cinder_mask.png") as source:
        source.resize((size,size), Image.Resampling.BILINEAR).save(TERRAIN/"cinder_mask.png")
    # The master already excludes the overhead cable route and the broken span
    # from its ground-road distance field. Sample texel centres in physical space.
    grid = surfaces["road_distance"]
    nx, nz = grid.shape[1], grid.shape[0]
    u = (np.arange(size)+.5)/size*(nx-1)
    v = (1-(np.arange(size)+.5)/size)*(nz-1)
    ix, iz = u.astype(int), v.astype(int)
    a, b = u-ix, (v-iz)[:,None]
    lower = grid[iz[:,None],ix]*(1-a) + grid[iz[:,None],ix+1]*a
    upper = grid[iz[:,None]+1,ix]*(1-a) + grid[iz[:,None]+1,ix+1]*a
    distance = lower*(1-b)+upper*b
    weight = np.clip((4.3-distance)/(4.3-2.1),0,1)
    Image.fromarray(np.rint(weight*255).astype("uint8")).save(TERRAIN/"roads_mask.png")
    # Rasterize individual strips so clipped channel ends remain well-defined.
    ss = size*4
    image = Image.new("L", (ss, ss))
    canvas = ImageDraw.Draw(image)
    banks = surfaces["banks"]
    for first, last in zip(banks,banks[1:]):
        quad = [first[0],first[1],last[1],last[0]]
        canvas.polygon([(float(x)/1000*ss,(1-float(z)/650)*ss) for x,z in quad],fill=255)
    image.resize((size,size), Image.Resampling.BOX).save(TERRAIN/"river_mask.png")


def main():
    assert Path(sys.executable).samefile(PYTHON)
    REVIEW.mkdir(parents=True,exist_ok=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    with tempfile.TemporaryDirectory(dir=REVIEW,prefix="survey-") as scratch:
        surfaces = Path(scratch)/"terrain.npz"
        subprocess.run(blender_command("ch2_07_scene.py","--",str(surfaces)),check=True,cwd=ROOT,env=env)
        with np.load(surfaces) as survey:
            terrain_images(survey)
    subprocess.run([str(PYTHON),"-B",str(ROOT/"scripts/qa_ch2_stage7.py")],check=True,cwd=ROOT,env=env)


if __name__ == "__main__":
    main()
