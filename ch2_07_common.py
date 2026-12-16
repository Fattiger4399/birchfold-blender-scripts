"""WO-013 paths and schema shared by the two locked runtimes."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BLENDER = Path(r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe")
PYTHON = Path(r"D:\MotionCapture\FreeMocap\runtime\cpython-3.12.13-windows-x86_64-none\python.exe")
MASTER = ROOT / "04_master/ch2_blackanvil_master.blend"
DATA = ROOT / "01_data/ch2_blackanvil"
REGISTRY = ROOT / "00_studio/contracts/ch2_poi_registry.json"
PACKAGE = ROOT / "05_unity_export/ch2_blackanvil"
TERRAIN = PACKAGE / "terrain"
REVIEW = ROOT / "renders/ch2_stage_7"
MANIFEST = PACKAGE / "ch2_unity_manifest.json"
META = TERRAIN / "ch2_terrain_export_meta.json"
RAW = TERRAIN / "ch2_heightmap_1025.raw"
N = 1025

# Collection names come from the linked Stage 5 master, including its two subsets.
COLLECTIONS = {
    "ch2_mine_headframe": "ch2_mine_headframe",
    "ch2_broken_bridge": "ch2_broken_bridge",
    "ch2_hydro_foundry": "ch2_hydro_foundry",
    "ch2_main_furnace": "ch2_main_furnace",
    "ch2_house_v1": "BA_Hewer",
    "ch2_house_v2": "BA_Washer",
    "ch2_house_v3": "BA_Foreman",
    "ch2_slag_inn": "BA_Inn",
    "ch2_cinder_chapel": "BA_Chapel",
    "ch2_winch_tower": "BA_Cliff_Winch",
    "ch2_forge_hall": "Industrial kit | forge hall",
    "ch2_bell_tower": "Watch station | bell tower",
    "ch2_bridge_west": "West | linked fractured bridge end",
    "ch2_bridge_east": "East | linked fractured bridge end",
}
OBJECTS = {
    "ch2_snow_pine": "Prototype | rime spruce",
    "ch2_charred_pine": "Prototype | burnt pine",
    "ch2_canyon_rock": "Prototype | frost-split schist",
    "ch2_viaduct_west": "SM_West coal-road viaduct",
    "ch2_viaduct_east": "SM_East coal-road viaduct",
    "ch2_terminal_north": "SM_Haulage terminal north",
    "ch2_terminal_slag": "SM_Haulage terminal slag",
}
MIN_TRIS = {
    "ch2_mine_headframe": 6000, "ch2_broken_bridge": 8000,
    "ch2_hydro_foundry": 10000, "ch2_main_furnace": 12000,
    "ch2_house_v1": 3500, "ch2_house_v2": 3500, "ch2_house_v3": 3500,
    "ch2_cinder_chapel": 8000,
}


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def write(path, data):
    tmp = path.with_suffix(".writing")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf8")
    tmp.replace(path)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def blender_command(script, *args):
    return [str(BLENDER), "--background", "--factory-startup", "--threads", "6",
            "--python-exit-code", "1", "--python", str(ROOT / "scripts" / script), *args]


def unity(v):
    return [float(v[0]), float(v[2]), float(v[1])]
