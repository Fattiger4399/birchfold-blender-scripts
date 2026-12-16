"""WO-018 source locations, including translation of historical export manifests."""
import json
from pathlib import Path
from functools import lru_cache

ROOT = Path(__file__).resolve().parents[1]
ASSET_ROOT = ROOT / "02_assets"
REGISTRY = ASSET_ROOT / "asset_tags_registry.json"
BLENDER = Path(r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe")


@lru_cache(maxsize=1)
def registry():
    return json.loads(REGISTRY.read_text(encoding="utf-8"))


def library_paths(chapter=None):
    for rel, entries in registry()["libraries"].items():
        if chapter is None or any("chapter:" + chapter in e["tags"] for e in entries.values()):
            yield ASSET_ROOT / rel


def library_path(name):
    filename = Path(name).with_suffix(".blend").name
    matches = [path for path in library_paths() if path.name == filename]
    if len(matches) != 1:
        raise ValueError(f"Unregistered or ambiguous asset library: {name}")
    return matches[0]


def migrated_path(path):
    """Translate only known pre-migration workspace locations."""
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    if path.is_relative_to(ASSET_ROOT):
        parts = path.relative_to(ASSET_ROOT).parts
        if parts:
            prefix, sep, category = parts[0].partition("_")
            if sep and prefix.isdecimal() and category in registry()["catalogs"]:
                return ASSET_ROOT.joinpath(category, *parts[1:])
    if path.parent in (ASSET_ROOT, ASSET_ROOT / "ch2_blackanvil") and path.suffix == ".blend":
        return library_path(path.name)
    for name, directory in (("external_foliage_library", "foliage"),
                            ("external_terrain_pbr", "materials_pbr")):
        old = ASSET_ROOT / name
        if path.is_relative_to(old):
            return ASSET_ROOT / directory / name / path.relative_to(old)
    return path


def scene_paths():
    return sorted((ROOT / "03_dioramas").glob("*.blend")) + sorted((ROOT / "04_master").glob("*.blend"))
