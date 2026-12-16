"""Apply the registry to local Blender assets, or verify and export native tags with -- --inspect PATH."""
import json
import os
import sys
import tempfile
import time
import uuid
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from asset_library_paths import ASSET_ROOT, BLENDER, registry


def native_ids():
    return {item.name: item for pool in (bpy.data.collections, bpy.data.objects)
            for item in pool if item.asset_data and not item.library}


def valid_preview(item):
    preview = item.preview
    if not preview or min(preview.image_size) < 32:
        return False
    pixels = set(preview.image_pixels[:])
    return len(pixels) > 8


def verify(rel, entries, catalog_id):
    actual = native_ids()
    if actual.keys() != entries.keys():
        raise ValueError(f"{rel}: native IDs differ: {actual.keys() ^ entries.keys()}")
    tags = {}
    for name, spec in entries.items():
        item = getattr(bpy.data, spec["type"])[name]
        data = item.asset_data
        names = [tag.name for tag in data.tags]
        if (sorted(names) != sorted(spec["tags"]) or data.catalog_id != catalog_id
                or spec["description"] not in data.description or not valid_preview(item)):
            raise ValueError(f"{rel} / {name}: tags, catalog, description or preview mismatch")
        tags[name] = names
    return tags


def tag(item, spec, catalog_id):
    item.asset_mark()
    data = item.asset_data
    for tag in list(data.tags):
        data.tags.remove(tag)
    for name in spec["tags"]:
        data.tags.new(name)
    data.catalog_id = catalog_id
    if spec["description"] not in data.description:
        data.description = (spec["description"] + "。" + data.description).strip()
    item.asset_generate_preview()
    deadline = time.monotonic() + 90
    while bpy.app.is_job_running("RENDER_PREVIEW") and time.monotonic() < deadline:
        time.sleep(0.1)
    if not valid_preview(item) and item.name == "ch2_town_kit":
        # The top of this kit contains collection instances. The default preview
        # engine frames their empty origins. Use the library's fitted hero camera.
        scene = bpy.context.scene
        render = scene.render
        previous = render.filepath, render.resolution_percentage, render.image_settings.file_format
        try:
            with tempfile.TemporaryDirectory(prefix="wo018-preview-") as directory:
                render.filepath = str(Path(directory) / "kit.png")
                render.resolution_percentage = 32
                render.image_settings.file_format = "PNG"
                bpy.ops.render.render(write_still=True)
                with bpy.context.temp_override(id=item):
                    bpy.ops.ed.lib_id_load_custom_preview(filepath=render.filepath)
        finally:
            render.filepath, render.resolution_percentage, render.image_settings.file_format = previous
    if not valid_preview(item):
        raise ValueError(f"No rendered thumbnail for {item.name}")


def main(inspect_path=None):
    if not bpy.app.background or bpy.app.version[:2] != (5, 2) or not BLENDER.samefile(bpy.app.binary_path):
        raise RuntimeError("Requires the designated Blender 5.2 background executable")
    spec = registry()
    if not inspect_path:
        catalogs = ["VERSION 1", ""]
        for cat in spec["catalogs"].values():
            catalogs.append(f"{cat['id']}:{cat['name']}:{cat['name']}")
        (ASSET_ROOT / "blender_assets.cats.txt").write_text("\n".join(catalogs) + "\n", encoding="utf-8")
    report = {}
    for rel, entries in spec["libraries"].items():
        path = ASSET_ROOT / rel
        catalog_id = spec["catalogs"][Path(rel).parts[0]]["id"]
        bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False)
        try:
            report[rel] = verify(rel, entries, catalog_id)
            continue
        except ValueError:
            if inspect_path:
                raise
        for name, entry in entries.items():
            item = getattr(bpy.data, entry["type"])[name]
            if item.library:
                raise ValueError(f"Expected local data in {rel}: {name}")
            tag(item, entry, catalog_id)
        stage = path.with_name(f".{path.stem}.{uuid.uuid4().hex}.blend")
        try:
            bpy.context.preferences.filepaths.save_version = 0
            bpy.ops.wm.save_as_mainfile(filepath=str(stage), copy=True, compress=True)
            bpy.ops.wm.open_mainfile(filepath=str(stage), load_ui=False)
            report[rel] = verify(rel, entries, catalog_id)
            os.replace(stage, path)
        finally:
            stage.unlink(missing_ok=True)
    if inspect_path:
        Path(inspect_path).write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    print(f"Verified {len(report)} libraries, {sum(map(len, report.values()))} native assets", flush=True)


if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if args and (len(args) != 2 or args[0] != "--inspect"):
        raise ValueError("Expected -- --inspect output.json")
    main(args[1] if args else None)
