"""Rebind old relative asset links, reopening a staged copy before replacing each scene."""
import os
import shutil
import sys
import tempfile
import uuid
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from asset_library_paths import BLENDER, ROOT, migrated_path, scene_paths


def library_target(lib):
    return Path(bpy.path.abspath(lib.filepath, library=lib.parent)).resolve()


def link_errors():
    return {
        "missing_libraries": [lib.filepath for lib in bpy.data.libraries
                              if lib.is_missing or not library_target(lib).is_file()],
        "broken_linked_objects": [o.name for o in bpy.data.objects if o.library and o.is_missing],
        "broken_linked_ids": [i.name for i in bpy.data.user_map() if i.library and i.is_missing],
    }


def snapshot():
    return sorted((item.bl_rna.identifier, item.name, item.library.name if item.library else "")
                  for item in bpy.data.user_map() if not isinstance(item, bpy.types.Library)
                  and not (isinstance(item, bpy.types.Image) and item.type == "RENDER_RESULT"))


def verify():
    errors = link_errors()
    if any(errors.values()):
        raise RuntimeError(errors)


def rebind(path):
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False)
    paths = [library_target(lib) for lib in bpy.data.libraries]
    if all(old == migrated_path(old) for old in paths):
        verify()
        return 0
    # Load all IDs at their *old* paths in an isolated mirror. Saving missing
    # placeholders can lose nested collection instances and mesh dependencies.
    with tempfile.TemporaryDirectory(prefix="wo018-links-") as tmp:
        mirror = Path(tmp)
        working = mirror / path.relative_to(ROOT)
        working.parent.mkdir(parents=True)
        shutil.copyfile(path, working)
        for old in paths:
            target = migrated_path(old)
            alias = mirror / old.relative_to(ROOT)
            alias.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(target, alias)
        bpy.ops.wm.open_mainfile(filepath=str(working), load_ui=False)
        verify()
        before = snapshot()
        changed = 0
        for lib in bpy.data.libraries:
            if lib.parent:
                continue
            old = ROOT / library_target(lib).relative_to(mirror)
            new = migrated_path(old)
            if new != old:
                lib.filepath = "//" + os.path.relpath(new, path.parent)
                changed += 1
        stage = path.with_name(f".{path.stem}.{uuid.uuid4().hex}.blend")
        try:
            bpy.context.preferences.filepaths.save_version = 0
            bpy.ops.wm.save_as_mainfile(filepath=str(stage), relative_remap=False, copy=True, compress=True)
            bpy.ops.wm.open_mainfile(filepath=str(stage), load_ui=False)
            verify()
            after = snapshot()
            if after != before:
                raise ValueError(f"{path.name}: ID difference: lost={set(before)-set(after)}, added={set(after)-set(before)}")
            os.replace(stage, path)
        finally:
            stage.unlink(missing_ok=True)
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False)
    verify()
    return changed


if __name__ == "__main__":
    if not bpy.app.background or not BLENDER.samefile(bpy.app.binary_path):
        raise RuntimeError("Requires the designated Blender background executable")
    for path in scene_paths():
        print(f"{path.name}: {rebind(path)} rebound, verified", flush=True)
