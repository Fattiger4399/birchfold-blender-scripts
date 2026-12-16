"""Stage 4 shared, terrain-only survey and portable collection instances. Blender Python."""
import math
from numbers import Real
from asset_library_paths import library_paths
from pathlib import Path

import bpy
from bpy.app.handlers import persistent

ROOT = Path(__file__).resolve().parents[1]
MASTER = ROOT / '04_master/birchfold_master.blend'
OUT = ROOT / 'renders/stage_4'
_OWNER = 'stage4_collection_owner'
_sample = None
_assets = {}


@persistent
def close_ground(*_):
    """Discard the transient scene, also before any save/open. Call after editing the terrain."""
    global _sample
    if _sample is not None:
        scene, _, _ = _sample
        _sample = None
        bpy.data.scenes.remove(scene)


for _handlers in (bpy.app.handlers.save_pre, bpy.app.handlers.load_pre):
    _handlers.append(close_ground)


def ground(x, y):
    global _sample
    if _sample is None:
        land = bpy.context.scene.objects['Terrain_Surface']
        scene = bpy.data.scenes.new('Stage 4 · transient terrain survey')
        scene.collection.objects.link(land)
        with bpy.context.temp_override(scene=scene, view_layer=scene.view_layers[0]):
            graph = bpy.context.evaluated_depsgraph_get()
        _sample = scene, graph, land
    scene, graph, land = _sample
    hit, point, _, _, obj, _ = scene.ray_cast(graph, (x, y, 250), (0, 0, -1))
    if not hit or obj.original != land:
        raise ValueError(f'No surveyed terrain at ({x:.3f}, {y:.3f})')
    return point.z


def folder(parent, name):
    if name in parent.children:
        return parent.children[name]
    if bpy.data.collections.get((name, None)) is not None:
        raise ValueError(f'{name!r} already exists outside {parent.name!r}')
    col = bpy.data.collections.new(name)
    parent.children.link(col)
    return col


def clear_owned(col, owner):
    """Unlink only locally generated objects with this owner; keep every other user intact."""
    for obj in list(col.objects):
        if obj.library is None and obj.get(_OWNER) == owner:
            col.objects.unlink(obj)
            if not obj.users:
                bpy.data.objects.remove(obj)


def owned_folder(parent, name):
    """Start/restart one exclusive child. put() tags its instances for the next run."""
    if name in parent.children and parent.children[name].get(_OWNER) != name:
        raise ValueError(f'Refusing to adopt existing {name!r}')
    col = folder(parent, name)
    col[_OWNER] = name
    clear_owned(col, name)
    return col


def _asset(name):
    if not _assets:
        for file in sorted(library_paths('ch01')):
            with bpy.data.libraries.load(str(file), link=True) as (src, _):
                for key in src.collections:
                    if key.startswith('Asset_'):
                        if key in _assets:
                            raise ValueError(f'Ambiguous library asset: {key}')
                        _assets[key] = file
    file = _assets[name]
    for col in bpy.data.collections:
        if col.name == name and col.library and Path(bpy.path.abspath(col.library.filepath)).resolve() == file:
            return col
    with bpy.data.libraries.load(str(file), link=True, relative=True) as (_, dst):
        dst.collections = [name]
    src = dst.collections[0]
    if src is None or src.library is None:
        raise RuntimeError(f'Cannot link {file.name}: {name}')
    return src


def put(col, asset, name, x, y, *, yaw=0, scale=1, sink=0, lift=0, tilt=(0, 0)):
    """Link the named library collection and seat an Empty. Angles are degrees; lengths metres."""
    if bpy.data.objects.get((name, None)) is not None:
        raise ValueError(f'Local object {name!r} already exists')
    src = _asset(asset)
    z = ground(x, y)
    obj = bpy.data.objects.new(name, None)
    obj.instance_type = 'COLLECTION'
    obj.instance_collection = src
    obj.empty_display_size = .35
    obj.location = (x, y, z - sink + lift)
    obj.rotation_euler = tuple(map(math.radians, (*tilt, yaw)))
    obj.scale = (scale,) * 3 if isinstance(scale, Real) else scale
    obj['ground_z'], obj['sink'], obj['lift'] = z, sink, lift
    if _OWNER in col:
        obj[_OWNER] = col[_OWNER]
    col.objects.link(obj)
    return obj
