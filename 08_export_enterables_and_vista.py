"""Stage 8. Run the AGENTS.md Blender --background --factory-startup --python-exit-code 1 --python this_file.
Build only derivative assets. Reimport the three FBXs and render QA before publishing any of them.
"""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from asset_library_paths import migrated_path
from unity7_assets import principled, require

BLENDER = Path(r'C:\Program Files\Blender Foundation\Blender 5.2\blender.exe')
PACKAGE = ROOT / '05_unity_export'
OUT, PLATES = PACKAGE / 'enterable_vista', ROOT / 'renders/stage_8'
ASSETS = {'church': ('Asset_Timber_Church_Enterable', 'Asset_Wooden_Church'),
          'farmhouse': ('Asset_Farmhouse_A_Enterable', 'Asset_Farmhouse_A')}
GROUPS = ['EXT_Foundation_Floor', 'EXT_LowerWalls', 'EXT_UpperWalls_Roof', 'INT_Door_Pivot', 'INT_Props']
CHANNELS = {'base_color': 'Base Color', 'normal': 'Normal', 'roughness': 'Roughness', 'emission': 'Emission Color', 'metallic_map': 'Metallic'}


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')


def unity(v):
    return [float(v[i]) for i in (0, 2, 1)]


def bind_materials(parts, source, out):
    """Old UV islands retain their exact Stage 7 maps, even if the FBX reader discarded a socket."""
    old = {r['name']: r for r in source['materials']}; rows = []
    for mat in sorted({m for obj in parts if obj.type == 'MESH' for m in obj.data.materials if m}, key=lambda m: m.name):
        bs = principled(mat); tree = mat.node_tree; row = dict(name=mat.name)
        ref = old.get(mat.name)
        if ref:
            for k in ('opacity', 'metallic', 'emission_strength', 'transmission', 'source_name'):
                row[k] = ref[k]
            for ch, socket in CHANNELS.items():
                if ch not in ref: continue
                src = PACKAGE / ref[ch]; dst = out / ref[ch]; dst.parent.mkdir(exist_ok=True, parents=True)
                if not dst.exists(): shutil.copyfile(src, dst)
                # Carry the actual baker's linear roughness and tangent normal, not FBX Phong shininess.
                image = bpy.data.images.load(str(dst), check_existing=True)
                image.colorspace_settings.name = 'sRGB' if ch in ('base_color', 'emission') else 'Non-Color'
                tex = tree.nodes.new('ShaderNodeTexImage'); tex.image = image; color = tex.outputs['Color']
                if ch == 'normal':
                    n = tree.nodes.new('ShaderNodeNormalMap'); tree.links.new(color, n.inputs['Color']); color = n.outputs['Normal']
                tree.links.new(color, bs.inputs[socket]); row[ch] = ref[ch]
            bs.inputs['Alpha'].default_value = ref['opacity']; bs.inputs['Metallic'].default_value = ref['metallic']; bs.inputs['Emission Strength'].default_value = ref['emission_strength']
        else:
            row.update(metallic=float(bs.inputs['Metallic'].default_value), opacity=float(bs.inputs['Alpha'].default_value), roughness_scalar=float(bs.inputs['Roughness'].default_value), base_color_linear=list(bs.inputs['Base Color'].default_value)[:3])
            for ch, socket in CHANNELS.items():
                feed = bs.inputs[socket]
                if not feed.is_linked: continue
                n = feed.links[0].from_node
                if ch == 'normal' and n.type == 'NORMAL_MAP': n = n.inputs['Color'].links[0].from_node
                if n.type != 'TEX_IMAGE' or not n.image: raise ValueError(f'{mat.name}: unbaked {ch} input')
                path = Path(bpy.path.abspath(n.image.filepath, library=n.image.library)).resolve()
                if not path.is_file() or not path.is_relative_to(out): raise ValueError(f'Non-deliverable texture: {path}')
                row[ch] = path.relative_to(out).as_posix()
        rows.append(row)
    return rows


def building(kind, out, original):
    from stage8_shells import build
    from stage8_interiors import build_interiors
    bpy.ops.wm.read_factory_settings(use_empty=True)
    name, old = ASSETS[kind]; ctx = build(kind, out); root = ctx['root']; report = ctx['report']
    assert root.name == name and not root.parent and np.allclose(root.matrix_world, np.eye(4))
    props, anchors = build_interiors(kind, root.users_collection[0], floor_z=report['floor_z'], texture_dir=out/'textures/Interior')
    props.parent = root; bpy.context.view_layer.update()
    for light in anchors:
        if not light.parent:
            light.parent = props; light.matrix_parent_inverse = props.matrix_world.inverted()
    bpy.context.view_layer.update(); parts = [root, *root.children_recursive]
    assert sorted(x.name for x in root.children) == sorted(GROUPS), [x.name for x in root.children]
    assert all(x.type == 'MESH' for x in root.children) and ctx['collider'].parent.name == GROUPS[0]
    mats = bind_materials(parts, original, out)
    bpy.ops.object.select_all(action='DESELECT')
    for ob in parts: ob.select_set(True)
    bpy.context.view_layer.objects.active = root
    file = name + '.fbx'
    from bpy_extras.io_utils import axis_conversion
    from mathutils import Matrix
    # Blender 5.2's FBX bake applies the inverse basis twice below a mesh parent (ramp and light empties).
    basis = axis_conversion(to_forward='-Z',to_up='Y').to_4x4() @ Matrix.Scale(100.,4)
    nested = {o:o.matrix_world.copy() for o in parts if o.parent and o.parent.parent}
    assert all(o.parent.parent == root for o in nested)
    try:
        for ob,world in nested.items(): ob.matrix_world = basis @ world
        bpy.context.view_layer.update()
        require(bpy.ops.export_scene.fbx(filepath=str(out/file), use_selection=True, object_types={'MESH','EMPTY'}, bake_anim=False,
                axis_forward='-Z', axis_up='Y', apply_unit_scale=True, apply_scale_options='FBX_SCALE_NONE', bake_space_transform=True,
                use_tspace=True, use_triangles=True, use_custom_props=False, path_mode='RELATIVE', colors_type='LINEAR'))
    finally:
        for ob,world in nested.items(): ob.matrix_world = world
        bpy.context.view_layer.update()
    minimum, maximum = map(np.array, report['interior_bounds_blender']); bounds = dict(min=unity(minimum), max=unity(maximum), center=unity((minimum+maximum)/2), size=unity(maximum-minimum))
    metadata = json.loads(props['stage8_interior_qa'])
    return dict(fbx=file, source_fbx=original['fbx'], source_bounds_blender=original['bounds_blender'], interior_bounds=bounds,
                light_anchors={a.name:unity(a.matrix_world.translation) for a in sorted(anchors,key=lambda ob:ob.name)},
                hinge_local_position=unity(ctx['door'].matrix_world.translation), door_open_local_y_degrees=[0,100],
                section_height_m=report['floor_z']+1.25, shell=report, furnishing=metadata, materials=mats)


def publish(source, destination):
    old = destination/'stage8_generated.json'; paths = [p for p in source.rglob('*') if p.is_file()]
    def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
    prior = json.loads(old.read_text('utf8')) if old.is_file() else {}
    for p in paths:
        rel = p.relative_to(source).as_posix(); target = destination/rel
        if target.exists() and (rel not in prior or sha(target) != prior[rel]):
            raise FileExistsError(f'Preserving modified or unowned output: {target}')
    hashes = {p.relative_to(source).as_posix():sha(p) for p in paths}
    for p in paths:
        target = destination/p.relative_to(source); target.parent.mkdir(parents=True,exist_ok=True); p.replace(target)
    # Do not delete removed outputs: they may now be referenced or user-authored.
    dump(old, hashes)


def main():
    assert bpy.app.background and Path(bpy.app.binary_path).samefile(BLENDER)
    from stage8_vista import build as vista
    from stage8_preview import cutaway
    from qa_stage8 import verify
    baseline = json.loads((PACKAGE/'material_manifest.json').read_text('utf8')); orig = {m['name']:m for m in baseline['models']}
    baseline_hashes = {migrated_path(p).relative_to(ROOT).as_posix(): digest
                       for p, digest in baseline['source'].items()}
    source = {p: baseline_hashes[p] for p in ('04_master/birchfold_master.blend',
              '02_assets/architecture/arch_wooden_church.blend', '02_assets/architecture/arch_farmhouses.blend')}
    for path,digest in source.items():
        if hashlib.sha256((ROOT/path).read_bytes()).hexdigest()!=digest: raise ValueError(f'Stage 7 textures/geometry no longer match the current source: {path}')
    with tempfile.TemporaryDirectory(prefix='.stage8-',dir=ROOT) as td:
        out, plates = Path(td)/'handoff', Path(td)/'plates';out.mkdir();plates.mkdir()
        buildings = {k:building(k,out,orig[v[1]]) for k,v in ASSETS.items()}
        cutaway(out,plates,buildings)
        bpy.ops.wm.read_factory_settings(use_empty=True); mountains = vista(out,plates)
        data = dict(version=1, units='metres', source_sha256=source, coordinates='Building-root-local Unity: east +X, up +Y, north +Z. Blender (x,y,z) -> Unity (x,z,y).',
            import_settings=dict(global_scale=1,convert_units=True,bake_axis_conversion=True,preserve_hierarchy=True,normal_map='Tangent/OpenGL; non-color; no green inversion',roughness='Linear; URP smoothness = 1 - roughness'),
            components=dict(enter_trigger='Root BoxCollider: isTrigger=true, use interior_bounds.center/size',
              roof='EXT_UpperWalls_Roof: Renderer.shadowCastingMode=ShadowsOnly when inside; On on exit',
              door='INT_Door_Pivot: closedLocalRotation * Quaternion.AngleAxis(angle, Vector3.up); do not replace its closed local rotation',
              stair_ramp='COL_StairRamp: static MeshCollider, MeshRenderer disabled. Do not add a second collider over individual stair treads.',
              replace='Preserve placement TRS; disable the original solid whole-building collider. Use actual hollow walls/floor and do not cap doorways with a box.'),
            buildings=buildings,vista=mountains)
        dump(out/'enterable_manifest.json',data); shutil.copyfile(ROOT/'scripts/stage8_unity_notes.md',out/'README.md')
        report=verify(out,plates,data); dump(out/'qa_stage8.json',report)
        publish(out,OUT); publish(plates,PLATES)
    print('STAGE 8 PASS:',OUT,PLATES,flush=True)

if __name__=='__main__': main()
