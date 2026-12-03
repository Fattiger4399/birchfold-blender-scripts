"""Bake one Birchfold asset in an isolated scene. Never saves a .blend.

Blender --background master.blend --threads 4 --python-exit-code 1 --python THIS --
  --jobs jobs.json --out PACKAGE --result rows.json
jobs: [{"name": asset_key, "collection" or "object": source_name, "library": optional_filename}]
"""
import argparse
import hashlib
import json
import re
import sys
import tempfile
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix


def array(items, prop, width=1, dtype='f'):
    a = np.empty((len(items), width), dtype)
    items.foreach_get(prop, a.ravel())
    return a if width != 1 else a[:, 0]


def require(result):
    if result != {'FINISHED'}:
        raise RuntimeError(f'Blender operator: {result}')


def configure(scene):
    scene.render.engine = 'CYCLES'
    scene.cycles.samples = 1  # Unlit color/roughness/tangent normals, no Monte Carlo lighting.
    scene.cycles.use_denoising = False
    scene.render.threads_mode = 'FIXED'
    scene.render.threads = 4
    pref = bpy.context.preferences.addons['cycles'].preferences
    for backend in ('OPTIX', 'CUDA', 'HIP', 'METAL', 'ONEAPI'):
        try:
            pref.compute_device_type = backend
            pref.refresh_devices()
        except (TypeError, RuntimeError):
            continue
        if any(d.type == backend for d in pref.devices):
            for d in pref.devices:
                d.use = d.type == backend
            scene.cycles.device = 'GPU'
            return backend
    scene.cycles.device = 'CPU'
    return 'CPU'


def principled(mat):
    return next(n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')


def feed(tree, old, new):
    if old.is_linked:
        tree.links.new(old.links[0].from_socket, new)
    else:
        new.default_value = old.default_value


def freeze_coordinates(mat):
    # Joining moves vertices into asset space; procedural weathering must still see each piece's metre coordinates.
    t = mat.node_tree
    attrs = {}
    def output(kind):
        if kind not in attrs:
            n = t.nodes.new('ShaderNodeAttribute'); n.attribute_name = 'BF7_' + kind
            attrs[kind] = n.outputs['Vector']
        return attrs[kind]
    for n in list(t.nodes):
        if n.type == 'TEX_COORD':
            for key in ('Object', 'Generated'):
                for edge in list(n.outputs[key].links):
                    if key == 'Object' and n.object:
                        raise ValueError(f'{mat.name}: external object coordinate reference')
                    t.links.new(output(key), edge.to_socket)
        elif n.type.startswith('TEX_') and n.type not in ('TEX_IMAGE', 'TEX_ENVIRONMENT'):
            v = n.inputs.get('Vector')
            if v and not v.is_linked:
                t.links.new(output('Generated'), v)
    return set(attrs)


def evaluated_asset(scene, source):
    is_col = isinstance(source, bpy.types.Collection)
    if is_col:
        scene.collection.children.link(source)
        pieces = sorted(source.all_objects, key=lambda o: o.name_full)
    elif isinstance(source, bpy.types.Object) and source.type == 'MESH':
        scene.collection.objects.link(source); pieces = [source]
    else:
        raise TypeError('source must be a collection or a mesh object')
    if any(o.instance_type != 'NONE' or o.type not in ('MESH', 'EMPTY', 'LIGHT') for o in pieces):
        raise ValueError(f'{source.name}: expected a leaf asset, not a nested instance/non-mesh')
    graph = bpy.context.evaluated_depsgraph_get()
    copies, materials, originals, coord, lights = [], {}, {}, {}, []
    for o in pieces:
        if o.type == 'LIGHT':
            e = o.evaluated_get(graph); matrix = Matrix.Translation(-source.instance_offset) @ e.matrix_world
            lights.append(dict(name=o.name, type=e.data.type, matrix_blender=[list(r) for r in matrix], linear_rgb=list(e.data.color), power_w=float(e.data.energy), radius_m=float(e.data.shadow_soft_size), temperature_k=float(e.data.temperature) if e.data.use_temperature else None))
        if o.type != 'MESH':
            continue
        e = o.evaluated_get(graph)
        mesh = bpy.data.meshes.new_from_object(e, preserve_all_data_layers=True, depsgraph=graph)
        local = bpy.data.objects.new('BF7_' + o.name, mesh)
        for i, slot in enumerate(e.material_slots):
            m = slot.material.original if slot.material else None
            if not m:
                raise ValueError(f'Missing material: {o.name} slot {i}')
            if m not in materials:
                copy = m.copy(); materials[m] = copy; originals[copy] = m
                coord[m] = freeze_coordinates(copy)
            mesh.materials[i] = materials[m]
        needed = {k for slot in e.material_slots for k in coord[slot.material.original]}
        if needed:
            xyz = array(mesh.vertices, 'co', 3)
            for k in needed:
                v = xyz if k == 'Object' else .5 + (xyz - np.array(e.data.texspace_location)) / (2 * np.maximum(np.array(e.data.texspace_size), 1e-12))
                mesh.attributes.new('BF7_' + k, 'FLOAT_VECTOR', 'POINT').data.foreach_set('vector', np.asarray(v, 'f').ravel())
        local.matrix_world = Matrix.Translation(-source.instance_offset) @ e.matrix_world if is_col else Matrix.Identity(4)
        copies.append(local)
    if is_col: scene.collection.children.unlink(source)
    else: scene.collection.objects.unlink(source)
    if not copies: raise ValueError(f'Empty asset: {source.name}')
    for o in copies:
        scene.collection.objects.link(o); o.select_set(True)
    root = copies[0]; bpy.context.view_layer.objects.active = root
    if len(copies) > 1: require(bpy.ops.object.join())
    # The FBX's root must be identity even when the first piece was an off-centre roof beam.
    root.data.transform(root.matrix_world); root.matrix_world = Matrix.Identity(4); root.data.update()
    return root, originals, lights


def atlas_uv(root, leaf_indices, horizon, size):
    m = root.data; polys = m.polygons; faces = array(polys, 'material_index', dtype='i')
    is_leaf = np.isin(faces, leaf_indices); leaf_loops = np.repeat(is_leaf, array(polys, 'loop_total', dtype='i'))
    if np.any(is_leaf) and not m.uv_layers.active:
        raise ValueError('Missing authored shoot UV')
    uv = m.uv_layers.active or m.uv_layers.new(name='UV0')
    # The source UV is only used by leaves. Baking on top of repeated branchlet UVs would destroy the silhouette.
    original = array(uv.uv, 'vector', 2)[leaf_loops].copy()
    if horizon:
        xy = array(m.vertices, 'co', 3)[:, :2]; xy = (xy - xy.min(0)) / np.ptp(xy, axis=0)
        mapped = xy[array(m.loops, 'vertex_index', dtype='i')] * .992 + .004
    else:
        require(bpy.ops.object.mode_set(mode='EDIT')); require(bpy.ops.mesh.select_all(action='DESELECT')); require(bpy.ops.object.mode_set(mode='OBJECT'))
        bpy.context.tool_settings.mesh_select_mode = (False, False, True)
        polys.foreach_set('select', ~is_leaf)
        require(bpy.ops.object.mode_set(mode='EDIT'))
        if leaf_indices: require(bpy.ops.mesh.hide(unselected=True))
        require(bpy.ops.uv.smart_project(angle_limit=1.15, area_weight=.8, island_margin=.001, margin_method='SCALED', correct_aspect=False, scale_to_bounds=True))
        require(bpy.ops.uv.select_all(action='SELECT'))
        require(bpy.ops.uv.pack_islands(shape_method='AABB', rotate=True, margin_method='ADD', margin=(1 if len(polys)>30000 else 2)/size))
        if leaf_indices: require(bpy.ops.mesh.reveal(select=False))
        require(bpy.ops.object.mode_set(mode='OBJECT'))
        mapped = array(m.uv_layers.active.uv, 'vector', 2)
    mapped[leaf_loops] = -2
    uv = m.uv_layers.active; uv.uv.foreach_set('vector', mapped.ravel()); uv.active_render = True
    m.calc_loop_triangles(); tri = array(m.loop_triangles, 'loops', 3, 'i'); pts = mapped[tri]
    d = pts[:, 1:] - pts[:, :1]; area = np.abs(d[:, 0, 0] * d[:, 1, 1] - d[:, 0, 1] * d[:, 1, 0]).sum() / 2
    if not .005 < area < 1.015: raise ValueError(f'{root.name}: bad UV atlas area {area:g}')
    return leaf_loops, original, float(area)


def make_image(name, size, color, alpha=False):
    im = bpy.data.images.new(name, size, size, alpha=alpha, is_data=not color)
    im.colorspace_settings.name = 'sRGB' if color else 'Non-Color'
    return im


def save(im, path):
    im.filepath_raw = str(path); im.file_format = 'PNG'; im.save()
    if not path.is_file() or path.stat().st_size < 50: raise IOError(path)


def bake(root, folder, prefix, size, channels, timers):
    mats = list(root.data.materials); nodes = {}
    for m in mats:
        t = m.node_tree; p = principled(m)
        diff = t.nodes.new('ShaderNodeBsdfDiffuse'); feed(t, p.inputs['Base Color'], diff.inputs['Color'])
        rough = t.nodes.new('ShaderNodeBsdfPrincipled'); feed(t, p.inputs['Roughness'], rough.inputs['Roughness'])
        feed(t, p.inputs['Normal'], rough.inputs['Normal']) if p.inputs['Normal'].is_linked else None
        emit = t.nodes.new('ShaderNodeEmission'); tex = t.nodes.new('ShaderNodeTexImage')
        nodes[m] = p, diff, rough, emit, tex, t.get_output_node('CYCLES').inputs['Surface']
    out = {}
    for ch in channels:
        started = time.monotonic(); im = make_image(prefix + '_' + ch, size, ch in ('base_color', 'emission'))
        for m, (p, diff, rough, emit, tex, surface) in nodes.items():
            t = m.node_tree
            if ch == 'base_color': active = diff
            elif ch in ('roughness','normal'): active = rough
            else:
                active = emit; inp = p.inputs[{'emission':'Emission Color','metallic_map':'Metallic','alpha_map':'Alpha'}[ch]]
                for edge in list(emit.inputs[0].links): t.links.remove(edge)
                if inp.is_linked: t.links.new(inp.links[0].from_socket, emit.inputs[0])
                elif ch == 'emission': emit.inputs[0].default_value = inp.default_value
                else: emit.inputs[0].default_value = (inp.default_value,) * 3 + (1,)
                for link in list(emit.inputs[1].links): t.links.remove(link)
                power = p.inputs['Emission Strength']; emit.inputs[1].default_value = 1.
                if ch == 'emission':
                    if power.is_linked: t.links.new(power.links[0].from_socket, emit.inputs[1])
                    elif power.default_value == 0: emit.inputs[1].default_value = 0.
            t.links.new(active.outputs[0], surface); tex.image = im; t.nodes.active = tex
        mode = {'base_color':'DIFFUSE','roughness':'ROUGHNESS','normal':'NORMAL'}.get(ch, 'EMIT')
        opts = {'pass_filter':{'COLOR'}} if mode == 'DIFFUSE' else {}
        require(bpy.ops.object.bake(type=mode, normal_space='TANGENT', normal_g='POS_Y', margin=4, margin_type='EXTEND', use_clear=True, **opts))
        save(im, folder / (prefix + '_' + ch + '.png')); out[ch] = im
        timers[prefix + '/' + ch] = round(time.monotonic() - started, 3)
        print(f'BF7: {prefix} {ch}: {timers[prefix + "/" + ch]} s', flush=True)
    return out


def leaf_maps(root, slot, folder, size, timers):
    mat = root.data.materials[slot]; t = mat.node_tree; p = principled(mat)
    ramp = p.inputs['Base Color'].links[0].from_node; multiply = ramp.inputs[0].links[0].from_node
    image = multiply.inputs[0].links[0].from_node.image; attr = multiply.inputs[2].links[0].from_node.attribute_name
    alpha = p.inputs['Alpha'].links[0].from_node
    assert ramp.type == 'VALTORGB' and ramp.color_ramp.interpolation == 'LINEAR' and multiply.operation == alpha.operation == 'MULTIPLY_ADD' and alpha.use_clamp
    assert alpha.inputs[0].links[0].from_node.image == image and alpha.inputs[0].links[0].from_socket.name == 'Alpha'
    source = folder / 'LeafSource.png'
    data = image.packed_file.data if image.packed_file else Path(bpy.path.abspath(image.filepath, library=image.library)).read_bytes()
    if not data.startswith(b'\x89PNG\r\n\x1a\n'): raise ValueError(f'{image.name}: expected original PNG')
    source.write_bytes(data)
    tone = array(root.data.attributes[attr].data, 'value'); loops = array(root.data.loops, 'vertex_index', dtype='i')
    leaf = array(root.data.polygons,'material_index',dtype='i') == slot
    at = loops[np.repeat(leaf, array(root.data.polygons,'loop_total',dtype='i'))]; lo, hi = float(tone[at].min()), float(tone[at].max())
    # FBX normalized colors cannot encode negative shoot tone; retain it losslessly in a floating-point second UV too.
    color = root.data.color_attributes.new('ShootTone', 'FLOAT_COLOR', 'POINT'); vals = np.ones((len(tone),4),'f'); vals[:, :3] = ((tone-lo)/(hi-lo))[:,None]
    color.data.foreach_set('color', vals.ravel()); root.data.color_attributes.active_color = color
    layer = root.data.uv_layers.new(name='ShootToneRaw'); layer.uv.foreach_set('vector', np.column_stack((tone[loops], np.zeros(len(loops),'f'))).ravel()); root.data.uv_layers.active_index = 0
    root.data.uv_layers[0].active_render = True
    recipe = dict(source=source.name, source_linear=True, gray_scale=float(multiply.inputs[1].default_value), tone_uv='UV1.x', tone_color='COLOR.r', tone_min=lo, tone_max=hi,
                  ramp=[[float(e.position), *map(float, e.color[:3])] for e in ramp.color_ramp.elements], alpha_scale=float(alpha.inputs[1].default_value), alpha_bias=float(alpha.inputs[2].default_value))
    # Bake the entire source rectangle (not the skinny, repeatedly overlapping mesh UV islands) for a standard Lit fallback.
    mesh = bpy.data.meshes.new('Leaf full frame'); mesh.from_pydata([(-1,-1,0),(1,-1,0),(1,1,0),(-1,1,0)], [], [(0,1,2,3)]); mesh.update()
    mesh.uv_layers.new().uv.foreach_set('vector', np.array([0,0,1,0,1,1,0,1],'f'))
    mesh.attributes.new(attr, 'FLOAT','POINT').data.foreach_set('value', np.full(4, np.median(tone[at]), 'f'))
    mesh.materials.append(mat.copy()); plane = bpy.data.objects.new('Full leaf atlas',mesh); bpy.context.scene.collection.objects.link(plane)
    root.select_set(False); plane.select_set(True); bpy.context.view_layer.objects.active = plane
    images = bake(plane, folder, 'Leaf', size, ['base_color','roughness','normal','alpha_map'], timers)
    base = images['base_color']; alpha_map = images['alpha_map']; buf = np.empty(size*size*4, 'f'); base.pixels.foreach_get(buf)
    a = np.empty_like(buf); alpha_map.pixels.foreach_get(a); rgba = make_image('Leaf RGBA',size,True,True); rgba.alpha_mode = 'STRAIGHT'; buf[3::4] = a[0::4]
    assert np.min(buf[3::4]) < .05 and np.max(buf[3::4]) > .95 and np.ptp(buf[0::4]) > .005
    rgba.pixels.foreach_set(buf); rgba.update(); save(rgba, folder / 'Leaf_base_color.png'); images['base_color'] = rgba
    bpy.data.objects.remove(plane, do_unlink=True); root.select_set(True); bpy.context.view_layer.objects.active = root
    return images, recipe


def fbx_material(name, maps, row):
    m = bpy.data.materials.new(name); t = m.node_tree; p = principled(m)
    for ch, sock in [('base_color','Base Color'),('roughness','Roughness'),('normal','Normal'),('emission','Emission Color'),('metallic_map','Metallic')]:
        if ch not in maps: continue
        tex = t.nodes.new('ShaderNodeTexImage'); tex.image = maps[ch]; output = tex.outputs['Color']
        if ch == 'base_color' and row['alpha_mode'] == 'CLIP': t.links.new(tex.outputs['Alpha'], p.inputs['Alpha'])
        if ch == 'normal':
            normal = t.nodes.new('ShaderNodeNormalMap'); t.links.new(output,normal.inputs['Color']); output = normal.outputs['Normal']
        t.links.new(output, p.inputs[sock])
    p.inputs['Metallic'].default_value = row['metallic']; p.inputs['Alpha'].default_value = row['opacity']; p.inputs['Emission Strength'].default_value = row['emission_strength']; p.inputs['IOR'].default_value = row['ior']; p.inputs['Transmission Weight'].default_value = row['transmission']
    return m


def _export(asset, source, stage):
    scene = bpy.data.scenes.new('BF7 Working Scene'); bpy.context.window.scene = scene
    device = configure(scene); timers = {}; t0 = time.monotonic()
    root, original, lights = evaluated_asset(scene, source); root.name = 'BF7 Geometry'
    folder = stage/'textures'/asset; folder.mkdir(parents=True); model = stage/'models'/(asset+'.fbx'); model.parent.mkdir(exist_ok=True)
    size = 2048 if (source.library and Path(source.library.filepath).name.lower().startswith('arch_')) or re.search(r'(church|farmhouse|hay.shed|wall.seg|fence|pasture.gate|gravestone)',asset,re.I) else 1024
    leaf = [i for i,m in enumerate(root.data.materials) if principled(m).inputs['Alpha'].is_linked]
    if len(leaf) > 1: raise ValueError(f'{asset}: unexpected alpha graphs: {leaf}')
    # Use the same tessellation and tangent basis for Cycles, FBX and Unity.
    mod = root.modifiers.new('Triangulate before baking', 'TRIANGULATE'); mod.keep_custom_normals = True
    require(bpy.ops.object.modifier_apply(modifier=mod.name))
    loops, original_uv, area = atlas_uv(root,leaf,source.get('ridge_revision') == 4,size)
    timers['prepare_geometry_uv'] = round(time.monotonic()-t0,3)
    mats = list(root.data.materials); rows = []; tags = []; extra = []
    for i,m in enumerate(mats):
        p = principled(m); ep = p.inputs['Emission Strength']; metal = p.inputs['Metallic']; alpha = p.inputs['Alpha']; power = float(ep.default_value) if not ep.is_linked else 1.
        tr = p.inputs['Transmission Weight'].default_value; surf = m.node_tree.get_output_node('CYCLES').inputs['Surface'].links[0].from_node
        opacity = float(alpha.default_value); mix = None
        if surf.type == 'MIX_SHADER':
            fac = surf.inputs[0].links[0].from_node
            assert surf.inputs[1].links[0].from_node.type == 'BSDF_TRANSPARENT' and surf.inputs[2].links[0].from_node == p and fac.type == 'MAP_RANGE' and fac.inputs['Value'].links[0].from_node.type == 'FRESNEL'
            mix = [float(fac.inputs[k].default_value) for k in ('To Min','To Max')]; opacity = mix[0]
        elif surf != p: raise ValueError(f'{m.name}: unsupported surface {surf.type}')
        tags.append([key for key,yes in [('emission',power>0),('metallic_map',metal.is_linked)] if yes]); extra.extend(tags[-1])
        row = dict(slot=i, source_name=original[m].name, opacity=opacity, alpha_mode='CLIP' if i in leaf else ('BLEND' if opacity<1 else 'OPAQUE'), cutoff=.5 if i in leaf else 0., metallic=float(metal.default_value), transmission=float(tr), ior=float(p.inputs['IOR'].default_value), emission_strength=power, double_sided=not original[m].use_backface_culling)
        if mix: row['fresnel_opacity_range'] = mix
        rows.append(row)
    maps = bake(root, folder, 'Atlas', size, ['base_color','roughness','normal',*dict.fromkeys(extra)], timers)
    leaf_result = {}
    if leaf:
        leaf_result[leaf[0]] = leaf_maps(root, leaf[0], folder, size, timers)
        uv = root.data.uv_layers[0]; packed = array(uv.uv,'vector',2); packed[loops]=original_uv; uv.uv.foreach_set('vector',packed.ravel()); uv.active_render=True
    digest = hashlib.sha1(asset.encode()).hexdigest()[:8]
    for i, (m,row) in enumerate(zip(mats,rows)):
        textures = {k:v for k,v in maps.items() if k in ['base_color','roughness','normal',*tags[i]]}
        if i in leaf_result:
            textures, recipe = leaf_result[i]; recipe['source'] = (folder/recipe['source']).relative_to(stage).as_posix(); row['shader_recipe']=recipe
        for k,im in textures.items(): row[k] = Path(im.filepath_raw).relative_to(stage).as_posix()
        if 'alpha_map' in row: row['alpha'] = row['alpha_map']
        mat = fbx_material(f'BF7_{digest}_{i:02d}_'+row['source_name'][:28], textures, row); root.data.materials[i] = mat; row['name']=mat.name
    require(bpy.ops.export_scene.fbx(filepath=str(model), use_selection=True, object_types={'MESH'}, bake_anim=False, axis_forward='-Z', axis_up='Y', use_tspace=True, colors_type='LINEAR', prioritize_active_color=True, path_mode='RELATIVE', bake_space_transform=True, apply_scale_options='FBX_SCALE_NONE'))
    if not model.is_file() or model.stat().st_size < 512: raise IOError(model)
    mesh=root.data;mesh.calc_loop_triangles();xyz=array(mesh.vertices,'co',3)
    return dict(name=asset, fbx=model.relative_to(stage).as_posix(), materials=rows, lights=lights, triangles=len(mesh.loop_triangles), vertices=len(xyz), bounds_blender=[xyz.min(0).tolist(),xyz.max(0).tolist()], resolution=size, uv_coverage=round(area,5), device=device, timings=timers)


def export_asset(asset_name, source, out):
    """Return one package-relative manifest row; collections subtract instance_offset, mesh objects exclude placement TRS."""
    if not asset_name or asset_name in ('.','..') or re.search(r'[<>:"/\\|?*\x00-\x1f]',asset_name) or asset_name.endswith((' ','.')):
        raise ValueError(f'Invalid Windows asset filename: {asset_name!r}')
    started=time.monotonic(); out=Path(out).resolve(); out.mkdir(parents=True,exist_ok=True); old=bpy.context.scene
    groups = [bpy.data.scenes, bpy.data.objects, bpy.data.meshes, bpy.data.materials, bpy.data.images]; before = [set(group) for group in groups]
    try:
        with tempfile.TemporaryDirectory(prefix='.bf7-', dir=out) as tmp:
            stage=Path(tmp); row=_export(asset_name, source, stage)
            for path in sorted(stage.rglob('*'),key=lambda p:p.suffix == '.fbx'):
                if path.is_file():
                    dest = out/path.relative_to(stage); dest.parent.mkdir(parents=True,exist_ok=True); path.replace(dest)
    finally:
        bpy.context.window.scene=old
        bpy.data.batch_remove(ids=set().union(*(set(g)-b for g,b in zip(groups,before))))
    row['seconds'] = round(time.monotonic()-started,3); return row


def resolve(job):
    keys = [k for k in ('object','collection') if k in job]
    if len(keys)!=1: raise ValueError(f'Expected one object or collection: {job}')
    key = keys[0]; ids = bpy.data.collections if key == 'collection' else bpy.data.objects
    hits=[x for x in ids if x.name == job[key] and ('library' not in job or (Path(x.library.filepath).name.casefold() if x.library else '') == Path(job['library'] or '').name.casefold())]
    if len(hits)!=1: raise ValueError(f'{job}: found {len(hits)} matching {key}s')
    return hits[0]


if __name__ == '__main__':
    parser=argparse.ArgumentParser(); [parser.add_argument('--'+name,required=True,type=Path) for name in ('jobs','out','result')]; args=parser.parse_args(sys.argv[sys.argv.index('--')+1:]); rows=[]
    jobs=json.loads(args.jobs.read_text('utf-8-sig')); assert len({j['name'].casefold() for j in jobs})==len(jobs)
    for job in jobs:
        print('BF7 START',job,flush=True); row=export_asset(job['name'],resolve(job),args.out); rows.append(row)
        args.result.parent.mkdir(exist_ok=True,parents=True); tmp=args.result.with_suffix('.partial.json'); tmp.write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n',encoding='utf8'); tmp.replace(args.result)
        print('BF7 DONE',row['name'],row['triangles'],row['seconds'],flush=True)
