"""Export the loaded Birchfold master to Unity; no .blend is written. Blender 5.2 background."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import bpy
import numpy as np
import OpenImageIO as oiio
from mathutils import Vector

MASTER = Path(__file__).resolve().parents[1] / '04_master/birchfold_master.blend'
MASKS = ('road_mask', 'farmland_mask', 'blight_mask', 'stream_bank_mask')


def _read(collection, prop, width, dtype='f'):
    a = np.empty((len(collection), width), dtype)
    collection.foreach_get(prop, a.ravel())
    return a


def _world(obj):
    p = _read(obj.data.vertices, 'co', 3)
    m = np.asarray(obj.matrix_world)
    return p @ m[:3, :3].T + m[:3, 3]


def _surface_grid(surface, lo, hi, n, normals=False):
    """Vertical rays on just the evaluated terrain mesh (no GN instances or overlying water)."""
    mat = surface.matrix_world.copy(); inv = mat.inverted(); nmat = inv.to_3x3().transposed()
    down = (inv.to_3x3() @ Vector((0, 0, -1))).normalized()
    top = hi[2] + 2; cast = surface.ray_cast
    xs, ys = [np.linspace(lo[k], hi[k], n).tolist() for k in (0, 1)]
    # A BVH ray on the outer edge is half-open. Pick its adjacent face, then intersect its plane at the EXACT requested XY.
    inner_x, inner_y = [np.nextafter(np.float32(hi[k]), np.float32(lo[k])).item() for k in (0, 1)]
    result = np.empty((n, n), np.float64)
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            hit, p, normal, _ = cast(inv @ Vector((min(x, inner_x), min(y, inner_y), top)), down)
            if not hit:
                raise ValueError(f'Terrain_Surface has no triangle at world ({x}, {y})')
            normal = (nmat @ normal).normalized()
            if normal.z <= 0:
                raise ValueError(f'Invalid upward terrain triangle at world ({x}, {y})')
            if normals:
                result[j, i] = normal.z
            else:
                p = mat @ p
                result[j, i] = p.z + ((p.x-x)*normal.x + (p.y-y)*normal.y) / normal.z
    return result


def _write_mask(path, south_first):
    if not np.isfinite(south_first).all() or np.min(south_first) < 0 or np.max(south_first) > 1:
        raise ValueError(f'Invalid linear mask: {path.name}')
    north = np.ascontiguousarray(np.rint(south_first[::-1] * 255), dtype=np.uint8)
    output = oiio.ImageOutput.create(str(path))
    if not output.open(str(path), oiio.ImageSpec(1024, 1024, 1, oiio.UINT8)):
        raise OSError(output.geterror())
    try:
        if not output.write_image(north[:, :, None]):
            raise OSError(output.geterror())
    finally:
        if not output.close():
            raise OSError(output.geterror())
    decoded = oiio.ImageBuf(str(path)).get_pixels(oiio.UINT8)
    if decoded is None or not np.array_equal(decoded, north[:, :, None]):
        raise ValueError(f'Grayscale PNG readback failed: {path.name}')


def _masks(land, surface, lo, hi, directory):
    for name in MASKS:
        image = land.active_material.node_tree.nodes[name].image
        if not image.packed_file or image.colorspace_settings.name != 'Non-Color':
            raise ValueError(f'Expected packed Non-Color {name} in the master')
        w, h = image.size
        rgba = np.empty((h, w, 4), 'f'); image.pixels.foreach_get(rgba.ravel())
        # Both source and output register the first/last texel centres to the map endpoints.
        u = np.linspace(0, w-1, 1024); v = np.linspace(0, h-1, 1024)[:, None]
        i = np.minimum(u.astype(int), w-2); j = np.minimum(v.astype(int), h-2)
        a, b = u-i, v-j; r = rgba[:, :, 0]
        values = (1-b)*((1-a)*r[j, i]+a*r[j, i+1]) + b*((1-a)*r[j+1, i]+a*r[j+1, i+1])
        _write_mask(directory / (name + '.png'), np.clip(values, 0, 1))
    nz = _surface_grid(surface, lo, hi, 1024, normals=True)
    t = np.clip((.946-nz)/(.946-.775), 0, 1)  # Source material's Normal.Z slope-outcrop ramp.
    _write_mask(directory/'slope_rock_mask.png', t*t*(3-2*t))


def _encode_water(mesh, rgba, xyz, source, village):
    loops = _read(mesh.loops, 'vertex_index', 1, 'i').ravel()
    uv = _read(mesh.uv_layers['Flow'].uv, 'vector', 2)
    point_uv = np.full((len(xyz), 2), np.nan); point_uv[loops] = uv
    if not np.isfinite(point_uv).all() or not np.array_equal(point_uv[loops], uv):
        raise ValueError('Flow UV is not single-valued per vertex')
    u, dist = point_uv.T; mid = np.flatnonzero(u == .5); r, g = rgba[:, 0], rgba[:, 1]
    g[:] = r; rgba[:, 2] = 0
    clear, peak = g[dist <= source], g[(dist > source+3.5) & (dist < source+19)]
    delta = np.max(np.abs(g - _read(mesh.attributes['BlightFlow'].data, 'value', 1).ravel()))
    if not (len(clear) and len(peak) and clear.max() == 0 and peak.min() == 1 and
            np.median(g[dist > village]) > .01 and delta > .05 and np.unique(g).size > 256):
        raise ValueError('Baked water factor lost its upstream boundary, plume, or diluted downstream reach')
    # Keep the authored concentration in G. R carries its strongest upstream value along the same flow lane.
    for lane in np.unique(u):
        ids = np.flatnonzero(u == lane); ids = ids[np.argsort(dist[ids])]
        if len(ids) < 2 or np.any(np.diff(dist[ids]) <= 0):
            raise ValueError(f'Flow lane {lane}: invalid downstream chainage')
        r[ids] = np.maximum.accumulate(g[ids])
    probes = {}
    for name, v in [('spring', 0), ('site_05', source), ('transition_05', source+1.75),
                    ('deepest', source+9), ('site_02', village), ('outlet', dist.max())]:
        i = int(mid[np.abs(dist[mid]-v).argmin()]); p = xyz[i]
        probes[name] = dict(index=i, flow_m=float(dist[i]), blender_xyz=p.tolist(),
                            unity_xyz=p[[0, 2, 1]].tolist(), red=float(r[i]), green=float(g[i]))
    return probes, dist


def _water(source_obj, path):
    window = bpy.context.window; original = window.scene; scratch = bpy.data.scenes.new('Water export QA')
    mats_before = set(bpy.data.materials); meshes_before = set(bpy.data.meshes)
    try:
        window.scene = scratch; scratch.unit_settings.system = 'METRIC'; scratch.unit_settings.scale_length = 1
        scratch.render.engine = 'CYCLES'; scratch.cycles.device = 'CPU'; scratch.cycles.samples = 1
        mesh = source_obj.data.copy(); obj = bpy.data.objects.new('Stream_Water_Mesh', mesh)
        scratch.collection.objects.link(obj); mesh.transform(source_obj.matrix_world)
        mat = source_obj.active_material.copy(); mesh.materials.clear(); mesh.materials.append(mat)
        tree = mat.node_tree; bs = tree.nodes['Principled BSDF']; mix = bs.inputs['Base Color'].links[0].from_node
        if mix.name != 'Dissolved blight • purple-black' or mix.type != 'MIX' or not mix.inputs[0].is_linked:
            raise ValueError('Master no longer has the expected final water dye-mix factor')
        emission = tree.nodes.new('ShaderNodeEmission')
        tree.links.new(mix.inputs[0].links[0].from_socket, emission.inputs['Color'])
        tree.links.new(emission.outputs[0], tree.nodes['Material Output'].inputs['Surface'])
        attr = mesh.color_attributes.new('Color', 'FLOAT_COLOR', 'POINT'); mesh.color_attributes.active_color = attr
        bpy.context.view_layer.objects.active = obj; obj.select_set(True)
        if 'FINISHED' not in bpy.ops.object.bake(type='EMIT', target='VERTEX_COLORS'):
            raise RuntimeError('Cycles vertex emission bake failed')
        rgba = _read(attr.data, 'color', 4)
        if not np.isfinite(rgba).all() or rgba.min() < 0 or rgba.max() > 1 or not np.all(rgba[:, 3] == 1):
            raise ValueError('Invalid baked water factor')
        xyz = _world(obj); source = float(source_obj['source_05_flow_m']); village = float(source_obj['site_02_flow_m'])
        probes, dist = _encode_water(mesh, rgba, xyz, source, village)
        attr.data.foreach_set('color', rgba.ravel())
        mesh.materials.clear(); slot = bpy.data.materials.new('MAT_StreamWater'); mesh.materials.append(slot)
        if 'FINISHED' not in bpy.ops.export_scene.fbx(filepath=str(path), use_selection=True, object_types={'MESH'},
                axis_forward='-Z', axis_up='Y', bake_space_transform=True, apply_unit_scale=True,
                apply_scale_options='FBX_SCALE_NONE', global_scale=1, colors_type='LINEAR',
                prioritize_active_color=True, bake_anim=False, add_leaf_bones=False):
            raise OSError('Water FBX export failed')
        if 'FINISHED' not in bpy.ops.import_scene.fbx(filepath=str(path), colors_type='LINEAR', use_anim=False):
            raise OSError('Water FBX readback failed')
        imported, = [o for o in scratch.objects if o != obj]; im = imported.data
        if len(im.vertices) != len(xyz) or len(im.polygons) != len(mesh.polygons) or len(im.materials) != 1:
            raise ValueError('FBX water geometry or material slots changed')
        ic = im.color_attributes['Color']; indices = _read(im.loops, 'vertex_index', 1, 'i').ravel()
        expected = rgba[indices] if ic.domain == 'CORNER' else rgba
        got = _read(ic.data, 'color', 4); color_error = float(np.max(np.abs(got - expected)))
        position_error = float(np.linalg.norm(_world(imported)-xyz, axis=1).max())
        v = dist[indices] if ic.domain == 'CORNER' else dist; r, g = got[:, 0], got[:, 1]
        nr, ng = len(np.unique(r)), len(np.unique(g))
        if not (r[v <= source].max() == 0 and r[v >= source+3.5].min() == 1 and r[v == v.max()].min() == 1
                and nr > 10 and ng > 256 and np.median(g[v > village]) < .5):
            raise ValueError('FBX R/G lost upstream/transition/deep-downstream reach or original dilution')
        if not (ic.data_type == 'FLOAT_COLOR' and color_error < 1e-6 and position_error < .001):
            raise ValueError(f'FBX linear color or world-space geometry changed: {color_error}, {position_error} m')
        return dict(file='models/Stream_Water.fbx', material=slot.name, mesh=obj.name, vertices=len(xyz),
                    source_material=source_obj.active_material.name, source_05_flow_m=source, site_02_flow_m=village,
                    bake='Cycles EMIT of final dissolved-blight Mix Factor at each vertex: Flow UV, BlightFlow, advected dye and shallows; not the land mask.',
                    color='Color POINT FLOAT_COLOR linear: R=running maximum of baked G by downstream Flow.V separately on each Flow.U lane (0 clear, 1 deepest from 05 to outlet); G=unaltered baked master dye factor including downstream dilution; B=0, A=1.',
                    fbx='-Z Forward / +Y Up; Apply Transform; global scale 1; apply unit scale; FBX_SCALE_NONE; LINEAR colors',
                    readback=dict(import_colors='LINEAR', domain=ic.domain, type=ic.data_type, loops=len(indices),
                                  min_r=float(r.min()), max_r=float(r.max()), min_g=float(g.min()), max_g=float(g.max()),
                                  distinct_red_values=nr, distinct_green_values=ng, max_rgba_error=color_error,
                                  upstream_max_r=float(r[v <= source].max()), downstream_min_r=float(r[v >= source+3.5].min()),
                                  outlet_min_r=float(r[v == v.max()].min()),
                                  max_world_position_error_m=position_error), probes=probes)
    finally:
        window.scene = original
        for o in list(scratch.objects):
            bpy.data.objects.remove(o, do_unlink=True)
        bpy.data.scenes.remove(scratch)
        for mesh in set(bpy.data.meshes)-meshes_before:
            if not mesh.users: bpy.data.meshes.remove(mesh)
        for mat in set(bpy.data.materials)-mats_before:
            if not mat.users: bpy.data.materials.remove(mat)


def export_terrain(scene, out: Path):
    """Write terrain/* and models/Stream_Water.fbx; return exactly the JSON contents of terrain/terrain_meta.json."""
    if Path(bpy.data.filepath).resolve() != MASTER or scene != bpy.context.scene:
        raise ValueError(f'Load and activate the prescribed master first: {MASTER}')
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    land = scene.objects['Terrain_Surface']; surface = land.evaluated_get(bpy.context.evaluated_depsgraph_get())
    points = _world(surface); lo = points.min(axis=0); hi = points.max(axis=0)
    if not (np.isfinite(points).all() and np.allclose(lo[:2], [0, 0]) and np.allclose(hi[:2], [500, 325])):
        raise ValueError('Evaluated terrain no longer matches the georeferenced 500 × 325 m atlas')
    with TemporaryDirectory(dir=out, prefix='terrain-build-') as tmp:
        stage = Path(tmp); td = stage/'terrain'; td.mkdir(); (stage/'models').mkdir()
        z = _surface_grid(surface, lo, hi, 513); low = float(z.min()); high = float(z.max()); span = high-low
        if not np.isfinite(z).all() or not span > 0:
            raise ValueError('Invalid terrain elevation range')
        raw = td/'terrain_carved_513.raw'; np.rint((z-low)*(65535/span)).astype('<u2').tofile(raw)
        decoded = np.fromfile(raw, dtype='<u2').reshape(z.shape).astype(float)*(span/65535)+low
        error = float(np.max(np.abs(decoded-z)))
        if error > span/131070 + 1e-10:
            raise ValueError(f'RAW height error exceeds half a code: {error} m')
        _masks(land, surface, lo, hi, td)
        origin = [float(lo[0]), low, float(lo[1])]; names = (*MASKS, 'slope_rock_mask')
        meta = dict(source='04_master/birchfold_master.blend:Terrain_Surface (evaluated mesh only)',
                    raw_file='terrain/'+raw.name, resolution=513, raw_dtype='<u2', raw_rows='south_to_north',
                    raw_layout='No header, little-endian uint16, [z,x] rows; column 0 west; row 0 south at Unity z=0; do not flip for SetHeights.',
                    min_height=low, max_height=high, height_range=span, height_min=low, height_max=high,
                    source_min_z=float(lo[2]), source_max_z=float(hi[2]), width_x=500., length_z=325.,
                    offset=origin, unity_origin=origin, unity_size=[500., span, 325.], sample_spacing_xz=[500/512, 325/512],
                    quantization='Y = min_height + uint16 * height_range / 65535; nearest code using sample extrema, not source mesh extrema.',
                    raw_max_quantization_error_m=error, masks={n:'terrain/'+n+'.png' for n in names},
                    mask_layout='1024x1024 8-bit grayscale linear; PNG row 0 north, Texture2D v=0 south; sRGB off, Clamp. Endpoint texel centres: uv=(world_xz/[500,325]*1023+0.5)/1024.',
                    slope_rock='Actual upward world triangle normals: smoothstep from Nz=.946 (0) to Nz=.775 (1), as in terrain_surface slope outcrop.',
                    coordinate_system='Geographic Blender (east,north,up) xyz → Unity (east,up,north) (x,z,y); inverse is the same swap. Terrain origin is SW/min_height; FBX water origin is world zero.',
                    unity_fbx_import='Unity 6000.0.84f1: Bake Axis Conversion ON, Scale Factor 1, Convert Units ON yields (x,z,y). With Bake Axis Conversion OFF the imported geometry can face (-x,z,-y). Use probes to verify; no extra manual flip with the stated importer settings.',
                    water=_water(scene.objects['Stream_Water'], stage/'models/Stream_Water.fbx'))
        manifest = td/'terrain_meta.json'; manifest.write_text(json.dumps(meta, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf8')
        for item in [raw, *(td/(n+'.png') for n in names), stage/'models/Stream_Water.fbx', manifest]:
            dest = out/item.relative_to(stage); dest.parent.mkdir(exist_ok=True); item.replace(dest)
    return meta
