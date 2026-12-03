"""Read-only Stage 1 inspection. Run in Blender after the three renders finish."""
import json
import math
import struct
from pathlib import Path

import bpy
import numpy as np
import OpenImageIO as oiio
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / '01_data'
BLEND = ROOT / '04_master/birchfold_blockout.blend'
OUT = ROOT / 'renders/stage_1'
VIEWS = ('01_topdown_ortho', '02_vista_06_church_ridge', '03_tactical_bg3_village')
COLLS = ('01_Terrain', '02_Architecture', '03_Foliage', '04_Props', '05_Lighting_Cam', '99_Presentation')
PATHS = ('waterway', 'walklow', 'walkhigh', 'walkspur')
CHECKS = {}


def check(name, ok, **evidence):
    try:
        json.dumps(evidence, allow_nan=False)
    except (TypeError, ValueError) as exc:
        ok, evidence = False, {'error': f'Invalid measurement: {exc}'}
    CHECKS[name] = {'pass': bool(ok), **evidence}


def run(name, func, *args):
    try:
        return func(*args)
    except Exception as e:
        check(name, False, error=f'{type(e).__name__}: {e}')


def read_json(name):
    value = json.loads((DATA / name).read_text(encoding='utf-8'))
    if not isinstance(value, dict) or not value:
        raise ValueError(f'Expected nonempty JSON object: {name}')
    return value


def png(path, fmt=oiio.FLOAT):
    with path.open('rb') as f:
        if f.read(16) != b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR':
            raise ValueError(f'Invalid PNG header: {path.name}')
        w, h, bits, color = struct.unpack('>IIBB', f.read(10))
    image = oiio.ImageInput.open(str(path))
    if not image:
        raise ValueError(oiio.geterror())
    try:
        pixels = image.read_image(format=fmt)  # Native file scanlines, not Blender's bottom-up display buffer.
        if pixels is None or pixels.shape[:2] != (h, w):
            raise ValueError(f'PNG decode failed: {image.geterror()}')
    finally:
        image.close()
    return (w, h, bits, color), pixels


def sample(z, x, y):
    h, w = z.shape
    u = np.clip(np.asarray(x) * (w - 1) / 500, 0, w - 1)
    v = np.clip((325 - np.asarray(y)) * (h - 1) / 325, 0, h - 1)
    i, j = u.astype(int), v.astype(int)
    ii, jj = np.minimum(i + 1, w - 1), np.minimum(j + 1, h - 1)
    a, b = u - i, v - j
    return (1-b)*((1-a)*z[j, i]+a*z[j, ii]) + b*((1-a)*z[jj, i]+a*z[jj, ii])


def roughness(z):
    h, w = z.shape
    slopes = np.concatenate((np.abs(np.diff(z, axis=1)).ravel()*(w-1)/500,
                             np.abs(np.diff(z, axis=0)).ravel()*(h-1)/325))
    # A steep continuous flank isn't an isolated peak/pit: compare with the nearest surrounding extreme.
    padded = np.pad(z, 1, constant_values=np.nan)
    near = (padded[:-2, 1:-1], padded[2:, 1:-1], padded[1:-1, :-2], padded[1:-1, 2:])
    spikes = np.maximum(z-np.fmax.reduce(near), np.fmin.reduce(near)-z)
    return float(slopes.max()), float(np.percentile(slopes, 99)), float(max(0, spikes.max()))


def surface(name, z, spike_limit):
    if not np.isfinite(z).all():
        raise ValueError(f'{name}: nonfinite Z')
    slope, p99, spike = roughness(z)
    lo, hi = float(z.min()), float(z.max())
    check(name, 6.99 <= lo < 8 and 68 < hi <= 69.01 and slope < 1.6 and spike < spike_limit,
          shape=list(z.shape), finite=True, z_range_m=[lo, hi], max_axis_slope=slope,
          p99_axis_slope=p99, slope_limit=1.6, max_isolated_spike_m=spike, spike_limit_m=spike_limit)


def dem():
    head, px = png(DATA / 'heightmap_16bit.png', oiio.UINT16)
    meta = read_json('terrain_meta.json')
    lo, hi = meta['min_z'], meta['max_z']
    levels = np.unique(px).size
    check('height_encoding', head == (1024, 666, 16, 0) and (lo, hi) == (7, 69) and levels > 256,
          ihdr_width_height_bits_color=list(head), distinct_codes=levels, decode_range_m=[lo, hi])
    z = lo + (hi-lo)*px[..., 0].astype(float)/65535
    surface('heightmap_surface', z, .25)
    # Independent upstream landmarks from the SVG's contour-values layer (SVG x, y, elevation).
    markers = np.array([(240,135.8,65), (108.2,293.4,45), (545.1,173.5,50), (964.2,209.5,50),
                        (605.8,318.7,40), (301.8,584.4,15), (570.7,603.9,20), (923.4,545.8,15)])
    values = sample(z, markers[:,0]/2, (650-markers[:,1])/2)
    check('north_first_source_contours', np.max(abs(values-markers[:,2])) < .25,
          svg_xy_expected_z=markers.tolist(), measured_z_m=values.tolist(), tolerance_m=.25)
    return z


def mask():
    head, px = png(DATA / 'blight_mask.png')
    z = px[..., 0]
    core, southwest = sample(z, np.array([407.5, 50]), np.array([265., 50.]))
    check('blight_mask', head[:2] == (1024,666) and np.unique(z).size > 16 and core > .5 and southwest < .1,
          size=list(head[:2]), forest_core=float(core), southwest=float(southwest))


def xyz(obj):
    verts = obj.data.vertices
    p = np.empty(len(verts)*3, np.float32)
    verts.foreach_get('co', p)
    return p.reshape(-1,3)


def world(obj, local):
    m = np.asarray(obj.matrix_world)
    return local @ m[:3,:3].T + m[:3,3]


def evaluated(name):
    obj = bpy.context.scene.objects[name]
    return obj.evaluated_get(bpy.context.evaluated_depsgraph_get())


def hit_z(obj, x, y, up=False):
    # Object-only rays cannot hit roofs, path overlays, foundations or a site marker instead of the terrain.
    m = obj.matrix_world.inverted()
    origin = m @ Vector((x, y, -1000 if up else 1000))
    direction = m.to_3x3() @ Vector((0, 0, 1 if up else -1))
    hit, pos, _, _ = obj.ray_cast(origin, direction)
    if not hit:
        raise ValueError(f'{obj.name}: no {"up" if up else "down"}ward surface hit at ({x:.4f}, {y:.4f})')
    return (obj.matrix_world @ pos).z


def terrain(z):
    obj = evaluated('Terrain')
    p = world(obj, xyz(obj)).reshape(166, 256, 3)
    if not np.isfinite(p).all():
        raise ValueError('Nonfinite terrain vertices')
    ex = np.linspace(0, 500, 256)[None, :]
    ey = np.linspace(0, 325, 166)[:, None]
    err = max(np.max(abs(p[...,0]-ex)), np.max(abs(p[...,1]-ey)))
    check('mesh_xy_grid', err < .001 and len(obj.data.polygons) >= 255*165,
          vertices=len(obj.data.vertices), faces=len(obj.data.polygons), max_xy_error_m=float(err),
          southwest=p[0,0].tolist(), northeast=p[-1,-1].tolist())
    surface('mesh_surface', p[...,2], .65)
    dz = p[...,2] - sample(z, p[...,0], p[...,1])
    check('all_mesh_vertices_vs_bilinear_dem', np.max(abs(dz)) < .01, count=dz.size,
          max_error_m=float(np.max(abs(dz))), rms_m=float(np.sqrt(np.mean(dz**2))), tolerance_m=.01)


def xy_array(v, n, min_y=0):
    p = np.asarray(v, dtype=float)
    if (p.ndim != 2 or p.shape[1] != 2 or len(p) < n or not np.isfinite(p).all()
            or (p < (0,min_y)).any() or (p > (500,325)).any()):
        raise ValueError('Invalid world XY points/count/bounds')
    return p


def data_checks(p, r):
    counts = {k:len(p[k]) for k in ('houses','churches','sites','monster_zones','resource_zones')}
    counts.update(paths=len(r['paths']), farmlands=len(r['farmlands']))
    ids = [v['id'] for k in ('houses','churches','sites','monster_zones','resource_zones') for v in p[k]]
    expected = (15,1,6,3,4,4,8)
    check('json_counts_and_ids', tuple(counts.values()) == expected and len(set(ids)) == len(ids)
          and set(r['paths']) == set(PATHS) and {s['id'] for s in p['sites']} == {f'{i:02}' for i in range(1,7)}
          and {s['id'] for s in p['monster_zones']+p['resource_zones']} == set('M1 M2 M3 R1 R2 R3 R4'.split()),
          counts=counts)
    buildings = p['houses']+p['churches']
    xy_array([v['xy'] for v in buildings+p['sites']], 22)
    for v in buildings:
        if not (np.isfinite(v['rotation_deg']) and np.isfinite(v['scale']) and v['scale'] > 0):
            raise ValueError(f'Invalid transform: {v["id"]}')
    for v in p['monster_zones']+p['resource_zones']:
        xy_array(v['polygon'], 3)
        xy_array(v['points'], 1)
    for farm in r['farmlands']:
        xy_array(farm, 3)
    # Water continues 10 m south of the map; this is present in the SVG, not a placement error.
    endpoints = ((407.5,262.5,357,-10), (34,17,402,259), (402,259,174,56), (246.5,120.5,369.5,185.5))
    for name, ends in zip(PATHS, endpoints):
        line = xy_array(r['paths'][name], 3, -10 if name == 'waterway' else 0)
        check('json_path_'+name, np.allclose(line[[0,-1]].ravel(), ends, atol=.002), samples=len(line))


def collections():
    col = {c.name:c for c in bpy.context.scene.collection.children_recursive}
    counts = {k:len(col[k].all_objects) if k in col else 0 for k in COLLS}
    forest = [o for o in col[COLLS[2]].all_objects if o.type == 'MESH']
    scene = bpy.context.scene
    unassigned = sorted({o.name for o in scene.objects} - {o.name for k in COLLS if k in col for o in col[k].all_objects})
    key = scene.collection.children['99_Presentation']
    marks = [o for o in scene.objects if o.type=='FONT' or o.name.startswith(('Topdown ·','Tag.','Zone tag.','Swatch ·','Scale ·','Divider','Locator.'))]
    graph = bpy.context.evaluated_depsgraph_get()
    sampled = {i.object.original.name for i in graph.object_instances}
    check('presentation_isolation', key.hide_viewport and not key.hide_render and len(marks)==len(key.objects)
          and all(tuple(o.users_collection)==(key,) for o in marks) and not sampled.intersection(key.objects.keys())
          and not scene.ray_cast(graph,(-50,100,150),(0,0,-1))[0], objects=len(marks), working_graph_members=sorted(sampled.intersection(key.objects.keys())))
    cameras = sorted(o.name for o in scene.objects if o.type == 'CAMERA')
    check('scene_collections', all(counts.values()) and 'Terrain' in col[COLLS[0]].all_objects and len(forest)==1
          and bool(len(forest[0].data.vertices)) and not unassigned and cameras==list(VIEWS),
          object_counts=counts, forest_meshes=[o.name for o in forest], outside_collections=unassigned, cameras=cameras)
    check('render_settings', scene.render.engine == 'BLENDER_EEVEE' and
          (scene.render.resolution_x,scene.render.resolution_y,scene.render.resolution_percentage) == (1280,720,100),
          engine=scene.render.engine, resolution=[scene.render.resolution_x,scene.render.resolution_y,scene.render.resolution_percentage])


def building(obj, placement, ground):
    obj = evaluated(obj.name)
    local = xyz(obj)
    min_z = float(local[:,2].min())
    base = local[np.abs(local[:,2]-min_z) < .001, :2]
    base_mid = (base.min(axis=0)+base.max(axis=0))/2
    x,y,z = obj.matrix_world.translation
    floor_z = hit_z(obj,x,y,up=True)
    height = hit_z(ground,x,y)
    dz = floor_z-height
    xy_error = math.dist((x,y), placement['xy'])
    scale = list(obj.matrix_world.to_scale())
    yaw = math.degrees(obj.matrix_world.to_euler().z)
    yaw_error = abs((yaw-placement['rotation_deg']+180)%360-180)
    check('building_'+placement['id'], np.isfinite(local).all() and xy_error < .01 and np.linalg.norm(base_mid)<.01
          and abs(min_z)<.001 and np.allclose(scale,1,atol=.0001) and yaw_error<.1
          and abs(z-height+.11)<.01 and abs(dz)<.15 and abs(dz+.11)<.01 and abs(floor_z-z)<.01,
          object=obj.name, world_origin_m=[x,y,z], expected_xy_m=placement['xy'], world_xy_error_m=xy_error,
          local_min_z_m=min_z, local_bottom_bbox_center_xy_m=base_mid.tolist(), scale=scale, yaw_error_deg=yaw_error,
          terrain_ray_z_m=height, actual_bottom_ray_z_m=floor_z, bottom_minus_ground_m=dz, target_m=-.11,
          max_abs_ground_error_m=.15, sink_tolerance_m=.01)


def buildings(p, ground):
    objs = list(bpy.data.collections[COLLS[1]].all_objects)
    pairs = {o.get('source_id'):o for o in objs if o.type=='MESH'}
    records = p['houses']+p['churches']
    check('scene_building_count', len(objs)==len(pairs)==16 and set(pairs)=={r['id'] for r in records},
          total=len(objs), mesh_source_ids=[o.get('source_id') for o in objs])
    for v in records:
        if v['id'] in pairs:
            run('building_'+v['id'],building,pairs[v['id']],v,ground)


def sites(p):
    scene = bpy.context.scene
    markers = [o.name for o in scene.objects if o.type=='MESH' and o.name.startswith('Site.')]
    wanted = ['Site.'+v['id'] for v in p['sites']]
    check('site_mesh_count', set(markers)==set(wanted), objects=markers)
    for name, v in zip(wanted,p['sites']):
        obj = evaluated(name)
        pxy = world(obj, xyz(obj))[:,:2]
        a = (pxy.max(axis=0)+pxy.min(axis=0))/2
        check('site_'+v['id'], np.linalg.norm(a-v['xy'])<.1, actual_xy_m=a.tolist(), expected_xy_m=v['xy'])


def polyline_gap(query, path):
    a, delta = path[:-1], np.diff(path,axis=0)
    length2 = np.maximum((delta**2).sum(axis=1),1e-16)
    worst = 0.
    for q in query:
        t = np.clip(((q-a)*delta).sum(axis=1)/length2,0,1)
        worst = max(worst, float(np.min(((a+t[:,None]*delta-q)**2).sum(axis=1))))
    return math.sqrt(worst)


def curve(name, reference, ground, closed):
    obj = evaluated(name)
    pen = obj.data.splines[0]
    controls = pen.bezier_points if pen.type=='BEZIER' else pen.points
    p = world(obj, np.array([tuple(v.co)[:3] for v in controls]))
    r = np.array(reference)
    if name=='waterway':
        i = np.flatnonzero(r[:,1]<0)[0]
        end = r[i-1] - r[i-1,1]*(r[i]-r[i-1])/(r[i,1]-r[i-1,1])
        r = np.vstack([r[:i],end])
    xy = p[:,:2]
    if closed:
        r = np.vstack([r,r[0]])
        if pen.use_cyclic_u:
            xy = np.vstack([xy,xy[0]])
    gap = max(polyline_gap(xy,r),polyline_gap(r,xy))
    offsets = [v[2]-hit_z(ground,*v[:2]) for v in p]
    check('curve_'+name, obj.type=='CURVE' and len(obj.data.splines)==1 and gap<.35
          and (not closed or np.linalg.norm(xy[0]-xy[-1])<.01) and np.max(np.abs(np.array(offsets)-.2))<.15,
          controls=len(p), max_xy_polyline_error_m=gap, terrain_offset_range_m=[min(offsets),max(offsets)])


def frame_probe(cam, point):
    v = world_to_camera_view(bpy.context.scene, cam, Vector(point))
    return {'in_frame': 0 <= v.x <= 1 and 0 <= v.y <= 1 and cam.data.clip_start <= v.z <= cam.data.clip_end,
            'pixel_xy': [1280*v.x, 720*(1-v.y)], 'depth_m': v.z, 'world_xyz_m': np.asarray(point).tolist()}


def camera(name, ground):
    obj = evaluated(name)
    direction = obj.matrix_world.to_quaternion() @ Vector((0,0,-1))
    x,y,z = obj.matrix_world.translation
    height = z-hit_z(ground,x,y) if 0<x<500 and 0<y<325 else None
    pitch = math.degrees(math.asin(np.clip(-direction.z,-1,1)))
    ok = obj.type=='CAMERA' and obj.name in bpy.data.collections[COLLS[4]].all_objects
    evidence = {}
    if name == VIEWS[0]:
        corners = [(0,325,7), (500,325,7), (500,0,7), (0,0,7)]
        ndc = [world_to_camera_view(bpy.context.scene,obj,Vector(v)) for v in corners]
        px = np.array([(v.x*1280,(1-v.y)*720) for v in ndc])
        expected = [[244,35],[1244,35],[1244,685],[244,685]]
        ok = ok and pitch>89.9 and obj.data.type=='ORTHO' and np.max(abs(px-expected))<1
        evidence['corners_nw_ne_se_sw_px'] = px.tolist()
    elif name == VIEWS[1]:
        # The SE view needs a ridge setback: from the literal site pin the church is behind the camera.
        setback = math.dist((x,y),(123,135))
        evidence.update(site06_xy_m=[123,135], distance_from_site06_m=setback, max_setback_m=50)
        ok = ok and height is not None and abs(height-3)<.02 and setback<=50 and direction.x>0 and direction.y<0
        probes = {}
        for model in bpy.data.collections[COLLS[1]].all_objects:
            building_obj = evaluated(model.name)
            verts = world(building_obj, xyz(building_obj))
            ridge = verts[verts[:,2] >= verts[:,2].max()-.01].mean(axis=0)
            probes[model['source_id']] = frame_probe(obj, ridge)
        forest_xy = (407.5,262.5)
        probes['ne_canopy_reference'] = frame_probe(obj, (*forest_xy, hit_z(ground,*forest_xy)+6))
        clusters = {'west':range(1,9), 'middle':range(9,11), 'east':range(11,14)}
        counts = {k:sum(probes[f'house_{i:02}']['in_frame'] for i in ids) for k,ids in clusters.items()}
        ok = ok and probes['church_01']['in_frame'] and all(counts.values()) and probes['ne_canopy_reference']['in_frame']
        evidence.update(frame_probes=probes, farm_clusters_in_frame=counts, occlusion_tested=False)
    else:
        probes = {}
        for key in ('Site.01','Site.02'):
            site = evaluated(key)
            verts = world(site,xyz(site))
            probes[key] = frame_probe(obj, (verts.min(axis=0)+verts.max(axis=0))/2)
        ok = ok and abs(pitch-45)<3 and all(v['in_frame'] for v in probes.values())
        evidence.update(frame_probes=probes, occlusion_tested=False)
    check('camera_'+name,ok,projection=obj.data.type,depression_deg=pitch,forward=list(direction),
          camera_xyz_m=[x,y,z],above_terrain_m=height,**evidence)


def render(name):
    head, pixels = png(OUT / (name+'.png'))
    rgb = pixels[...,:3]
    if pixels.shape[2]==4:
        rgb = rgb*pixels[...,3:4]
    lum = rgb @ np.array([.2126,.7152,.0722],np.float32)
    lo,hi = np.percentile(lum,[1,99]); std = float(np.std(lum))
    check('render_'+name, head[:2]==(1280,720) and np.isfinite(lum).all() and hi-lo>.02 and std>.005,
          size=list(head[:2]), luma_p01=float(lo), luma_p99=float(hi), luma_std=std)


def main():
    ramp = np.arange(9.).reshape(3,3)
    pit = np.zeros((3,3)); pit[1,1] = -2
    check('qa_numeric_selftest', np.allclose(sample(ramp,[0,500,125],[325,0,243.75]),[0,8,2])
          and roughness(pit)[2]==2)
    z = run('heightmap_input',dem)
    run('blight_input',mask)
    p = run('placements_input',read_json,'placements.json')
    r = run('roads_water_input',read_json,'roads_water.json')
    if p is not None and r is not None:
        run('json_geometry',data_checks,p,r)
    try:
        bpy.ops.wm.open_mainfile(filepath=str(BLEND),load_ui=False)
        if Path(bpy.data.filepath).resolve() != BLEND:
            raise RuntimeError('Wrong .blend opened')
        check('open_blend',True,path=str(BLEND.relative_to(ROOT)))
        run('collections',collections)
        ground = evaluated('Terrain')
        if z is not None:
            run('terrain_mesh',terrain,z)
        if p is not None:
            run('buildings',buildings,p,ground)
            run('sites',sites,p)
            for zone in p['monster_zones']+p['resource_zones']:
                run('curve_'+zone['id'],curve,zone['id'],zone['polygon'],ground,True)
        if r is not None:
            for key in PATHS:
                run('curve_'+key,curve,key,r['paths'][key],ground,False)
        for view in VIEWS:
            run('camera_'+view,camera,view,ground)
    except Exception as e:
        check('scene_inspection',False,error=f'{type(e).__name__}: {e}')
    for view in VIEWS:
        run('render_'+view,render,view)
    failed = [k for k,s in CHECKS.items() if not s['pass']]
    report = {'stage':1,'status':'FAIL' if failed else 'PASS','blender':bpy.app.version_string,
              'blender_build_hash':bpy.app.build_hash.decode('ascii'),'failed':failed,'checks':CHECKS}
    OUT.mkdir(parents=True,exist_ok=True)
    target = OUT / 'qa_stage1.json'
    target.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(f'Stage 1 {report["status"]}: {len(CHECKS)} checks; {target}',flush=True)
    if failed:
        raise SystemExit('Failed QA: '+', '.join(failed))


if __name__ == '__main__':
    main()
