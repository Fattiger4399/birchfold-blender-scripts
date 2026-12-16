"""Independent source and binary FBX checks, followed by an actual FBX reimport plate."""
import math
import sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0,str(Path(__file__).resolve().parent))

import bpy
import numpy as np
from io_scene_fbx.parse_fbx import parse
from mathutils import Matrix, Quaternion, Vector, kdtree
from ch2_07_common import (ROOT, PACKAGE, MANIFEST, MASTER, DATA, REGISTRY, BLENDER,
                           MIN_TRIS, COLLECTIONS, OBJECTS, RAW, N, read, write, digest, unity)
from ch2_03_terrain_shading import Ground


def child(node, key):
    return next(e for e in node.elems if e.id == key)


def near(a, b, tolerance=.0002):
    np.testing.assert_allclose(a, b, rtol=0, atol=tolerance)


def xyz(mesh):
    data = np.empty((len(mesh.vertices),3),"f")
    mesh.vertices.foreach_get("co",data.ravel())
    return data


def audit_fbx(key, row):
    path = PACKAGE / row["fbx"]
    assert path == PACKAGE/"meshes"/(key+".fbx") and path.stat().st_size > 0
    tree, version = parse(str(path))
    objects = child(tree,b"Objects")
    geom, = [e for e in objects.elems if e.id == b"Geometry"]
    model, = [e for e in objects.elems if e.id == b"Model"]
    name = lambda e: e.props[1].split(b"\0")[0].decode()
    assert name(model) == key and geom.props[-1] == b"Mesh"
    axis = {e.props[0]:e.props[-1] for e in child(child(tree,b"GlobalSettings"),b"Properties70").elems}
    assert [axis[k] for k in (b"UpAxis",b"FrontAxis",b"CoordAxis",b"UpAxisSign",b"FrontAxisSign",b"CoordAxisSign",b"UnitScaleFactor")] == [1,2,0,1,1,1,1]
    verts = np.asarray(child(geom,b"Vertices").props[0]).reshape(-1,3)[:,[0,2,1]]*[.01,-.01,.01]
    idx = np.asarray(child(geom,b"PolygonVertexIndex").props[0]).reshape(-1,3)
    assert (idx[:,:2]>=0).all() and (idx[:,2]<0).all() and np.where(idx<0,~idx,idx).max()<len(verts)
    uv = np.asarray(child(child(geom,b"LayerElementUV"),b"UV").props[0]).reshape(-1,2)
    assert np.isfinite(uv).all() and np.ptp(uv,axis=0).min()>.01
    assert np.isfinite(verts).all()
    extent = verts.max(0)-verts.min(0)
    near([(verts.min(0)[i]+verts.max(0)[i])/2 for i in (0,1)]+[verts[:,2].min()],[0,0,0])
    near(unity(extent),row["size_xyz_m"])
    col = bpy.data.collections[COLLECTIONS[key]] if key in COLLECTIONS else None
    parts = col.all_objects if col else [bpy.data.objects[OBJECTS[key]]]
    chunks = []
    tris = 0
    names = set()
    for ob in parts:
        names.update(m.name for m in ob.data.materials)
        ob.data.calc_loop_triangles()
        tris += len(ob.data.loop_triangles)
        p = xyz(ob.data)
        if col:
            m = np.array(ob.matrix_local)
            p = p @ m[:3,:3].T + m[:3,3] - np.array(col.instance_offset)
        chunks.append(p)
    ref = np.vstack(chunks)
    pivot = (ref.min(0)+ref.max(0))/2
    pivot[2] = ref[:,2].min()
    near(pivot,row["pivot_offset_blender_m"])
    assert len(verts)==len(ref)==row["vertices"] and len(idx)==tris==row["triangles"] and tris>=MIN_TRIS.get(key,1)
    # Material blocks may be serialized in a different order from their slots.
    mats = {name(e) for e in objects.elems if e.id==b"Material"}
    assert mats==set(row["materials"]) and mats<=names
    used = {ob.data.materials[p.material_index].name for ob in parts for p in ob.data.polygons}
    assert used<=mats
    # Signed, asymmetric geometry probes also catch a 180 degree horizontal flip.
    spatial = kdtree.KDTree(len(verts))
    for i,p in enumerate(verts):
        spatial.insert(p,i)
    spatial.balance()
    delta = max(spatial.find(p-pivot)[2] for p in ref)
    assert delta < .0002, (key,delta)
    return dict(bytes=path.stat().st_size, triangles=tris, vertices=len(ref), materials=len(mats),
                max_vertex_error_m=delta, fbx_version=version, sha256=digest(path))


def rotation(row):
    x,y,z,w = row["rotation_xyzw"]
    near(np.linalg.norm([x,y,z,w]),1)
    return Quaternion((w,x,y,z))


def check_placement(row, ob, expected_key, m):
    assert row["prefab_key"]==expected_key
    near(row["position"],unity(ob.matrix_world @ Vector(m["assets"][expected_key]["pivot_offset_blender_m"])))
    for i,axis in enumerate(((1,0,0),(0,0,1),(0,1,0))):
        vector = rotation(row) @ Vector(unity(axis))*row["scale"][i]
        near(vector,unity(ob.matrix_world.to_3x3() @ Vector(axis)))


def audit_scene(m):
    scene = bpy.context.scene
    scene.frame_set(1)
    land = scene.objects["Blackanvil | 185 m surveyed relief"]
    g = Ground(land)
    raw = 10 + np.fromfile(RAW,"<u2").reshape(N,N).astype(float)*185/65535
    ray_errors = [abs(raw[j,i]-g(1000*i/(N-1),650*j/(N-1))) for j in range(1,N,23) for i in range(1,N,19)]
    assert max(ray_errors)<185/65535*.51+.00008
    placements = read(DATA/"placements.json")
    registry = read(REGISTRY)
    building_map = {ob["building_id"]:ob for ob in scene.objects if ob.get("building_id")}
    assert set(building_map)=={r["id"] for r in placements["buildings"]}=={r["id"] for r in m["buildings"]}
    model_keys = {v:k for k,v in COLLECTIONS.items()}
    contacts = []
    for row in m["buildings"]:
        ob = building_map[row["id"]]
        check_placement(row,ob,model_keys[ob.instance_collection.name],m)
        x,y,z = row["position"]
        ground = g(x,z)
        near(ground,row["survey_ground_y_m"])
        near(ground-y,.12,.002)
        contacts.append(abs(ground-y))
    for field, sources, uid in [("pois",registry["sites"],"site_id"),("interior_anchors",registry["enterable_anchors"],"id")]:
        lookup = {r[uid]:r for r in sources}
        for r in m[field]:
            x,z = lookup[r[uid]]["blender_xy"]
            near(r["position"],[x,g(x,z),z])
    for kind in ("monster_zones","resource_zones"):
        lookup = {r["zone_id"]:r for r in placements[kind]}
        for r in m[kind]:
            ref = lookup[r["zone_id"]]
            if kind=="monster_zones":
                near(r["polygon"],[[x,g(x,z),z] for x,z in ref["polygon_xy"]])
            else:
                x,z = ref["center_xy"]
                near(r["center"],[x,g(x,z),z])
                near(r["radius_m"],ref["radius_m"])
    bridge_objects = {**OBJECTS,"ch2_bridge_west":"West | fractured arch and cart",
                      "ch2_bridge_east":"East | fractured arch and cart"}
    for row in m["cable_terminals"]+m["bridge_parts"]:
        check_placement(row,scene.objects[bridge_objects[row["id"]]],row["id"],m)
    for i,line in enumerate(m["cables"],1):
        assert (line["from_site"],line["to_site"])==("05",("18","15")[i-1])
        curves = []
        for strand, offset in zip(line["strands"],(-.48,.48),strict=True):
            ob = scene.objects[f"Haulage {i} | cable {offset:+.2f}"]
            ref = [unity(ob.matrix_world @ p.co.xyz) for p in ob.data.splines[0].points]
            near(strand["points"],ref)
            near(strand["radius_m"],ob.data.bevel_depth)
            near(line["catenary_m"],ob["catenary_m"])
            curves.append(ref)
        near([line["start"],line["end"]],np.mean(curves,axis=0)[[0,-1]])
    for r in m["memorial_lights"]:
        ob=scene.objects[r["id"]]
        near(r["position"],unity(ob.location))
        near(r["color_linear"],ob.data.color)
    g.close()
    for row,marker in zip(m["cameras"],sorted(scene.timeline_markers,key=lambda t:t.frame),strict=True):
        scene.frame_set(marker.frame)
        ob = marker.camera
        assert row["id"]==ob.name and row["frame"]==marker.frame and row["projection"]==ob.data.type
        near(row["position"],unity(ob.location))
        near(row["forward"],unity(ob.matrix_world.to_quaternion() @ Vector((0,0,-1))))
        near(row["up"],unity(ob.matrix_world.to_quaternion() @ Vector((0,1,0))))
        near(rotation(row) @ Vector((0,0,1)),row["forward"])
        near(rotation(row) @ Vector((0,1,0)),row["up"])
        near(row["lens_mm"],ob.data.lens)
        near([row["near_m"],row["far_m"]],[ob.data.clip_start,ob.data.clip_end])
        aspect = row["aspect"]
        if ob.data.type=="ORTHO":
            near(row["orthographic_size_m"],ob.data.ortho_scale/(2*aspect))
        else:
            near(row["vertical_fov_deg"],math.degrees(2*math.atan(ob.data.sensor_width/(2*ob.data.lens*aspect))))
        proof = read(ROOT/"renders/ch2_stage_5/verification"/(ob.name+".json"))
        assert proof["master_sha256"]==m["source_sha256"][MASTER.relative_to(ROOT).as_posix()]
        assert row["resolution"]==[proof["width"],proof["height"]]
    return dict(raw_ray_samples=len(ray_errors), max_raw_vertex_error_m=max(ray_errors),
                max_building_contact_m=max(contacts), stage5_reference_cameras=len(m["cameras"]))


def plate(assets, target):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine="BLENDER_EEVEE"
    scene.eevee.taa_render_samples=12
    scene.render.resolution_x,scene.render.resolution_y=2100,900
    scene.render.resolution_percentage=100
    scene.world=bpy.data.worlds.new("Studio ambient")
    scene.world.color=(.24,.27,.30)
    camera_rot=Vector((-1,1.65,-.94)).to_track_quat("-Z","Y")
    right, up, back = [camera_rot @ Vector(v) for v in ((1,0,0),(0,1,0),(0,0,1))]
    order = [*list(COLLECTIONS)[:10], *list(OBJECTS)[:3], *list(COLLECTIONS)[10:], *list(OBJECTS)[3:]]
    for i,key in enumerate(order):
        bpy.ops.object.select_all(action="DESELECT")
        assert bpy.ops.import_scene.fbx(filepath=str(PACKAGE/assets[key]["fbx"]),use_anim=False,
                                        use_image_search=False,mtl_name_collision_mode="REFERENCE_EXISTING")=={"FINISHED"}
        ob, = bpy.context.selected_objects
        points=xyz(ob.data)
        matrix=np.asarray(ob.matrix_world)
        points=points @ matrix[:3,:3].T+matrix[:3,3]
        near(unity(np.ptp(points,axis=0)),assets[key]["size_xyz_m"],.0003)
        px,py=points@right,points@up
        scale=min(.90/np.ptp(px),.77/np.ptp(py))
        center=right*((i%7)-3-(px.min()+px.max())*scale/2)+up*(1-(i//7)+.06-(py.min()+py.max())*scale/2)
        ob.matrix_world=Matrix.Translation(center) @ Matrix.Scale(scale,4) @ ob.matrix_world
    bpy.ops.object.camera_add(location=back*16)
    camera=bpy.context.object
    camera.rotation_euler=camera_rot.to_euler()
    camera.data.type="ORTHO"
    camera.data.ortho_scale=7
    scene.camera=camera
    for direction,power in [((.48,.6,-1),3.4),((-.8,-.5,-.55),1.8)]:
        bpy.ops.object.light_add(type="SUN")
        light=bpy.context.object
        light.rotation_euler=Vector(direction).to_track_quat("-Z","Y").to_euler()
        light.data.energy=power
        light.data.angle=.20
    scene.render.filepath=str(target)
    assert bpy.ops.render.render(write_still=True)=={"FINISHED"}
    return order


def main():
    assert bpy.app.background and Path(bpy.app.binary_path).samefile(BLENDER)
    scratch = Path(sys.argv[sys.argv.index("--")+1])
    bpy.ops.wm.open_mainfile(filepath=str(MASTER),load_ui=False)
    m=read(MANIFEST)
    metrics=audit_scene(m)
    rows={key:audit_fbx(key,r) for key,r in m["assets"].items()}
    order=plate(m["assets"],scratch/"plate.png")
    write(scratch/"readback.json",dict(terrain_and_scene=metrics,meshes=rows,plate_order=order,
                                       blender_version=bpy.app.version_string))


if __name__=="__main__":
    main()
