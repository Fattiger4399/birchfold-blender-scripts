"""Read the Stage 5 master in background Blender. No .blend is saved."""
import math
import sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import bpy
import numpy as np
from mathutils import Matrix, Vector
from ch2_07_common import (BLENDER, MASTER, ROOT, DATA, REGISTRY, MANIFEST, META, N,
                           RAW, TERRAIN, COLLECTIONS, OBJECTS, read, write, digest, unity)
from asset_library_paths import library_paths
from ch2_07_meshes import export_meshes, values
from ch2_03_terrain_shading import Ground, sight_targets
from unity7_terrain import _surface_grid

SWAP = Matrix(((1,0,0), (0,0,1), (0,1,0)))


def quaternion(matrix):
    q = matrix.to_quaternion().normalized()
    return [q.x, q.y, q.z, q.w]


def placement(ob, key, assets):
    pivot = Vector(assets[key]["pivot_offset_blender_m"])
    _, rot, scale = ob.matrix_world.decompose()
    return dict(prefab_key=key, position=unity(ob.matrix_world @ pivot),
                rotation_xyzw=quaternion(SWAP @ rot.to_matrix() @ SWAP), scale=unity(scale))


def cameras(scene):
    result = []
    aspect = scene.render.resolution_x / scene.render.resolution_y
    for marker in sorted(scene.timeline_markers, key=lambda m: m.frame):
        scene.frame_set(marker.frame)
        ob = marker.camera
        rotation = ob.matrix_world.to_quaternion()
        vectors = [unity(rotation @ Vector(v)) for v in ((1,0,0),(0,1,0),(0,0,-1))]
        data = ob.data
        frame = data.view_frame(scene=scene)
        h = max(v.y for v in frame) - min(v.y for v in frame)
        result.append(dict(id=ob.name, frame=marker.frame, position=unity(ob.matrix_world.translation),
                           rotation_xyzw=quaternion(Matrix(vectors).transposed()), forward=vectors[2], up=vectors[1],
                           projection=data.type, orthographic_size_m=h/2 if data.type=="ORTHO" else None,
                           vertical_fov_deg=math.degrees(2*math.atan(h/(2*abs(frame[0].z)))) if data.type=="PERSP" else None,
                           lens_mm=data.lens, sensor_mm=[data.sensor_width, data.sensor_height],
                           sensor_fit=data.sensor_fit, lens_shift=[data.shift_x, data.shift_y], aspect=aspect,
                           resolution=[scene.render.resolution_x,scene.render.resolution_y],
                           near_m=data.clip_start, far_m=data.clip_end))
    scene.frame_set(1)
    return result


def cables(scene):
    records = []
    for i, end_site in enumerate(("18", "15"), 1):
        strands = []
        for offset in (-.48, .48):
            ob = scene.objects[f"Haulage {i} | cable {offset:+.2f}"]
            points = [unity(ob.matrix_world @ p.co.xyz) for p in ob.data.splines[0].points]
            strands.append(dict(points=points, radius_m=ob.data.bevel_depth))
        center = np.mean([s["points"] for s in strands], axis=0)
        records.append(dict(id=f"haulage_{i}", from_site="05", to_site=end_site,
                            start=center[0].tolist(), end=center[-1].tolist(),
                            catenary_m=ob["catenary_m"], strands=strands))
    return records


def main():
    assert bpy.app.background and Path(bpy.app.binary_path).samefile(BLENDER)
    tmp = Path(sys.argv[sys.argv.index("--")+1])
    bpy.ops.wm.open_mainfile(filepath=str(MASTER), load_ui=False)
    scene = bpy.context.scene
    shots = cameras(scene)
    assets, materials = export_meshes()
    bpy.context.window.scene = scene
    scene.frame_set(1)
    land = scene.objects["Blackanvil | 185 m surveyed relief"]
    inputs = read(DATA / "placements.json")
    registry = read(REGISTRY)
    survey = Ground(land)

    def ground(xy):
        x, y = xy
        return [x, survey(x,y), y]

    def anchored(row):
        return {**{k:v for k,v in row.items() if k!="blender_xy"}, "position":ground(row["blender_xy"])}

    sites = [dict(anchored(row), sight_target_site=sight_targets[row["site_id"]]) for row in inputs["sites"]]
    anchors = [anchored(a) for a in registry["enterable_anchors"]]
    inverse = {v:k for k,v in COLLECTIONS.items()}
    buildings = []
    for row in inputs["buildings"]:
        ob = scene.objects[row["id"]]
        key = inverse[ob.instance_collection.name]
        buildings.append(dict(id=ob["building_id"], type=row["type"], **placement(ob,key,assets),
                              survey_ground_y_m=survey(*row["blender_xy"]), embed_m=ob["embed_m"]))
    bridges = []
    terminals = []
    for side in ("West","East"):
        for key, ob in [(f"ch2_bridge_{side.lower()}", scene.objects[side+" | fractured arch and cart"]),
                        (f"ch2_viaduct_{side.lower()}", scene.objects["SM_"+side+" coal-road viaduct"])]:
            bridges.append(dict(id=key, **placement(ob,key,assets)))
    for key in ("ch2_terminal_north", "ch2_terminal_slag"):
        terminals.append(dict(id=key, **placement(scene.objects[OBJECTS[key]],key,assets)))
    lights = [dict(id=ob.name, position=unity(ob.matrix_world.translation), color_linear=list(ob.data.color),
                   blender_power_w=ob.data.energy, radius_m=ob.data.shadow_soft_size)
              for ob in sorted(scene.objects,key=lambda o:o.name) if ob.name.startswith("Memorial wick ")]
    manifest = dict(schema_version=1, work_order="WO-013", units="metres", space="Unity world: east +X, up +Y, north +Z",
                    terrain="terrain/"+META.name, assets=assets, materials=materials, buildings=buildings,
                    pois=sites, interior_anchors=anchors, bridge_parts=bridges, cable_terminals=terminals,
                    cables=cables(scene), cameras=shots, memorial_lights=lights,
                    monster_zones=[dict(zone_id=r["zone_id"], polygon=[ground(p) for p in r["polygon_xy"]])
                                   for r in inputs["monster_zones"]],
                    resource_zones=[dict(zone_id=r["zone_id"], center=ground(r["center_xy"]), radius_m=r["radius_m"])
                                    for r in inputs["resource_zones"]])
    survey.close()
    paths = [MASTER, REGISTRY, *sorted(DATA.glob("*.*")), *sorted(library_paths('ch02'))]
    manifest["source_sha256"] = {p.relative_to(ROOT).as_posix():digest(p) for p in paths}
    meta = read(DATA/"terrain_meta.json")
    width, depth = meta["world_size_m"]
    low, high = meta["min_z"], meta["max_z"]
    height = _surface_grid(land, (0,0,low), (width,depth,high), N)
    assert np.isfinite(height).all() and height.min() >= low-.001 and height.max() <= high+.001
    TERRAIN.mkdir(parents=True,exist_ok=True)
    np.rint(np.clip((height-low)/(high-low),0,1)*65535).astype("<u2").tofile(RAW)
    road = values(land.data.attributes["Road distance"].data,"value",1).reshape(391,601)
    channel = scene.objects["Iceanvil | fractured blue channel"]
    banks = values(channel.data.vertices,"co",3).reshape(-1,11,3)[:,[0,-1],:2]
    np.savez(tmp, road_distance=road, banks=banks)
    write(META, dict(world_size_m=[width,depth], min_height_m=low, max_height_m=high,
                     terrain_size=[width,high-low,depth], terrain_origin=[0,low,0],
                     heightmap=RAW.name, resolution=N, encoding="uint16 little-endian, no header",
                     raw_layout="h[z,x], row 0 south, column 0 west; world Y = 10 + 185 * value / 65535",
                     mask_layout="linear 1024x1024 PNG, north at top; UV=(x/1000,z/650)",
                     blender_to_unity="(x,y,z) -> (x,z,y); R_unity = H R_blender H where H swaps Y/Z",
                     heightmap_preview="ch2_heightmap_preview.png", preview_row_0="north",
                     masks=["cinder_mask.png","roads_mask.png","river_mask.png"],
                     pois=[dict(site_id=s["site_id"],position=s["position"]) for s in sites]))
    write(MANIFEST, manifest)


if __name__ == "__main__":
    main()
