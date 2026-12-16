#!/usr/bin/env python3
r"""
WO-001 Blender 5.2 Studio Inspector & Card Renderer (02-blender)
================================================================
Run with Blender 5.2 exclusively:
  & "C:\Program Files\Blender Foundation\Blender 5.2\blender.exe" --background --factory-startup --python-exit-code 1 --python d:/Pipeline/scripts/foliage_render_catalog.py

For every asset in 02_assets/foliage/external_foliage_library/catalog.json:
  1. Imports the primary 3D model (.gltf / lod0.glb / .blend) in a clean scene.
  2. Measures true geometry stats (vertices, triangles, WxDxH in meters, mesh count,
     max texture resolution, detected PBR channels) and writes them back to catalog.json.
  3. Renders a brightly lit, neutral-studio 3/4 EEVEE card with a metric scale reference
     pole (1.7m human height for tall assets, 0.5m/0.25m for groundcover/rocks) to:
       renders/foliage_donors/_cards/<category>/<asset_id>.png
Afterwards run `py d:/Pipeline/scripts/foliage_build_docs.py` to compose all
Contact Sheets, LICENSES.md, and qa_wo001_report.json.
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import bpy
from mathutils import Vector

ROOT = Path(r"d:\Pipeline")
LIB_ROOT = ROOT / "02_assets/foliage" / "external_foliage_library"
CATALOG_PATH = LIB_ROOT / "catalog.json"
RENDER_ROOT = ROOT / "renders" / "foliage_donors"
CARDS_ROOT = RENDER_ROOT / "_cards"

CATEGORY_META = {
    "01_conifer_trees": ("01 · Conifer Trees (针叶乔木 / 幼松 / 枯立木)", "ref_02 / ref_03"),
    "02_broadleaf_trees": ("02 · Broadleaf Trees (阔叶乔木 / 白桦 / 秋枫 / 幼树)", "ref_01"),
    "03_shrubs_bushes": ("03 · Shrubs & Bushes (林缘高灌木 / 越橘 / 石楠 / 荆棘)", "ref_01 / ref_03"),
    "04_grass_sedges": ("04 · Grass & Sedges (干枯秋草 / 溪岸莎草 / 芦苇)", "ref_01 / ref_02"),
    "05_ferns_groundcover": ("05 · Ferns & Groundcover (林下蕨类 / 苔藓 / 三叶草 / 野花)", "ref_03"),
    "06_deadwood_stumps": ("06 · Deadwood & Stumps (剥皮倒木 / 树桩 / 枯枝 / 树根)", "ref_02 / ref_03"),
    "07_woodland_rocks": ("07 · Woodland Rocks (苔藓林地石 / 岩块 / 溪滩卵石)", "ref_02 / ref_03"),
}


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true", help="Re-render existing cards")
    p.add_argument("--only-category", type=str, default="", help="Filter to one category")
    p.add_argument("--card-w", type=int, default=520)
    p.add_argument("--card-h", type=int, default=390)
    return p.parse_args(argv)


def setup_render_engine(scene: bpy.types.Scene, w: int, h: int) -> None:
    if bpy.app.version >= (5, 0, 0):
        scene.render.engine = "BLENDER_EEVEE"
    else:
        scene.render.engine = "BLENDER_EEVEE_NEXT"
    scene.render.resolution_x = w
    scene.render.resolution_y = h
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.film_transparent = False
    if hasattr(scene.eevee, "taa_render_samples"):
        scene.eevee.taa_render_samples = 16
    if hasattr(scene.eevee, "use_shadows"):
        scene.eevee.use_shadows = True

    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.25


def setup_world(scene: bpy.types.Scene) -> None:
    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (0.20, 0.23, 0.27, 1.0)
    bg.inputs["Strength"].default_value = 0.95
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])


def inspect_scene_meshes() -> Dict[str, Any]:
    deps = bpy.context.evaluated_depsgraph_get()
    total_verts = 0
    total_tris = 0
    mesh_objs = [o for o in bpy.context.scene.objects if o.type == "MESH"]

    min_v = Vector((1e9, 1e9, 1e9))
    max_v = Vector((-1e9, -1e9, -1e9))
    valid_bounds = False

    for obj in mesh_objs:
        eo = obj.evaluated_get(deps)
        mesh = eo.to_mesh()
        if mesh is not None:
            mesh.calc_loop_triangles()
            total_verts += len(mesh.vertices)
            total_tris += len(mesh.loop_triangles)
            mat = obj.matrix_world
            for corner in obj.bound_box:
                wc = mat @ Vector(corner)
                min_v.x = min(min_v.x, wc.x)
                min_v.y = min(min_v.y, wc.y)
                min_v.z = min(min_v.z, wc.z)
                max_v.x = max(max_v.x, wc.x)
                max_v.y = max(max_v.y, wc.y)
                max_v.z = max(max_v.z, wc.z)
                valid_bounds = True
            eo.to_mesh_clear()

    if not valid_bounds:
        min_v = Vector((-0.5, -0.5, 0.0))
        max_v = Vector((0.5, 0.5, 1.0))

    size = max_v - min_v

    # Inspect images & PBR channels
    max_w, max_h = 0, 0
    res_set = set()
    for img in bpy.data.images:
        iw, ih = img.size[0], img.size[1]
        if iw > 0 and ih > 0:
            res_set.add(f"{iw}x{ih}")
            if iw * ih > max_w * max_h:
                max_w, max_h = iw, ih

    channels = set()
    for mat in bpy.data.materials:
        if not mat.use_nodes or not mat.node_tree:
            continue
        for node in mat.node_tree.nodes:
            if node.type == "BSDF_PRINCIPLED":
                if node.inputs["Base Color"].is_linked:
                    channels.add("BaseColor")
                if node.inputs["Roughness"].is_linked:
                    channels.add("Roughness")
                if node.inputs["Normal"].is_linked:
                    channels.add("Normal")
                if node.inputs["Alpha"].is_linked:
                    channels.add("Alpha")
            elif node.type == "TEX_IMAGE" and node.image:
                nm = node.image.name.lower()
                if "ao" in nm or "arm" in nm or "occ" in nm:
                    channels.add("AO")

    return {
        "vertices": int(total_verts),
        "triangles": int(total_tris),
        "mesh_count": len(mesh_objs),
        "material_count": len(bpy.data.materials),
        "min_v": min_v,
        "max_v": max_v,
        "dimensions_m": [round(float(size.x), 3), round(float(size.y), 3), round(float(size.z), 3)],
        "max_tex_res": f"{max_w}x{max_h}" if max_w > 0 else "Procedural/Vertex",
        "all_tex_res": sorted(res_set),
        "pbr_channels": sorted(channels),
    }


def add_studio_stage(min_v: Vector, max_v: Vector) -> Tuple[float, str]:
    size = max_v - min_v
    cx = (min_v.x + max_v.x) * 0.5
    cy = (min_v.y + max_v.y) * 0.5
    max_span = max(size.x, size.y, size.z, 0.25)

    # Neutral matte studio floor right at min_z
    bpy.ops.mesh.primitive_plane_add(size=max_span * 10.0, location=(cx, cy, min_v.z - 0.002))
    floor = bpy.context.active_object
    floor.name = "_StudioFloor"
    fmat = bpy.data.materials.new("_StudioFloorMat")
    fmat.use_nodes = True
    bsdf = fmat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (0.14, 0.16, 0.18, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.88
    floor.data.materials.append(fmat)

    # Subtle metric scale reference bar on the right side
    h = size.z
    if h >= 1.4:
        ref_h = 1.70
        ref_label = "1.7m"
    elif h >= 0.45:
        ref_h = 0.50
        ref_label = "0.5m"
    else:
        ref_h = 0.25
        ref_label = "0.25m"

    bar_r = max(ref_h * 0.022, max_span * 0.007)
    bar_x = max_v.x + max(size.x * 0.12, max_span * 0.08)
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=12,
        radius=bar_r,
        depth=ref_h,
        location=(bar_x, cy, min_v.z + ref_h * 0.5),
    )
    bar = bpy.context.active_object
    bar.name = "_ScaleBar"
    bmat = bpy.data.materials.new("_ScaleBarMat")
    bmat.use_nodes = True
    bbsdf = bmat.node_tree.nodes.get("Principled BSDF")
    if bbsdf:
        bbsdf.inputs["Base Color"].default_value = (0.95, 0.62, 0.16, 1.0)
        bbsdf.inputs["Roughness"].default_value = 0.45
        if "Emission Color" in bbsdf.inputs:
            bbsdf.inputs["Emission Color"].default_value = (0.95, 0.58, 0.12, 1.0)
            bbsdf.inputs["Emission Strength"].default_value = 0.35
    bar.data.materials.append(bmat)

    # 3-point warm-autumn daylight studio rig
    def add_sun(name: str, rot_deg: Tuple[float, float, float], energy: float, color: Tuple[float, float, float]):
        ldata = bpy.data.lights.new(name=name, type="SUN")
        ldata.energy = energy
        ldata.color = color
        ldata.angle = math.radians(3.5)
        lobj = bpy.data.objects.new(name=name, object_data=ldata)
        bpy.context.scene.collection.objects.link(lobj)
        lobj.rotation_euler = tuple(math.radians(a) for a in rot_deg)
        return lobj

    # Key: warm autumn late-afternoon sun from front-left-top
    add_sun("_KeySun", (48.0, 0.0, -35.0), 3.8, (1.0, 0.94, 0.84))
    # Fill: cool sky bounce from right-front
    add_sun("_FillSun", (62.0, 0.0, 125.0), 1.4, (0.76, 0.86, 1.0))
    # Rim: subtle warm backlight to reveal translucent leaf edges
    add_sun("_RimSun", (55.0, 0.0, 195.0), 1.6, (1.0, 0.86, 0.68))

    return ref_h, ref_label


def add_framed_camera(scene: bpy.types.Scene, min_v: Vector, max_v: Vector, ref_h: float) -> None:
    size = max_v - min_v
    # Include scale bar gently in horizontal framing if tall
    box_min = Vector((min_v.x, min_v.y, min_v.z))
    box_max = Vector((max_v.x + max(size.x * 0.16, 0.08), max_v.y, max(max_v.z, min_v.z + ref_h * 0.65)))
    center = (box_min + box_max) * 0.5
    ext = box_max - box_min

    # Adaptive pitch: higher angle for low/flat groundcover & logs, natural 3/4 for trees/shrubs
    aspect_h = size.z / max(size.x, size.y, 1e-4)
    if aspect_h < 0.35:
        elev_deg = 34.0
        azim_deg = 28.0
    elif aspect_h < 0.75:
        elev_deg = 25.0
        azim_deg = 24.0
    else:
        elev_deg = 16.0
        azim_deg = 22.0

    elev = math.radians(elev_deg)
    azim = math.radians(azim_deg)
    # Direction from target to camera (front is -Y in Blender)
    view_dir = Vector((
        math.sin(azim) * math.cos(elev),
        -math.cos(azim) * math.cos(elev),
        math.sin(elev),
    )).normalized()

    cdata = bpy.data.cameras.new("_StudioCam")
    cdata.lens = 50.0
    cdata.sensor_width = 36.0
    cdata.clip_start = 0.01
    cdata.clip_end = 2000.0
    cobj = bpy.data.objects.new("_StudioCam", cdata)
    scene.collection.objects.link(cobj)
    scene.camera = cobj

    # Compute tight orthographic-equivalent projection extents along camera right/up
    world_up = Vector((0.0, 0.0, 1.0))
    cam_right = (-view_dir).cross(world_up).normalized()
    cam_up = cam_right.cross(-view_dir).normalized()

    corners = [
        Vector((x, y, z))
        for x in (box_min.x, box_max.x)
        for y in (box_min.y, box_max.y)
        for z in (box_min.z, box_max.z)
    ]
    half_w = max(abs((c - center).dot(cam_right)) for c in corners)
    half_h = max(abs((c - center).dot(cam_up)) for c in corners)
    half_d = max(abs((c - center).dot(view_dir)) for c in corners)

    fov_x = 2.0 * math.atan((cdata.sensor_width * 0.5) / cdata.lens)
    aspect = scene.render.resolution_x / float(scene.render.resolution_y)
    fov_y = 2.0 * math.atan(math.tan(fov_x * 0.5) / aspect)

    dist_w = (half_w * 1.18) / math.tan(fov_x * 0.5)
    dist_h = (half_h * 1.18) / math.tan(fov_y * 0.5)
    dist = max(dist_w, dist_h) + half_d * 0.85

    cobj.location = center + view_dir * dist
    direction = (center - cobj.location).normalized()
    cobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def render_and_inspect_asset(entry: Dict[str, Any], card_w: int, card_h: int, force: bool) -> Dict[str, Any]:
    cat = entry["category"]
    aid = entry["asset_id"]
    card_dir = CARDS_ROOT / cat
    card_dir.mkdir(parents=True, exist_ok=True)
    card_path = card_dir / f"{aid}.png"

    primary_path = LIB_ROOT / entry["primary_file"]
    if not primary_path.exists():
        print(f"  [MISS] {aid}: {primary_path}")
        return entry

    # Reset clean scene
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    setup_render_engine(scene, card_w, card_h)
    setup_world(scene)

    # Import glTF / GLB or append from native .blend
    if primary_path.suffix.lower() == ".blend":
        with bpy.data.libraries.load(str(primary_path), link=False) as (data_from, data_to):
            data_to.objects = list(data_from.objects)
        for obj in data_to.objects:
            if obj is not None and obj.type == "MESH":
                scene.collection.objects.link(obj)
        # Ensure relative texture paths resolve against the .blend directory
        blend_dir = primary_path.parent
        for img in bpy.data.images:
            if img.filepath and img.filepath.startswith("//"):
                rel = img.filepath[2:].replace("\\", "/")
                cand = blend_dir / rel
                if cand.exists():
                    img.filepath = str(cand)
                    img.reload()
    else:
        bpy.ops.import_scene.gltf(filepath=str(primary_path))

    stats = inspect_scene_meshes()
    entry["vertices"] = stats["vertices"]
    entry["triangles"] = stats["triangles"]
    entry["mesh_count"] = stats["mesh_count"]
    entry["material_count"] = stats["material_count"]
    entry["dimensions_m"] = stats["dimensions_m"]
    entry["texture_resolution"] = stats["max_tex_res"]
    entry["all_texture_resolutions"] = stats["all_tex_res"]
    entry["pbr_channels"] = stats["pbr_channels"]

    ref_h, ref_label = add_studio_stage(stats["min_v"], stats["max_v"])
    entry["scale_ref_label"] = ref_label
    entry["card_render"] = str(card_path.relative_to(ROOT)).replace("\\", "/")

    if force or not card_path.exists():
        add_framed_camera(scene, stats["min_v"], stats["max_v"], ref_h)
        scene.render.filepath = str(card_path)
        bpy.ops.render.render(write_still=True)

    # Update per-asset _meta.json
    meta_path = primary_path.parent / "_meta.json"
    if meta_path.exists():
        meta_path.write_text(json.dumps(entry, indent=2, ensure_ascii=False), encoding="utf-8")

    return entry


def main() -> int:
    args = parse_args()
    RENDER_ROOT.mkdir(parents=True, exist_ok=True)
    CARDS_ROOT.mkdir(parents=True, exist_ok=True)

    catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    assets: List[Dict[str, Any]] = catalog.get("assets", [])

    t0 = time.time()
    print(f"[Blender {'.'.join(map(str, bpy.app.version))}] Inspecting & rendering {len(assets)} assets...")
    for idx, entry in enumerate(assets, 1):
        if args.only_category and entry["category"] != args.only_category:
            continue
        t_a = time.time()
        try:
            render_and_inspect_asset(entry, args.card_w, args.card_h, args.force)
            d = entry.get("dimensions_m", [0, 0, 0])
            print(
                f"  [{idx:02d}/{len(assets):02d}] {entry['category']}/{entry['asset_id']:30s} "
                f"tris={entry.get('triangles',0):7d} verts={entry.get('vertices',0):7d} "
                f"size={d[0]:.2f}x{d[1]:.2f}x{d[2]:.2f}m tex={entry.get('texture_resolution')} ({time.time()-t_a:.1f}s)"
            )
        except Exception as e:
            print(f"  [{idx:02d}/{len(assets):02d}] ERROR {entry['asset_id']}: {e}")

    # Write updated catalog.json with real measured stats
    CATALOG_PATH.write_text(json.dumps(catalog, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDone inspecting & rendering all cards in {time.time() - t0:.1f}s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
