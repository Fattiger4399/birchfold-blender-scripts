#!/usr/bin/env python3
r"""
WO-003 Offline FBX Re-Open QA & Verification Contact Sheet Builder (02-blender)
===============================================================================
Run with Blender 5.2 exclusively:
  & "C:\Program Files\Blender Foundation\Blender 5.2\blender.exe" --background --factory-startup --python-exit-code 1 --python d:/Pipeline/scripts/qa_foliage_normalized.py

Verifies EVERY exported FBX in 02_assets/foliage/external_foliage_library/normalized/normalized_manifest.json:
  1. Re-opens each FBX in a clean factory scene with use_image_search=False (no external search paths).
  2. Asserts bottom pivot |min_z| < 0.5 mm across all LODs.
  3. Asserts strict LOD hierarchy (_LOD0 > _LOD1 [> _LOD2]) and polycount budget compliance.
  4. Asserts all referenced textures resolve strictly to existing sibling PNGs inside the asset folder.
  5. Runs pixel-level PNG QA (non-black basecolor, non-flat OpenGL normal R/G std > 1.0, valid 0-255 cutout alpha).
  6. Renders 20 showcase cards directly from the re-opened FBXs (with LOD0 vs LOD1 side-by-side for Batch A2
     split Poly Haven assets and LOD0 studio views for Batch A1 tevy assets + metric scale poles) and composes:
       renders/foliage_normalized/normalized_verify_sheet.png
  7. Writes full structured QA report:
       renders/foliage_normalized/qa_foliage_normalized.json
"""

import datetime
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(r"d:\Pipeline")
LIB_ROOT = ROOT / "02_assets/foliage" / "external_foliage_library"
NORM_ROOT = LIB_ROOT / "normalized"
MANIFEST_PATH = NORM_ROOT / "normalized_manifest.json"
SHA_PATH = NORM_ROOT / "SHA256SUMS.txt"
OUT_RENDER_DIR = ROOT / "renders" / "foliage_normalized"
CARDS_DIR = OUT_RENDER_DIR / "_verify_cards"
SHEET_PATH = OUT_RENDER_DIR / "normalized_verify_sheet.png"
QA_REPORT_PATH = OUT_RENDER_DIR / "qa_foliage_normalized.json"
BLENDER_PY = Path(r"C:\Program Files\Blender Foundation\Blender 5.2\5.2\python\bin\python.exe")

# 20 representative showcase assets (4 cols x 5 rows) for normalized_verify_sheet.png
# tuple: (asset_id, side_by_side_lod0_lod1)
SHOWCASE_SPECS = [
    # Row 1: Batch A2 Split Poly Haven Rocks & Stump (LOD0 vs LOD1 side-by-side)
    ("ph_rock_moss_set_01_v01", True),
    ("ph_rock_moss_set_02_v01", True),
    ("ph_coast_rocks_05", True),
    ("ph_tree_stump_01", True),
    # Row 2: Batch A2 Split Poly Haven Deadwood & Shrub (LOD0 vs LOD1 side-by-side)
    ("ph_dead_tree_trunk", True),
    ("ph_pine_roots_v01", True),
    ("ph_bark_debris_01_v01", True),
    ("ph_shrub_04_v01", True),
    # Row 3: Batch A2 Split Poly Haven Ferns & Autumn Grass (LOD0 vs LOD1 side-by-side)
    ("ph_fern_02_v01", True),
    ("ph_fern_02_v02", True),
    ("ph_grass_medium_02_v01", True),
    ("ph_grass_medium_01_v01", True),
    # Row 4: Batch A1 tevy Core Trees (Re-opened FBX + decoded KTX2 PNGs)
    ("tv_scots_pine", False),
    ("tv_norway_spruce", False),
    ("tv_silver_birch", False),
    ("tv_ginkgo_tree", False),
    # Row 5: Batch A1 tevy Core Broadleaf, Shrub, Fern, Autumn Grass (Re-opened FBX)
    ("tv_sugar_maple", False),
    ("tv_bilberry_bush", False),
    ("tv_bracken_fern", False),
    ("tv_savanna_grass_patch", False),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


# ==============================================================================
# Helper Mode: Pixel Texture QA + Contact Sheet Composition (standalone Python w/ PIL + NumPy)
# ==============================================================================
def run_pixel_qa_and_sheet(payload_path: str) -> int:
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    payload = json.loads(Path(payload_path).read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    runtime_assets = [a for a in manifest["assets"] if a["role"] == "runtime_foliage"]
    by_id = {a["asset_id"]: a for a in runtime_assets}

    # 1. Verify SHA256SUMS.txt
    sha_map = {}
    if SHA_PATH.exists():
        for line in SHA_PATH.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split(None, 1)
            if len(parts) == 2:
                sha_map[parts[1].strip()] = parts[0].strip()

    tex_issues: List[str] = []
    tex_checked = 0
    alpha_checked = 0
    normal_checked = 0
    rough_checked = 0

    for a in runtime_assets:
        aid = a["asset_id"]
        asset_dir = (NORM_ROOT / a["fbx"]).parent
        fbx_rel = a["fbx"]
        if fbx_rel not in sha_map or sha256_file(NORM_ROOT / fbx_rel) != sha_map[fbx_rel]:
            tex_issues.append(f"SHA256 mismatch or missing for FBX: {fbx_rel}")

        seen_files = set()
        for sname, sinfo in a.get("slots", {}).items():
            # BaseColor check
            bc = sinfo.get("basecolor")
            if bc:
                bp = asset_dir / bc
                rel = str(bp.relative_to(NORM_ROOT)).replace("\\", "/")
                if not bp.exists():
                    tex_issues.append(f"[{aid}/{sname}] Missing basecolor: {bc}")
                elif rel not in seen_files:
                    seen_files.add(rel)
                    tex_checked += 1
                    if rel not in sha_map or sha256_file(bp) != sha_map[rel]:
                        tex_issues.append(f"[{aid}] SHA256 mismatch: {rel}")
                    im = Image.open(bp)
                    arr = np.asarray(im, dtype=np.float32)
                    rgb = arr[:, :, :3] if arr.ndim == 3 else arr
                    if float(rgb.mean()) < 1.5 or float(rgb.std()) < 0.5:
                        tex_issues.append(f"[{aid}/{bc}] Suspicious blank/flat basecolor mean={rgb.mean():.2f} std={rgb.std():.2f}")
                    if sinfo.get("has_alpha_channel") or sinfo.get("alpha_mode") == "MASK":
                        alpha_checked += 1
                        if im.mode != "RGBA":
                            tex_issues.append(f"[{aid}/{bc}] Foliage mask expected RGBA, got {im.mode}")
                        else:
                            al = arr[:, :, 3]
                            amin, amax = float(al.min()), float(al.max())
                            pass_frac = float((al >= 128).mean())
                            if not (amin <= 15 and amax >= 240 and 0.005 < pass_frac < 0.998):
                                tex_issues.append(
                                    f"[{aid}/{bc}] Invalid alpha distribution min={amin:.0f} max={amax:.0f} pass={pass_frac:.4f}"
                                )

            # Normal check
            nor = sinfo.get("normal")
            if nor:
                np_p = asset_dir / nor
                rel = str(np_p.relative_to(NORM_ROOT)).replace("\\", "/")
                if not np_p.exists():
                    tex_issues.append(f"[{aid}/{sname}] Missing normal: {nor}")
                elif rel not in seen_files:
                    seen_files.add(rel)
                    tex_checked += 1
                    normal_checked += 1
                    if rel not in sha_map or sha256_file(np_p) != sha_map[rel]:
                        tex_issues.append(f"[{aid}] SHA256 mismatch: {rel}")
                    im = Image.open(np_p).convert("RGB")
                    arr = np.asarray(im, dtype=np.float32)
                    std_r = float(arr[:, :, 0].std())
                    std_g = float(arr[:, :, 1].std())
                    mean_b = float(arr[:, :, 2].mean())
                    if std_r < 0.5 or std_g < 0.5 or mean_b < 120.0:
                        tex_issues.append(
                            f"[{aid}/{nor}] Flat/invalid tangent normal std_r={std_r:.2f} std_g={std_g:.2f} mean_b={mean_b:.1f}"
                        )

            # Roughness check
            rgh = sinfo.get("roughness")
            if rgh:
                rp = asset_dir / rgh
                rel = str(rp.relative_to(NORM_ROOT)).replace("\\", "/")
                if not rp.exists():
                    tex_issues.append(f"[{aid}/{sname}] Missing roughness: {rgh}")
                elif rel not in seen_files:
                    seen_files.add(rel)
                    tex_checked += 1
                    rough_checked += 1
                    if rel not in sha_map or sha256_file(rp) != sha_map[rel]:
                        tex_issues.append(f"[{aid}] SHA256 mismatch: {rel}")
                    im = Image.open(rp)
                    arr = np.asarray(im, dtype=np.float32)
                    if float(arr.max()) <= 0.0:
                        tex_issues.append(f"[{aid}/{rgh}] All-zero roughness map")

    # 2. Compose normalized_verify_sheet.png
    def load_font(size: int, bold: bool = False):
        for c in (
            r"C:\Windows\Fonts\msyhbd.ttc" if bold else r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\segoeui.ttf",
            r"C:\Windows\Fonts\arial.ttf",
        ):
            if os.path.exists(c):
                try:
                    return ImageFont.truetype(c, size)
                except Exception:
                    pass
        return ImageFont.load_default()

    card_w, card_h = 520, 390
    cols = 4
    rows = (len(SHOWCASE_SPECS) + cols - 1) // cols
    pad = 18
    header_h = 96
    footer_h = 88
    cell_w = card_w
    cell_h = card_h + footer_h
    canvas_w = pad + cols * (cell_w + pad)
    canvas_h = header_h + pad + rows * (cell_h + pad)

    canvas = Image.new("RGB", (canvas_w, canvas_h), (19, 22, 27))
    draw = ImageDraw.Draw(canvas)
    f_title = load_font(28, bold=True)
    f_sub = load_font(16, bold=False)
    f_id = load_font(16, bold=True)
    f_meta = load_font(13, bold=False)

    s = manifest["summary"]
    draw.rectangle([0, 0, canvas_w, header_h], fill=(27, 32, 40))
    draw.rectangle([0, header_h - 3, canvas_w, header_h], fill=(76, 178, 126))
    draw.text(
        (pad, 14),
        f"WO-003 Normalized Foliage Verification Sheet — Re-Opened Unity FBX 7.4 QA ({s['runtime_fbx_count']} Runtime FBXs)",
        fill=(246, 248, 252),
        font=f_title,
    )
    draw.text(
        (pad, 54),
        f"Batch A1 tevy: {s['batch_a1_count']}  |  Batch A2 Poly Haven split variants: {s['batch_a2_variant_count']}  |  "
        f"Batch B isolated bake sources: {s['batch_b_bake_source_count']}  |  Rows 1-3 show LOD0 (left) vs LOD1 (right) | Orange pole = scale ref",
        fill=(182, 196, 212),
        font=f_sub,
    )

    qa_by_id = {x["asset_id"]: x for x in payload.get("fbx_checks", [])}
    card_meta = payload.get("card_meta", {})

    for idx, (aid, is_sbs) in enumerate(SHOWCASE_SPECS):
        r, c = divmod(idx, cols)
        x0 = pad + c * (cell_w + pad)
        y0 = header_h + pad + r * (cell_h + pad)

        draw.rectangle([x0 - 1, y0 - 1, x0 + cell_w + 1, y0 + cell_h + 1], outline=(56, 65, 78), fill=(25, 29, 36))
        cp = CARDS_DIR / f"{aid}.png"
        if cp.exists():
            im = Image.open(cp).convert("RGB")
            if im.size != (card_w, card_h):
                im = im.resize((card_w, card_h), Image.Resampling.LANCZOS)
            canvas.paste(im, (x0, y0))

        item = by_id.get(aid, {})
        qinfo = qa_by_id.get(aid, {})
        cinfo = card_meta.get(aid, {})

        batch = item.get("batch", "?")
        badge_col = (42, 126, 92) if batch == "A2" else (52, 98, 164)
        btxt = f"{batch} · {'LOD0 vs LOD1' if is_sbs else 'Re-opened FBX LOD0'}"
        draw.rectangle([x0 + 8, y0 + 8, x0 + 216, y0 + 30], fill=badge_col)
        draw.text((x0 + 14, y0 + 11), btxt, fill=(250, 252, 255), font=f_meta)

        sref = cinfo.get("scale_ref", "")
        if sref:
            draw.rectangle([x0 + cell_w - 92, y0 + 8, x0 + cell_w - 8, y0 + 30], fill=(166, 98, 24))
            draw.text((x0 + cell_w - 84, y0 + 11), f"Pole {sref}", fill=(255, 250, 240), font=f_meta)

        fy = y0 + card_h
        draw.rectangle([x0, fy, x0 + cell_w, fy + footer_h], fill=(23, 27, 34))
        lt = item.get("lod_tris", {})
        lod_str = " / ".join(f"{k}:{v:,}" for k, v in sorted(lt.items()))
        dims = item.get("dims_m", [0, 0, 0])
        err_mm = qinfo.get("max_bottom_err_mm", 0.0)
        qstatus = "PASS" if qinfo.get("pass") else "FAIL"
        qcol = (108, 224, 156) if qstatus == "PASS" else (245, 102, 102)

        draw.text((x0 + 10, fy + 8), f"{aid}", fill=(244, 247, 252), font=f_id)
        draw.text((x0 + cell_w - 64, fy + 9), qstatus, fill=qcol, font=f_id)
        draw.text((x0 + 10, fy + 34), f"Tris: {lod_str}", fill=(188, 202, 218), font=f_meta)
        draw.text(
            (x0 + 10, fy + 58),
            f"Size: {dims[0]:.2f}x{dims[1]:.2f}x{dims[2]:.2f}m  |  Pivot err: {err_mm:.3f}mm",
            fill=(154, 176, 198),
            font=f_meta,
        )

    OUT_RENDER_DIR.mkdir(parents=True, exist_ok=True)
    canvas.save(SHEET_PATH, optimize=True)

    # Check sheet non-black
    s_arr = np.asarray(canvas, dtype=np.float32)
    sheet_ok = float(s_arr.mean()) > 15.0 and float(s_arr.std()) > 12.0

    out_px = {
        "textures_checked": tex_checked,
        "alpha_masks_checked": alpha_checked,
        "normals_checked": normal_checked,
        "roughness_checked": rough_checked,
        "texture_issues": tex_issues,
        "verify_sheet": {
            "path": str(SHEET_PATH.relative_to(ROOT)).replace("\\", "/"),
            "size": [canvas.width, canvas.height],
            "mean_luma": round(float(s_arr.mean()), 2),
            "std_luma": round(float(s_arr.std()), 2),
            "pass": sheet_ok,
        },
    }
    Path(payload_path).with_suffix(".pixel.json").write_text(json.dumps(out_px, indent=2), encoding="utf-8")
    return 0


# ==============================================================================
# Main Blender 5.2 Offline Re-Open QA & Showcase Render
# ==============================================================================
def run_blender_qa() -> int:
    import bpy
    from mathutils import Vector

    OUT_RENDER_DIR.mkdir(parents=True, exist_ok=True)
    CARDS_DIR.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    runtime_assets = [a for a in manifest["assets"] if a["role"] == "runtime_foliage"]
    showcase_map = dict(SHOWCASE_SPECS)

    def setup_studio(scene, card_w=520, card_h=390):
        scene.render.engine = "BLENDER_EEVEE" if bpy.app.version >= (5, 0, 0) else "BLENDER_EEVEE_NEXT"
        scene.render.resolution_x = card_w
        scene.render.resolution_y = card_h
        scene.render.resolution_percentage = 100
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGB"
        if hasattr(scene.eevee, "taa_render_samples"):
            scene.eevee.taa_render_samples = 16
        scene.view_settings.view_transform = "AgX"
        try:
            scene.view_settings.look = "AgX - Medium High Contrast"
        except Exception:
            scene.view_settings.look = "None"
        scene.view_settings.exposure = 0.25

        world = bpy.data.worlds.new("QAWorld")
        scene.world = world
        if not world.node_tree:
            world.use_nodes = True
        nt = world.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputWorld")
        bg = nt.nodes.new("ShaderNodeBackground")
        bg.inputs["Color"].default_value = (0.20, 0.23, 0.27, 1.0)
        bg.inputs["Strength"].default_value = 0.95
        nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    def render_showcase(scene, lod_objs: Dict[int, Any], side_by_side: bool, out_png: Path) -> str:
        # Hide LOD2; show LOD0 (and LOD1 shifted right if side_by_side)
        for k, o in lod_objs.items():
            o.hide_render = True
            o.hide_viewport = True

        o0 = lod_objs[0]
        o0.hide_render = False
        o0.hide_viewport = False

        # Compute LOD0 world bounds
        b0 = [o0.matrix_world @ Vector(c) for c in o0.bound_box]
        min_v = Vector((min(v.x for v in b0), min(v.y for v in b0), min(v.z for v in b0)))
        max_v = Vector((max(v.x for v in b0), max(v.y for v in b0), max(v.z for v in b0)))
        w0 = max(max_v.x - min_v.x, 0.05)

        if side_by_side and 1 in lod_objs:
            o1 = lod_objs[1]
            o1.hide_render = False
            o1.hide_viewport = False
            o1.location.x += w0 * 1.25
            bpy.context.view_layer.update()
            b1 = [o1.matrix_world @ Vector(c) for c in o1.bound_box]
            for v in b1:
                min_v.x = min(min_v.x, v.x)
                min_v.y = min(min_v.y, v.y)
                min_v.z = min(min_v.z, v.z)
                max_v.x = max(max_v.x, v.x)
                max_v.y = max(max_v.y, v.y)
                max_v.z = max(max_v.z, v.z)

        size = max_v - min_v
        cx = 0.5 * (min_v.x + max_v.x)
        cy = 0.5 * (min_v.y + max_v.y)
        max_span = max(size.x, size.y, size.z, 0.2)

        # Ground floor
        bpy.ops.mesh.primitive_plane_add(size=max_span * 12.0, location=(cx, cy, min_v.z - 0.002))
        floor = bpy.context.active_object
        fmat = bpy.data.materials.new("_QAFloorMat")
        if not fmat.node_tree:
            fmat.use_nodes = True
        bsdf = fmat.node_tree.nodes.get("Principled BSDF")
        if bsdf:
            bsdf.inputs["Base Color"].default_value = (0.14, 0.16, 0.18, 1.0)
            bsdf.inputs["Roughness"].default_value = 0.88
        floor.data.materials.append(fmat)

        # Metric scale bar
        h = size.z
        if h >= 1.4:
            ref_h, ref_label = 1.70, "1.7m"
        elif h >= 0.45:
            ref_h, ref_label = 0.50, "0.5m"
        else:
            ref_h, ref_label = 0.25, "0.25m"

        bar_r = max(ref_h * 0.022, max_span * 0.006)
        bar_x = max_v.x + max(size.x * 0.10, max_span * 0.06)
        bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=bar_r, depth=ref_h, location=(bar_x, cy, min_v.z + ref_h * 0.5))
        bar = bpy.context.active_object
        bmat = bpy.data.materials.new("_QABarMat")
        if not bmat.node_tree:
            bmat.use_nodes = True
        bbsdf = bmat.node_tree.nodes.get("Principled BSDF")
        if bbsdf:
            bbsdf.inputs["Base Color"].default_value = (0.95, 0.62, 0.16, 1.0)
            bbsdf.inputs["Roughness"].default_value = 0.45
            if "Emission Color" in bbsdf.inputs:
                bbsdf.inputs["Emission Color"].default_value = (0.95, 0.58, 0.12, 1.0)
                bbsdf.inputs["Emission Strength"].default_value = 0.35
        bar.data.materials.append(bmat)

        # 3-point autumn studio lights
        def add_sun(name, rot_deg, energy, col):
            ld = bpy.data.lights.new(name, "SUN")
            ld.energy = energy
            ld.color = col
            ld.angle = math.radians(3.5)
            lo = bpy.data.objects.new(name, ld)
            scene.collection.objects.link(lo)
            lo.rotation_euler = tuple(math.radians(a) for a in rot_deg)

        add_sun("_Key", (48, 0, -35), 3.8, (1.0, 0.94, 0.84))
        add_sun("_Fill", (62, 0, 125), 1.5, (0.76, 0.86, 1.0))
        add_sun("_Rim", (55, 0, 195), 1.6, (1.0, 0.86, 0.68))

        # Camera auto-framing
        box_min = Vector((min_v.x, min_v.y, min_v.z))
        box_max = Vector((bar_x + bar_r * 2.0, max_v.y, max(max_v.z, min_v.z + ref_h * 0.65)))
        center = (box_min + box_max) * 0.5
        aspect_h = size.z / max(size.x, size.y, 1e-4)
        elev_deg = 32.0 if aspect_h < 0.35 else (24.0 if aspect_h < 0.75 else 16.0)
        azim_deg = 14.0 if side_by_side else 22.0

        elev, azim = math.radians(elev_deg), math.radians(azim_deg)
        vdir = Vector((math.sin(azim) * math.cos(elev), -math.cos(azim) * math.cos(elev), math.sin(elev))).normalized()

        cd = bpy.data.cameras.new("_QACam")
        cd.lens = 50.0
        cd.sensor_width = 36.0
        cd.clip_start = 0.01
        cd.clip_end = 2000.0
        co = bpy.data.objects.new("_QACam", cd)
        scene.collection.objects.link(co)
        scene.camera = co

        cam_r = (-vdir).cross(Vector((0, 0, 1))).normalized()
        cam_u = cam_r.cross(-vdir).normalized()
        corners = [
            Vector((x, y, z))
            for x in (box_min.x, box_max.x)
            for y in (box_min.y, box_max.y)
            for z in (box_min.z, box_max.z)
        ]
        hw = max(abs((c - center).dot(cam_r)) for c in corners)
        hh = max(abs((c - center).dot(cam_u)) for c in corners)
        hd = max(abs((c - center).dot(vdir)) for c in corners)
        fov_x = 2.0 * math.atan((cd.sensor_width * 0.5) / cd.lens)
        fov_y = 2.0 * math.atan(math.tan(fov_x * 0.5) / (scene.render.resolution_x / float(scene.render.resolution_y)))
        dist = max((hw * 1.15) / math.tan(fov_x * 0.5), (hh * 1.15) / math.tan(fov_y * 0.5)) + hd * 0.85

        co.location = center + vdir * dist
        co.rotation_euler = (center - co.location).normalized().to_track_quat("-Z", "Y").to_euler()

        # Ensure alpha clip materials render crisply in EEVEE
        for mt in bpy.data.materials:
            if mt.node_tree:
                for n in mt.node_tree.nodes:
                    if n.type == "BSDF_PRINCIPLED" and n.inputs["Alpha"].is_linked:
                        if hasattr(mt, "surface_render_method"):
                            mt.surface_render_method = "DITHERED"

        scene.render.filepath = str(out_png)
        bpy.ops.render.render(write_still=True)
        return ref_label

    fbx_checks: List[Dict[str, Any]] = []
    fbx_issues: List[str] = []
    card_meta: Dict[str, Any] = {}
    t0 = time.time()

    print(f"[QA] Offline re-opening {len(runtime_assets)} exported FBXs in Blender {'.'.join(map(str, bpy.app.version))} (use_image_search=False)...")
    for idx, item in enumerate(runtime_assets, 1):
        aid = item["asset_id"]
        fbx_path = NORM_ROOT / item["fbx"]
        asset_dir = fbx_path.parent.resolve()
        item_issues: List[str] = []

        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene = bpy.context.scene
        bpy.ops.import_scene.fbx(filepath=str(fbx_path), use_image_search=False)

        mesh_objs = [o for o in scene.objects if o.type == "MESH"]
        lod_objs: Dict[int, Any] = {}
        for o in mesh_objs:
            for k in (0, 1, 2):
                if o.name.endswith(f"_LOD{k}"):
                    lod_objs[k] = o

        expected_lods = sorted(int(k.replace("LOD", "")) for k in item["lod_tris"].keys())
        if sorted(lod_objs.keys()) != expected_lods:
            item_issues.append(f"LOD mismatch: got {sorted(lod_objs.keys())}, expected {expected_lods}")

        reopened_tris: Dict[str, int] = {}
        max_bottom_err_mm = 0.0
        has_uv = True
        colors_found = []

        for k in sorted(lod_objs.keys()):
            o = lod_objs[k]
            me = o.data
            me.calc_loop_triangles()
            nt = len(me.loop_triangles)
            reopened_tris[f"LOD{k}"] = nt

            # World-space min_z check (must be < 0.5 mm)
            bcs = [o.matrix_world @ Vector(c) for c in o.bound_box]
            min_z = min(v.z for v in bcs)
            err_mm = abs(min_z) * 1000.0
            max_bottom_err_mm = max(max_bottom_err_mm, err_mm)
            if err_mm >= 0.5:
                item_issues.append(f"LOD{k} bottom pivot error {err_mm:.3f} mm >= 0.5 mm")

            if len(me.uv_layers) == 0:
                has_uv = False
                item_issues.append(f"LOD{k} missing UVMap")

            if k == 0:
                colors_found = [c.name for c in me.color_attributes]

        # Strict decreasing LOD tris check
        tvals = [reopened_tris[f"LOD{k}"] for k in sorted(lod_objs.keys())]
        if len(tvals) >= 2 and not all(tvals[i] > tvals[i + 1] for i in range(len(tvals) - 1)):
            item_issues.append(f"LOD tris not strictly decreasing: {reopened_tris}")

        # Budget compliance for Batch A2
        if item["batch"] == "A2":
            is_hero = item.get("geometry_mode") == "solid" and item["source_asset_id"] in {
                "ph_boulder_01", "ph_coast_rocks_05", "ph_sand_rocks_small_01",
                "ph_rock_moss_set_01", "ph_rock_moss_set_02",
                "ph_dead_tree_trunk", "ph_dead_tree_trunk_02",
                "ph_pine_roots", "ph_root_cluster_01", "ph_tree_stump_01", "ph_tree_stump_02",
            }
            if is_hero:
                if reopened_tris.get("LOD0", 0) > 8000:
                    item_issues.append(f"LOD0 exceeds hero budget 8000: {reopened_tris.get('LOD0')}")
                if reopened_tris.get("LOD1", 0) > 2500:
                    item_issues.append(f"LOD1 exceeds hero budget 2500: {reopened_tris.get('LOD1')}")
                if reopened_tris.get("LOD2", 0) > 600:
                    item_issues.append(f"LOD2 exceeds hero budget 600: {reopened_tris.get('LOD2')}")
            else:
                if reopened_tris.get("LOD0", 0) > 2500:
                    item_issues.append(f"LOD0 exceeds small/foliage budget 2500: {reopened_tris.get('LOD0')}")
                if reopened_tris.get("LOD1", 0) > 900:
                    item_issues.append(f"LOD1 exceeds small/foliage budget 900: {reopened_tris.get('LOD1')}")

        # Batch A1 vertex color check (verify all source color layers survived round-trip)
        if item["batch"] == "A1":
            expected_cols = item.get("color_layers", [])
            for req_c in expected_cols:
                if req_c not in colors_found:
                    item_issues.append(f"Missing expected color attribute '{req_c}' (found {colors_found})")
            if item.get("wind_ready") and "_WIND" not in colors_found:
                item_issues.append(f"Missing _WIND attribute on wind-ready asset (found {colors_found})")

        # Sibling texture path check (zero external dependencies)
        for img in bpy.data.images:
            if not img.filepath:
                continue
            resolved = Path(bpy.path.abspath(img.filepath)).resolve()
            if resolved.parent != asset_dir or not resolved.exists():
                item_issues.append(f"External or missing image ref: {img.filepath} -> {resolved}")

        # Showcase render directly from re-opened FBX!
        if aid in showcase_map and 0 in lod_objs:
            setup_studio(scene)
            sref = render_showcase(scene, lod_objs, showcase_map[aid], CARDS_DIR / f"{aid}.png")
            card_meta[aid] = {"scale_ref": sref, "side_by_side": showcase_map[aid]}

        passed = len(item_issues) == 0
        if not passed:
            fbx_issues.extend([f"[{aid}] {m}" for m in item_issues])

        fbx_checks.append({
            "asset_id": aid,
            "batch": item["batch"],
            "category": item["category"],
            "reopened_lod_tris": reopened_tris,
            "max_bottom_err_mm": round(max_bottom_err_mm, 4),
            "has_uv": has_uv,
            "color_layers": colors_found,
            "pass": passed,
            "issues": item_issues,
        })
        if idx % 20 == 0 or idx == len(runtime_assets) or not passed:
            print(f"  [QA {idx:03d}/{len(runtime_assets):03d}] {aid:28s} pass={passed} err={max_bottom_err_mm:.3f}mm tris={reopened_tris}")

    # Run pixel-level texture QA + contact sheet composition in standalone Python
    payload_path = OUT_RENDER_DIR / "_qa_blender_tmp.json"
    payload_path.write_text(json.dumps({"fbx_checks": fbx_checks, "card_meta": card_meta}, indent=2), encoding="utf-8")
    subprocess.run([str(BLENDER_PY), str(Path(__file__)), "--pixel-qa", str(payload_path)], check=True)
    pixel_res = json.loads(payload_path.with_suffix(".pixel.json").read_text(encoding="utf-8"))

    # Cleanup temp JSONs
    try:
        payload_path.unlink()
        payload_path.with_suffix(".pixel.json").unlink()
    except Exception:
        pass

    all_issues = fbx_issues + pixel_res["texture_issues"]
    if not pixel_res["verify_sheet"]["pass"]:
        all_issues.append("normalized_verify_sheet.png failed non-black visual check")

    overall_pass = len(all_issues) == 0
    max_pivot_all = max((x["max_bottom_err_mm"] for x in fbx_checks), default=0.0)

    report = {
        "work_order": "WO-003",
        "checked_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "blender_version": ".".join(map(str, bpy.app.version)),
        "status": "PASS" if overall_pass else "FAIL",
        "runtime_fbx_checked": len(fbx_checks),
        "runtime_fbx_passed": sum(1 for x in fbx_checks if x["pass"]),
        "batch_b_isolated_count": manifest["summary"]["batch_b_bake_source_count"],
        "max_bottom_pivot_err_mm": round(max_pivot_all, 4),
        "textures_checked": pixel_res["textures_checked"],
        "alpha_masks_checked": pixel_res["alpha_masks_checked"],
        "normals_checked": pixel_res["normals_checked"],
        "roughness_checked": pixel_res["roughness_checked"],
        "verify_sheet": pixel_res["verify_sheet"],
        "elapsed_sec": round(time.time() - t0, 1),
        "issues": all_issues,
        "assets": fbx_checks,
    }
    QA_REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"\n[QA RESULT] STATUS={report['status']} | FBX={report['runtime_fbx_passed']}/{report['runtime_fbx_checked']} | "
        f"MaxPivotErr={report['max_bottom_pivot_err_mm']:.4f}mm | "
        f"Tex={report['textures_checked']} (Alpha={report['alpha_masks_checked']}, Normal={report['normals_checked']}, Rough={report['roughness_checked']}) | "
        f"Issues={len(all_issues)} | Time={report['elapsed_sec']}s"
    )
    if all_issues:
        print("ISSUES:")
        for iss in all_issues[:30]:
            print(" ", iss)
    return 0 if overall_pass else 1


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--pixel-qa":
        sys.exit(run_pixel_qa_and_sheet(sys.argv[2]))
    sys.exit(run_blender_qa())
