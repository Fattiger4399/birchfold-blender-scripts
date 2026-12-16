#!/usr/bin/env python3
r"""
WO-003 Foliage & Woodland Ecology Normalizer & Unity Handoff Exporter (02-blender)
==================================================================================
Run with Blender 5.2 exclusively:
  & "C:\Program Files\Blender Foundation\Blender 5.2\blender.exe" --background --factory-startup --python-exit-code 1 --python d:/Pipeline/scripts/foliage_normalize_export.py -- [--batch all|A1|A2|B] [--only <asset_id>] [--force]

Implements the 3-tier poly-safety normalization strategy from WO-003:
  - Batch A1 (56 tevy multi-LOD assets):
      Decodes EXT_meshopt_compression + KHR_texture_basisu (KTX2 mip 0) via scripts/_tevy_decoder/tevy_glb_decode.mjs
      into lossless sibling PNGs (RGB for opaque/normal, RGBA straight alpha for foliage, L grayscale for roughness if present),
      preserves authored _LOD0/_LOD1/_LOD2 hierarchy, UVs, custom normals, Color & _WIND vertex colors,
      recenters bottom pivot to (0, 0, min_z) within < 0.1 mm, and exports Unity-ready FBX 7.4.
  - Batch A2 (24 Poly Haven non-tree assets -> single-piece variants + game-ready LODs):
      Fetches missing official 2K Poly Haven Alpha PNGs for foliage cards, packs RGBA basecolor + OpenGL +Y normal
      + linear grayscale roughness (from ARM G-channel or rough map), splits multi-item sets into single centered
      variants (<asset_id>_v01.._v04), applies UV-preserving collapse decimation for solid rocks/deadwood and
      connected-island card thinning (zero shredded cards) for alpha foliage.
  - Batch B (9 Poly Haven offline high-poly trees, 142k-6.95M tris/tree):
      Probes & isolates as role="highpoly_bake_source" referencing untouched raw/ sources for rpg_foliage_foundry.

Outputs:
  - 02_assets/foliage/external_foliage_library/normalized/<category>/<asset_id>/<asset_id>.fbx + sibling PNGs
  - 02_assets/foliage/external_foliage_library/normalized/normalized_manifest.json
  - 02_assets/foliage/external_foliage_library/normalized/SHA256SUMS.txt
"""

import argparse
import datetime
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(r"d:\Pipeline")
LIB_ROOT = ROOT / "02_assets/foliage" / "external_foliage_library"
RAW_ROOT = LIB_ROOT / "raw"
NORM_ROOT = LIB_ROOT / "normalized"
DROPIN_ROOT = LIB_ROOT / "_manual_dropin"
CATALOG_PATH = LIB_ROOT / "catalog.json"
SELECTION_PATH = ROOT / "00_studio" / "review" / "foliage_selection.json"
MANIFEST_PATH = NORM_ROOT / "normalized_manifest.json"
SHA_PATH = NORM_ROOT / "SHA256SUMS.txt"

DECODER_SCRIPT = ROOT / "scripts" / "_tevy_decoder" / "tevy_glb_decode.mjs"
BLENDER_PY = Path(r"C:\Program Files\Blender Foundation\Blender 5.2\5.2\python\bin\python.exe")

# Batch B: 9 offline high-poly Poly Haven trees (probed: 142k - 6.95M tris per individual tree)
BATCH_B_IDS = {
    "ph_fir_sapling",
    "ph_fir_sapling_medium",
    "ph_fir_tree_01",
    "ph_pine_sapling_small",
    "ph_pine_sapling_medium",
    "ph_pine_tree_01",
    "ph_island_tree_01",
    "ph_island_tree_02",
    "ph_tree_small_02",
}

# Batch A2 explicit split, budget & material-mode specifications
# mode: "solid" (UV-preserving decimate LOD0/1/2) or "alpha_card" (connected-island thinning LOD0/1, zero shredded cards)
A2_SPECS: Dict[str, Dict[str, Any]] = {
    # 03_shrubs_bushes
    "ph_shrub_04": {
        "mode": "alpha_card",
        "split": "x_clusters",
        "cluster_count": 4,
        "budgets": [2400, 850],
        "has_ph_alpha": True,
    },
    # 04_grass_sedges
    "ph_grass_bermuda_01": {
        "mode": "alpha_card",
        "split": "pick_objects",
        "picks": ["grass_bermuda_01_seedling_d", "grass_bermuda_01_seedling_a", "grass_bermuda_01_seedling_b"],
        "budgets": [2400, 850],
        "has_ph_alpha": True,
    },
    "ph_grass_medium_01": {
        "mode": "alpha_card",
        "split": "pick_objects",
        "picks": [
            "grass_medium_01_large_b_LOD0",
            "grass_medium_01_mid_a_LOD0",
            "grass_medium_01_tall_a_LOD0",
            "grass_medium_01_small_a_LOD0",
        ],
        "budgets": [2400, 850],
        "has_ph_alpha": True,
    },
    "ph_grass_medium_02": {
        "mode": "alpha_card",
        "split": "pick_objects",
        "picks": ["grass_medium_02_e", "grass_medium_02_d", "grass_medium_02_c", "grass_medium_02_b"],
        "budgets": [2400, 850],
        "has_ph_alpha": True,
    },
    # 05_ferns_groundcover
    "ph_celandine_01": {
        "mode": "alpha_card",
        "split": "pick_objects",
        "picks": ["celandine_01_c_LOD0", "celandine_01_d_LOD0", "celandine_01_a_LOD0"],
        "budgets": [2400, 850],
        "has_ph_alpha": True,
    },
    "ph_dandelion_01": {
        "mode": "alpha_card",
        "split": "pick_objects",
        "picks": ["dandelion_01_c_LOD0", "dandelion_01_d_LOD0", "dandelion_01_e_LOD0"],
        "budgets": [2400, 850],
        "has_ph_alpha": True,
    },
    "ph_fern_02": {
        "mode": "alpha_card",
        "split": "pick_objects",
        "picks": ["fern_02_b", "fern_02_c", "fern_02_a", "fern_02_d"],
        "budgets": [2400, 850],
        "has_ph_alpha": True,
    },
    "ph_moss_01": {
        "mode": "alpha_card",
        "split": "pick_objects",
        "picks": ["moss_01_tall_b_LOD0", "moss_01_a_LOD0"],
        "budgets": [2400, 850],
        "has_ph_alpha": True,
    },
    # 06_deadwood_stumps
    "ph_bark_debris_01": {
        "mode": "solid",
        "split": "pick_objects",
        "picks": ["bark_debris_01_a", "bark_debris_01_b", "bark_debris_01_c", "bark_debris_01_d"],
        "budgets": [2400, 850, 320],
        "has_ph_alpha": False,
    },
    "ph_dead_tree_trunk": {
        "mode": "solid",
        "split": "single",
        "budgets": [7600, 2350, 560],
        "has_ph_alpha": False,
    },
    "ph_dead_tree_trunk_02": {
        "mode": "solid",
        "split": "single",
        "budgets": [7600, 2350, 560],
        "has_ph_alpha": False,
    },
    "ph_dry_branches_medium_01": {
        "mode": "solid",
        "split": "pick_objects",
        "picks": ["dry_branches_medium_01_a", "dry_branches_medium_01_b", "dry_branches_medium_01_c"],
        "budgets": [2400, 850, 320],
        "has_ph_alpha": False,
    },
    "ph_pine_roots": {
        "mode": "solid",
        "split": "pick_objects",
        "picks": ["pine_roots_a", "pine_roots_b"],
        "budgets": [7600, 2350, 560],
        "has_ph_alpha": False,
    },
    "ph_root_cluster_01": {
        "mode": "solid",
        "split": "single",
        "budgets": [7600, 2350, 560],
        "has_ph_alpha": False,
    },
    "ph_tree_stump_01": {
        "mode": "solid",
        "split": "single",
        "budgets": [7600, 2350, 560],
        "has_ph_alpha": False,
    },
    "ph_tree_stump_02": {
        "mode": "solid",
        "split": "single",
        "budgets": [7600, 2350, 560],
        "has_ph_alpha": False,
    },
    # 07_woodland_rocks
    "ph_boulder_01": {
        "mode": "solid",
        "split": "single",
        "budgets": [7600, 2350, 560],
        "has_ph_alpha": False,
    },
    "ph_coast_rocks_05": {
        "mode": "solid",
        "split": "single",
        "budgets": [7600, 2350, 560],
        "has_ph_alpha": False,
    },
    "ph_rock_07": {
        "mode": "solid",
        "split": "single",
        "budgets": [2400, 850, 320],
        "has_ph_alpha": False,
    },
    "ph_rock_09": {
        "mode": "solid",
        "split": "single",
        "budgets": [2400, 850, 320],
        "has_ph_alpha": False,
    },
    "ph_rock_moss_set_01": {
        "mode": "solid",
        "split": "pick_objects",
        "picks": [
            "rock_moss_set_01_rock01",
            "rock_moss_set_01_rock02",
            "rock_moss_set_01_rock04",
            "rock_moss_set_01_rock05",
        ],
        "budgets": [7600, 2350, 560],
        "has_ph_alpha": False,
    },
    "ph_rock_moss_set_02": {
        "mode": "solid",
        "split": "pick_objects",
        "picks": [
            "rock_moss_set_02_rock07",
            "rock_moss_set_02_rock08",
            "rock_moss_set_02_rock10",
            "rock_moss_set_02_rock13",
        ],
        "budgets": [7600, 2350, 560],
        "has_ph_alpha": False,
    },
    "ph_sand_rocks_small_01": {
        "mode": "solid",
        "split": "single",
        "budgets": [7600, 2350, 560],
        "has_ph_alpha": False,
    },
    "ph_stone_01": {
        "mode": "solid",
        "split": "single",
        "budgets": [2400, 850, 320],
        "has_ph_alpha": False,
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


# ==============================================================================
# Helper Mode: Texture Preparation for Batch A2 (runs under standalone Python w/ PIL + requests)
# ==============================================================================
def run_prep_a2_textures(job_json_path: str) -> int:
    import io
    import numpy as np
    import requests
    from PIL import Image

    jobs = json.loads(Path(job_json_path).read_text(encoding="utf-8"))
    alpha_cache = Path(tempfile.gettempdir()) / "birchfold_ph_alpha_cache"
    alpha_cache.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "BirchfoldFoliageNorm/1.0 (WO-003)"}
    sess = requests.Session()

    def fetch_ph_alpha_png(ph_id: str) -> Optional[Path]:
        cached = alpha_cache / f"{ph_id}_alpha_2k.png"
        if cached.exists() and cached.stat().st_size > 1000:
            return cached
        r = sess.get(f"https://api.polyhaven.com/files/{ph_id}", headers=headers, timeout=30)
        r.raise_for_status()
        fdict = r.json()
        alpha_block = fdict.get("Alpha", {})
        if not alpha_block:
            return None
        res_key = "2k" if "2k" in alpha_block else sorted(alpha_block.keys())[0]
        fmt_key = "png" if "png" in alpha_block[res_key] else ("jpg" if "jpg" in alpha_block[res_key] else sorted(alpha_block[res_key].keys())[0])
        url = alpha_block[res_key][fmt_key]["url"]
        resp = sess.get(url, headers=headers, timeout=60)
        resp.raise_for_status()
        im = Image.open(io.BytesIO(resp.content)).convert("L")
        im.save(cached, optimize=True)
        return cached

    results: Dict[str, Any] = {}
    for job in jobs:
        aid = job["asset_id"]
        ph_id = job["source_id"]
        raw_tex_dir = Path(job["raw_dir"]) / "textures"
        staging_dir = Path(job["tex_stage_dir"])
        staging_dir.mkdir(parents=True, exist_ok=True)
        has_ph_alpha = job.get("has_ph_alpha", False)

        alpha_path = fetch_ph_alpha_png(ph_id) if has_ph_alpha else None

        # Discover slot prefixes in raw_tex_dir (*_diff_2k.*)
        diff_files = sorted(raw_tex_dir.glob("*_diff_2k.*"))
        if not diff_files:
            diff_files = sorted(raw_tex_dir.glob("*_diff_*.*"))

        slot_contracts = {}
        for df in diff_files:
            stem = df.name
            slot = stem.split("_diff_")[0]
            nor_cand = sorted(raw_tex_dir.glob(f"{slot}_nor_gl_*.*"))
            arm_cand = sorted(raw_tex_dir.glob(f"{slot}_arm_*.*"))
            rough_cand = sorted(raw_tex_dir.glob(f"{slot}_rough_*.*"))

            bc_name = f"{slot}_basecolor.png"
            nor_name = f"{slot}_normal.png" if nor_cand else None
            rgh_name = f"{slot}_roughness.png" if (rough_cand or arm_cand) else None

            # BaseColor (+ straight Alpha if foliage)
            bc_img = Image.open(df).convert("RGB")
            has_alpha_out = False
            if alpha_path and alpha_path.exists():
                a_img = Image.open(alpha_path).convert("L")
                if a_img.size != bc_img.size:
                    a_img = a_img.resize(bc_img.size, Image.Resampling.LANCZOS)
                a_arr = np.asarray(a_img)
                if int(a_arr.min()) < 255 and int(a_arr.max()) > 0:
                    rgba = Image.merge("RGBA", (*bc_img.split(), a_img))
                    rgba.save(staging_dir / bc_name, optimize=True)
                    has_alpha_out = True
                else:
                    bc_img.save(staging_dir / bc_name, optimize=True)
            else:
                bc_img.save(staging_dir / bc_name, optimize=True)

            # Normal (+Y OpenGL RGB PNG)
            nor_size = None
            if nor_cand:
                n_img = Image.open(nor_cand[0]).convert("RGB")
                nor_size = list(n_img.size)
                n_img.save(staging_dir / nor_name, optimize=True)

            # Roughness (linear grayscale L PNG from rough map or ARM G-channel)
            rgh_size = None
            if rough_cand:
                r_img = Image.open(rough_cand[0]).convert("L")
                rgh_size = list(r_img.size)
                r_img.save(staging_dir / rgh_name, optimize=True)
            elif arm_cand:
                arm_img = Image.open(arm_cand[0]).convert("RGB")
                _, g_ch, _ = arm_img.split()
                rgh_size = list(g_ch.size)
                g_ch.save(staging_dir / rgh_name, optimize=True)

            slot_contracts[slot] = {
                "slot_name": slot,
                "base_color_factor": [1.0, 1.0, 1.0, 1.0],
                "roughness_factor": 1.0,
                "metallic_factor": 0.0,
                "alpha_mode": "MASK" if has_alpha_out else "OPAQUE",
                "alpha_cutoff": 0.5,
                "double_sided": bool(has_alpha_out),
                "basecolor": bc_name,
                "basecolor_size": list(bc_img.size),
                "normal": nor_name,
                "normal_size": nor_size,
                "roughness": rgh_name,
                "roughness_size": rgh_size,
                "has_alpha_channel": has_alpha_out,
            }

        results[aid] = slot_contracts
        print(f"  [A2 tex] {aid:28s} -> {len(slot_contracts)} slot(s), alpha={any(v['has_alpha_channel'] for v in slot_contracts.values())}")

    out_summary = Path(job_json_path).with_suffix(".out.json")
    out_summary.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0


# ==============================================================================
# Blender 5.2 Core Pipeline
# ==============================================================================
def run_blender_pipeline(argv: List[str]) -> int:
    import bmesh
    import bpy
    from mathutils import Vector

    parser = argparse.ArgumentParser(description="WO-003 Foliage Normalizer & Exporter")
    parser.add_argument("--batch", type=str, default="all", choices=["all", "A1", "A2", "B"])
    parser.add_argument("--only", type=str, default="", help="Process single source asset_id")
    parser.add_argument("--force", action="store_true", help="Overwrite existing FBX outputs")
    args = parser.parse_args(argv)

    catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    cat_by_id = {a["asset_id"]: a for a in catalog["assets"]}
    selection = json.loads(SELECTION_PATH.read_text(encoding="utf-8"))
    keep_ids: List[str] = selection["keep_ids"]

    if args.only:
        keep_ids = [x for x in keep_ids if x == args.only]

    a1_ids = [x for x in keep_ids if x.startswith("tv_")]
    b_ids = [x for x in keep_ids if x in BATCH_B_IDS]
    a2_ids = [x for x in keep_ids if x.startswith("ph_") and x not in BATCH_B_IDS]

    NORM_ROOT.mkdir(parents=True, exist_ok=True)
    work_root = Path(tempfile.gettempdir()) / "birchfold_wo003_work"
    work_root.mkdir(parents=True, exist_ok=True)

    # Load existing manifest if partial batch rerun
    manifest_entries: Dict[str, Dict[str, Any]] = {}
    if MANIFEST_PATH.exists() and (args.batch != "all" or args.only):
        old = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        for entry in old.get("assets", []):
            manifest_entries[entry["asset_id"]] = entry

    def ensure_mat_nodes(mat: bpy.types.Material, slot_info: Dict[str, Any], tex_dir: Path) -> None:
        if not mat.node_tree:
            mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

        bcf = slot_info.get("base_color_factor", [1.0, 1.0, 1.0, 1.0])
        bsdf.inputs["Base Color"].default_value = (bcf[0], bcf[1], bcf[2], 1.0)
        bsdf.inputs["Roughness"].default_value = float(slot_info.get("roughness_factor", 0.85))
        bsdf.inputs["Metallic"].default_value = float(slot_info.get("metallic_factor", 0.0))

        def load_img(fname: Optional[str], colorspace: str):
            if not fname:
                return None
            p = tex_dir / fname
            if not p.exists():
                return None
            img = bpy.data.images.load(str(p), check_existing=True)
            img.filepath = str(p)
            try:
                img.colorspace_settings.name = colorspace
            except Exception:
                pass
            return img

        bc_img = load_img(slot_info.get("basecolor"), "sRGB")
        if bc_img:
            tn = nt.nodes.new("ShaderNodeTexImage")
            tn.image = bc_img
            nt.links.new(tn.outputs["Color"], bsdf.inputs["Base Color"])
            if slot_info.get("has_alpha_channel") or slot_info.get("alpha_mode") == "MASK":
                nt.links.new(tn.outputs["Alpha"], bsdf.inputs["Alpha"])

        nor_img = load_img(slot_info.get("normal"), "Non-Color")
        if nor_img:
            tn = nt.nodes.new("ShaderNodeTexImage")
            tn.image = nor_img
            nmap = nt.nodes.new("ShaderNodeNormalMap")
            nmap.space = "TANGENT"
            nt.links.new(tn.outputs["Color"], nmap.inputs["Color"])
            nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

        rgh_img = load_img(slot_info.get("roughness"), "Non-Color")
        if rgh_img:
            tn = nt.nodes.new("ShaderNodeTexImage")
            tn.image = rgh_img
            nt.links.new(tn.outputs["Color"], bsdf.inputs["Roughness"])

    def count_mesh_tris_verts(obj: bpy.types.Object) -> Tuple[int, int]:
        me = obj.data
        me.calc_loop_triangles()
        return len(me.loop_triangles), len(me.vertices)

    def recenter_bottom(obj: bpy.types.Object, fixed_xy: Optional[Tuple[float, float]] = None) -> Tuple[float, float, List[float]]:
        me = obj.data
        verts = me.vertices
        if not verts:
            return 0.0, 0.0, [0.0, 0.0, 0.0]
        xs = [v.co.x for v in verts]
        ys = [v.co.y for v in verts]
        zs = [v.co.z for v in verts]
        min_z, max_z = min(zs), max(zs)
        h = max_z - min_z

        if fixed_xy is not None:
            cx, cy = fixed_xy
        else:
            # For tall trees (> 2.5m), center XY on the lower trunk base (bottom 15% of height)
            if h > 2.5:
                z_cut = min_z + h * 0.15
                low_x = [v.co.x for v in verts if v.co.z <= z_cut]
                low_y = [v.co.y for v in verts if v.co.z <= z_cut]
                if low_x:
                    cx = 0.5 * (min(low_x) + max(low_x))
                    cy = 0.5 * (min(low_y) + max(low_y))
                else:
                    cx = 0.5 * (min(xs) + max(xs))
                    cy = 0.5 * (min(ys) + max(ys))
            else:
                cx = 0.5 * (min(xs) + max(xs))
                cy = 0.5 * (min(ys) + max(ys))

        for v in verts:
            v.co.x -= cx
            v.co.y -= cy
            v.co.z -= min_z
        me.update()
        dims = [round(max(xs) - min(xs), 4), round(max(ys) - min(ys), 4), round(h, 4)]
        return cx, cy, dims

    def export_selected_fbx(objs: List[bpy.types.Object], fbx_path: Path) -> None:
        bpy.ops.object.select_all(action="DESELECT")
        for o in objs:
            o.select_set(True)
        bpy.context.view_layer.objects.active = objs[0]
        bpy.ops.export_scene.fbx(
            filepath=str(fbx_path),
            use_selection=True,
            global_scale=1.0,
            apply_unit_scale=True,
            apply_scale_options="FBX_SCALE_ALL",
            use_space_transform=True,
            bake_space_transform=False,
            axis_forward="-Z",
            axis_up="Y",
            mesh_smooth_type="FACE",
            colors_type="LINEAR",
            use_mesh_modifiers=True,
            add_leaf_bones=False,
            bake_anim=False,
            path_mode="RELATIVE",
        )

    # ==========================================================================
    # BATCH A1: 56 tevy Multi-LOD Runtime Assets
    # ==========================================================================
    if args.batch in ("all", "A1") and a1_ids:
        print(f"\n================ BATCH A1: {len(a1_ids)} tevy multi-LOD assets ================")
        decode_jobs = []
        for aid in a1_ids:
            meta = cat_by_id[aid]
            cat = meta["category"]
            decode_jobs.append({
                "asset_id": aid,
                "raw_dir": str(RAW_ROOT / cat / aid),
                "out_dir": str(NORM_ROOT / cat / aid),
                "work_dir": str(work_root / "a1" / aid),
            })
        jobs_file = work_root / "a1_decode_jobs.json"
        jobs_file.write_text(json.dumps(decode_jobs, indent=2), encoding="utf-8")

        # Skip Node decode if all 56 work dirs already have decode_meta.json and not --force
        need_decode = args.force or any(not (Path(j["work_dir"]) / "decode_meta.json").exists() for j in decode_jobs)
        if need_decode:
            print(f"[A1 1/2] Batch-decoding {len(decode_jobs)} tevy assets (KTX2 mip0 + meshopt) via Node...")
            subprocess.run(["node", str(DECODER_SCRIPT), str(jobs_file)], check=True)
        else:
            print(f"[A1 1/2] Reusing cached decoded GLBs & PNGs for {len(decode_jobs)} tevy assets.")

        print(f"[A1 2/2] Importing decoded LOD0/1/2 into Blender 5.2 and exporting Unity FBX 7.4...")
        for idx, aid in enumerate(a1_ids, 1):
            meta = cat_by_id[aid]
            cat = meta["category"]
            out_dir = NORM_ROOT / cat / aid
            wdir = work_root / "a1" / aid
            dec_meta = json.loads((wdir / "decode_meta.json").read_text(encoding="utf-8"))
            slots_contract = dec_meta["slots"]

            bpy.ops.wm.read_factory_settings(use_empty=True)
            scene = bpy.context.scene

            # Build canonical materials upfront
            canonical_mats: Dict[str, bpy.types.Material] = {}
            for sname, sinfo in slots_contract.items():
                mt = bpy.data.materials.new(name=sname)
                ensure_mat_nodes(mt, sinfo, out_dir)
                canonical_mats[sname] = mt

            lod_objs: List[bpy.types.Object] = []
            lod_tris: Dict[str, int] = {}
            lod_verts: Dict[str, int] = {}
            lod0_xy: Optional[Tuple[float, float]] = None
            dims_m = [0.0, 0.0, 0.0]

            for lod_info in sorted(dec_meta["lods"], key=lambda x: x["lod"]):
                k = lod_info["lod"]
                before_objs = set(scene.objects)
                bpy.ops.import_scene.gltf(filepath=lod_info["decoded_glb"])
                new_objs = [o for o in scene.objects if o not in before_objs]
                new_meshes = [o for o in new_objs if o.type == "MESH"]
                new_non_meshes = [o for o in new_objs if o.type != "MESH"]

                if not new_meshes:
                    continue

                # Clear parent keeping world transform, apply transforms, remap material slots to canonical mats
                bpy.ops.object.select_all(action="DESELECT")
                for o in new_meshes:
                    o.select_set(True)
                bpy.context.view_layer.objects.active = new_meshes[0]
                bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
                bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

                for o in new_meshes:
                    for sl_idx, m in enumerate(o.data.materials):
                        if not m:
                            continue
                        base = m.name
                        if base not in canonical_mats:
                            stripped = base.rsplit(".", 1)[0]
                            if stripped in canonical_mats:
                                base = stripped
                        if base in canonical_mats:
                            o.data.materials[sl_idx] = canonical_mats[base]

                if len(new_meshes) > 1:
                    bpy.ops.object.join()
                joined = bpy.context.view_layer.objects.active
                joined.name = f"{aid}_LOD{k}"
                joined.data.name = f"{aid}_LOD{k}"

                # Delete empty parent nodes from glTF import
                for nm in new_non_meshes:
                    bpy.data.objects.remove(nm, do_unlink=True)

                if k == 0:
                    cx, cy, dims_m = recenter_bottom(joined, fixed_xy=None)
                    lod0_xy = (cx, cy)
                else:
                    recenter_bottom(joined, fixed_xy=lod0_xy)

                nt, nv = count_mesh_tris_verts(joined)
                lod_tris[f"LOD{k}"] = nt
                lod_verts[f"LOD{k}"] = nv
                lod_objs.append(joined)

            fbx_path = out_dir / f"{aid}.fbx"
            export_selected_fbx(lod_objs, fbx_path)

            color_layers = [c.name for c in lod_objs[0].data.color_attributes] if lod_objs else []
            uv_layers = [u.name for u in lod_objs[0].data.uv_layers] if lod_objs else []

            manifest_entries[aid] = {
                "asset_id": aid,
                "source_asset_id": aid,
                "display_name": meta["display_name"],
                "category": cat,
                "batch": "A1",
                "role": "runtime_foliage",
                "source_platform": "tevy",
                "source_url": meta["source_url"],
                "license": meta["license"],
                "fbx": str(fbx_path.relative_to(NORM_ROOT)).replace("\\", "/"),
                "lod_objects": [o.name for o in lod_objs],
                "lod_tris": lod_tris,
                "lod_verts": lod_verts,
                "dims_m": dims_m,
                "uv_layers": uv_layers,
                "color_layers": color_layers,
                "wind_ready": bool(meta.get("wind_ready", False)),
                "slots": slots_contract,
                "fbx_sha256": sha256_file(fbx_path),
            }
            print(
                f"  [A1 {idx:02d}/{len(a1_ids):02d}] {cat}/{aid:28s} "
                f"LODs={lod_tris} dims={dims_m[0]:.2f}x{dims_m[1]:.2f}x{dims_m[2]:.2f}m colors={color_layers}"
            )

    # ==========================================================================
    # BATCH A2: 24 Poly Haven Non-Tree Assets -> Split Variants + Game LODs
    # ==========================================================================
    if args.batch in ("all", "A2") and a2_ids:
        print(f"\n================ BATCH A2: {len(a2_ids)} Poly Haven assets (split + LOD) ================")
        tex_jobs = []
        for aid in a2_ids:
            meta = cat_by_id[aid]
            spec = A2_SPECS[aid]
            tex_jobs.append({
                "asset_id": aid,
                "source_id": meta["source_id"],
                "raw_dir": str(RAW_ROOT / meta["category"] / aid),
                "tex_stage_dir": str(work_root / "a2_tex" / aid),
                "has_ph_alpha": spec.get("has_ph_alpha", False),
            })
        tex_jobs_path = work_root / "a2_tex_jobs.json"
        tex_jobs_path.write_text(json.dumps(tex_jobs, indent=2), encoding="utf-8")

        print(f"[A2 1/2] Preparing 2K PBR PNGs (fetching official Alpha PNGs & unpacking ARM Roughness)...")
        subprocess.run([str(BLENDER_PY), str(Path(__file__)), "--prep-a2-textures", str(tex_jobs_path)], check=True)
        a2_tex_contracts = json.loads(tex_jobs_path.with_suffix(".out.json").read_text(encoding="utf-8"))

        def mesh_connected_islands(bm: bmesh.types.BMesh) -> List[List[int]]:
            bm.verts.ensure_lookup_table()
            bm.faces.ensure_lookup_table()
            seen_v = set()
            islands_faces: List[List[int]] = []
            for v in bm.verts:
                if v.index in seen_v:
                    continue
                comp_v = []
                stack = [v]
                seen_v.add(v.index)
                while stack:
                    cur = stack.pop()
                    comp_v.append(cur)
                    for e in cur.link_edges:
                        ov = e.other_vert(cur)
                        if ov.index not in seen_v:
                            seen_v.add(ov.index)
                            stack.append(ov)
                fset = set()
                for cv in comp_v:
                    for f in cv.link_faces:
                        fset.add(f.index)
                if fset:
                    islands_faces.append(sorted(fset))
            return islands_faces

        def split_object_into_x_clusters(obj: bpy.types.Object, k_clusters: int) -> List[bpy.types.Object]:
            """Split a single mesh containing k plants arranged along X into k independent mesh objects."""
            bm = bmesh.new()
            bm.from_mesh(obj.data)
            islands = mesh_connected_islands(bm)
            bm.faces.ensure_lookup_table()

            # Compute each island's mean X coordinate
            island_x = []
            for fidxs in islands:
                cx = sum(bm.faces[fi].calc_center_median().x for fi in fidxs) / len(fidxs)
                island_x.append((cx, fidxs))
            island_x.sort(key=lambda t: t[0])

            # Find (k_clusters - 1) largest X gaps between sorted islands
            gaps = []
            for i in range(len(island_x) - 1):
                gaps.append((island_x[i + 1][0] - island_x[i][0], i + 1))
            gaps.sort(key=lambda t: -t[0])
            cut_indices = sorted([g[1] for g in gaps[: k_clusters - 1]])

            groups: List[List[int]] = []
            prev = 0
            for ci in cut_indices + [len(island_x)]:
                grp_faces: List[int] = []
                for _, fidxs in island_x[prev:ci]:
                    grp_faces.extend(fidxs)
                if grp_faces:
                    groups.append(grp_faces)
                prev = ci
            bm.free()

            out_objs: List[bpy.types.Object] = []
            for gi, keep_fidxs in enumerate(groups):
                keep_set = set(keep_fidxs)
                new_me = obj.data.copy()
                bm2 = bmesh.new()
                bm2.from_mesh(new_me)
                bm2.faces.ensure_lookup_table()
                del_faces = [f for f in bm2.faces if f.index not in keep_set]
                bmesh.ops.delete(bm2, geom=del_faces, context="FACES")
                # Remove orphan verts
                orphan_v = [v for v in bm2.verts if not v.link_faces]
                if orphan_v:
                    bmesh.ops.delete(bm2, geom=orphan_v, context="VERTS")
                bm2.to_mesh(new_me)
                bm2.free()
                new_me.update()
                no = bpy.data.objects.new(f"{obj.name}_cluster_{gi+1}", new_me)
                bpy.context.scene.collection.objects.link(no)
                out_objs.append(no)
            return out_objs

        def make_solid_lod(src_obj: bpy.types.Object, lod_name: str, target_tris: int, prev_tris: Optional[int] = None) -> bpy.types.Object:
            dup = src_obj.copy()
            dup.data = src_obj.data.copy()
            dup.name = lod_name
            dup.data.name = lod_name
            bpy.context.scene.collection.objects.link(dup)

            cur_t, _ = count_mesh_tris_verts(dup)
            effective_target = target_tris
            if prev_tris is not None and effective_target >= prev_tris:
                effective_target = max(12, int(prev_tris * 0.55))

            if cur_t > effective_target:
                # If raw scan has massively unwelded triangles (>30% boundary edges, e.g. ph_boulder_01),
                # weld BEFORE decimating so COLLAPSE operates on a clean manifold surface while keeping UVs.
                bm_chk = bmesh.new()
                bm_chk.from_mesh(dup.data)
                bnd_cnt = sum(1 for e in bm_chk.edges if e.is_boundary)
                if len(bm_chk.edges) > 0 and (bnd_cnt / len(bm_chk.edges)) > 0.30:
                    bmesh.ops.remove_doubles(bm_chk, verts=bm_chk.verts, dist=0.005)
                    bmesh.ops.recalc_face_normals(bm_chk, faces=bm_chk.faces)
                    bm_chk.to_mesh(dup.data)
                    dup.data.update()
                bm_chk.free()

                for attempt in range(4):
                    cur_t, _ = count_mesh_tris_verts(dup)
                    if cur_t <= effective_target:
                        break
                    ratio = max(0.005, min(0.95, (effective_target * (0.96 if attempt == 0 else 0.90)) / float(cur_t)))
                    bpy.ops.object.select_all(action="DESELECT")
                    dup.select_set(True)
                    bpy.context.view_layer.objects.active = dup
                    mod = dup.modifiers.new("DecimateLOD", "DECIMATE")
                    mod.decimate_type = "COLLAPSE"
                    mod.ratio = ratio
                    mod.use_collapse_triangulate = True
                    bpy.ops.object.modifier_apply(modifier=mod.name)

            # Enforce strict decrease if still equal to prev_tris
            cur_t, _ = count_mesh_tris_verts(dup)
            if prev_tris is not None and cur_t >= prev_tris and cur_t > 24:
                bpy.ops.object.select_all(action="DESELECT")
                dup.select_set(True)
                bpy.context.view_layer.objects.active = dup
                mod = dup.modifiers.new("DecimateForce", "DECIMATE")
                mod.decimate_type = "COLLAPSE"
                mod.ratio = 0.6
                mod.use_collapse_triangulate = True
                bpy.ops.object.modifier_apply(modifier=mod.name)

            return dup

        def make_alpha_card_lod(src_obj: bpy.types.Object, lod_name: str, target_tris: int, prev_tris: Optional[int] = None) -> bpy.types.Object:
            """Thin alpha-card foliage by removing complete connected leaf/frond islands evenly around 360 deg (zero shredded UVs!)."""
            dup = src_obj.copy()
            dup.data = src_obj.data.copy()
            dup.name = lod_name
            dup.data.name = lod_name
            bpy.context.scene.collection.objects.link(dup)

            cur_t, _ = count_mesh_tris_verts(dup)
            effective_target = target_tris
            if prev_tris is not None:
                effective_target = min(effective_target, max(8, int(prev_tris * 0.55)))

            if cur_t <= effective_target:
                return dup

            bm = bmesh.new()
            bm.from_mesh(dup.data)
            bm.faces.ensure_lookup_table()
            islands = mesh_connected_islands(bm)

            # If mesh has multiple card islands, drop spatially interleaved islands to preserve full 360 silhouette
            if len(islands) >= 2:
                # Compute tris & azimuth angle around center for each island
                isl_info = []
                for fidxs in islands:
                    itris = sum(len(bm.faces[fi].verts) - 2 for fi in fidxs)
                    cx = sum(bm.faces[fi].calc_center_median().x for fi in fidxs) / len(fidxs)
                    cy = sum(bm.faces[fi].calc_center_median().y for fi in fidxs) / len(fidxs)
                    ang = math.atan2(cy, cx)
                    rad = math.hypot(cx, cy)
                    isl_info.append((ang, rad, itris, fidxs))
                # Sort by angle so evenly-spaced selection preserves full radial balance
                isl_info.sort(key=lambda t: t[0])

                # Preserve primary structural woody stem island(s) if an island is much larger than median leaf card
                n = len(isl_info)
                med_tris = sorted(x[2] for x in isl_info)[n // 2]
                locked_indices = set()
                kept_tris = 0
                for idx_i, (_, _, itris, _) in enumerate(isl_info):
                    if itris >= max(40, med_tris * 4) and kept_tris + itris <= int(effective_target * 0.72):
                        locked_indices.add(idx_i)
                        kept_tris += itris

                rem_target = max(8, effective_target - kept_tris)
                rem_total = max(1, cur_t - kept_tris)
                keep_ratio = max(0.05, min(0.95, rem_target / float(rem_total)))
                kept_indices = set(locked_indices)
                acc = 0.0
                for i in range(n):
                    if i in locked_indices:
                        continue
                    acc += keep_ratio
                    if acc >= 1.0 - 1e-6:
                        acc -= 1.0
                        if kept_tris + isl_info[i][2] <= effective_target or not kept_indices:
                            kept_indices.add(i)
                            kept_tris += isl_info[i][2]

                # Ensure we never end up with >= prev_tris if prev_tris is set
                if prev_tris is not None and kept_tris >= prev_tris and len(kept_indices) > 1:
                    # Drop smallest kept island
                    drop_i = min(kept_indices, key=lambda idx: isl_info[idx][2])
                    kept_indices.remove(drop_i)

                keep_faces = set()
                for i in kept_indices:
                    keep_faces.update(isl_info[i][3])

                del_faces = [f for f in bm.faces if f.index not in keep_faces]
                if del_faces and len(keep_faces) > 0:
                    bmesh.ops.delete(bm, geom=del_faces, context="FACES")
                    orphan_v = [v for v in bm.verts if not v.link_faces]
                    if orphan_v:
                        bmesh.ops.delete(bm, geom=orphan_v, context="VERTS")
                    bm.to_mesh(dup.data)
                    dup.data.update()
                bm.free()
            else:
                bm.free()
                # Fallback if single-island card mesh: gentle UV-delimited decimate
                bpy.ops.object.select_all(action="DESELECT")
                dup.select_set(True)
                bpy.context.view_layer.objects.active = dup
                mod = dup.modifiers.new("DecimateCard", "DECIMATE")
                mod.decimate_type = "COLLAPSE"
                mod.delimit = {"UV"}
                mod.ratio = max(0.25, effective_target / float(cur_t))
                mod.use_collapse_triangulate = True
                bpy.ops.object.modifier_apply(modifier=mod.name)

            return dup

        print(f"[A2 2/2] Splitting, decimating/thinning, recentering & exporting {len(a2_ids)} Poly Haven assets...")
        a2_exported = 0
        for aid in a2_ids:
            meta = cat_by_id[aid]
            cat = meta["category"]
            spec = A2_SPECS[aid]
            raw_primary = LIB_ROOT / meta["primary_file"]
            tex_stage_dir = work_root / "a2_tex" / aid
            slot_contracts = a2_tex_contracts[aid]

            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.ops.import_scene.gltf(filepath=str(raw_primary))

            mesh_objs = [o for o in bpy.context.scene.objects if o.type == "MESH"]
            bpy.ops.object.select_all(action="DESELECT")
            for o in mesh_objs:
                o.select_set(True)
            bpy.context.view_layer.objects.active = mesh_objs[0]
            bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
            bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

            # Determine variant objects to export
            variants: List[Tuple[str, bpy.types.Object]] = []
            if spec["split"] == "single":
                if len(mesh_objs) > 1:
                    bpy.ops.object.join()
                    src_o = bpy.context.view_layer.objects.active
                else:
                    src_o = mesh_objs[0]
                variants.append((aid, src_o))
            elif spec["split"] == "pick_objects":
                by_name = {o.name: o for o in mesh_objs}
                for vi, pname in enumerate(spec["picks"], 1):
                    if pname in by_name:
                        variants.append((f"{aid}_v{vi:02d}", by_name[pname]))
                    else:
                        print(f"  [WARN] {aid}: pick '{pname}' not found in {list(by_name.keys())}")
            elif spec["split"] == "x_clusters":
                if len(mesh_objs) > 1:
                    bpy.ops.object.join()
                    src_o = bpy.context.view_layer.objects.active
                else:
                    src_o = mesh_objs[0]
                clusters = split_object_into_x_clusters(src_o, spec["cluster_count"])
                for vi, co in enumerate(clusters, 1):
                    variants.append((f"{aid}_v{vi:02d}", co))

            # Export each variant cleanly into its own sibling-texture directory
            for var_id, var_obj in variants:
                out_dir = NORM_ROOT / cat / var_id
                out_dir.mkdir(parents=True, exist_ok=True)

                # Copy required slot textures into variant's sibling folder
                used_slot_names = []
                for m in var_obj.data.materials:
                    if not m:
                        continue
                    sname = m.name
                    if sname not in slot_contracts:
                        # fallback to first matching prefix or single slot
                        if len(slot_contracts) == 1:
                            sname = next(iter(slot_contracts.keys()))
                        else:
                            for cand in slot_contracts:
                                if cand in sname or sname in cand:
                                    sname = cand
                                    break
                    if sname in slot_contracts and sname not in used_slot_names:
                        used_slot_names.append(sname)

                if not used_slot_names and slot_contracts:
                    used_slot_names = [next(iter(slot_contracts.keys()))]

                var_slots_contract: Dict[str, Any] = {}
                rebound_mats: Dict[str, bpy.types.Material] = {}
                for sname in used_slot_names:
                    sinfo = slot_contracts[sname]
                    for tkey in ("basecolor", "normal", "roughness"):
                        tf = sinfo.get(tkey)
                        if tf and (tex_stage_dir / tf).exists():
                            shutil.copy2(tex_stage_dir / tf, out_dir / tf)
                    mt = bpy.data.materials.new(name=sname)
                    ensure_mat_nodes(mt, sinfo, out_dir)
                    rebound_mats[sname] = mt
                    var_slots_contract[sname] = sinfo

                # Rebind variant object's material slots cleanly
                for sl_idx, m in enumerate(var_obj.data.materials):
                    target_name = used_slot_names[0]
                    if m and m.name in rebound_mats:
                        target_name = m.name
                    var_obj.data.materials[sl_idx] = rebound_mats[target_name]

                # Recenter source variant at bottom (0, 0, min_z) BEFORE generating LODs
                _, _, dims_m = recenter_bottom(var_obj, fixed_xy=None)

                budgets = spec["budgets"]
                mode = spec["mode"]
                lod_objs: List[bpy.types.Object] = []
                lod_tris: Dict[str, int] = {}
                lod_verts: Dict[str, int] = {}
                prev_t: Optional[int] = None

                for k, budget in enumerate(budgets):
                    lname = f"{var_id}_LOD{k}"
                    if mode == "solid":
                        lo = make_solid_lod(var_obj, lname, budget, prev_tris=prev_t)
                    else:
                        lo = make_alpha_card_lod(var_obj, lname, budget, prev_tris=prev_t)
                    # Guarantee exact bottom alignment after decimation/thinning
                    recenter_bottom(lo, fixed_xy=(0.0, 0.0))
                    nt, nv = count_mesh_tris_verts(lo)
                    lod_tris[f"LOD{k}"] = nt
                    lod_verts[f"LOD{k}"] = nv
                    prev_t = nt
                    lod_objs.append(lo)

                fbx_path = out_dir / f"{var_id}.fbx"
                export_selected_fbx(lod_objs, fbx_path)

                uv_layers = [u.name for u in lod_objs[0].data.uv_layers] if lod_objs else []
                color_layers = [c.name for c in lod_objs[0].data.color_attributes] if lod_objs else []

                # Clean up temp LOD objects & rebound mats for this variant
                for lo in lod_objs:
                    bpy.data.objects.remove(lo, do_unlink=True)
                for mt in rebound_mats.values():
                    bpy.data.materials.remove(mt, do_unlink=True)

                manifest_entries[var_id] = {
                    "asset_id": var_id,
                    "source_asset_id": aid,
                    "display_name": f"{meta['display_name']} ({var_id.split('_')[-1]})" if var_id != aid else meta["display_name"],
                    "category": cat,
                    "batch": "A2",
                    "role": "runtime_foliage",
                    "geometry_mode": mode,
                    "source_platform": "Poly Haven",
                    "source_url": meta["source_url"],
                    "license": meta["license"],
                    "fbx": str(fbx_path.relative_to(NORM_ROOT)).replace("\\", "/"),
                    "lod_objects": [f"{var_id}_LOD{k}" for k in range(len(budgets))],
                    "lod_tris": lod_tris,
                    "lod_verts": lod_verts,
                    "dims_m": dims_m,
                    "uv_layers": uv_layers,
                    "color_layers": color_layers,
                    "wind_ready": False,
                    "slots": var_slots_contract,
                    "fbx_sha256": sha256_file(fbx_path),
                }
                a2_exported += 1
                print(
                    f"  [A2 #{a2_exported:02d}] {cat}/{var_id:28s} ({mode:10s}) "
                    f"LODs={lod_tris} dims={dims_m[0]:.2f}x{dims_m[1]:.2f}x{dims_m[2]:.2f}m"
                )

    # ==========================================================================
    # BATCH B: 9 Poly Haven Offline High-Poly Trees (Safe Isolation)
    # ==========================================================================
    if args.batch in ("all", "B") and b_ids:
        print(f"\n================ BATCH B: {len(b_ids)} Poly Haven offline trees (isolated as highpoly_bake_source) ================")
        for aid in sorted(b_ids):
            meta = cat_by_id[aid]
            cat = meta["category"]
            manifest_entries[aid] = {
                "asset_id": aid,
                "source_asset_id": aid,
                "display_name": meta["display_name"],
                "category": cat,
                "batch": "B",
                "role": "highpoly_bake_source",
                "source_platform": "Poly Haven",
                "source_url": meta["source_url"],
                "license": meta["license"],
                "raw_primary_file": meta["primary_file"],
                "raw_total_tris": meta.get("triangles", 0),
                "raw_mesh_count": meta.get("mesh_count", 1),
                "dims_m": meta.get("dimensions_m", [0, 0, 0]),
                "isolation_reason": (
                    "Pure 3D-modeled needles/individual-leaf offline cinema mesh (142k-6.95M tris per single tree, "
                    "3x-150x above 45k runtime cap). Isolated in raw/ as high-poly bake source for rpg_foliage_foundry; "
                    "not exported to Unity runtime FBX."
                ),
            }
            print(f"  [B  ISOLATED] {cat}/{aid:26s} raw_tris={meta.get('triangles',0):10,d} -> role=highpoly_bake_source")

    # ==========================================================================
    # Write normalized_manifest.json & SHA256SUMS.txt
    # ==========================================================================
    ordered = sorted(manifest_entries.values(), key=lambda x: (x["category"], x["batch"], x["asset_id"]))
    runtime_list = [x for x in ordered if x["role"] == "runtime_foliage"]
    bake_list = [x for x in ordered if x["role"] == "highpoly_bake_source"]

    counts_by_cat: Dict[str, Dict[str, int]] = {}
    for x in ordered:
        c = x["category"]
        d = counts_by_cat.setdefault(c, {"runtime_A1": 0, "runtime_A2": 0, "bake_source_B": 0})
        if x["batch"] == "A1":
            d["runtime_A1"] += 1
        elif x["batch"] == "A2":
            d["runtime_A2"] += 1
        else:
            d["bake_source_B"] += 1

    # Check _manual_dropin/ for any future manual assets
    dropin_files = [
        str(p.relative_to(DROPIN_ROOT)).replace("\\", "/")
        for p in DROPIN_ROOT.rglob("*")
        if p.is_file() and p.name.lower() != "readme.md"
    ] if DROPIN_ROOT.exists() else []

    manifest = {
        "schema_version": "1.0",
        "work_order": "WO-003",
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "blender_version": ".".join(map(str, bpy.app.version)),
        "fbx_export_contract": {
            "fbx_version": "7.4",
            "axis_up": "Y",
            "axis_forward": "-Z",
            "units": "meters",
            "unity_importer_settings": "Bake Axis Conversion = ON, Convert Units = ON, Global Scale = 1",
            "lod_naming": "<asset_id>_LOD0 / _LOD1 / _LOD2 (never render simultaneously)",
            "pivot": "bottom_center (0, 0, min_z), error < 0.1 mm",
            "texture_contract": {
                "basecolor": "sRGB PNG; foliage cutout alpha in straight A channel (double-sided Alpha Clipping)",
                "normal": "Tangent-space OpenGL +Y RGB PNG (Non-Color / Normal Map import)",
                "roughness": "Linear grayscale PNG (Non-Color) when authored; otherwise scalar roughness_factor",
            },
        },
        "summary": {
            "selected_upstream_count": len(selection["keep_ids"]),
            "runtime_fbx_count": len(runtime_list),
            "batch_a1_count": sum(1 for x in runtime_list if x["batch"] == "A1"),
            "batch_a2_variant_count": sum(1 for x in runtime_list if x["batch"] == "A2"),
            "batch_b_bake_source_count": len(bake_list),
            "manual_dropin_detected": len(dropin_files),
            "counts_by_category": counts_by_cat,
        },
        "assets": ordered,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    # Generate SHA256SUMS.txt for all shipped FBXs and PNGs under normalized/
    sha_lines = []
    for p in sorted(NORM_ROOT.rglob("*")):
        if p.is_file() and p.suffix.lower() in (".fbx", ".png"):
            rel = str(p.relative_to(NORM_ROOT)).replace("\\", "/")
            sha_lines.append(f"{sha256_file(p)}  {rel}")
    SHA_PATH.write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    print(
        f"\n[DONE] Manifest written: {MANIFEST_PATH}\n"
        f"       Runtime FBXs: {len(runtime_list)} (A1={manifest['summary']['batch_a1_count']}, A2={manifest['summary']['batch_a2_variant_count']})\n"
        f"       Isolated Batch B bake sources: {len(bake_list)}\n"
        f"       SHA256SUMS entries: {len(sha_lines)}"
    )
    return 0


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--prep-a2-textures":
        sys.exit(run_prep_a2_textures(sys.argv[2]))
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    sys.exit(run_blender_pipeline(argv))
