#!/usr/bin/env python3
"""
WO-001 Reusable Foliage Donor Scout & Fetcher (02-blender)
==========================================================
Incrementally fetches visually-vetted, photorealistic CC0 3D botanical & woodland
ecology assets from:
  1. Poly Haven public API (https://api.polyhaven.com) — 100% CC0 photogrammetry/studio scans (2K glTF + textures)
  2. tevy public catalog (https://tevy.dev/models.json) — 100% CC0-1.0 multi-LOD GLB models (LOD0/1/2 + preview)

Strict rules:
  - Preserves all downloaded raw files untouched under:
      02_assets/foliage/external_foliage_library/raw/<category>/<asset_id>/
  - Verifies integrity (MD5 for Poly Haven, SHA256 for tevy) and computes SHA256 for catalog.json.
  - Idempotent & resumable: re-running skips already verified files and supports incremental additions.
  - Never touches BirchfoldUnity/ or 04_master/.
"""

import argparse
import concurrent.futures
import datetime
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import requests

ROOT = Path(r"d:\Pipeline")
LIB_ROOT = ROOT / "02_assets/foliage" / "external_foliage_library"
RAW_ROOT = LIB_ROOT / "raw"
MANUAL_DROPIN = LIB_ROOT / "_manual_dropin"

HEADERS = {"User-Agent": "BirchfoldFoliageScout/1.0 (Agent-02-Blender; WO-001)"}

CATEGORIES = [
    "01_conifer_trees",
    "02_broadleaf_trees",
    "03_shrubs_bushes",
    "04_grass_sedges",
    "05_ferns_groundcover",
    "06_deadwood_stumps",
    "07_woodland_rocks",
]

# Visually vetted against 00_source/refs_foliage/ref_01..03 (strictly realistic/photogrammetry, temperate autumn woodland)
POLYHAVEN_CURATED: Dict[str, List[str]] = {
    "01_conifer_trees": [
        "pine_tree_01",
        "fir_tree_01",
        "pine_sapling_medium",
        "pine_sapling_small",
        "fir_sapling_medium",
        "fir_sapling",
    ],
    "02_broadleaf_trees": [
        "tree_small_02",
        "island_tree_01",
        "island_tree_02",
    ],
    "03_shrubs_bushes": [
        "shrub_01",
        "shrub_02",
        "shrub_03",
        "shrub_04",
    ],
    "04_grass_sedges": [
        "grass_medium_01",
        "grass_medium_02",
        "grass_bermuda_01",
    ],
    "05_ferns_groundcover": [
        "fern_02",
        "moss_01",
        "celandine_01",
        "dandelion_01",
    ],
    "06_deadwood_stumps": [
        "dead_tree_trunk",
        "dead_tree_trunk_02",
        "dry_branches_medium_01",
        "tree_stump_01",
        "tree_stump_02",
        "pine_roots",
        "root_cluster_01",
        "bark_debris_01",
    ],
    "07_woodland_rocks": [
        "rock_moss_set_01",
        "rock_moss_set_02",
        "boulder_01",
        "rock_07",
        "rock_09",
        "stone_01",
        "sand_rocks_small_01",
        "coast_rocks_05",
    ],
}

TEVY_CURATED: Dict[str, List[str]] = {
    "01_conifer_trees": [
        "scots-pine",
        "norway-spruce",
        "young-spruce",
        "dead-spruce",
    ],
    "02_broadleaf_trees": [
        "silver-birch",
        "sugar-maple",
        "ginkgo-tree",
        "aspen",
        "european-beech",
        "grey-alder",
        "rowan",
        "plane-tree",
        "horse-chestnut",
        "apple-tree",
    ],
    "03_shrubs_bushes": [
        "hazel-shrub",
        "juniper-shrub",
        "bilberry-bush",
        "heather-clump",
        "dead-thornbush",
    ],
    "04_grass_sedges": [
        "grass-clump",
        "meadow-grass-patch",
        "sedge-tuft",
        "common-reed",
        "cattail-clump",
        "cattail-clump-sparse",
        "red-oat-grass-clump",
        "thatching-grass-tussock",
        "grazed-grass-tussock",
        "savanna-grass-patch",
        "lawn-tufts",
    ],
    "05_ferns_groundcover": [
        "bracken-fern",
        "lady-fern",
        "male-fern",
        "harts-tongue-fern",
        "moss-tufts",
        "clover-patch",
        "creeping-ivy",
        "nettle-clump",
        "cow-parsley",
        "wildflower-patch",
        "chanterelle-cluster",
    ],
    "06_deadwood_stumps": [
        "fallen-log",
        "rotting-swamp-log",
        "dead-branches",
        "tree-stump",
        "tree-stump-fresh",
        "swamp-root-tangle",
    ],
    "07_woodland_rocks": [
        "mossy-rocks",
        "rock-outcrop",
        "granite-boulder",
        "erratic-boulder",
        "half-buried-boulder",
        "limestone-boulder-large",
        "limestone-boulder-medium",
        "limestone-boulder-flat",
        "river-stones",
        "shore-stones",
        "granite-river-boulder",
    ],
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(
    session: requests.Session,
    url: str,
    dest: Path,
    expected_md5: str = "",
    expected_sha256: str = "",
    retries: int = 3,
) -> Tuple[int, str]:
    """Download file if missing or checksum mismatch; returns (size_bytes, sha256)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        if expected_sha256:
            cur_sha = sha256_file(dest)
            if cur_sha.lower() == expected_sha256.lower():
                return dest.stat().st_size, cur_sha
        elif expected_md5:
            if md5_file(dest).lower() == expected_md5.lower():
                return dest.stat().st_size, sha256_file(dest)
        else:
            return dest.stat().st_size, sha256_file(dest)

    last_err = None
    for attempt in range(1, retries + 1):
        try:
            tmp = dest.with_suffix(dest.suffix + ".part")
            with session.get(url, headers=HEADERS, stream=True, timeout=(15, 45)) as r:
                r.raise_for_status()
                with tmp.open("wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 18):
                        if chunk:
                            f.write(chunk)
            if expected_sha256:
                got = sha256_file(tmp)
                if got.lower() != expected_sha256.lower():
                    raise ValueError(f"SHA256 mismatch for {dest.name}: got {got}, expected {expected_sha256}")
            if expected_md5:
                got_md5 = md5_file(tmp)
                if got_md5.lower() != expected_md5.lower():
                    raise ValueError(f"MD5 mismatch for {dest.name}: got {got_md5}, expected {expected_md5}")
            tmp.replace(dest)
            return dest.stat().st_size, sha256_file(dest)
        except Exception as e:
            last_err = e
            try:
                if tmp.exists():
                    tmp.unlink()
            except Exception:
                pass
            time.sleep(2.0 * attempt)
    raise RuntimeError(f"Failed to download {url} after {retries} retries: {last_err}")


def fetch_polyhaven_asset(category: str, ph_id: str, res_pref: str = "2k") -> Dict[str, Any]:
    session = requests.Session()
    asset_id = f"ph_{ph_id}"
    asset_dir = RAW_ROOT / category / asset_id
    asset_dir.mkdir(parents=True, exist_ok=True)

    info_url = f"https://api.polyhaven.com/info/{ph_id}"
    files_url = f"https://api.polyhaven.com/files/{ph_id}"
    info = session.get(info_url, headers=HEADERS, timeout=30).json()
    files = session.get(files_url, headers=HEADERS, timeout=30).json()

    gltf_block = files.get("gltf", {})
    blend_block = files.get("blend", {})
    chosen_res = res_pref if res_pref in gltf_block else ("4k" if "4k" in gltf_block else sorted(gltf_block.keys())[0])
    gltf_entry = gltf_block[chosen_res]["gltf"]
    gltf_total = gltf_entry.get("size", 0) + sum(v.get("size", 0) for v in gltf_entry.get("include", {}).values())

    # If uncompressed glTF exceeds 300 MB and hasn't already been downloaded, prefer native .blend (much smaller & faster in Blender)
    existing_gltf = asset_dir / gltf_entry["url"].split("/")[-1]
    use_blend = (gltf_total > 300 * 1024 * 1024) and (not existing_gltf.exists()) and (chosen_res in blend_block)
    if use_blend:
        entry = blend_block[chosen_res]["blend"]
        fmt_label = "Blender Native (.blend + textures)"
    else:
        entry = gltf_entry
        fmt_label = "glTF 2.0 (.gltf + .bin + textures)"

    main_url = entry["url"]
    main_fname = main_url.split("/")[-1]
    main_path = asset_dir / main_fname
    main_size, main_sha = download_file(session, main_url, main_path, expected_md5=entry.get("md5", ""))

    file_hashes: Dict[str, str] = {main_fname: main_sha}
    total_bytes = main_size

    for rel_path, inc in entry.get("include", {}).items():
        target = asset_dir / rel_path
        sz, sh = download_file(session, inc["url"], target, expected_md5=inc.get("md5", ""))
        file_hashes[rel_path] = sh
        total_bytes += sz

    # Clean up any stale .part files
    for part in asset_dir.rglob("*.part"):
        try:
            part.unlink()
        except Exception:
            pass

    # Also save official high-res thumbnail preview
    thumb_url = f"https://cdn.polyhaven.com/asset_img/thumbs/{ph_id}.png?height=512"
    thumb_path = asset_dir / "_source_preview.png"
    try:
        download_file(session, thumb_url, thumb_path)
    except Exception:
        pass

    dims_mm = info.get("dimensions") or [0, 0, 0]
    dims_m = [round(float(x) / 1000.0, 3) for x in dims_mm[:3]]
    authors = info.get("authors") or {}
    author_str = ", ".join(f"{k} ({v})" for k, v in authors.items()) if isinstance(authors, dict) else str(authors)

    meta = {
        "asset_id": asset_id,
        "display_name": info.get("name", ph_id),
        "category": category,
        "source_platform": "Poly Haven",
        "source_id": ph_id,
        "source_url": f"https://polyhaven.com/a/{ph_id}",
        "license": "CC0-1.0",
        "authors": author_str or "Poly Haven Contributors",
        "file_format": fmt_label,
        "primary_file": str(main_path.relative_to(LIB_ROOT)).replace("\\", "/"),
        "texture_resolution": chosen_res.upper(),
        "vertices": None,  # Populated accurately by Blender 5.2 mesh inspection pass
        "triangles": int(info.get("polycount") or 0),
        "dimensions_m": dims_m,
        "lods": ["LOD0"],
        "tags": info.get("tags", []),
        "collections": [c for c in info.get("categories", []) if c.startswith("collection:")],
        "total_bytes": total_bytes,
        "sha256": main_sha,
        "files_sha256": file_hashes,
        "fetched_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    (asset_dir / "_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


def fetch_tevy_asset(category: str, slug: str, tv_entry: Dict[str, Any]) -> Dict[str, Any]:
    session = requests.Session()
    asset_id = f"tv_{slug.replace('-', '_')}"
    asset_dir = RAW_ROOT / category / asset_id
    asset_dir.mkdir(parents=True, exist_ok=True)

    file_hashes: Dict[str, str] = {}
    lods: List[str] = []
    lod_tris: Dict[str, int] = {}
    total_bytes = 0
    primary_file = ""
    primary_sha = ""

    for f_info in sorted(tv_entry.get("files", []), key=lambda x: x.get("lod", 0)):
        lod_idx = f_info.get("lod", 0)
        rel_url = f_info["path"]
        url = "https://tevy.dev" + rel_url
        fname = f"lod{lod_idx}.glb"
        dest = asset_dir / fname
        sz, sh = download_file(session, url, dest, expected_sha256=f_info.get("sha256", ""))
        file_hashes[fname] = sh
        total_bytes += sz
        lods.append(f"LOD{lod_idx}")
        lod_tris[f"LOD{lod_idx}"] = int(f_info.get("triangles", 0))
        if lod_idx == 0:
            primary_file = str(dest.relative_to(LIB_ROOT)).replace("\\", "/")
            primary_sha = sh

    # Download official preview image
    prev_rel = tv_entry.get("preview")
    if prev_rel:
        try:
            download_file(session, "https://tevy.dev" + prev_rel, asset_dir / "_source_preview.webp")
        except Exception:
            pass

    d = tv_entry.get("dimensions", {})
    # tevy is +Y up; normalize to [width_X, depth_Y, height_Z] in meters
    dims_m = [
        round(float(d.get("x", 0.0)), 3),
        round(float(d.get("z", 0.0)), 3),
        round(float(d.get("y", 0.0)), 3),
    ]

    meta = {
        "asset_id": asset_id,
        "display_name": tv_entry.get("name", slug),
        "category": category,
        "source_platform": "tevy",
        "source_id": slug,
        "source_url": f"https://tevy.dev/models/{slug}",
        "license": tv_entry.get("license", "CC0-1.0"),
        "authors": "tevy.dev Contributors",
        "file_format": "glTF Binary (.glb, multi-LOD)",
        "primary_file": primary_file,
        "texture_resolution": "Embedded (inspected by Blender)",
        "vertices": None,  # Populated accurately by Blender 5.2 mesh inspection pass
        "triangles": lod_tris.get("LOD0", 0),
        "lod_triangles": lod_tris,
        "dimensions_m": dims_m,
        "wind_ready": bool(tv_entry.get("wind", False)),
        "lods": lods,
        "tags": tv_entry.get("tags", []),
        "description": tv_entry.get("description", ""),
        "total_bytes": total_bytes,
        "sha256": primary_sha,
        "files_sha256": file_hashes,
        "fetched_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    (asset_dir / "_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


def ensure_dirs() -> None:
    for cat in CATEGORIES:
        (RAW_ROOT / cat).mkdir(parents=True, exist_ok=True)
    MANUAL_DROPIN.mkdir(parents=True, exist_ok=True)
    readme = MANUAL_DROPIN / "README.md"
    if not readme.exists():
        readme.write_text(
            "# Manual Drop-In Folder (`_manual_dropin/`)\n\n"
            "请导演将从 **Fab (Quixel Megascans)**、**Sketchfab**、**Unity Asset Store** 或 **BlenderKit** "
            "手动下载的高精植物包解压放入对应子目录（建议按 `01_conifer_trees` ~ `07_woodland_rocks` 分放）。\n\n"
            "放入后通知 `02-blender`，将自动纳入 `catalog.json`、生成补充图鉴并进入下一阶段的统一清洗管线。\n",
            encoding="utf-8",
        )
    for cat in CATEGORIES:
        (MANUAL_DROPIN / cat).mkdir(parents=True, exist_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch curated CC0 foliage donor library (WO-001)")
    parser.add_argument("--workers", type=int, default=6, help="Parallel download threads")
    parser.add_argument("--ph-res", type=str, default="2k", choices=["1k", "2k", "4k"], help="Poly Haven texture resolution")
    parser.add_argument("--only-category", type=str, default="", help="Optional single category filter")
    args = parser.parse_args()

    ensure_dirs()

    print("[1/3] Fetching tevy.dev master manifest...")
    tv_manifest = requests.get("https://tevy.dev/models.json", headers=HEADERS, timeout=30).json()
    tv_by_slug = {m["slug"]: m for m in tv_manifest.get("models", [])}
    print(f"      tevy manifest loaded: {len(tv_by_slug)} total models.")

    jobs: List[Tuple[str, str, str]] = []
    for cat in CATEGORIES:
        if args.only_category and cat != args.only_category:
            continue
        for ph_id in POLYHAVEN_CURATED.get(cat, []):
            jobs.append(("PH", cat, ph_id))
        for slug in TEVY_CURATED.get(cat, []):
            if slug not in tv_by_slug:
                print(f"[WARN] tevy slug not found in manifest: {slug}")
                continue
            jobs.append(("TV", cat, slug))

    print(f"[2/3] Starting parallel download & checksum verification for {len(jobs)} curated CC0 assets (workers={args.workers})...")
    catalog_entries: List[Dict[str, Any]] = []
    failures: List[Tuple[str, str, str]] = []

    def run_job(job: Tuple[str, str, str]) -> Dict[str, Any]:
        src, cat, ident = job
        if src == "PH":
            return fetch_polyhaven_asset(cat, ident, res_pref=args.ph_res)
        return fetch_tevy_asset(cat, ident, tv_by_slug[ident])

    t0 = time.time()
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        fut_map = {ex.submit(run_job, j): j for j in jobs}
        for fut in concurrent.futures.as_completed(fut_map):
            j = fut_map[fut]
            done += 1
            try:
                meta = fut.result()
                catalog_entries.append(meta)
                mb = meta["total_bytes"] / (1024 * 1024)
                print(f"  [{done:02d}/{len(jobs):02d}] OK   {meta['category']}/{meta['asset_id']:32s} ({mb:5.2f} MB) sha={meta['sha256'][:10]}")
            except Exception as e:
                failures.append((j[0], j[1], f"{j[2]}: {e}"))
                print(f"  [{done:02d}/{len(jobs):02d}] FAIL {j}: {e}")

    catalog_entries.sort(key=lambda x: (x["category"], x["asset_id"]))

    summary_by_cat = {c: 0 for c in CATEGORIES}
    total_bytes = 0
    for item in catalog_entries:
        summary_by_cat[item["category"]] = summary_by_cat.get(item["category"], 0) + 1
        total_bytes += item.get("total_bytes", 0)

    catalog = {
        "schema_version": "1.0",
        "work_order": "WO-001",
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "total_assets": len(catalog_entries),
        "total_size_mb": round(total_bytes / (1024 * 1024), 2),
        "counts_by_category": summary_by_cat,
        "assets": catalog_entries,
    }
    catalog_path = LIB_ROOT / "catalog.json"
    catalog_path.write_text(json.dumps(catalog, indent=2, ensure_ascii=False), encoding="utf-8")

    dt = time.time() - t0
    print(f"\n[3/3] Completed in {dt:.1f}s | OK={len(catalog_entries)} | FAIL={len(failures)} | Total={catalog['total_size_mb']} MB")
    for c, cnt in summary_by_cat.items():
        print(f"      {c}: {cnt}")
    if failures:
        print("FAILURES:")
        for f in failures:
            print(" ", f)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
