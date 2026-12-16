"""Reopen the WO-018 libraries and scenes and audit the published inventory."""
import json
import re
import subprocess
import sys
from pathlib import Path
from uuid import UUID

sys.path.insert(0, str(Path(__file__).resolve().parent))
from asset_library_paths import ASSET_ROOT, BLENDER, ROOT, registry, scene_paths

REPORT = ROOT / "renders/qa_asset_library_migration.json"
TYPES = {"architecture", "industrial", "foliage", "props", "materials_pbr"}
PACKAGES = ("foliage/external_foliage_library", "materials_pbr/external_terrain_pbr")


def require(test, detail):
    if not test:
        raise ValueError(detail)


def audit(report):
    import bpy
    from asset_lib_relink_masters import library_target, link_errors
    from asset_lib_tag_and_catalog import verify

    require(bpy.app.background and BLENDER.samefile(bpy.app.binary_path), "Wrong Blender executable")
    report["blender_version"] = bpy.app.version_string
    spec = registry()
    roots = {p.name for p in ASSET_ROOT.iterdir() if p.is_dir()}
    require(roots == TYPES == spec["catalogs"].keys(), f"Unexpected roots: {roots}")
    require(not list(ASSET_ROOT.glob("*.blend*")), "Loose Blender library in asset root")
    numbered_root = re.compile(r"\b0[1-5]_(?:" + "|".join(sorted(TYPES)) + r")\b")
    files = [*(ROOT / "scripts").glob("*.py"), ASSET_ROOT / "asset_tags_registry.json",
             ASSET_ROOT / "blender_assets.cats.txt", ROOT / "00_studio/contracts/ASSET_TAXONOMY.md",
             ROOT / "00_studio/contracts/build_asset_catalog.py", ROOT / "00_studio/contracts/asset_master_catalog.json",
             ROOT / "00_studio/review_board/serve_board.py", ROOT / "00_studio/review_board/static/view_assets.js"]
    obsolete = [p.relative_to(ROOT).as_posix() for p in files if numbered_root.search(p.read_text("utf-8-sig"))]
    report["obsolete_path_references"] = obsolete
    require(not obsolete, f"Numbered asset directory references: {obsolete}")
    for package in PACKAGES:
        require((ASSET_ROOT / package).is_dir(), package)
    packages = tuple(ASSET_ROOT / p for p in PACKAGES)
    blends = {p.relative_to(ASSET_ROOT).as_posix() for p in ASSET_ROOT.rglob("*.blend")
              if not any(p.is_relative_to(pkg) for pkg in packages)}
    require(len(blends) == 11 and blends == spec["libraries"].keys(), f"Wrong libraries: {blends}")
    report["asset_directories"] = sorted(roots)
    report["external_packages"] = list(PACKAGES)

    lines = [s.strip() for s in (ASSET_ROOT / "blender_assets.cats.txt").read_text("utf8").splitlines()
             if s.strip() and not s.lstrip().startswith("#")]
    require(lines.pop(0) == "VERSION 1", "Invalid catalog header")
    rows = [line.split(":") for line in lines]
    expected = {(str(UUID(c["id"])), c["name"], c["name"]) for c in spec["catalogs"].values()}
    require(len(rows) == 5 and len({r[0] for r in rows}) == 5 and set(map(tuple, rows)) == expected,
            "Catalog UUIDs, names or paths differ from registry")

    vocabulary = {name if group == "flags" else f"{group}:{name}"
                  for group, values in spec["dimensions"].items() for name in values}
    native = {}
    report["libraries"] = {}
    for rel in sorted(blends):
        bpy.ops.wm.open_mainfile(filepath=str(ASSET_ROOT / rel), load_ui=False)
        entries = spec["libraries"][rel]
        native[rel] = verify(rel, entries, spec["catalogs"][Path(rel).parts[0]]["id"])
        for name, tags in native[rel].items():
            require(set(tags) <= vocabulary and {"chapter", "biome", "mat", "tier"} <=
                    {t.split(":")[0] for t in tags}, f"{rel}: invalid tags for {name}")
        report["libraries"][rel] = {"verified_asset_ids": sorted(entries), "previews": len(entries)}

    scenes = scene_paths()
    required = {f"POI_{i:02}.blend" for i in range(1, 7)} | {
        f"{name}_{kind}.blend" for name in ("birchfold", "ch2_blackanvil") for kind in ("blockout", "master")}
    require(required <= {p.name for p in scenes}, "A required scene is missing")
    report["scenes"] = {}
    for path in scenes:
        bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False)
        errors = link_errors()
        paths = sorted(library_target(lib).relative_to(ROOT).as_posix() for lib in bpy.data.libraries)
        report["scenes"][path.relative_to(ROOT).as_posix()] = {"linked_paths": paths, **{
            k: len(v) for k, v in errors.items()}}
        require(not any(errors.values()), f"{path}: {errors}")
        for link in paths:
            target = ROOT / link
            if target.is_relative_to(ASSET_ROOT):
                require(target.relative_to(ASSET_ROOT).parts[0] in TYPES, f"Obsolete link: {link}")

    ledger = json.loads((ROOT / "00_studio/contracts/asset_master_catalog.json").read_text("utf8"))
    records = ledger["assets"]
    require(len(records) == ledger["total_assets"] == len(spec["inventory"]) and len(records) >= 380,
            "Wrong master catalog size")
    require({r["asset_id"] for r in records} == spec["inventory"].keys(), "Inventory IDs differ")
    paths = set(ledger["manifests"])
    for row in records:
        aid = row["asset_id"]
        entry = spec["inventory"][aid]
        tags = native[entry["library"]][entry["id"]] if "library" in entry else entry["tags"]
        require(tags == row["tags"] and tags and set(tags) <= vocabulary, f"Tag mismatch: {aid}")
        require(row["reusable"] == ("reusable" in tags), f"Reuse mismatch: {aid}")
        if "library" in entry:
            require("02_assets/" + entry["library"] in row["files"].get("source", []),
                    f"Native source missing: {aid}")
        paths.update(p for values in row["files"].values() for p in values)
        paths.update(p for p in row["pipeline_links"].values() if p)
    missing = sorted(p for p in paths if not (ROOT / p).is_file())
    report["catalog"] = {"assets": len(records), "distinct_paths_checked": len(paths), "missing_paths": missing}
    require(not missing, f"Missing catalog paths: {missing}")


if __name__ == "__main__":
    if "bpy" not in sys.modules:
        try:
            import bpy
        except ImportError:
            sys.exit(subprocess.call([str(BLENDER), "--background", "--python-exit-code", "1",
                                      "--python", str(Path(__file__).resolve())]))
    report = {"status": "FAIL"}
    try:
        audit(report)
        report["status"] = "PASS"
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
        print(f"WO-018 {report['status']}: {REPORT}", flush=True)
