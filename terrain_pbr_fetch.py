"""Fetch WO-005B terrain scans and audit their delivered maps (Python, Pillow, NumPy, curl)."""
import hashlib
import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "02_assets/materials_pbr/external_terrain_pbr"
RENDER = ROOT / "renders/terrain_pbr"
SETS = {
    "pine_needles_floor": "forrest_ground_03",
    "muddy_gravel_path": "brown_mud_rocks_01",
    "wet_river_pebbles": "low_tide_rocks",
    "mossy_woodland_soil": "forest_leaves_02",
}
CHANNELS = {"Color": "Diffuse", "NormalGL": "nor_gl", "Roughness": "Rough", "AO": "AO"}
API = "https://api.polyhaven.com"
LICENSE = "https://polyhaven.com/license"


def fetch(url, destination=None):
    args = ["curl", "--fail", "--location", "--silent", "--show-error", "--retry", "3",
            "--max-time", "240", "--user-agent", "Birchfold-Terrain/1.0"]
    if destination:
        args.extend(["--output", str(destination)])
    return subprocess.check_output([*args, url])


def digest(path, algorithm):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def get_map(folder, key, channel, entries):
    fmt = "jpg" if channel == "Color" or "png" not in entries else "png"
    source = entries[fmt]
    name = f"{key}_{channel}." + ("jpg" if channel == "Color" else "png")
    target = folder / name
    with TemporaryDirectory(dir=folder) as tmp:
        raw = Path(tmp) / ("original." + fmt)
        fetch(source["url"], raw)
        if raw.stat().st_size != source["size"] or digest(raw, "md5") != source["md5"]:
            raise ValueError(f"Incomplete or altered download: {source['url']}")
        with Image.open(raw) as src:
            if channel == "Color":
                shutil.copyfile(raw, target)
            else:
                mode = "RGB" if channel == "NormalGL" else "L"
                if src.mode.startswith("I;16") and mode == "L":
                    data = Image.fromarray(((np.asarray(src, dtype=np.uint32) + 128) // 257).astype(np.uint8))
                else:
                    data = src.convert(mode)
                data.info.clear()
                data.save(target, compress_level=2)
    return {"file": f"{key}/{name}", "size_px": list(src.size), "source_url": source["url"],
            "source_md5": source["md5"], "sha256": digest(target, "sha256"),
            "encoding": {"Color": "sRGB", "NormalGL": "linear tangent-space +Y",
                         "Roughness": "linear grayscale", "AO": "linear grayscale"}[channel]}


def audit_map(im):
    pixels = np.asarray(im)
    axes = {}
    for axis in (0, 1):
        rows = np.moveaxis(pixels, axis, 0)
        def delta(a, b):
            return float(np.abs(a.astype(np.int16) - b).mean())
        seam = delta(rows[-1], rows[0])
        baseline = np.percentile([delta(rows[i], rows[i+1])
                                  for i in np.linspace(0, len(rows)-2, 256, dtype=int)], 99)
        axes[("y", "x")[axis]] = {"edge_mae": round(seam, 3),
                                  "internal_p99_mae": round(float(baseline), 3),
                                  "pass": bool(seam <= 1.5 * baseline + 1)}
    return axes


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    RENDER.mkdir(parents=True, exist_ok=True)
    catalog = json.loads(fetch(API + "/assets?t=textures"))
    manifest = {"work_order": "WO-005B", "provider": "Poly Haven", "license": "CC0-1.0",
                "license_url": LICENSE, "sets": {}}
    qa = {"work_order": "WO-005B", "seam_test": "per-axis full edge MAE <= 1.5 * p99 of 256 interior adjacent-line MAEs + 1 (8-bit units)", "sets": {}}
    sheet = Image.new("RGB", (1496, 1072), "#212321")
    draw = ImageDraw.Draw(sheet)
    title = ImageFont.load_default(size=23)
    label = ImageFont.load_default(size=16)
    licenses = ["# WO-005B terrain scans", "", f"Poly Haven distributes these textures under [CC0 1.0]({LICENSE}).", ""]
    with TemporaryDirectory(dir=ASSETS) as work:
        stage = Path(work)
        for index, (key, asset) in enumerate(SETS.items()):
            folder = stage / key
            folder.mkdir()
            spec = json.loads(fetch(f"{API}/files/{asset}"))
            info = catalog[asset]
            page = f"https://polyhaven.com/a/{asset}"
            print(f"Fetching {asset} (4K)", flush=True)
            maps = {}
            with ThreadPoolExecutor(max_workers=4) as pool:
                jobs = {c: pool.submit(get_map, folder, key, c, spec[s]["4k"])
                        for c, s in CHANNELS.items() if c != "AO" or s in spec}
                for channel, job in jobs.items():
                    maps[channel] = job.result()
            manifest["sets"][key] = {"asset_id": asset, "name": info["name"], "source_url": page,
                                     "authors": list(info["authors"]), "tile_size_mm": info.get("dimensions"),
                                     "license": "CC0-1.0", "maps": maps}
            licenses.append(f"- `{key}` — [{info['name']}]({page}), {', '.join(info['authors'])}.")
            x, y = 16 + index % 2 * 748, 12 + index // 2 * 536
            draw.text((x,y), key, font=title, fill="white")
            results = {}
            for channel, record in maps.items():
                with Image.open(stage / record["file"]) as im:
                    seams = audit_map(im)
                    ok = im.size == (4096, 4096) and all(s["pass"] for s in seams.values())
                    results[channel] = {"size_px": list(im.size), "seams": seams}
                    if channel in ("Roughness", "AO"):
                        limits = im.getextrema()
                        results[channel]["range"] = list(limits)
                        ok = ok and limits[1] > limits[0]
                    if channel == "NormalGL":
                        samples = np.asarray(im)[::8, ::8].astype(float)
                        std = samples.std(axis=(0, 1))
                        results[channel]["xy_std"] = std[:2].tolist()
                        ok = ok and bool(min(std[:2]) > 2 and samples[:,:,2].mean() > 128)
                    results[channel]["pass"] = ok
                    if channel == "Color":
                        tile = im.resize((230,230), Image.Resampling.LANCZOS)
                        for dx, dy in ((0,0),(230,0),(0,230),(230,230)):
                            sheet.paste(tile,(x+dx,y+54+dy))
                        draw.text((x,y+32), "Color  /  2 x 2 tiles", font=label)
                    elif channel in ("NormalGL","Roughness"):
                        top = y+54+(230 if channel == "Roughness" else 0)
                        sheet.paste(im.resize((204,204),Image.Resampling.LANCZOS),(x+478,top+22))
                        draw.text((x+478,top),channel,font=label)
            qa["sets"][key] = {"maps": results, "pass": all(r["pass"] for r in results.values())}
        qa["pass"] = len(qa["sets"]) == 4 and all(v["pass"] for v in qa["sets"].values())
        dump(RENDER / "qa_terrain_pbr.json", qa)
        sheet.save(RENDER / "terrain_pbr_sheet.png")
        if not qa["pass"]:
            raise ValueError("QA failed. See qa_terrain_pbr.json")
        for key in SETS:
            (ASSETS / key).mkdir(exist_ok=True)
            for path in (stage / key).iterdir():
                path.replace(ASSETS / key / path.name)
        dump(ASSETS / "manifest.json", manifest)
        (ASSETS / "LICENSES.md").write_text("\n".join(licenses)+"\n", encoding="utf-8")
    print("PASS", flush=True)


if __name__ == "__main__":
    main()
