#!/usr/bin/env python3
"""
WO-001 GLB/KTX2 Inspector, Contact Sheet Composer, License Ledger & QA (02-blender)
===================================================================================
Run with system Python 3 (Pillow + NumPy):
  py d:/Pipeline/scripts/foliage_build_docs.py

Does:
  1. Inspects all tevy multi-LOD .glb files (binary glTF + KTX2 headers) to populate
     exact vertices, triangles, mesh/material counts, KTX2 texture resolutions, and PBR channels
     into catalog.json, and renders matching neutral-studio 520x390 cards from their 1024x1024 RGBA
     official studio previews (note: tevy GLBs use KHR_texture_basisu KTX2 + EXT_meshopt_compression).
  2. Composes all 7 per-category Contact Sheets:
       renders/foliage_donors/catalog_<category>.png
     plus the master 7-category overview poster:
       renders/foliage_donors/catalog_00_overview.png
  3. Generates 02_assets/foliage/external_foliage_library/LICENSES.md
  4. Runs full QA (SHA256 verification, geometry & PBR checks, non-black image checks)
     and outputs 02_assets/foliage/external_foliage_library/qa_wo001_report.json
"""

import datetime
import hashlib
import json
import os
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(r"d:\Pipeline")
LIB_ROOT = ROOT / "02_assets/foliage" / "external_foliage_library"
CATALOG_PATH = LIB_ROOT / "catalog.json"
LICENSES_PATH = LIB_ROOT / "LICENSES.md"
QA_PATH = LIB_ROOT / "qa_wo001_report.json"
RENDER_ROOT = ROOT / "renders" / "foliage_donors"
CARDS_ROOT = RENDER_ROOT / "_cards"

CATEGORIES = [
    "01_conifer_trees",
    "02_broadleaf_trees",
    "03_shrubs_bushes",
    "04_grass_sedges",
    "05_ferns_groundcover",
    "06_deadwood_stumps",
    "07_woodland_rocks",
]

CATEGORY_META = {
    "01_conifer_trees": ("01 · Conifer Trees (针叶乔木 / 幼松 / 枯立木)", "ref_02 / ref_03"),
    "02_broadleaf_trees": ("02 · Broadleaf Trees (阔叶乔木 / 白桦 / 秋枫 / 幼树)", "ref_01"),
    "03_shrubs_bushes": ("03 · Shrubs & Bushes (林缘高灌木 / 越橘 / 石楠 / 荆棘)", "ref_01 / ref_03"),
    "04_grass_sedges": ("04 · Grass & Sedges (干枯秋草 / 溪岸莎草 / 芦苇)", "ref_01 / ref_02"),
    "05_ferns_groundcover": ("05 · Ferns & Groundcover (林下蕨类 / 苔藓 / 三叶草 / 野花)", "ref_03"),
    "06_deadwood_stumps": ("06 · Deadwood & Stumps (剥皮倒木 / 树桩 / 枯枝 / 树根)", "ref_02 / ref_03"),
    "07_woodland_rocks": ("07 · Woodland Rocks (苔藓林地石 / 岩块 / 溪滩卵石)", "ref_02 / ref_03"),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_glb_binary(glb_path: Path) -> Dict[str, Any]:
    """Parse binary GLB JSON chunk + embedded KTX2/PNG/JPEG headers for exact stats."""
    with glb_path.open("rb") as f:
        magic, _ver, _length = struct.unpack("<III", f.read(12))
        if magic != 0x46546C67:
            raise ValueError(f"Not a valid GLB: {glb_path}")
        json_len, json_type = struct.unpack("<II", f.read(8))
        j = json.loads(f.read(json_len).decode("utf-8"))
        bin_offset = 12 + 8 + json_len
        bin_hdr = f.read(8)
        bin_data_start = bin_offset + 8 if len(bin_hdr) == 8 else 0

        accessors = j.get("accessors", [])
        buffer_views = j.get("bufferViews", [])
        meshes = j.get("meshes", [])
        materials = j.get("materials", [])
        images = j.get("images", [])

        verts = 0
        tris = 0
        for m in meshes:
            for prim in m.get("primitives", []):
                pos_idx = prim.get("attributes", {}).get("POSITION")
                if pos_idx is not None and pos_idx < len(accessors):
                    verts += int(accessors[pos_idx].get("count", 0))
                ind_idx = prim.get("indices")
                if ind_idx is not None and ind_idx < len(accessors):
                    tris += int(accessors[ind_idx].get("count", 0)) // 3
                elif pos_idx is not None and pos_idx < len(accessors):
                    tris += int(accessors[pos_idx].get("count", 0)) // 3

        # Inspect KTX2 / PNG image resolutions
        max_w, max_h = 0, 0
        res_set = set()
        for img in images:
            bv_idx = img.get("bufferView")
            if bv_idx is None or bv_idx >= len(buffer_views) or not bin_data_start:
                continue
            bv = buffer_views[bv_idx]
            f.seek(bin_data_start + bv.get("byteOffset", 0))
            hdr = f.read(48)
            iw, ih = 0, 0
            if hdr[:12] == b"\xabKTX 20\xbb\r\n\x1a\n" and len(hdr) >= 28:
                iw, ih = struct.unpack("<II", hdr[20:28])
            elif hdr[:8] == b"\x89PNG\r\n\x1a\n" and len(hdr) >= 24:
                iw, ih = struct.unpack(">II", hdr[16:24])
            if iw > 0 and ih > 0:
                res_set.add(f"{iw}x{ih}")
                if iw * ih > max_w * max_h:
                    max_w, max_h = iw, ih

        # Detect PBR channels
        channels = set()
        for mat in materials:
            pbr = mat.get("pbrMetallicRoughness", {})
            if "baseColorTexture" in pbr:
                channels.add("BaseColor")
            if "metallicRoughnessTexture" in pbr:
                channels.add("Roughness")
            if "normalTexture" in mat:
                channels.add("Normal")
            if "occlusionTexture" in mat:
                channels.add("AO")
            if mat.get("alphaMode") in ("MASK", "BLEND"):
                channels.add("Alpha")

        return {
            "vertices": verts,
            "triangles": tris,
            "mesh_count": len(meshes),
            "material_count": len(materials),
            "texture_resolution": f"{max_w}x{max_h} (KTX2)" if max_w > 0 else "Embedded",
            "all_texture_resolutions": sorted(res_set),
            "pbr_channels": sorted(channels),
            "gltf_extensions_required": j.get("extensionsRequired", []),
        }


def compose_tevy_studio_card(src_preview: Path, out_card: Path, height_m: float, card_w: int = 520, card_h: int = 390) -> str:
    """Composite tevy's 1024x1024 RGBA render onto a matching neutral studio backdrop with crisp lighting lift."""
    out_card.parent.mkdir(parents=True, exist_ok=True)
    im = Image.open(src_preview).convert("RGBA")
    arr = np.asarray(im, dtype=np.float32)

    # Clean up thin 1-2px horizontal scale/ruler artifact lines on the right if any exist in tevy webp:
    # Detect rows where opaque pixels span continuously to the far right edge (x > 960) with low row thickness
    alpha = arr[:, :, 3]
    # Find main object bounding box excluding isolated 1-3px horizontal hairline artifacts on right margin
    col_counts = (alpha > 16).sum(axis=0)
    # Remove columns on the right where only <= 6 pixels exist vertically (hairline ruler ticks)
    clean_alpha = alpha.copy()
    for y in range(arr.shape[0]):
        row_mask = alpha[y, :] > 16
        # Check if right edge pixel is active in a thin 1-4px band
        if row_mask[-1] or row_mask[-2]:
            # Check vertical neighbors: if thin horizontal line (height <= 5px), erase the right-tail segment
            y0, y1 = max(0, y - 3), min(arr.shape[0], y + 4)
            vert_support = (alpha[y0:y1, -1] > 16).sum()
            if vert_support <= 5:
                # Walk left from right edge while alpha > 16 and vertical thickness <= 5
                x = arr.shape[1] - 1
                while x >= 0 and alpha[y, x] > 16:
                    if (alpha[y0:y1, x] > 16).sum() <= 5:
                        clean_alpha[y, x] = 0.0
                        x -= 1
                    else:
                        break

    arr[:, :, 3] = clean_alpha

    # Apply gentle exposure/gamma lift to RGB so dark conifers/heather read as clearly as Blender studio cards
    rgb = arr[:, :, :3] / 255.0
    rgb = np.clip((rgb ** 0.78) * 1.18, 0.0, 1.0) * 255.0
    arr[:, :, :3] = rgb

    cleaned = Image.fromarray(arr.astype(np.uint8), mode="RGBA")
    bbox = cleaned.getbbox()
    if bbox:
        cleaned = cleaned.crop(bbox)

    # Neutral studio gradient matching Blender 5.2 cards (#9AA0A8 top -> #858B94 bottom)
    bg_arr = np.zeros((card_h, card_w, 3), dtype=np.uint8)
    for y in range(card_h):
        t = y / max(card_h - 1, 1)
        r = int(156 * (1 - t) + 132 * t)
        g = int(161 * (1 - t) + 137 * t)
        b = int(168 * (1 - t) + 144 * t)
        bg_arr[y, :, :] = (r, g, b)
    bg = Image.fromarray(bg_arr, mode="RGB").convert("RGBA")

    # Subtle contact ellipse shadow under object
    pad_x, pad_y = 36, 26
    avail_w = card_w - pad_x * 2 - 22  # leave room on right for scale indicator
    avail_h = card_h - pad_y * 2
    scale = min(avail_w / max(cleaned.width, 1), avail_h / max(cleaned.height, 1))
    nw = max(1, int(cleaned.width * scale))
    nh = max(1, int(cleaned.height * scale))
    subj = cleaned.resize((nw, nh), Image.Resampling.LANCZOS)

    px = (card_w - 18 - nw) // 2
    py = card_h - pad_y - nh

    # Draw subtle soft ground shadow
    shadow = Image.new("RGBA", (card_w, card_h), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(shadow)
    sw = max(int(nw * 0.55), 32)
    sh = max(int(sw * 0.14), 10)
    scx = px + nw // 2
    scy = py + nh - 4
    sdraw.ellipse([scx - sw // 2, scy - sh // 2, scx + sw // 2, scy + sh // 2], fill=(45, 50, 58, 70))
    bg = Image.alpha_composite(bg, shadow)
    bg.alpha_composite(subj, (px, py))

    # Draw proportional orange scale bar on right matching Blender cards
    if height_m >= 1.4:
        ref_h, ref_label = 1.70, "1.7m"
    elif height_m >= 0.45:
        ref_h, ref_label = 0.50, "0.5m"
    else:
        ref_h, ref_label = 0.25, "0.25m"

    if height_m > 0.01:
        bar_px_h = max(8, min(int((ref_h / height_m) * nh), avail_h))
    else:
        bar_px_h = 30
    bx = card_w - 38
    by_bot = py + nh
    by_top = max(pad_y, by_bot - bar_px_h)
    draw_bg = ImageDraw.Draw(bg)
    draw_bg.rectangle([bx, by_top, bx + 6, by_bot], fill=(238, 178, 92, 245), outline=(140, 88, 20, 220))

    bg.convert("RGB").save(out_card, optimize=True)
    return ref_label


def load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = [
        r"C:\Windows\Fonts\msyhbd.ttc" if bold else r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arial.ttf",
    ]
    for c in candidates:
        if os.path.exists(c):
            try:
                return ImageFont.truetype(c, size)
            except Exception:
                pass
    return ImageFont.load_default()


def build_contact_sheet(cat: str, items: List[Dict[str, Any]], card_w: int = 520, card_h: int = 390) -> Path:
    cols = 4
    pad = 18
    footer_h = 86
    header_h = 86
    cell_w = card_w
    cell_h = card_h + footer_h
    rows = max(1, (len(items) + cols - 1) // cols)

    canvas_w = pad + cols * (cell_w + pad)
    canvas_h = header_h + pad + rows * (cell_h + pad)

    canvas = Image.new("RGB", (canvas_w, canvas_h), (20, 23, 28))
    draw = ImageDraw.Draw(canvas)

    f_title = load_font(28, bold=True)
    f_sub = load_font(16, bold=False)
    f_id = load_font(17, bold=True)
    f_meta = load_font(13, bold=False)

    title_str, ref_str = CATEGORY_META.get(cat, (cat, ""))
    ph_cnt = sum(1 for x in items if x["source_platform"] == "Poly Haven")
    tv_cnt = sum(1 for x in items if x["source_platform"] == "tevy")

    draw.rectangle([0, 0, canvas_w, header_h], fill=(28, 33, 41))
    draw.rectangle([0, header_h - 3, canvas_w, header_h], fill=(212, 146, 56))
    draw.text((pad, 14), f"Birchfold Foliage Donor Catalog  |  {title_str}", fill=(244, 246, 250), font=f_title)
    draw.text(
        (pad, 52),
        f"Total: {len(items)} assets (Poly Haven: {ph_cnt}, tevy: {tv_cnt})  |  All 100% CC0-1.0  |  Ref Anchor: {ref_str}  |  Orange bar = metric scale ref",
        fill=(180, 192, 206),
        font=f_sub,
    )

    for idx, item in enumerate(items):
        r, c = divmod(idx, cols)
        x0 = pad + c * (cell_w + pad)
        y0 = header_h + pad + r * (cell_h + pad)

        draw.rectangle([x0 - 1, y0 - 1, x0 + cell_w + 1, y0 + cell_h + 1], outline=(58, 66, 78), fill=(26, 30, 36))

        card_rel = item.get("card_render", "")
        card_p = ROOT / card_rel if card_rel else None
        if card_p and card_p.exists():
            im = Image.open(card_p).convert("RGB")
            if im.size != (card_w, card_h):
                im = im.resize((card_w, card_h), Image.Resampling.LANCZOS)
            canvas.paste(im, (x0, y0))

        # Source badge top-left
        src = item["source_platform"]
        badge_col = (42, 118, 88) if src == "Poly Haven" else (52, 96, 158)
        badge_txt = f"{src} · {item['license']}"
        draw.rectangle([x0 + 8, y0 + 8, x0 + 214, y0 + 30], fill=badge_col)
        draw.text((x0 + 14, y0 + 11), badge_txt, fill=(250, 252, 255), font=f_meta)

        # Scale pole badge top-right
        sref = item.get("scale_ref_label", "")
        if sref:
            draw.rectangle([x0 + cell_w - 94, y0 + 8, x0 + cell_w - 8, y0 + 30], fill=(160, 96, 22))
            draw.text((x0 + cell_w - 86, y0 + 11), f"Ref {sref}", fill=(255, 250, 240), font=f_meta)

        # Footer info strip
        fy = y0 + card_h
        draw.rectangle([x0, fy, x0 + cell_w, fy + footer_h], fill=(24, 28, 34))
        dims = item.get("dimensions_m") or [0, 0, 0]
        tris = item.get("triangles") or 0
        verts = item.get("vertices") or 0
        tex = item.get("texture_resolution", "?")
        lods = ",".join(item.get("lods", ["LOD0"]))
        m_cnt = item.get("mesh_count", 1)

        line1 = f"{item['asset_id']}  ({item['display_name']})"
        if len(line1) > 46:
            line1 = line1[:45] + "…"
        line2 = f"Tris: {tris:,}  |  Verts: {verts:,}  |  Meshes: {m_cnt}  |  {lods}"
        line3 = f"Size (WxDxH): {dims[0]:.2f} x {dims[1]:.2f} x {dims[2]:.2f} m  |  Tex: {tex}"

        draw.text((x0 + 10, fy + 8), line1, fill=(242, 245, 250), font=f_id)
        draw.text((x0 + 10, fy + 35), line2, fill=(186, 200, 216), font=f_meta)
        draw.text((x0 + 10, fy + 57), line3, fill=(156, 178, 198), font=f_meta)

    out_path = RENDER_ROOT / f"catalog_{cat}.png"
    canvas.save(out_path, optimize=True)
    return out_path


def build_overview_sheet(by_cat: Dict[str, List[Dict[str, Any]]]) -> Path:
    tw, th = 320, 240
    pad = 14
    label_w = 290
    cols = 5
    header_h = 78
    cats = sorted(CATEGORY_META.keys())
    canvas_w = pad + label_w + cols * (tw + pad)
    canvas_h = header_h + pad + len(cats) * (th + 26 + pad)

    canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 21, 26))
    draw = ImageDraw.Draw(canvas)
    f_title = load_font(26, bold=True)
    f_cat = load_font(17, bold=True)
    f_sub = load_font(14, bold=False)
    f_small = load_font(12, bold=False)

    total = sum(len(v) for v in by_cat.values())
    draw.rectangle([0, 0, canvas_w, header_h], fill=(28, 33, 41))
    draw.rectangle([0, header_h - 3, canvas_w, header_h], fill=(212, 146, 56))
    draw.text((pad, 14), f"WO-001 Birchfold Foliage Donor Library — Master Overview ({total} CC0 Assets)", fill=(246, 248, 252), font=f_title)
    draw.text((pad, 48), "Highlights across all 7 woodland ecology categories (see catalog_<category>.png for complete sheets)", fill=(182, 194, 210), font=f_sub)

    for r, cat in enumerate(cats):
        items = by_cat.get(cat, [])
        y0 = header_h + pad + r * (th + 26 + pad)
        draw.rectangle([pad, y0, pad + label_w - 10, y0 + th + 24], fill=(28, 33, 40), outline=(56, 64, 76))
        title_str, ref_str = CATEGORY_META[cat]
        parts = title_str.split(" (", 1)
        draw.text((pad + 12, y0 + 18), parts[0], fill=(242, 246, 252), font=f_cat)
        if len(parts) > 1:
            draw.text((pad + 12, y0 + 48), "(" + parts[1], fill=(176, 192, 210), font=f_small)
        draw.text((pad + 12, y0 + 86), f"Assets: {len(items)}", fill=(228, 174, 86), font=f_cat)
        draw.text((pad + 12, y0 + 116), f"Ref: {ref_str}", fill=(160, 174, 190), font=f_sub)
        draw.text((pad + 12, y0 + 146), f"Sheet: catalog_{cat}.png", fill=(130, 152, 176), font=f_small)

        ph_items = [x for x in items if x["source_platform"] == "Poly Haven"]
        tv_items = [x for x in items if x["source_platform"] == "tevy"]
        picks = []
        i = 0
        while len(picks) < cols and (i < len(ph_items) or i < len(tv_items)):
            if i < len(ph_items) and len(picks) < cols:
                picks.append(ph_items[i])
            if i < len(tv_items) and len(picks) < cols:
                picks.append(tv_items[i])
            i += 1

        for c, item in enumerate(picks):
            x0 = pad + label_w + c * (tw + pad)
            card_p = ROOT / item.get("card_render", "")
            if card_p.exists():
                im = Image.open(card_p).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
                canvas.paste(im, (x0, y0))
            draw.rectangle([x0, y0 + th, x0 + tw, y0 + th + 24], fill=(25, 29, 36))
            d = item.get("dimensions_m", [0, 0, 0])
            draw.text((x0 + 6, y0 + th + 4), f"{item['asset_id']}  |  H={d[2]:.2f}m", fill=(220, 228, 238), font=f_small)

    out_path = RENDER_ROOT / "catalog_00_overview.png"
    canvas.save(out_path, optimize=True)
    return out_path


def generate_licenses_md(catalog: Dict[str, Any]) -> None:
    assets: List[Dict[str, Any]] = catalog.get("assets", [])
    ph_cnt = sum(1 for a in assets if a["source_platform"] == "Poly Haven")
    tv_cnt = sum(1 for a in assets if a["source_platform"] == "tevy")
    cc0_cnt = sum(1 for a in assets if "CC0" in a.get("license", ""))

    lines: List[str] = [
        "# LICENSES · Birchfold 外部写实植物资产库版权与署名台账",
        "",
        f"- **生成时间（UTC）**：`{datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}`",
        f"- **入库资产总数**：**{len(assets)}** 款（Poly Haven: {ph_cnt} 款，tevy: {tv_cnt} 款）",
        f"- **商用安全核验**：**{cc0_cnt}/{len(assets)}** 均为 **CC0-1.0 Universal (Public Domain Dedication)** —— 可无限制免费商用、修改、烘焙、重拓扑、分发，无需强制署名（本台账仍完整保留来源与原作者信息以备法务审计）。",
        "- **合规声明**：所有资产均通过公开无鉴权官方 API（`api.polyhaven.com`、`tevy.dev/models.json`）合法下载，未绕过任何登录墙、付费墙或验证码；任何后续放入 `_manual_dropin/` 的 CC-BY / Standard License 资产须在合并入库时同步补登本台账。",
        "- **技术格式备注**：Poly Haven 资产为 glTF 2.0（2K JPG/PNG）或原生 `.blend`（2K 贴图，2 款超大型松/冷杉）；tevy 资产为多 LOD（LOD0/1/2）`.glb`，内嵌 `KHR_texture_basisu` (KTX2) 与 `EXT_meshopt_compression`，下阶段清洗入 Blender 时需先经 `gltf-transform` 解码 KTX2→PNG。",
        "",
        "## 1. 上游开源授权摘要",
        "",
        "| 平台 | 授权协议 | 官方许可说明 | 商用权限 | 署名要求 |",
        "| :--- | :--- | :--- | :---: | :---: |",
        "| **Poly Haven** | CC0-1.0 | <https://polyhaven.com/license> | 允许 | 非强制（已留档作者） |",
        "| **tevy (`tevy.dev`)** | CC0-1.0 | <https://creativecommons.org/publicdomain/zero/1.0/> | 允许 | 非强制（已留档出处） |",
        "",
        "## 2. 全量资产逐项版权与校验台账",
        "",
    ]

    by_cat: Dict[str, List[Dict[str, Any]]] = {}
    for a in assets:
        by_cat.setdefault(a["category"], []).append(a)

    for cat in CATEGORIES:
        items = by_cat.get(cat, [])
        lines.append(f"### `{cat}`（{len(items)} 款）")
        lines.append("")
        lines.append("| Asset ID | 资产名称 | 来源平台 | 授权协议 | 原作者 / 贡献者 | 面数 (LOD0) | 贴图分辨率 | 原始链接 | 主文件 SHA256 (前12位) |")
        lines.append("| :--- | :--- | :--- | :---: | :--- | :---: | :---: | :--- | :---: |")
        for a in items:
            sha12 = (a.get("sha256") or "")[:12]
            tris = f"{(a.get('triangles') or 0):,}"
            tex = a.get("texture_resolution", "?")
            authors = str(a.get("authors", "")).replace("|", "/")
            name = str(a.get("display_name", "")).replace("|", "/")
            url = a.get("source_url", "")
            lines.append(
                f"| `{a['asset_id']}` | {name} | {a['source_platform']} | `{a['license']}` | {authors} | {tris} | `{tex}` | {url} | `{sha12}` |"
            )
        lines.append("")

    LICENSES_PATH.write_text("\n".join(lines), encoding="utf-8")


def run_qa(catalog: Dict[str, Any]) -> Dict[str, Any]:
    assets: List[Dict[str, Any]] = catalog.get("assets", [])
    issues: List[str] = []
    verified_files = 0
    zero_tri_assets = []
    missing_pbr = []
    missing_cards = []

    for a in assets:
        p = LIB_ROOT / a["primary_file"]
        if not p.exists():
            issues.append(f"MISSING primary file: {a['asset_id']} -> {p}")
            continue
        actual_sha = sha256_file(p)
        if actual_sha != a.get("sha256"):
            issues.append(f"SHA256 mismatch: {a['asset_id']}")
        else:
            verified_files += 1
        if (a.get("triangles") or 0) <= 0 or (a.get("vertices") or 0) <= 0:
            zero_tri_assets.append(a["asset_id"])
        if not a.get("pbr_channels"):
            missing_pbr.append(a["asset_id"])
        cp = ROOT / a.get("card_render", "")
        if not cp.exists():
            missing_cards.append(a["asset_id"])

    sheets_checked = {}
    expected_sheets = [f"catalog_{c}.png" for c in CATEGORIES] + ["catalog_00_overview.png"]
    for sf in expected_sheets:
        sp = RENDER_ROOT / sf
        if not sp.exists():
            issues.append(f"MISSING contact sheet: {sf}")
            sheets_checked[sf] = {"exists": False}
            continue
        im = Image.open(sp).convert("RGB")
        arr = np.asarray(im, dtype=np.float32)
        mean_luma = float(arr.mean())
        std_luma = float(arr.std())
        ok = mean_luma > 12.0 and std_luma > 10.0 and im.width >= 1000
        sheets_checked[sf] = {
            "exists": True,
            "size": [im.width, im.height],
            "mean_luma": round(mean_luma, 2),
            "std_luma": round(std_luma, 2),
            "pass": ok,
        }
        if not ok:
            issues.append(f"CONTACT SHEET failed visual non-black check: {sf}")

    if zero_tri_assets:
        issues.append(f"Zero-triangle assets: {zero_tri_assets}")
    if missing_cards:
        issues.append(f"Missing card renders: {missing_cards}")

    report = {
        "work_order": "WO-001",
        "checked_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "status": "PASS" if not issues else "FAIL",
        "total_assets": len(assets),
        "verified_sha256_count": verified_files,
        "counts_by_category": catalog.get("counts_by_category", {}),
        "missing_pbr_warnings": missing_pbr,
        "contact_sheets": sheets_checked,
        "manual_wishlist_exists": (LIB_ROOT / "MANUAL_WISHLIST.md").exists(),
        "licenses_md_exists": LICENSES_PATH.exists(),
        "manual_dropin_exists": (LIB_ROOT / "_manual_dropin").exists(),
        "issues": issues,
    }
    QA_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> int:
    RENDER_ROOT.mkdir(parents=True, exist_ok=True)
    CARDS_ROOT.mkdir(parents=True, exist_ok=True)
    catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))

    print("[1/4] Inspecting tevy GLB/KTX2 metadata & composing matching studio cards...")
    tv_done = 0
    for entry in catalog.get("assets", []):
        if entry["source_platform"] == "tevy":
            glb_path = LIB_ROOT / entry["primary_file"]
            stats = inspect_glb_binary(glb_path)
            entry["vertices"] = stats["vertices"]
            entry["triangles"] = stats["triangles"]
            entry["mesh_count"] = stats["mesh_count"]
            entry["material_count"] = stats["material_count"]
            entry["texture_resolution"] = stats["texture_resolution"]
            entry["all_texture_resolutions"] = stats["all_texture_resolutions"]
            entry["pbr_channels"] = stats["pbr_channels"]
            entry["gltf_extensions_required"] = stats["gltf_extensions_required"]

            prev_p = glb_path.parent / "_source_preview.webp"
            card_p = CARDS_ROOT / entry["category"] / f"{entry['asset_id']}.png"
            height_m = float((entry.get("dimensions_m") or [0, 0, 1.0])[2])
            if prev_p.exists():
                ref_label = compose_tevy_studio_card(prev_p, card_p, height_m)
                entry["scale_ref_label"] = ref_label
                entry["card_render"] = str(card_p.relative_to(ROOT)).replace("\\", "/")
            meta_p = glb_path.parent / "_meta.json"
            if meta_p.exists():
                meta_p.write_text(json.dumps(entry, indent=2, ensure_ascii=False), encoding="utf-8")
            tv_done += 1
    print(f"      Processed {tv_done} tevy GLB assets.")

    # Save enriched catalog.json
    CATALOG_PATH.write_text(json.dumps(catalog, indent=2, ensure_ascii=False), encoding="utf-8")

    by_cat: Dict[str, List[Dict[str, Any]]] = {}
    for entry in catalog.get("assets", []):
        by_cat.setdefault(entry["category"], []).append(entry)

    print("[2/4] Composing Contact Sheets...")
    for cat in CATEGORIES:
        if cat in by_cat:
            p = build_contact_sheet(cat, by_cat[cat])
            print(f"  Saved {p} ({len(by_cat[cat])} assets)")
    ov = build_overview_sheet(by_cat)
    print(f"  Saved {ov}")

    print("[3/4] Generating LICENSES.md...")
    generate_licenses_md(catalog)
    print(f"  Saved {LICENSES_PATH}")

    print("[4/4] Running QA verification...")
    report = run_qa(catalog)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
