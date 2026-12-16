"""Compile the Blackanvil SVG and reconcile its terrain with the authored POI levels."""
from pathlib import Path
import json
import re
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "01_data/ch2_blackanvil"
SVG = ROOT / "00_source/黑砧矿镇-交互地图.html"
REG = ROOT / "00_studio/contracts/ch2_poi_registry.json"
GAZ = ROOT / "00_studio/world_bible/chapter2/locations/blackanvil_gazetteer.json"
W, H = 2048, 1332
NUMBER = r"[-+]?(?:\d*\.?\d+)(?:[eE][-+]?\d+)?"
SCALE = np.array([(W - 1) / 2000, (H - 1) / 1300])


def save(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf8")


def path_lines(d):
    """Return separate SVG subpaths, sampling quadratic/cubic curves in SVG units."""
    tokens = re.findall(r"[A-Za-z]|" + NUMBER, d)
    points = []
    parts = []
    pos = np.zeros(2)
    control = pos
    prev = ""
    i = 0
    while i < len(tokens):
        if tokens[i].isalpha():
            op = tokens[i]
            i += 1
        key = op.upper()
        if key == "Z":
            points.append(points[0])
            pos = points[0]
            prev = key
            continue
        count = {"M": 1, "L": 1, "T": 1, "S": 2, "Q": 2, "C": 3}[key] * 2
        args = np.array(tokens[i:i + count], dtype=float).reshape(-1, 2)
        i += count
        if op.islower():
            args += pos
        end = args[-1]
        if key == "M":
            if points:
                parts.append(np.asarray(points))
            points = [end]
            op = "l" if op.islower() else "L"
        elif key == "L":
            points.append(end)
        else:
            handles = list(args[:-1])
            if key in ("T", "S"):
                family = "QT" if key == "T" else "CS"
                handles.insert(0, 2 * pos - control if prev in family else pos)
            control = handles[-1]
            segment = np.array([pos, *handles, end])
            steps = max(2, int(np.ceil(np.linalg.norm(np.diff(segment, axis=0), axis=1).sum() / 5)))
            for t in np.linspace(0, 1, steps + 1)[1:]:
                q = segment
                while len(q) > 1:
                    q = q[:-1] * (1 - t) + q[1:] * t
                points.append(q[0])
        pos = end
        prev = key
    if points:
        parts.append(np.asarray(points))
    return parts


def world(points):
    return np.round(np.asarray(points) * [.5, -.5] + [0, 650], 4).tolist()


def center(e):
    return world([float(e.get(k)) for k in ("cx", "cy")])


def extract(svg, registry, gaz):
    get = lambda ident: svg.find(f'.//*[@id="{ident}"]')
    catalog = {p["site_id"]: p for p in gaz["sites"]}
    expected = {p["site_id"]: p for p in registry["sites"]}
    sites = []
    for e in svg.findall('.//*[@class="pin"]'):
        key = e.attrib["data-site"]
        xy = center(e.find('*[@class="pincore"]'))
        item = catalog[key]
        assert xy == expected[key]["blender_xy"] == item["blender_xy"]
        sites.append(dict(site_id=key, blender_xy=xy, name=item["name"],
                          design_z=int(re.search(r"\((\d+)m\)", item["zone_label"])[1]),
                          sightline_rule=expected[key]["sightline_rule"]))
    assert len(sites) == len(expected) == len({s["site_id"] for s in sites}) == 18
    buildings = []
    for e in svg.iter("use"):
        kind = e.get("href", "")[1:]
        if kind not in ("house", "foundry", "minehead", "chapel", "furnace"):
            continue
        t = e.attrib["transform"]
        x, y, rot, scale = map(float, re.fullmatch(
            r"translate\(("+NUMBER+r"),("+NUMBER+r")\) rotate\(("+NUMBER+r")\) scale\(("+NUMBER+r")\)", t).groups())
        buildings.append(dict(id=f"{kind}_{len(buildings)+1:02d}", type=kind, blender_xy=world([x,y]),
                              rotation_deg=-rot, scale=scale, svg_transform=t, source="svg"))
    assert len(buildings) == 43
    anchors = registry["enterable_anchors"]
    mill = next(a for a in anchors if a["id"] == "forge_watermill_04")
    buildings.append(dict(id=mill["id"], type="watermill", blender_xy=mill["blender_xy"],
                          rotation_deg=0, scale=1, source="ch2_poi_registry.enterable_anchors"))
    placements = dict(buildings=buildings, sites=sites, enterable_anchors=anchors)
    placements["pine_symbols"] = []
    for e in get("foliage-layer").findall('use[@href="#pine"]'):
        x,y,scale = map(float,re.findall(NUMBER,e.attrib["transform"]))
        placements["pine_symbols"].append(dict(blender_xy=world([x,y]),scale=scale))
    for kind in ("monster", "resource"):
        key = kind + "_zones"
        zones = []
        for e in get("zones-" + kind):
            shape = e[0]
            zone = dict(zone_id=e.attrib["data-area"])
            if shape.tag == "polygon":
                zone["polygon_xy"] = world(np.array(re.findall(NUMBER, shape.get("points")),float).reshape(-1,2))
            else:
                zone.update(center_xy=center(shape), radius_m=float(shape.attrib["r"]) * .5)
            zones.append(zone)
        assert sorted(q["zone_id"] for q in zones) == sorted(registry[key])
        placements[key] = zones
    routes = {k: [world(p) for p in path_lines(get(k).attrib["d"])]
              for k in ("waterway", "walklow", "walkhigh", "walkspur")}
    bridge = get("landmark-broken-bridge").findall("path")
    routes["bridge_stubs"] = [world(path_lines(bridge[i].attrib["d"])[0]) for i in (0, 2)]
    routes["cables"] = [[world([float(line.get("x"+i)), float(line.get("y"+i))]) for i in ("1","2")]
                        for line in get("landmark-cableway").findall("line")]
    return placements, routes


def reconstruct(group, placements):
    # Distance to each actual contour polyline. Blend the two closest levels.
    size = (667, 1025)
    scale = (np.array(size[::-1]) - 1) / [2000, 1300]
    d1 = np.full(size, np.inf, np.float32)
    d2 = d1.copy()
    z1 = np.zeros(size, np.float32)
    z2 = z1.copy()
    levels = {}
    for path in group.findall("path[@data-elevation]"):
        level = float(path.attrib["data-elevation"])
        levels.setdefault(level, []).extend(path_lines(path.attrib["d"]))
    assert sorted(levels) == list(range(15, 196, 3))
    for z, lines in levels.items():
        canvas = np.ones(size, np.uint8)
        cv2.polylines(canvas, [np.rint(p * scale).astype("int32") for p in lines], False, 0, 1)
        d = cv2.distanceTransform(canvas, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        closer = d < d1
        second = (~closer) & (d < d2)
        d2[closer], z2[closer] = d1[closer], z1[closer]
        d2[second], z2[second] = d[second], z
        d1[closer], z1[closer] = d[closer], z
    base = (z1*d2 + z2*d1) / np.maximum(d1+d2, 1e-6)
    # Relax between fixed contour traces. Nearest-level interpolation alone
    # leaves ridges where the second-nearest trace changes on broad slopes.
    fixed = d1 == 0
    kernel = np.array([[0,.25,0],[.25,0,.25],[0,.25,0]],np.float32)
    for _ in range(240):
        base = cv2.filter2D(base,-1,kernel)
        base[fixed] = z1[fixed]
    base = cv2.GaussianBlur(base, (0,0), 2)
    Y, X = np.mgrid[650:0:complex(size[0]), 0:1000:complex(size[1])]
    def sample(a, x, y):
        return float(a[round((650-y)/650*(size[0]-1)), round(x/1000*(size[1]-1))])
    def fade(t):
        t = np.clip(t, 0, 1)
        return t*t*(3-2*t)
    # Gazetteer spot heights govern the playable landings where illustrative
    # contours disagree. Interpolate their residuals smoothly over the contour field.
    controls = [(s["blender_xy"], s["design_z"]) for s in placements["sites"]]
    controls.extend([([507.5,325],10), ([482.5,127.5],10), ([907.5,570],195)])
    delta = np.zeros(size)
    total = np.zeros(size)
    for (x,y), z in controls:
        d = np.hypot(X-x, Y-y)
        w = (1-fade(d/155)) / np.maximum(d, .01)**2
        total += w
        delta += (z-sample(base,x,y))*w
    height = base + delta/(total + 1/180**2)
    # Shape benches into the basin and east cliff, keeping softened risers.
    bench = fade((X-320)/100) * (1-fade((Y-490)/90))
    height += bench * np.sin(height * (2*np.pi/8)) * .95
    # Surveyed west settlement envelope, blended out beyond its inhabited slope.
    town = (1-fade((X-300)/45)) * (1-fade((Y-490)/50))
    height += town * (np.clip(height,42,114)-height)
    for (x,y), z in controls:
        w = 1-fade((np.hypot(X-x,Y-y)-5)/21)
        height += w * (z-height)
    # Grade footprints before meshing. Range covers the exact scaled footprints.
    for b in placements["buildings"]:
        x,y = b["blender_xy"]
        z = sample(height,x,y)
        if b["type"] == "furnace":
            z = 192
        if b["type"] == "minehead" and x == 507.5:
            z = 18
        radius = (13 if b["type"] in ("chapel","foundry","furnace","watermill") else 9) * b["scale"]
        if b["type"]=="foundry" and x==752.5:
            radius=19*b["scale"]
        w = 1-fade((np.hypot(X-x,Y-y)-radius)/10)
        height += w * (z-height)
    height = np.clip(cv2.resize(height,(W,H),interpolation=cv2.INTER_CUBIC),10,195)
    encoded = np.rint((height-10)/185*65535).astype(np.uint16)
    Image.fromarray(encoded).save(OUT/"heightmap_16bit.png")
    z = encoded.astype(float)*185/65535+10
    def at(x,y):
        return round(float(z[round((650-y)*(H-1)/650),round(x*(W-1)/1000)]),3)
    west = [at(*b["blender_xy"]) for b in placements["buildings"] if b["blender_xy"][0]<320]
    return dict(min_z=10,max_z=195, measured_min_z=float(z.min()), measured_max_z=float(z.max()),
                world_size_m=[1000,650], raster_size=[W,H], pixel_origin="northwest",
                meters_per_svg_unit=.5, contour_levels_m=sorted(levels),
                reconstruction="Contour-distance interpolation, gazetteer spot heights, softened benches and graded foundations",
                region_checks_m=dict(west_building_range=[min(west),max(west)],
                    pit_floor=at(507.5,325),main_furnace=at(907.5,542.5)),
                site_samples_m={s["site_id"]:at(*s["blender_xy"]) for s in placements["sites"]})


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    svg = ET.fromstring(re.search(r'<svg\b[^>]*id="terrain".*?</svg>', SVG.read_text("utf8"), re.S)[0])
    for e in svg.iter():
        e.tag = e.tag.split("}")[-1]
    assert svg.get("viewBox") == "0 0 2000 1300"
    placements, routes = extract(svg,json.loads(REG.read_text("utf8")),json.loads(GAZ.read_text("utf8")))
    save("placements.json", placements)
    save("roads_water.json", routes)
    mask = np.zeros((H,W),np.float32)
    for e in svg.find('.//*[@id="afflicted-cinder-floor"]'):
        layer = np.zeros_like(mask)
        cv2.fillPoly(layer, [np.rint(p*SCALE).astype("int32") for p in path_lines(e.attrib["d"])],
                     float(e.get("opacity","1")))
        mask += layer*(1-mask)
    Image.fromarray(np.rint(255*cv2.GaussianBlur(mask,(0,0),5)).astype("uint8")).save(OUT/"cinder_mask.png")
    meta = reconstruct(svg.find('.//*[@id="terrain-contours"]'), placements)
    save("terrain_meta.json",meta)
    print(meta["region_checks_m"],meta["site_samples_m"])


if __name__ == "__main__":
    main()
