"""Compile the survey SVG (not the separate vista illustration) into metric map data."""
import json
import re
import xml.etree.ElementTree as ET
from math import ceil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import RBFInterpolator, RectBivariateSpline
from scipy.ndimage import gaussian_filter, map_coordinates

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / '00_source' / '桦坡村-交互地图.html'
OUT = ROOT / '01_data'
SIZE = 1024, 666
SVG_SIZE = np.array([1000, 650])
PIX = (np.array(SIZE) - 1) / SVG_SIZE
NUM = r'[-+]?(?:\d*\.\d+|\d+\.?\d*)(?:[eE][-+]?\d+)?'
COMMANDS = dict(M=2, L=2, H=1, V=1, C=6, S=4, Q=4, T=2)


def load_map():
    html = SOURCE.read_text(encoding='utf-8')
    svg = ET.fromstring(re.search(r'<svg\b(?=[^>]*\bid="terrain")[^>]*>.*?</svg>', html, re.S)[0])
    for node in svg.iter():
        node.tag = node.tag.split('}')[-1]
    assert svg.attrib['viewBox'] == '0 0 1000 650'
    return svg


def subpaths(d):
    """Return separate SVG subpaths. Never connect across an M or carry controls across families."""
    tokens = re.findall(NUM + r'|[^\s,]', d)
    pos = 0j
    cmd = previous = ''
    curves = []
    i = 0
    while i < len(tokens):
        if tokens[i].isalpha():
            cmd = tokens[i]
            i += 1
        op = cmd.upper()
        if op == 'Z':
            pos = curves[-1][0]
            curves[-1].append(pos)
            previous, cmd = op, ''
            continue
        if op not in COMMANDS:
            raise ValueError(f'Unsupported or missing SVG command {cmd!r} at token {i}')
        arity = COMMANDS[op]
        vals = list(map(float, tokens[i:i + arity]))
        if len(vals) != arity:
            raise ValueError(f'Incomplete {cmd}: {vals}')
        i += arity
        offset = pos if cmd.islower() else 0j
        pts = [complex(x, y) + offset for x, y in zip(vals[::2], vals[1::2])]
        if op == 'M':
            pos, = pts
            curves.append([pos])
            cmd = 'l' if cmd.islower() else 'L'
        elif op in ('L', 'H', 'V'):
            if op == 'H':
                pos = complex(vals[0] + offset.real, pos.imag)
            elif op == 'V':
                pos = complex(pos.real, vals[0] + offset.imag)
            else:
                pos, = pts
            curves[-1].append(pos)
        else:
            if op == 'S':
                pts.insert(0, 2 * pos - control if previous in ('C', 'S') else pos)
            if op == 'T':
                pts.insert(0, 2 * pos - control if previous in ('Q', 'T') else pos)
            degree = len(pts)
            # The derivative is bounded by degree * longest control edge; spans are <= 1 m.
            steps = max(2, ceil(degree * np.max(np.abs(np.diff([pos, *pts]))) / 2))
            t = np.arange(1, steps + 1) / steps
            u = 1 - t
            if degree == 3:
                a, b, end = pts
                curve = u**3*pos + 3*u*u*t*a + 3*u*t*t*b + t**3*end
            else:
                a, end = pts
                curve = u*u*pos + 2*u*t*a + t*t*end
            curves[-1].extend(curve)
            control, pos = pts[-2:]
        previous = op
    return [np.column_stack((np.real(c), np.imag(c))) for c in curves]


def path(node):
    line, = subpaths(node.attrib['d'])
    return line


def world(xy):
    return np.round(np.asarray(xy) * [0.5, -0.5] + [0, 325], 6).tolist()


def transform(node):
    # shortcut: the survey uses ordered T [R] S only; reject rather than misread new transform types.
    m = re.fullmatch(fr'translate\(({NUM})[ ,]+({NUM})\)\s*(?:rotate\(({NUM})\)\s*)?scale\(({NUM})\)', node.attrib['transform'])
    if not m:
        raise ValueError(node.attrib['transform'])
    x, y, rot, scale = m.groups('0')
    return dict(xy=world([float(x), float(y)]), rotation_deg=-float(rot), scale=float(scale))


def vectors(svg, ids):
    paths = {k: world(path(ids[k])) for k in ('waterway', 'walklow', 'walkhigh', 'walkspur')}
    fields = []
    for node in svg.findall('.//path[@fill="#d3bd86"]'):
        p = path(node)
        assert np.array_equal(p[0], p[-1])
        fields.append(world(p[:-1]))
    obj = {}
    for symbol, key in [('house', 'houses'), ('church', 'churches')]:
        obj[key] = [dict(id=f'{symbol}_{i:02}', **transform(n))
                    for i, n in enumerate(svg.findall(f'.//use[@href="#{symbol}"]'), 1)]
    obj['sites'] = []
    for pin in svg.findall('.//*[@data-site]'):
        assert 'pin' in pin.attrib['class'].split()
        core = pin.find('circle[@class="pincore"]').attrib
        obj['sites'].append(dict(id=pin.attrib['data-site'].zfill(2), xy=world([float(core['cx']), float(core['cy'])])))
    for kind in ('monster', 'resource'):
        zones = []
        for node in ids[f'zones-{kind}'].findall('a'):
            key = node.attrib['data-area']
            poly = np.fromstring(node.find('polygon').attrib['points'].replace(',', ' '), sep=' ').reshape(-1, 2)
            points = []
            for n in node.findall('path[@data-spawn]'):
                tri = path(n)
                assert n.get('data-spawn') == key and len(tri) == 4 and np.allclose(tri[0], tri[-1])
                points.append(world(tri[:3].mean(axis=0)))
            for n in node.findall('rect[@data-pickup]'):
                assert n.get('data-pickup') == key
                x, y, w, h = (float(n.attrib[k]) for k in ('x', 'y', 'width', 'height'))
                points.append(world([x+w/2, y+h/2]))
            zones.append(dict(id=key, polygon=world(poly), points=points))
        obj[f'{kind}_zones'] = zones
    trees = ids['deepwood-copse'].findall('use[@href="#pine"]')
    trunks = [transform(n) for n in trees]
    obj['deepwood_xy'] = [t['xy'] for t in trunks]
    obj['deepwood_scale'] = [t['scale'] for t in trunks]
    obj['deepwood_color'] = [n.attrib['color'] for n in trees]
    assert all(s > 0 for s in obj['deepwood_scale']) and all(re.fullmatch(r'#[\da-fA-F]{6}', c) for c in obj['deepwood_color'])
    assert [len(obj[k]) for k in ('houses', 'churches', 'sites', 'monster_zones', 'resource_zones', 'deepwood_xy')] == [15, 1, 6, 3, 4, 168]
    assert [len(z['points']) for k in ('monster_zones', 'resource_zones') for z in obj[k]] == [1, 1, 2, 1, 2, 1, 1]
    assert len(fields) == 8 and paths['waterway'][-1] == [357, -10]
    return dict(paths=paths, farmlands=fields), obj


def blight(svg, ids):
    mask = np.zeros(SIZE[::-1])
    rows = np.arange(SIZE[1]) / PIX[1]

    def paint(curves, strength, width=0):
        im = Image.new('L', SIZE)
        draw = ImageDraw.Draw(im)
        for xy in curves:
            p = [tuple(v) for v in np.rint(xy * PIX).astype(int).tolist()]
            if width:
                draw.line(p, fill=1, width=width)
            else:
                assert p[0] == p[-1]
                draw.polygon(p, fill=1)
        np.maximum(mask, np.asarray(im) * np.asarray(strength).reshape(-1, 1), out=mask)

    # The SVG gives colored footprints, not chemical concentrations. Mask levels encode relative strength.
    surfaces = [n for n in ids['afflicted-forest-floor'].findall('path') if not n.get('fill').startswith('url')]
    assert [n.get('fill') for n in surfaces] == ['#b69bb7', '#a47ca4', '#855180', '#a17aa1', '#a17aa1', '#ae91a7']
    for node, (top, bottom) in zip(surfaces, [(0.36, 0.36), (0.7, 0.7), (1, 1), (0.58, 0.36), (0.36, 0.17), (0.18, 0.18)]):
        xy = path(node)
        paint([xy], np.interp(rows, [min(xy[:, 1]), max(xy[:, 1])], [top, bottom]))
    gradient = ids['runoff-ink']
    stops = gradient.findall('stop')
    ys = float(gradient.get('y1')) + (float(gradient.get('y2')) - float(gradient.get('y1'))) * np.array([float(s.get('offset')) for s in stops])
    ink = np.array([sum(bytes.fromhex(s.get('stop-color')[1:])) for s in stops])
    strength = 0.03 + 0.65 * (ink[-1] - ink) / (ink[-1] - ink[0])
    water = svg.find('.//use[@stroke="url(#runoff-ink)"]')
    paint([path(ids['waterway'])], np.interp(rows, ys, strength), round(float(water.attrib['stroke-width']) * PIX[0]))
    deposit = ids['fragment-and-trough'].find('path[@fill="#77476f"]')
    paint(subpaths(deposit.attrib['d']), 0.40)
    out = np.rint(255 * gaussian_filter(mask, 1.5)).astype('uint8')
    def sample(x, y):
        col, row = np.rint([x, y] * PIX).astype(int)
        return int(out[row, col])
    probes = [sample(*p) for p in [(805, 130), (746, 126), (720, 120), (770, 338), (680, 444), (641, 516), (348, 538)]]
    assert probes[0] > probes[1] > probes[2] > 0 and min(probes[3:6]) > 0 and probes[-1] == 0, probes
    return out


def heights(ids):
    samples, original, levels = [], [], []
    for n in ids['terrain-contours'].findall('path[@data-elevation]'):
        z = float(n.attrib['data-elevation'])
        levels.append(z)
        for p in subpaths(n.attrib['d']):
            original.extend((x, y, z) for x, y in p)
            samples.append((*p[0], z))
            for a, b in zip(p, p[1:]):
                count = max(1, ceil(np.linalg.norm(b-a) / 5))
                samples.extend((x, y, z) for x, y in np.linspace(a, b, count + 1)[1:])
    assert sorted(levels) == list(range(7, 70))
    obs = np.unique(samples, axis=0)
    xy, z = obs[:, :2], obs[:, 2]
    assert len(np.unique(xy, axis=0)) == len(xy), 'Conflicting contour samples'
    # Local thin plates also extrapolate outside the convex hull; no nearest/zero-fill seam at the edges.
    interp = RBFInterpolator(xy, z, neighbors=80, smoothing=0.05)
    x, y = np.linspace(0, 1000, 501), np.linspace(0, 650, 326)
    xx, yy = np.meshgrid(x, y)
    patch = interp(np.column_stack((xx.ravel(), yy.ravel()))).reshape(xx.shape)
    surface = RectBivariateSpline(y, x, patch)(np.linspace(0, 650, SIZE[1]), np.linspace(0, 1000, SIZE[0]))
    lo, hi = min(levels), max(levels)
    surface = np.clip(surface, lo, hi)
    assert np.isfinite(surface).all()
    encoded = np.rint((surface-lo) * (65535/(hi-lo))).astype('uint16')
    decoded = encoded.astype(float) * ((hi-lo)/65535) + lo
    inside = ((xy >= 0) & (xy <= SVG_SIZE)).all(axis=1)
    observed = map_coordinates(decoded, (xy[inside] * PIX).T[::-1], order=1)
    error = abs(observed - z[inside])
    dy, dx = np.gradient(decoded, *(0.5 / PIX[::-1]))
    slope = np.hypot(dx, dy)
    edge = np.concatenate([slope[0], slope[-1], slope[:, 0], slope[:, -1]])
    step = max(abs(np.diff(decoded, axis=i)).max() for i in (0, 1))
    bend = max(abs(np.diff(decoded, n=2, axis=i)).max() for i in (0, 1))
    qa = dict(contour_levels=len(levels), source_vertices=len(original), fit_samples=len(xy),
              checked_in_bounds=int(inside.sum()), contour_error_max_m=float(error.max()),
              contour_error_p99_m=float(np.percentile(error, 99)), slope_max_m_per_m=float(slope.max()),
              slope_p99_m_per_m=float(np.percentile(slope, 99)), edge_slope_max_m_per_m=float(edge.max()),
              adjacent_step_max_m=float(step), axis_second_difference_max_m=float(bend))
    assert error.max() < 0.1 and slope.max() < 1.4 and edge.max() < 0.8 and step < 0.7 and bend < 0.18, qa
    return encoded, dict(min_z=lo, max_z=hi, size_px=SIZE, size_m=[500, 325],
        top_left_xy_m=[0, 325], bottom_right_xy_m=[500, 0], pixel_spacing_m=(0.5 / PIX).tolist(), raster_qa=qa)


def check_curves():
    def line(d):
        p, = subpaths(d)
        return p
    c = line('M0 0 C0 4 4 4 4 0')
    q = line('M0 0 Q0 4 4 4')
    assert np.allclose(c[len(c)//2], [2, 3]) and np.allclose(q[len(q)//2], [1, 3])
    assert np.allclose(line('M0 0 c0 4 4 4 4 0 s4 -4 4 0'), line('M0 0 C0 4 4 4 4 0 C4 -4 8 -4 8 0'))
    assert np.allclose(line('M0 0 q2 4 4 0 t4 0'), line('M0 0 Q2 4 4 0 Q6 -4 8 0'))
    assert np.allclose(line('M0 0 C0 4 4 4 4 0 T8 0'), line('M0 0 C0 4 4 4 4 0 Q4 0 8 0'))
    a, b = subpaths('M3 4l1 2 2 1z m5 0v2h-1z')
    assert np.array_equal(a, [[3,4], [4,6], [6,7], [3,4]]) and np.array_equal(b, [[8,4], [8,6], [7,6], [8,4]])


def main():
    check_curves()
    svg = load_map()
    ids = {n.attrib['id']: n for n in svg.iter() if 'id' in n.attrib}
    roads, placements = vectors(svg, ids)
    mask = blight(svg, ids)
    height, meta = heights(ids)
    OUT.mkdir(exist_ok=True)
    for name, image in [('heightmap_16bit.png', height), ('blight_mask.png', mask)]:
        Image.fromarray(image).save(OUT/name)
        with Image.open(OUT/name) as saved:
            assert saved.size == SIZE and np.array_equal(np.asarray(saved), image)
    for name, data in [('terrain_meta', meta), ('roads_water', roads), ('placements', placements)]:
        (OUT/f'{name}.json').write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':')), encoding='utf-8')
    print(json.dumps(meta, indent=2))


if __name__ == '__main__':
    main()
