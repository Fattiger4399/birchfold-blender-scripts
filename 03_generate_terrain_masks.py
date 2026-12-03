"""Stage 3 metric masks. Run with system Python + NumPy/SciPy/Pillow, not Blender.

PNG row 0 = north; first/last pixel centers coincide with world map endpoints.
Road/bed/bank: M=2**(-4*(d/W)**2), W=FWHM in metres; bank covers the core.
Field: signed distance positive inside; smoothstep from -1 m to +1 m.
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import label, map_coordinates

DATA = Path(__file__).resolve().parents[1] / '01_data'
SIZE = (2048, 1332)
X, Y = np.linspace(0, 500, SIZE[0]), np.linspace(0, 325, SIZE[1])
ROAD_WIDTH = {'walklow': 3.2, 'walkhigh': 2.6, 'walkspur': 2.2}


def window(points, pad):
    lo, hi = points.min(axis=0) - pad, points.max(axis=0) + pad
    cols = slice(X.searchsorted(lo[0]), X.searchsorted(hi[0], side='right'))
    rows = slice(Y.searchsorted(lo[1]), Y.searchsorted(hi[1], side='right'))
    return (rows, cols), X[None, cols], Y[rows, None]


def project(x, y, a, b):
    dx, dy = b - a
    t = np.clip(((x-a[0])*dx + (y-a[1])*dy) / (dx*dx + dy*dy), 0, 1)
    return (x-a[0]-t*dx)**2 + (y-a[1]-t*dy)**2, t


def centerline(points, max_width):
    """Squared distance and chainage of the nearest projected point on the metric polyline."""
    d2 = np.full(SIZE[::-1], np.inf)
    chain = np.zeros_like(d2)
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    assert np.isfinite(points).all() and np.all(lengths > 0)
    s = 0.0
    for i, length in enumerate(lengths):
        segment = points[i:i+2]
        # Beyond 1.5 FWHM even the broadest Gaussian rounds to zero in 8 bits.
        cut, x, y = window(segment, 1.5 * max_width)
        dist2, t = project(x, y, *segment)
        closer = dist2 < d2[cut]
        np.copyto(chain[cut], s + t*length, where=closer)
        np.minimum(d2[cut], dist2, out=d2[cut])
        s += length
    return d2, chain


def bed_width(s):
    return 4.25 + .75*np.sin(s/16 + .7*np.sin(s/37) - 1.1)


def gaussian(d2, width):
    return np.rint(255*np.exp2(-4*d2/width**2)).astype(np.uint8)


def farms(polygons):
    result = np.zeros(SIZE[::-1], np.uint8)
    for p in polygons:
        assert len(p) >= 3 and np.isfinite(p).all()
        cut, x, y = window(p, 1.)
        inside = np.zeros(result[cut].shape, bool)
        d2 = np.full(inside.shape, np.inf)
        for a, b in zip(p, np.roll(p, -1, axis=0)):
            assert np.any(a != b)
            np.minimum(d2, project(x, y, a, b)[0], out=d2)
            if b[1] != a[1]:
                inside ^= ((a[1] > y) != (b[1] > y)) & (x < a[0]+(y-a[1])*(b[0]-a[0])/(b[1]-a[1]))
        t = np.clip(.5 + .5*np.where(inside, 1., -1.)*np.sqrt(d2), 0, 1)
        np.maximum(result[cut], np.rint(255*t*t*(3-2*t)).astype(np.uint8), out=result[cut])
    return result


def sample(image, xy):
    """Bilinearly sample a north-first PNG in world metres (linear 0..255)."""
    x, y = np.atleast_2d(xy).T
    return map_coordinates(image, [(325-y)*(SIZE[1]-1)/325, x*(SIZE[0]-1)/500],
                           order=1, output=float)


def check_width(image, path, at, width):
    a, b = path[at:at+2]
    normal = (b-a)[::-1] * [-1, 1] / np.linalg.norm(b-a)
    r = np.linspace(0, width, 201)
    crossings = []
    for side in (-1, 1):
        profile = sample(image, (a+b)/2 + side*r[:, None]*normal)
        assert profile[0] >= 248
        i = np.flatnonzero(profile < 127.5)[0]
        crossings.append(np.interp(127.5, profile[i-1:i+1][::-1], r[i-1:i+1][::-1]))
    assert abs(sum(crossings)-width) < .10, (crossings, width)
    return round(float(sum(crossings)), 3)


def main():
    def read(name):
        return json.loads((DATA / f'{name}.json').read_text(encoding='utf-8'))

    meta, vectors, placements = map(read, ['terrain_meta', 'roads_water', 'placements'])
    assert meta['top_left_xy_m'] == [0, 325] and meta['bottom_right_xy_m'] == [500, 0]
    assert meta['size_m'] == [500, 325] and len(vectors['farmlands']) == 8
    paths = {k: np.array(p) for k, p in vectors['paths'].items()}
    assert set(paths) == set(ROAD_WIDTH) | {'waterway'}
    road = np.zeros(SIZE[::-1], np.uint8)
    for name, w in ROAD_WIDTH.items():
        np.maximum(road, gaussian(centerline(paths[name], w)[0], w), out=road)
    water = paths['waterway']
    assert np.array_equal(water[[0, -1]], [[407.5, 262.5], [357., -10.]])
    d2, s = centerline(water, 10.)
    w = bed_width(s)
    polygons = [np.array(p) for p in vectors['farmlands']]
    masks = dict(road_mask=road, stream_bed_mask=gaussian(d2, w),
                 stream_bank_mask=gaussian(d2, 2*w), farmland_mask=farms(polygons))
    for name, south_first in masks.items():
        filename = DATA / f'{name}.png'
        Image.fromarray(south_first[::-1]).save(filename)
        with Image.open(filename) as image:
            assert image.size == SIZE and image.mode == 'L' and image.format == 'PNG'
            masks[name] = np.array(image)
        assert np.array_equal(masks[name], south_first[::-1])

    road, bed, bank, field = (masks[k] for k in ('road_mask', 'stream_bed_mask', 'stream_bank_mask', 'farmland_mask'))
    sites = placements['sites']
    assert [p['id'] for p in sites] == ['01', '02', '03', '04', '05', '06']
    assert sample(road, [p['xy'] for p in sites]).min() >= 248
    outlet_x = np.interp(0., water[::-1, 1], water[::-1, 0])
    assert min(sample(bed, [water[0], [outlet_x, 0.]])) >= 250
    assert sample(bed, [407.5, 62.5])[0] == 0 and np.all(bank >= bed)
    components, count = label(field >= 128)
    centroids = [p.mean(axis=0) for p in polygons]
    assert count == 8 and set(sample(components, centroids)) == set(range(1, 9))
    assert sample(field, centroids).min() == 255 and sample(field, [[50, 245]])[0] == 0
    for p in polygons:
        assert abs(sample(field, (p[0]+p[1])/2)[0] - 127.5) < 3
    widths = {k: check_width(road, paths[k], len(paths[k])//3, width) for k, width in ROAD_WIDTH.items()}
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(water, axis=0), axis=1))]
    for i in (50, 230, 320, 460, 550):
        width = bed_width((arc[i]+arc[i+1])/2)
        widths[f'water_segment_{i}_bed/bank'] = [check_width(im, water, i, width*m) for im, m in ((bed, 1), (bank, 2))]
    print('Saved four 2048x1332 L PNGs; detected 8 fields; FWHM measured from PNGs (m):', widths)


if __name__ == '__main__':
    main()
