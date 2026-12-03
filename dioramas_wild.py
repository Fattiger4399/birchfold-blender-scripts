"""Local, linked set dressing for Birchfold's seep, spring and churchyard."""
from math import atan, atan2, cos, degrees, hypot, radians, sin
from random import Random

import bpy
import numpy as np

from stage4_site import ground, put


def _water_frames(sites):
    water = bpy.context.scene.objects['Stream_Water']
    coords = np.empty(3 * len(water.data.vertices), dtype='f')
    water.data.vertices.foreach_get('co', coords)
    # Stage 3 stores five surveyed vertices per transect, left bank through right bank.
    rows = coords.reshape(-1, 5, 3).astype(float)
    center = rows[:, 2, :2]
    chain = np.r_[0., np.cumsum(np.linalg.norm(np.diff(center, axis=0), axis=1))]
    assert np.all(np.diff(chain) > 0), 'Stream_Water has lost its downstream station order'
    origins = {'04': chain[np.argmin(np.linalg.norm(center - sites['04'], axis=1))],
               '05': water['source_05_flow_m']}

    def frame(site, d, r):
        distance = origins[site] + d
        if not 0 <= distance < chain[-1]:
            raise ValueError(f'{site} transect outside the stream: {distance}')
        i = np.searchsorted(chain, distance, side='right') - 1
        row = rows[i] + (rows[i+1]-rows[i]) * ((distance-chain[i]) / (chain[i+1]-chain[i]))
        x, y, z = row[2]
        nx, ny = row[0, :2] - row[4, :2]
        length = hypot(nx, ny)
        return x+r*nx/length, y+r*ny/length, z, degrees(atan2(ny, nx))
    return frame


def _grade(x, y, yaw, radius):
    a = radians(yaw); u, v = cos(a)*radius, sin(a)*radius
    along = (ground(x+u, y+v)-ground(x-u, y-v))/(2*radius)
    cross = (ground(x-v, y+u)-ground(x+v, y-u))/(2*radius)
    pitch = -atan(along)
    return degrees(atan(cross*cos(pitch))), degrees(pitch)


def _stream(site, col, frame):
    rng = Random(4071 if site == '04' else 5109)
    count = 0

    def place(asset, label, x, y, **kwargs):
        nonlocal count
        count += 1
        return put(col, 'Asset_'+asset, f'{site} | {label} {count:02}', float(x), float(y), **kwargs)

    def stone(d, r, kind, scale, angle, sink=.09, label='Bank stone'):
        x, y, _, bearing = frame(site, d, r)
        yaw = bearing + angle
        tilt = _grade(x, y, yaw, min(.77, .44*scale[0]))
        return place('Wet_Boulder_'+kind, label, x, y, yaw=yaw, tilt=tilt, scale=scale, sink=min(.14,sink))

    def pockets(asset, centers, size):
        for d, r, number in centers:
            for _ in range(number):
                x, y, _, across = frame(site, d+rng.uniform(-.83,.83), r+rng.uniform(-.48,.48))
                yaw = across + (rng.uniform(54,123) if asset == 'Stream_Pebbles' else rng.uniform(0,360))
                scale = rng.uniform(*size)
                tilt = _grade(x, y, yaw, .20*scale) if asset == 'Stream_Pebbles' else (0,0)
                place(asset, asset.replace('_',' '), x, y, scale=scale, yaw=yaw, tilt=tilt,
                      sink=.016 if asset == 'Stream_Pebbles' else .032)

    if site == '04':
        # Two buried till shoulders carry the fallen gneiss tongue; the thalweg stays open under it.
        bearings = [stone(-.19, -1.60, 'B', (1.28,.96,.96), -21, .14, 'West bearing'),
                    stone(.34, 1.55, 'B', (1.08,1.04,.82), 26, .12, 'East bearing')]
        x, y, level, yaw = frame(site, 0, -.12)
        lid = place('Wet_Boulder_A', 'Underflow cap', x, y, yaw=yaw-13, scale=(2.27,1.24,.80),
                    tilt=(4,-3), lift=level+.17-ground(x,y))
        lid['bearing_objects'] = ';'.join(obj.name for obj in bearings)
        rocks = [(-8.9,1.8,'B',1.04),(-7.8,2.7,'A',.85),(-6.9,-2.0,'B',1.26),
                 (-6.1,-2.9,'A',1.38),(-5.3,-1.5,'B',.68),(-4.7,1.4,'A',.83),
                 (-3.8,-2.2,'B',.64),(-3.0,2.6,'A',1.57),(-2.4,1.64,'B',1.19),
                 (-1.8,-2.62,'A',1.49),(-1.3,-1.08,'B',.93),(-.9,3.28,'B',1.40),
                 (.75,-2.26,'A',1.32),(1.25,2.13,'A',1.21),(1.78,-1.68,'B',.71),
                 (2.40,3.30,'B',.84),(3.08,1.62,'A',.83),(3.9,-2.6,'B',.68),
                 (4.64,-1.74,'A',.74),(5.9,2.2,'B',1.12),(6.71,3.15,'A',.98),
                 (7.91,-2.4,'B',1.17),(8.82,-1.72,'A',.60)]
        sedges = [(-8.2,2.18,4),(-7.1,-2.64,4),(-5.55,2.18,6),(-3.7,-2.12,7),
                  (-1.8,2.94,5),(.68,-3.3,6),(2.85,-2.18,8),(4.68,2.32,6),
                  (5.6,-2.35,6),(7.82,2.95,4)]
        gravel = [(-8.1,-1.94,3),(-5.5,2.22,3),(-2.70,-2.46,4),(-.80,2.11,3),
                  (2.4,-2.38,4),(4.65,2.38,4),(6.77,-2.45,3)]
        trees = [(-9.5,-4.8,'C',.96),(-8.6,3.84,'B',.98),(-5.6,-7.4,'A',.91),
                 (-1.8,5.87,'C',.87),(5.86,-8.5,'B',.94)]
        eye = frame(site, 6.4, -4.15)[:2]
        tx, ty, level, _ = frame(site, -.42, .02)
        camera = (eye,(tx,ty,level+.62-ground(tx,ty)),39)
    else:
        # The intergrown crystal brings its own split host. Hide its round outer base below water.
        x, y, level, _ = frame(site, 1.70, -1.58)
        shard = place('Blight_Crystal', 'Embedded shard', x, y, yaw=-25, scale=1.81, sink=.088, tilt=(-4,13))
        wet, surface, _, _ = bpy.context.scene.objects['Stream_Water'].ray_cast((x,y,level+2), (0,0,-1))
        depth = surface.z-shard.location.z
        assert wet and .35 < depth < .82, f'Crystal no longer straddles the spring waterline: {depth:.2f} m'
        shard['waterline_above_datum_m'] = depth
        stone(1.38,-2.28,'A',(1.13,.74,.67),78,.14,'Fractured host ledge')
        stone(.23,-2.25,'A',(1.61,.91,.78),64,.14,'West bedding')
        stone(-1.63,-2.44,'A',(1.45,1.03,.91),110,.14,'West bedding')
        stone(2.41,-1.95,'B',(.64,.73,.54),-17,.11,'Fracture toe')
        rocks = [(-6.94,-1.32,'B',.82),(-6.6,1.84,'A',1.33),(-5.42,2.25,'B',1.0),
                 (-4.84,-2.36,'A',1.22),(-4.30,-2.08,'B',1.01),(-3.72,2.15,'A',1.40),
                 (-2.33,1.84,'B',.77),(-2.9,-2.0,'B',.91),(-1.1,2.02,'A',1.48),
                 (-.50,2.74,'B',1.18),(.62,1.92,'B',.75),(1.61,2.12,'A',1.45),
                 (2.95,2.27,'B',.88),(3.88,3.23,'A',1.37),(4.82,2.06,'B',.91),
                 (5.85,-2.20,'A',.60),(6.6,2.56,'A',.84),(8.25,2.22,'B',.77)]
        sedges = [(-5.75,-2.25,5),(-4.80,2.74,4),(-2.3,-2.68,5),(-.60,2.48,5),
                  (2.18,-2.35,3),(3.73,2.82,5),(6.96,-2.78,4)]
        gravel = [(-5.4,1.9,3),(-3.2,-2.16,3),(-.9,2.08,3),(2.34,-2.18,4),(4.98,2.30,3)]
        trees = [(-7.06,3.76,'C',1.03),(-6.73,-3.65,'A',.95),(-4.33,-6.16,'C',.91),
                 (-2.97,6.21,'B',.86),(-.12,-7.24,'B',1.06),(3.91,6.48,'C',.91),
                 (7.72,-7.91,'A',.81)]
        eye = (x-2.69,y-4.36)
        tx, ty, level, _ = frame(site, 1.57, -.76)
        camera = (eye,(tx,ty,level+.53-ground(tx,ty)),41)

    for d,r,kind,size in rocks:
        stone(d,r,kind,(size*rng.uniform(.97,1.23),size*rng.uniform(.76,1.08),size*rng.uniform(.74,1.02)),
              rng.uniform(-74,108), .10*size)
    pockets('Stream_Pebbles', gravel, (.95,1.86))
    pockets('Curled_Sedge', sedges, (.96,1.75))
    pockets('Forest_Grass', [(d,r+(1.30 if r>0 else -1.30),2) for d,r,_ in sedges[::2]], (.87,1.43))
    for d,r,variant,size in trees:
        x, y, _, _ = frame(site,d,r)
        kind = 'Spruce_Healthy_' if site == '04' else 'Spruce_Blighted_'
        place(kind+variant, kind+variant, x, y, yaw=rng.randrange(360), scale=size, sink=.095)
    return camera


def _yard(col, church):
    cx, cy = church['xy']
    rng = Random(6026)
    def plant(asset, label, x,y, **props):
        return put(col,'Asset_'+asset,'06 | '+label,cx+x,cy+y,**props)

    # Follow the church's actual west stair and south footing, leaving a gate on each side.
    runs = [((-13.56,-2.36),(-13.84,-10.96),3),((-13.24,7.98),(-13.56,2.51),2),
            ((-13.84,-10.96),(-7.73,-11.31),2),((-7.73,-11.31),(-4.68,-11.12),1),
            ((-2.77,-11.11),(6.25,-10.98),3)]
    index=0
    for (ax,ay),(bx,by),bays in runs:
        dx,dy=(bx-ax)/bays,(by-ay)/bays; width=hypot(dx,dy); yaw=degrees(atan2(dy,dx))
        for j in range(bays):
            x,y=ax+j*dx,ay+j*dy
            dz=ground(cx+x+dx,cy+y+dy)-ground(cx+x,cy+y); index+=1
            plant('Stone_Wall_Seg',f'Kirkyard wall {index:02}',x+dx/2,y+dy/2,yaw=yaw,
                  tilt=(0,-degrees(atan2(dz,width))),scale=(hypot(width,dz)/3,.92,.70),sink=.11)

    graves = [(-11.50,-5.55,'B',.88,-128),(-9.83,-7.45,'A',.93,-117),
              (-4.75,-7.04,'B',.80,-116),(-2.71,-9.32,'A',.86,-102),
              (-.59,-6.87,'A',.93,-110),(1.14,-8.32,'B',.81,-98),(4.30,-9.21,'A',.87,-119)]
    for j,(x,y,kind,size,yaw) in enumerate(graves,1):
        plant('Gravestone_'+kind,f'Inscribed stone {kind} {j}',x,y,yaw=yaw,scale=size,sink=.07,
              tilt=(rng.uniform(-3.0,3.0),rng.choice((-1,1))*rng.uniform(2.1,4.6)))
        for k in range(3 if j in (1,2,6) else 2):
            plant('Forest_Grass',f'Sward at foot {j}.{k}',x+rng.uniform(-.7,.7),y+rng.uniform(-.59,.59),
                  yaw=rng.randrange(360),scale=rng.uniform(.77,1.43),sink=.029)
    for j,(x,y) in enumerate([(-14.14,-2.85),(-14.26,-5.40),(-14.49,-8.74),(-10.81,-11.65)]):
        plant('Stream_Pebbles',f'Wall-foot spalls {j}',x,y,yaw=76,scale=1.46,sink=.022,
              tilt=_grade(cx+x,cy+y,76,.31))
        for k in range(3):
            plant('Forest_Grass',f'Wall-foot tuft {j}.{k}',x+rng.uniform(-.32,.26),y+rng.uniform(-.55,.55),
                  yaw=rng.randrange(360),scale=rng.uniform(1.10,1.70),sink=.035)
    # The downhill birch frames the village from the right; neither eastern corridor is planted.
    for j,(x,y,kind,scale) in enumerate([(11.0,2.0,'B',.83),(-15.6,6.62,'A',.86),
                                         (9.0,-10.0,'C',.86)],1):
        plant('Birch_Autumn_'+kind,f'Autumn birch {j}',x,y,yaw=rng.randrange(360),scale=scale,sink=.10)
    return ((cx-17.20,cy-1.35),(cx+3.35,cy-9.35,4.82),24)


def dress(pois, sites, placements):
    """Dress 04–06 in their owning collections; return eye, target (terrain offset), lens."""
    frame = _water_frames(sites)
    cameras = {site:_stream(site,pois[site],frame) for site in ('04','05')}
    cameras['06'] = _yard(pois['06'],placements['churches'][0])
    return cameras
