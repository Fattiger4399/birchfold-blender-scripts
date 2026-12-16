"""Village POIs on the surveyed map. Cameras are (eye XY, target XY + AGL, focal mm)."""
from math import atan2, cos, degrees, radians, sin
from pathlib import Path

import bpy
from mathutils import Vector

from stage4_site import ground, put


def offset(xy, dx, dy, yaw=0):
    a = radians(yaw)
    return xy[0]+dx*cos(a)-dy*sin(a), xy[1]+dx*sin(a)+dy*cos(a)


def local(building, x, y, z=0):
    return building.matrix_world @ (Vector((x, y, z))-building.instance_collection.instance_offset)


def bearing(a, b):
    return degrees(atan2(b[1]-a[1], b[0]-a[0]))


def dress(pois, sites, placements):
    zones = {z['id']: z for z in placements['resource_zones']}
    bpy.context.view_layer.update()
    barn, shed = (bpy.data.objects[name] for name in ('house_13', 'house_15'))
    assert (barn.instance_collection.name, shed.instance_collection.name) == ('Asset_Farmhouse_B', 'Asset_Hay_Shed')
    lib = Path(__file__).resolve().parents[1]/'02_assets/props'/'props_narrative.blend'
    parts = ('Handcart', 'Split firewood', 'Grain sacks', 'Pine crate', 'Tin lantern')
    with bpy.data.libraries.load(str(lib), link=True, relative=True) as (src, dst):
        assert set(parts) <= set(src.objects)
        dst.objects = list(parts)
    meshes = {o.name: o.data for o in dst.objects}

    def part(col, kind, name, xy, yaw, *, lift=0, scale=1):
        # The five stock meshes have independent sole-centred origins; ignore the kit display offsets.
        z = ground(*xy)
        obj = bpy.data.objects.new(name, meshes[kind]); col.objects.link(obj)
        obj.location = (*xy, z+lift); obj.rotation_euler.z = radians(yaw); obj.scale = (scale,)*3
        obj['ground_z'], obj['sink'], obj['lift'] = z, 0.0, lift
        obj['source_asset'], obj['source_part'] = 'Asset_Village_Clutter', kind
        if 'stage4_collection_owner' in col: obj['stage4_collection_owner'] = col['stage4_collection_owner']
        return obj

    def prop(col, asset, name, xy, **kw):
        return put(col, 'Asset_'+asset, name, *xy, **kw)

    def details(station, xy, rows):
        # Authored contact accents at a few posts/steps only; no field or forest scattering here.
        for i, (asset, dx, dy, yaw, scale) in enumerate(rows, 1):
            prop(pois[station], asset, f'POI{station}_{asset}_{i:02}', offset(xy, dx, dy), yaw=yaw, scale=scale)

    yard = pois['01']; basket_xy, = zones['R1']['points']
    # The R1 marker is not the POI centre. Raise the clean linen out of the mud on a real box lid.
    crate = part(yard, 'Pine crate', 'POI01_R1_Pine_crate', basket_xy, 10)
    box_top = max(v.co.z for v in crate.data.vertices)
    basket = prop(yard, 'Supply_Basket', 'POI01_R1_Supply_Basket', basket_xy, yaw=10, lift=box_top)
    basket['support_object'] = crate.name
    for kind, dx, dy, yaw in [('Handcart',1.07,1.57,-24), ('Grain sacks',-.75,.36,21),
                              ('Split firewood',-1.12,1.44,8), ('Split firewood',-1.99,1.29,-9)]:
        part(yard, kind, 'POI01_R1_'+kind.replace(' ','_'), offset(basket_xy, dx, dy), yaw)
    lamp_xy = offset(basket_xy, .96, -.38)
    stand = part(yard, 'Pine crate', 'POI01_R1_Lamp_stand', lamp_xy, -23, scale=.80)
    lamp = part(yard, 'Tin lantern', 'POI01_R1_Tin_lantern', lamp_xy, -12, lift=box_top*stand.scale.z)
    lamp['support_object'] = stand.name
    # Three work bays along the lane, staggered so the gap between roofs stays open uphill.
    core = sites['01']
    for i, (kind, dx, dy, yaw) in enumerate([
        ('Split firewood',-8.9,-5.9,8),('Pine crate',-7.9,-5.5,-14),('Grain sacks',-7.65,-4.78,9),
        ('Handcart',-2.4,-3.9,-26),('Pine crate',-3.7,-3.1,6),('Grain sacks',-4.3,-2.8,37),
        ('Split firewood',1.8,4.7,-7),('Split firewood',2.78,4.55,12),('Pine crate',3.71,4.41,-9),
        ('Grain sacks',3.41,3.75,30),('Grain sacks',-1.4,5.4,-33)],1):
        part(yard, kind, f'POI01_Workbay_{i:02}_{kind}', offset(core, dx, dy), yaw)
    for i, (dx,dy,a) in enumerate([(-8.1,-6.9,11),(-5.15,-6.33,11),(.9,5.7,-4),(3.89,5.49,-4)],1):
        prop(yard,'Wood_Fence_Intact',f'POI01_Hitching_rail_{i}',offset(core, dx, dy),yaw=a)
    details('01', core, [('Forest_Grass',-10.1,-7.4,44,.78),('Forest_Grass',-8.3,-6.85,15,.92),
                         ('Forest_Grass',-4.8,-6.5,130,1),('Forest_Grass',1.3,5.53,17,1.2),
                         ('Forest_Grass',4.77,5.51,-21,1.35),('Stream_Pebbles',-9.8,-4.6,75,1.14),
                         ('Stream_Pebbles',-1.9,-3,38,1.42),('Stream_Pebbles',4,3.65,-16,1.7),
                         ('Forest_Grass',-13.63,-8.10,50,.79),('Forest_Grass',-13.28,-6.95,14,.64),
                         ('Forest_Grass',-12.93,-8.29,-41,.58),('Stream_Pebbles',-12.76,-8.55,34,.63)])

    pen = pois['02']; barn_yaw = degrees(barn.rotation_euler.z)
    def by_barn(x, y): return tuple(local(barn, x, y)[:2])
    barrel_xy = by_barn(-5.95,3.90); trough_xy = by_barn(-5.75,5.65)
    barrel = prop(pen,'Rain_Barrel','POI02_Eave_Rain_Barrel',barrel_xy, yaw=barn_yaw+13)
    barrel['eave_owner'] = barn.name
    # In the source mesh the raised, upstream end of the half-log feeder lies +(.29,1.148) from its lip.
    spout_yaw = bearing(trough_xy,sites['03'])-degrees(atan2(1.148,.29))
    trough = prop(pen,'Blighted_Trough','POI02_Feed_Blighted_Trough',trough_xy,yaw=spout_yaw)
    trough['upstream_toward'] = 'POI03_Fork_Pasture_Gate'
    # A stockyard runs from the actual barn eave up to the surveyed pin. Two snapped bays by the cattle run.
    for i, (lx,ly,a,broken) in enumerate([
        (3.9,6.2,90,False),(3.9,9.2,90,False),(3.9,12.2,90,True),(3.9,15.2,90,False),
        (3.9,18.2,90,False),(2.4,19.7,0,False),(-.6,19.7,0,True),(-3.6,19.7,0,False),
        (-8.8,9.3,90,True),(-8.8,12.3,90,False)],1):
        kind = 'Wood_Fence_'+('Broken' if broken else 'Intact')
        prop(pen,kind,f'POI02_{kind}_{i:02}',by_barn(lx,ly),yaw=barn_yaw+a,scale=barn.scale.x)
    for i,(asset,lx,ly,a,s) in enumerate([
        ('Stream_Pebbles',-5.90,4.17,15,1.15),('Stream_Pebbles',-5.08,4.93,-65,1.23),
        ('Stream_Pebbles',-6.75,6.45,-2,1.5),('Forest_Grass',-5.76,3.73,13,.75),
        ('Forest_Grass',-6.55,4.10,-69,1.1),('Forest_Grass',-7.22,5.19,-4,.78),
        ('Forest_Grass',-7.48,6.55,18,1.25),('Forest_Grass',-8.57,8.56,47,1.4),
        ('Fern_Cluster',-8.67,10.3,61,.77),('Forest_Grass',4.16,7.65,-22,1.2),
        ('Birch_Autumn_B',-7.50,16.5,220,.64)],1):
        prop(pen,asset,f'POI02_Yard_{i:02}_{asset}',by_barn(lx,ly),yaw=a,scale=s)

    fork=sites['03']; edge=pois['03']; angle=44
    origin=offset(fork,0,-1.55,angle)
    gate=prop(edge,'Pasture_Gate','POI03_Fork_Pasture_Gate',origin,yaw=angle,sink=.11)
    for i,u in enumerate((-9.70,-6.70,-3.70,3.70,6.70),1):
        xy=offset(origin,u,.664,angle)
        dz=ground(*offset(xy,1.5,0,angle))-ground(*offset(xy,-1.5,0,angle))
        prop(edge,'Stone_Wall_Seg',f'POI03_Stone_Wall_{i}',xy,yaw=angle,tilt=(0,-degrees(atan2(dz,3))),sink=.11)
    assert len(zones['R2']['points'])==2
    for i,xy in enumerate(zones['R2']['points'],1):
        prop(edge,'Hemostasis_Herb',f'POI03_R2_Hemostasis_Herb_{i}',xy,yaw=73*i,scale=1.08)
    details('03',fork,[('Wet_Boulder_A',4.3,4.65,63,.67),('Wet_Boulder_B',5.3,5.05,98,.56),
                       ('Wet_Boulder_B',8.1,6.1,-41,.41),('Stream_Pebbles',6.55,5.56,21,1.65),
                       ('Stream_Pebbles',3.5,4.06,-62,1.42),('Forest_Grass',3.82,4.44,46,1.37),
                       ('Forest_Grass',5.7,5.61,-81,1.45),('Forest_Grass',6,5,109,1.09),
                       ('Forest_Grass',8.9,6.63,22,1.33),('Fern_Cluster',3.36,4.84,19,.78),
                       ('Forest_Grass',-2.88,-3.56,6,1.26),('Fern_Cluster',-4.4,-4.5,48,.87),
                       ('Forest_Grass',-5,-3.48,79,1.28),('Birch_Autumn_A',-6.2,-2,28,.90),
                       ('Birch_Autumn_C',3.7,8.51,94,.74),('Birch_Autumn_B',8.4,8.7,-37,.90),
                       ('Wet_Boulder_A',3.53,.12,38,.52),('Wet_Boulder_B',4.07,.63,73,.29),
                       ('Stream_Pebbles',3.10,-.41,48,1.16),('Forest_Grass',3.72,.57,34,1.16),
                       ('Forest_Grass',4.49,.87,87,1.33),('Fern_Cluster',-1.14,-3.62,11,.61),
                       ('Forest_Grass',-.78,-3.50,97,.74)])

    # Marker R3 lies beyond the shed wall. Use the nearest unobstructed interior peg on its east truss.
    peg=shed.instance_collection.objects['Truss · drawbore pegs']
    corners=[peg.matrix_world @ v.co for v in peg.data.vertices]
    corners=[v for v in corners if abs(v.x-3.651)<.05 and abs(v.y+1.54)<.05]
    assert len(corners)==8, 'Missing surveyed R3 peg on the east truss'
    v=sum(corners,Vector())/len(corners)
    support=local(shed,v.x,v.y,max(p.z for p in corners)); attachment=tuple(support.xy)
    z=ground(*attachment); lift=support.z+.012-z
    assert lift>1.7, 'Shed tie buried in terrain'
    ration=prop(edge,'Travel_Rations','POI03_R3_Travel_Rations',attachment,yaw=degrees(shed.rotation_euler.z)-90,lift=lift)
    ration['support_object'],ration['support_member'],ration['support_z']=shed.name,peg.name,support.z
    ration['source_marker_xy']=zones['R3']['points'][0]

    eye2=by_barn(-7.09,3.79); target2=by_barn(-5.75,4.60)
    return {'01':(offset(basket_xy,1.60,-3.05),(*offset(basket_xy,-.78,2.05),1.50),30),
            '02':(eye2,(*target2,.76),21),'03':(offset(fork,4.8,-3.9),(*fork,1.22),25),
            'R3':(tuple(local(shed,1.18,-2.61).xy),(*attachment,lift-.36),34)}
