"""Reopen the surveyed master; measure linked geometry and supports, never save a scene."""
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import permutations
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0,str(Path(__file__).resolve().parent))
from asset_library_paths import library_paths
from qa_stage1 import CHECKS, check, run, png, xyz

ROOT=Path(__file__).resolve().parents[1];MASTER=ROOT/'04_master/birchfold_master.blend';OUT=ROOT/'renders/stage_4'
DIORAMAS=ROOT/'03_dioramas'
VIEWS=('01_dioramas_01_to_03','02_dioramas_04_to_06','03_village_tactical_45')
FARMS={'Asset_Farmhouse_'+v for v in 'ABC'};SHED='Asset_Hay_Shed';CHURCH='Asset_Wooden_Church';WALL='Asset_Stone_Wall_Seg'


def asset(o): return o.instance_collection.name if o.instance_collection else o.data.name if o.type=='MESH' else ''


def survey(scene):
    land=scene.objects['Terrain_Surface'];probe=bpy.data.scenes.new('QA · terrain only');probe.collection.objects.link(land)
    with bpy.context.temp_override(scene=probe,view_layer=probe.view_layers[0]): graph=bpy.context.evaluated_depsgraph_get()
    def height(x,y):
        hit,p,_,_,obj,_=probe.ray_cast(graph,(x,y,250),(0,0,-1))
        if not hit or obj.original!=land: raise ValueError(f'No terrain at ({x:.3f}, {y:.3f})')
        return p.z
    return probe,height


def instances():
    pieces=defaultdict(list)
    for i in bpy.context.evaluated_depsgraph_get().object_instances:
        if i.object.type=='MESH': pieces[(i.parent if i.is_instance else i.object).original].append((i.object.original,i.matrix_world.copy()))
    return pieces


def points(parts):
    rows=[];graph=bpy.context.evaluated_depsgraph_get()
    for mesh,m in parts:
        a=np.asarray(m,dtype=float);rows.append(xyz(mesh.evaluated_get(graph))@a[:3,:3].T+a[:3,3])
    if not rows: raise ValueError('No evaluated mesh instances')
    return np.concatenate(rows)


def cast(parts,start,end):
    # Cast against only the actual supporting instance, with its evaluated world transform.
    a,b=Vector(start),Vector(end);hits=[]
    for mesh,m in parts:
        inv=m.inverted();d=inv@b-inv@a
        yes,p,_,_=mesh.ray_cast(inv@a,d.normalized(),distance=d.length)
        if yes: hits.append(((m@p-a).length,(m@p).z,mesh.name))
    return min(hits) if hits else None


def footing(parts,ground):
    p=points(parts);z=p[:,2].min();base=p[p[:,2]<z+.055];q=base[:,:2]-base[:,:2].mean(0)
    ends=base[np.unique([np.argmax(q@d) for d in ((1,1),(-1,1),(-1,-1),(1,-1))])]
    return [float(h-ground(x,y)) for x,y,h in ends]


def library_ok(data):
    lib=data.library if data else None
    if not lib or data.is_missing:return False
    p=Path(bpy.path.abspath(lib.filepath,library=lib.parent)).resolve()
    return p in library_paths('ch01') and p.is_file()


def provenance(physical,pieces):
    bad=[];files=Counter()
    for o in physical:
        src=o.instance_collection if o.instance_type=='COLLECTION' else o.data
        if not library_ok(src) or not pieces[o] or o.hide_render or any(not library_ok(mesh.original.data) for mesh,_ in pieces[o]):bad.append(o.name)
        if src and src.library:files[Path(src.library.filepath).name]+=1
    check('links/assets',bool(physical) and not bad,instances_or_linked_meshes=len(physical),libraries=dict(files),invalid_or_invisible=bad)


def building(scene,row,physical,pieces,ground):
    name=row['id'];o=scene.objects[name];tag=asset(o);w=np.asarray(o.matrix_world,dtype=float);x,y,z=w[:3,3];dz=float(z-ground(x,y))
    a=math.radians(row['rotation_deg']);c=math.cos(a);s=math.sin(a);basis=np.array([[c,-s,0],[s,c,0],[0,0,1]])*row['scale']
    footing_parts=[p for p in pieces[o] if p[0].name.startswith(('Hall · dry-laid','Foundation · buried stone raft'))]
    corners=footing(footing_parts,ground)
    trims=[v for v in physical if v.get('building_id')==name];names={asset(v) for v in trims}
    near=[math.hypot(v.matrix_world.translation.x-x,v.matrix_world.translation.y-y) for v in trims]
    attached=(bool(names&{'Asset_Forest_Grass','Asset_Fern_Cluster'}) and 'Asset_Stream_Pebbles' in names and bool(names&{'Asset_Village_Clutter','Asset_Rain_Barrel'}) and max(near)<14*row['scale'])
    ok=(o.instance_type=='COLLECTION' and tag in ({CHURCH} if name=='church_01' else {SHED} if name=='house_15' else FARMS)
        and math.dist((x,y),row['xy'])<.005 and np.allclose(w[:3,:3],basis,atol=.0001) and -.15<dz<=-.099 and max(corners)<.01 and attached)
    check('buildings/'+name,ok,asset=tag,xyz_m=[x,y,z],expected_xy=row['xy'],yaw_deg=row['rotation_deg'],scale=row['scale'],basis_max_error=float(abs(w[:3,:3]-basis).max()),grade_delta_m=dz,real_foundation_base_minus_terrain_m=corners,wall_foot_assets=sorted(names),max_trim_radius_m=max(near,default=None))


def contact(child,support,top=False):
    p=points(child);z=(p[:,2].max() if top else p[:,2].min());end=p[abs(p[:,2]-z)<.012];xs=np.vstack((end.mean(0),end[::max(1,len(end)//12)]));hits=[]
    for x,y,h in xs:
        for s in (-1,1):
            hit=cast(support,(x,y,h+.149*s),(x,y,h-.149*s))
            if hit:hits.append((abs(hit[1]-h),hit[2],hit[1]))
    if not hits:raise ValueError('No support surface within 0.15 m of the actual mesh contact')
    return min(hits)


def relative_height(o,ground):
    x,y,z=o.matrix_world.translation;return z-ground(x,y)


def ground_art(objs,pieces,ground,exceptions):
    rows={};bad=[]
    for o in objs:
        if o in exceptions:continue
        delta=relative_height(o,ground);gaps=footing(pieces[o],ground);tag=asset(o)
        ok=abs(delta)<.15 and min(gaps)<.15
        row=dict(center_minus_terrain_m=round(delta,4),base_minus_terrain_m=[round(min(gaps),4),round(max(gaps),4)])
        if tag.startswith('Asset_Wet_Boulder_'):
            # A ledge can be deeply embedded: test actual rock/soil intersection plus exposed crown, not its buried pivot.
            p=points(pieces[o]);g=[h-ground(x,y) for x,y,h in p];gap=max(0,min(g),-max(g))
            ok=abs(delta)<.15 and gap<.15 and max(g)>.045;row.update(contact_error_m=round(gap,4),rock_vs_grade_range_m=[round(min(g),4),round(max(g),4)])
        if tag==WALL:ok=ok and -.15<delta<=-.099
        if not ok:bad.append(o.name)
        rows[o.name]=row
    max_error=max((abs(r['center_minus_terrain_m']) for r in rows.values()),default=None)
    check('supports/terrain',not bad and bool(rows),invalid=bad,max_abs_center_grade_m=max_error,objects=rows)


def inventory(k,objs,site):
    labels=Counter(asset(o) for o in objs);xy=np.array([o.matrix_world.translation[:2] for o in objs]);local=xy[np.linalg.norm(xy-site,axis=1)<32]
    if not len(local):raise ValueError('No local occupied core near surveyed station')
    core=max((local[np.all(abs(local-q)<=10,axis=1)] for q in local),key=len)
    def count(prefix):return sum(v for n,v in labels.items() if n.startswith(prefix))
    if k=='01':ok=count('Asset_Supply_Basket')==1 and all(count(n)>=1 for n in ('Handcart','Split firewood','Grain sacks','Tin lantern'))
    elif k=='02':ok=count('Asset_Rain_Barrel')>=1 and count('Asset_Blighted_Trough')==1 and 2<=count('Asset_Wood_Fence_Broken')<=3
    elif k=='03':ok=count('Asset_Pasture_Gate')>=1 and count(WALL)>=2 and count('Asset_Hemostasis_Herb')==2 and count('Asset_Travel_Rations')==1
    elif k=='04':ok=4<=count('Asset_Spruce_Healthy_')<=6 and count('Asset_Wet_Boulder_')>=2 and count('Asset_Curled_Sedge')>=1
    elif k=='05':ok=6<=count('Asset_Spruce_Blighted_')<=8 and count('Asset_Blight_Crystal')==1 and count('Asset_Wet_Boulder_')>=2
    else:ok=3<=count('Asset_Birch_Autumn_')<=4 and 6<=count('Asset_Gravestone_')<=8 and count(WALL)>=2
    check('stations/'+k,ok and len(core)>=4 and np.ptp(core,axis=0).min()>1,assets=dict(labels),objects=len(objs),local_assets_in_20m_window=len(core),core_bounds_m=[core.min(0).tolist(),core.max(0).tolist()])


def resource_positions(pois,data):
    zones={r['id']:r for r in data['resource_zones']};r1=next(o for o in pois['01'] if asset(o)=='Asset_Supply_Basket');r2=[o for o in pois['03'] if asset(o)=='Asset_Hemostasis_Herb'];r3=next(o for o in pois['03'] if asset(o)=='Asset_Travel_Rations')
    # Map R3 marks a shed, not an airborne point: allow the surveyed pin to move onto its real beam.
    d=lambda o,p:math.dist(o.matrix_world.translation[:2],p)
    r2err=min(max(d(o,p) for o,p in zip(order,zones['R2']['points'])) for order in permutations(r2,2))
    r1err=d(r1,zones['R1']['points'][0]);r3err=d(r3,zones['R3']['points'][0])
    check('stations/resource_positions',r1err<1 and r2err<.20 and r3err<6,R1_m=r1err,R2_max_m=r2err,R3_to_shed_peg_m=r3err)


def village_support(scene,pois,pieces,ground):
    exceptions=set();p1={o.name:o for o in pois['01']};p3={o.name:o for o in pois['03']}
    for key,child,support in [('R1_basket','POI01_R1_Supply_Basket','POI01_R1_Pine_crate'),('R1_lantern','POI01_R1_Tin_lantern','POI01_R1_Lamp_stand')]:
        o=p1[child];exceptions.add(o);run('supports/'+key,stack,key,o,pieces[o],pieces[p1[support]],False,ground)
    food=p3['POI03_R3_Travel_Rations'];exceptions.add(food);beam=[p for p in pieces[scene.objects['house_15']] if p[0].name.startswith(('Truss · drawbore pegs','Truss · heavy tie'))]
    run('supports/R3_hanger',stack,'R3_hanger',food,pieces[food],beam,True,ground)
    barrel=next(o for o in pois['02'] if asset(o)=='Asset_Rain_Barrel');x,y,z=barrel.matrix_world.translation
    h=points(pieces[barrel])[:,2].max();roof=cast([p for p in pieces[scene.objects['house_13']] if any(s in p[0].name.lower() for s in ('underboards','shakes','rafter tails'))],(x,y,h),(x,y,h+9))
    local=scene.objects['house_13'].matrix_world.inverted()@barrel.matrix_world.translation
    check('supports/02_roof_over_barrel',roof is not None and 3.5<local.y<4.15,overhead_hit=roof,barrel_height_m=float(h-z),north_eave_local_y_m=local.y)
    gate=next(o for o in pois['03'] if asset(o)=='Asset_Pasture_Gate');walls=[gate.matrix_world.inverted()@o.matrix_world.translation for o in pois['03'] if asset(o)==WALL]
    sides=[min((abs(v.x) for v in walls if v.x*side>0 and abs(v.y)<1.7),default=None) for side in (-1,1)]
    check('stations/03_gate_wall_returns',all(v is not None and 1.5<v<4.5 for v in sides),nearest_wall_centres_each_side_m=sides)
    return exceptions


def stack(key,o,child,support,hanging,ground):
    gap,name,z=contact(child,support,hanging);above=relative_height(o,ground)
    check('supports/'+key,gap<.035 and above>(1 if hanging else .15),actual_mesh_contact_gap_m=gap,support_mesh=name,support_z_m=z,above_terrain_m=above)


def water_z(parts,x,y):
    hit=cast(parts,(x,y,150),(x,y,-50));return hit[1] if hit else None


def wild_support(scene,pois,pieces,ground):
    water=pieces[scene.objects['Stream_Water']];crystal=next(o for o in pois['05'] if asset(o)=='Asset_Blight_Crystal');x,y,z=crystal.matrix_world.translation
    q=points(pieces[crystal]);lo,hi=map(float,(q[:,2].min(),q[:,2].max()));wet=water_z(water,x,y);floor=ground(x,y)
    rocks=[part for o in pois['05'] if asset(o).startswith('Asset_Wet_Boulder_') for part in pieces[o]];rock=cast(rocks,(x,y,hi),(x,y,lo-.15));support=max(floor,rock[1] if rock else floor)
    embed=support-lo;fraction=(wet-lo)/(hi-lo) if wet is not None else None
    relief=np.ptp([ground(x+dx,y+dy) for dx in range(-5,6) for dy in range(-5,6)])
    check('supports/05_waterline_crystal',fraction is not None and .15<fraction<.88 and -.15<embed<(hi-lo)*.65 and relief>1,mesh_z_m=[lo,hi],stream_surface_m=wet,submerged_fraction=fraction,terrain_m=floor,terrain_relief_in_10m=float(relief),support_rock=rock,embed_m=embed)
    cap=next(o for o in pois['04'] if 'underflow cap' in o.name.lower());q=points(pieces[cap]);x,y,z=cap.matrix_world.translation;centre=np.array([x,y]);axis=np.linalg.eigh(np.cov(q[:,:2].T))[1][:,-1];proj=(q[:,:2]-centre)@axis
    rocks=[part for o in pois['04'] if o!=cap and asset(o).startswith('Asset_Wet_Boulder_') and math.dist(o.matrix_world.translation[:2],centre)<8 for part in pieces[o]]
    ends=[]
    for side in (-1,1):
        flank=q[proj*side>np.max(proj*side)*.55];gaps=[]
        for u,v,_ in flank[::max(1,len(flank)//40)]:
            bottom=cast(pieces[cap],(u,v,z-12),(u,v,z+12));r=water_z(rocks,u,v)
            if bottom:gaps.append(bottom[1]-max(ground(u,v),r if r is not None else -100))
        ends.append(min(gaps) if gaps else None)
    wet=water_z(water,x,y);under=cast(pieces[cap],(x,y,z-12),(x,y,z+12));air=under[1]-wet if under and wet is not None else None
    check('supports/04_underflow_cap',air is not None and .03<air<.85 and all(d is not None and d<.15 for d in ends),actual_underface_minus_water_m=air,ends_minus_support_m=ends)
    return {crystal,cap}


def church_sightlines(scene,pois,ground,site):
    # Compare the same sightlines with/without the frame trees; don't blame a birch for an intervening hill.
    trees=[o for o in pois['06'] if asset(o).startswith('Asset_Birch_Autumn')]
    eye=scene.objects['Eye_06'].location.copy();x,y=site+[-45,4];eyes=[Vector((x,y,ground(x,y)+3)),eye]
    targets=[(o,o.matrix_world@Vector((u,v,h))) for o in scene.collection.children['02_Architecture'].objects if asset(o) in FARMS
             for u,v,h in ((-2.8,-1.8,3.2),(2.8,2,3.6),(-1,2.5,3.7),(1.1,-2,4.),(0,0,4.5),(0,0,3.))]
    targets += [(o,o.matrix_world@Vector((0,0,h))) for o in pois['05'] if asset(o).startswith('Asset_Spruce_Blighted') for h in (4,7,10)]
    def visible():
        graph=bpy.context.evaluated_depsgraph_get();hits=[]
        for e in eyes:
            for o,p in targets:
                d=p-e;yes,_,_,_,mesh,_=scene.ray_cast(graph,e,d.normalized(),distance=d.length+1)
                hits.append(bool(yes and mesh.original in o.instance_collection.all_objects[:]))
        return np.array(hits)
    with_trees=visible();flags=[t.hide_viewport for t in trees]
    try:
        for t in trees:t.hide_viewport=True
        bpy.context.view_layer.update();without=visible()
    finally:
        for t,f in zip(trees,flags):t.hide_viewport=f
        bpy.context.view_layer.update()
    lost=int((without & ~with_trees).sum());check('cameras/06_birches_clear',len(trees) in (3,4) and without.any() and lost==0,standpoints=['Plate 02','Eye_06'],test_rays=len(without),baseline_visible=int(without.sum()),newly_blocked=lost)


def module(k,col,ground,site):
    file=DIORAMAS/(col.name+'.blend')
    with bpy.data.libraries.load(str(file),link=True) as (src,dst):
        if col.name not in src.collections:raise ValueError('Collection missing from standalone module')
        dst.collections=[col.name]
    exported=dst.collections[0];members={o.name for o in col.all_objects};sources={o.name:asset(o) for o in exported.all_objects}
    errs=[o.name for o in exported.all_objects if not library_ok(o.instance_collection if o.instance_type=='COLLECTION' else o.data)]
    dist=math.dist(exported.instance_offset,(*site,ground(*site)))
    stale=[o.name for o in col.all_objects if o.name in sources and not np.allclose(o.matrix_basis,exported.all_objects[o.name].matrix_basis,rtol=0,atol=.001)]
    check('modules/'+k,sources=={o.name:asset(o) for o in col.all_objects} and not errs and not stale and dist<.02,members=len(members),exported=len(sources),invalid_assets=errs,stale_transforms=stale,georeference_error_m=dist)


def cameras(scene,ground):
    for k in [f'{i:02}' for i in range(1,7)]+['45']:
        name='Tactical_45' if k=='45' else 'Eye_'+k;o=scene.objects.get(name)
        if not o or o.type!='CAMERA':check('cameras/'+name,False,error='Missing camera');continue
        f=o.matrix_world.to_quaternion()@Vector((0,0,-1));pitch=math.degrees(math.asin(np.clip(-f.z,-1,1)))
        eye=relative_height(o,ground) if k!='45' else None
        ok=abs(pitch-45)<.15 and o.data.type=='ORTHO' if k=='45' else abs(eye-1.7)<.02 and o.data.type=='PERSP'
        check('cameras/'+name,ok,eye_height_m=eye,pitch_deg=pitch,forward=list(f))


def utc(ns):return datetime.fromtimestamp(ns/1e9,timezone.utc).isoformat(timespec='milliseconds')


def render(name):
    p=OUT/(name+'.png');head,rgb=png(p);lum=rgb[:,:,:3]@[.2126,.7152,.0722];panels=[lum[76:575,x+10:x+405] for x in (8,432,856)] if name!=VIEWS[2] else [lum]
    metrics=[dict(p05_p95=np.percentile(a,[5,95]).tolist(),stdev=float(a.std())) for a in panels];mtime=p.stat().st_mtime_ns
    print(f'{p.name}: {utc(mtime)} ({mtime} ns), {head[0]} × {head[1]}; per-panel contrast {[round(v["p05_p95"][1]-v["p05_p95"][0],3) for v in metrics]}',flush=True)
    check('renders/'+name,head[:2]==(1280,720) and mtime>MASTER.stat().st_mtime_ns and all(v['p05_p95'][1]-v['p05_p95'][0]>.065 and v['stdev']>.025 for v in metrics),size=list(head[:2]),mtime_ns=mtime,master_mtime_ns=MASTER.stat().st_mtime_ns,panels=metrics)


def inspect():
    bpy.ops.wm.open_mainfile(filepath=str(MASTER),load_ui=False);s=bpy.context.scene;data=json.loads((ROOT/'01_data/placements.json').read_text(encoding='utf8'));sites={r['id']:np.array(r['xy']) for r in data['sites']}
    print(f'Reopened {bpy.data.filepath}, modified {utc(MASTER.stat().st_mtime_ns)} ({MASTER.stat().st_mtime_ns} ns)',flush=True)
    probe,ground=survey(s)
    try:
        pieces=instances();physical=[o for o in s.objects if (o.type=='MESH' and o.name not in ('Terrain_Surface','Stream_Water')) or o.instance_type=='COLLECTION'];run('links/assets',provenance,physical,pieces)
        entries=data['houses']+data['churches'];build={o.name for o in physical if asset(o) in FARMS|{SHED,CHURCH}}
        check('buildings/inventory',build=={v['id'] for v in entries} and len(build)==16 and {asset(s.objects[n]) for n in build}==FARMS|{SHED,CHURCH},linked_buildings=sorted(build))
        for row in entries:run('buildings/'+row['id'],building,s,row,physical,pieces,ground)
        cols={k:s.collection.children['03_Dioramas'].children['POI_'+k] for k in sites};pois={k:list(col.all_objects) for k,col in cols.items()}
        for k,objs in pois.items():run('stations/'+k,inventory,k,objs,sites[k])
        run('stations/resource_positions',resource_positions,pois,data)
        exceptions={s.objects[k] for k in build};exceptions.update(run('supports/village',village_support,s,pois,pieces,ground) or ());exceptions.update(run('supports/wild',wild_support,s,pois,pieces,ground) or ())
        run('supports/terrain',ground_art,physical,pieces,ground,exceptions);run('cameras',cameras,s,ground)
        run('cameras/06_birches_clear',church_sightlines,s,pois,ground,sites['06'])
        for k,col in cols.items():run('modules/'+k,module,k,col,ground,sites[k])
    finally:bpy.data.scenes.remove(probe)


def main():
    CHECKS.clear();run('master/reopen',inspect)
    for name in VIEWS:run('renders/'+name,render,name)
    grades={k:abs(v['grade_delta_m']) for k,v in CHECKS.items() if 'grade_delta_m' in v};props=CHECKS.get('supports/terrain',{}).get('objects',{});grades.update((k,abs(v['center_minus_terrain_m'])) for k,v in props.items())
    if grades:
        peak=max(grades,key=grades.get);attachments=[r['actual_mesh_contact_gap_m'] for r in CHECKS.values() if 'actual_mesh_contact_gap_m' in r]
        print(f'Surveyed {len(grades)} ground anchors: max |centre − terrain| = {grades[peak]:.4f} m ({peak}); max actual stacked/hung gap = {max(attachments,default=0):.4f} m',flush=True)
    failed=[k for k,v in CHECKS.items() if not v['pass']];report=dict(stage=4,status='FAIL' if failed else 'PASS',blender=bpy.app.version_string,failed=failed,checks=CHECKS)
    OUT.mkdir(parents=True,exist_ok=True);path=OUT/'qa_stage4.json';path.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8');print(f'Stage 4 {report["status"]} / {len(CHECKS)} checks: {path}',flush=True)
    for k in failed:print('[FAIL]',k,CHECKS[k].get('error',CHECKS[k].get('invalid','see metrics')),flush=True)
    if failed:raise SystemExit('Failed: '+', '.join(failed))


if __name__=='__main__':main()
