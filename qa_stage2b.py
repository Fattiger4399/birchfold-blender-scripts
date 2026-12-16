"""Read the saved libraries and link each collection into an otherwise empty Blender scene."""
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(Path(__file__).resolve().parent))
import qa_stage2a as baseline  # Same closed-shingle and pixel luminance tests used to accept the church.

OUT=ROOT/'renders/stage_2/village_arch'
HOUSES=('Asset_Farmhouse_A','Asset_Farmhouse_B','Asset_Farmhouse_C','Asset_Hay_Shed')
WALLS=('Asset_Stone_Wall_Seg','Asset_Gravestone_A','Asset_Gravestone_B','Asset_Pasture_Gate','Asset_Wood_Fence_Intact','Asset_Wood_Fence_Broken')
VIEWS=('01_farmhouses_lineup','02_farmhouses_tactical_45','03_walls_fences_kit')
checks={}


def check(key,ok,**vals):
    checks[key]={'pass':bool(ok),**vals}


def measure(obj):
    data=obj.data;coords=np.empty(len(data.vertices)*3,'f');data.vertices.foreach_get('co',coords)
    m=np.asarray(obj.matrix_world);return coords.reshape(-1,3) @ m[:3,:3].T + m[:3,3]


def unit(obj):
    return np.allclose(obj.scale[:],(1.,1.,1.),atol=1e-6,rtol=0)


def library(path,names,views):
    bpy.ops.wm.open_mainfile(filepath=str(path),load_ui=False);scene=bpy.context.scene
    got=sorted(c.name for c in bpy.data.collections if c.name.startswith('Asset_'))
    nonunit=[o.name for o in bpy.data.objects if not unit(o)]
    check(path.stem+' · inventory',got==sorted(names) and not nonunit and len(bpy.data.libraries)==0,
          collections=got,nonunit_objects=nonunit,external_libraries=len(bpy.data.libraries))
    missing=[i.name for i in bpy.data.images if i.source=='FILE' and i.users and i.packed_file is None and not Path(bpy.path.abspath(i.filepath)).is_file()]
    check(path.stem+' · studio',scene.render.engine=='BLENDER_EEVEE' and not missing and
          (scene.render.resolution_x,scene.render.resolution_y,scene.render.resolution_percentage)==(1280,720,100),engine=scene.render.engine,missing_images=missing)
    for f,v in enumerate(views,1):
        scene.frame_set(f);cam=scene.camera;direction=cam.matrix_world.to_quaternion() @ Vector((0,0,-1));angle=math.degrees(math.asin(-direction.z))
        inst=[o for o in scene.objects if o.instance_type=='COLLECTION' and o.instance_collection and not o.hide_render]
        visible={o.instance_collection.name for o in inst};expected=set(names)
        if v==VIEWS[1]:
            expected.remove(HOUSES[3]);expected.add('Preview · shed cutaway')
            full=bpy.data.collections[HOUSES[3]];cut=bpy.data.collections['Preview · shed cutaway'];skin={o.data for o in full.objects if o.name.startswith('Lift-off skin')}
            complete={o.data for o in full.objects if o.type=='MESH'};kept={o.data for o in cut.objects if o.type=='MESH'}
            check('D · cutaway only in preview',bool(skin) and kept==complete-skin,full_meshes=len(complete),retained_meshes=len(kept))
        check(v+' · camera',cam.name==v and len(inst)==len(names) and visible==expected and (v!=VIEWS[1] or abs(angle-45)<.02),
              pitch_deg=round(angle,4),visible_instances=sorted(visible))


def section_gap(a,b):
    distances=np.linalg.norm(a[:,None,:]-b[None,:,:],axis=2)
    return float(max(distances.min(0).max(),distances.min(1).max()))


def linked_asset(path,name,seams):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    with bpy.data.libraries.load(str(path),link=True) as (src,dst):dst.collections=[name]
    col=dst.collections[0];scene=bpy.context.scene;scene.collection.children.link(col);bpy.context.view_layer.update()
    objects=list(col.all_objects);meshes=[o for o in objects if o.type=='MESH'];roots=[o for o in objects if o.parent is None]
    imported={c.name for c in bpy.data.collections if c.library};bad=[o.name for o in objects if not unit(o)]
    standalone=(imported=={name} and col.asset_data is not None and not bpy.data.cameras and not bpy.data.lights and
                col.instance_offset.length<1e-6 and len(roots)==1 and roots[0].type=='EMPTY' and roots[0].matrix_world.translation.length<1e-6
                and all(o==roots[0] or o.parent==roots[0] for o in objects) and not bad and meshes)
    check(name+' · Link',standalone,mesh_objects=len(meshes),asset_origin=list(roots[0].location) if len(roots)==1 else None,
          imported_collections=sorted(imported),nonunit_objects=bad)
    graph=bpy.context.evaluated_depsgraph_get();base=tris=0;cloud=[]
    for o in meshes:
        o.data.calc_loop_triangles();base+=len(o.data.loop_triangles)
        ev=o.evaluated_get(graph);d=ev.data;d.calc_loop_triangles();tris+=len(d.loop_triangles);cloud.append(measure(ev))
    xyz=np.concatenate(cloud);lo,hi=xyz.min(0),xyz.max(0);house=name in HOUSES;bottom=-1.5 if house else -.5
    buried=xyz[xyz[:,2] <= bottom+.065];buried_span=np.ptp(buried[:,:2],axis=0) if len(buried) else np.zeros(2)
    required=(3500 if name in HOUSES[:2] else 3000) if house else 1
    good=np.isfinite(xyz).all() and abs(lo[2]-bottom)<.035 and base>=required and tris>=required and len(buried)>=3 and min(buried_span)>.08 and np.linalg.matrix_rank(buried[:,:2]-buried[0,:2],tol=.005)==2
    if house:
        short,long=sorted(buried_span);w,l=((8,10),(7,12),(6,7),(6,8))[HOUSES.index(name)]
        good=good and short>=w*.82 and long>=l*.83
    if name in (WALLS[0],*WALLS[4:]):good=good and abs(lo[0]+1.5)<.035 and abs(hi[0]-1.5)<.035
    check(name+' · mesh',good,base_tris=base,evaluated_tris=tris,required_base_tris=required,
          bounds_m=[lo.round(4).tolist(),hi.round(4).tolist()],deep_footprint_m=buried_span.round(3).tolist())
    if name in (WALLS[0],*WALLS[4:]):
        ends=[np.unique(xyz[np.abs(xyz[:,0]-s*1.5)<.002,1:],axis=0) for s in (-1,1)]
        error=section_gap(*ends);check(name+' · repeat seam',error<.005,end_profile_error_m=error);seams[name]=ends
    if name==HOUSES[3]:
        # With the library directly linked, probe the cart opening, the overhead tie and a planted ladder rung.
        def cast(origin,delta,distance):
            hit,_,_,_,o,_=scene.ray_cast(graph,origin,delta,distance=distance);return o.name if hit else None
        opening=cast((0,-4.2,1.74),(0,1,0),1.8);overhead=cast((0,-.8,2.90),(0,0,1),1.);ladder=cast((2.80,-3.8,.025+3.695*4.8/11.8),(0,1,0),1.6)
        check('D · open bay, overhead tie and ladder',opening is None and overhead and overhead.startswith('Truss · heavy tie') and ladder and ladder.startswith('Ladder · mortised rungs'),
              opening_obstacle=opening,overhead_hit=overhead,ladder_hit=ladder)
    if name==HOUSES[0]:
        ok,point,_,_,obj,_=scene.ray_cast(graph,(2.76,-5.65,12),(0,0,-1),distance=6.25)
        check('A · chimney mouth',not ok,clear_depth_below_rim_m=.485,obstruction=obj.name if ok else None)
    if house:
        baseline.shingle_shells(meshes);e=baseline.checks.pop('real_overlapping_shingles');check(name+' · shakes',e['pass'] and e['other_shingle_components']==0,
              closed_shingle_shells=e['closed_shingle_shells'],unclosed_groups=e['other_shingle_components'])


def main():
    def run(key,fn,*a):
        try:fn(*a)
        except Exception as e:check(key,False,error=f'{type(e).__name__}: {e}')
    seams={}
    for stem,names,views in [('arch_farmhouses',HOUSES,VIEWS[:2]),('arch_walls_fences',WALLS,VIEWS[2:])]:
        path=ROOT/'02_assets/architecture'/(stem+'.blend');run(stem,library,path,names,views)
        for name in names:run(name,linked_asset,path,name,seams)
    if all(n in seams for n in WALLS[4:]):
        error=max(section_gap(a,b) for a,b in zip(seams[WALLS[4]],seams[WALLS[5]]))
        check('intact ↔ broken · interchangeable ends',error<.015,end_profile_error_m=error)
    baseline.OUT=OUT
    for v in VIEWS:
        def image():
            with (OUT/(v+'.png')).open('rb') as file:
                if file.read(8)!=b'\x89PNG\r\n\x1a\n':raise ValueError('Not a PNG')
            baseline.probe_image(v);checks[v+' · image']=baseline.checks.pop(v+'_png')
        run(v,image)
    failed=[k for k,r in checks.items() if not r['pass']];status='FAIL' if failed else 'PASS'
    report=dict(stage='2B',status=status,blender=bpy.app.version_string,build_hash=bpy.app.build_hash.decode(),failed=failed,checks=checks)
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'qa_stage2b.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(f'Stage 2B {status}: {len(checks)} checks',flush=True)
    if failed:raise SystemExit('Failed QA: '+', '.join(failed))


if __name__=='__main__':main()
