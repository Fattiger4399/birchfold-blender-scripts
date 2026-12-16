"""Blender QA for the saved, linkable church (not the builder's in-memory mesh counts)."""
import json
import math
from pathlib import Path

import bpy
import numpy as np
import OpenImageIO as oiio
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view

ROOT=Path(__file__).resolve().parents[1]
LIB=ROOT/'02_assets/architecture/arch_wooden_church.blend'
OUT=ROOT/'renders/stage_2/church'
ASSET='Asset_Wooden_Church'
VIEWS=('01_church_hero_34','02_church_tactical_45','03_church_closeup_detail')
checks={}


def check(name,ok,**values):
    checks[name]={'pass':bool(ok),**values}


def silhouette_camera(scene,name,landmarks):
    cam=scene.objects[name];fwd=cam.matrix_world.to_quaternion() @ Vector((0,0,-1))
    slope=math.degrees(math.asin(np.clip(-fwd.z,-1,1)))
    points=[world_to_camera_view(scene,cam,Vector(x)) for x in landmarks]
    inside=all(.002<p.x<.998 and .002<p.y<.998 and p.z>0 for p in points)
    result=inside and (abs(slope-45)<.1 if name==VIEWS[1] else True)
    ground_z=scene.objects['Preview · neutral grade'].data.vertices[0].co.z
    if name==VIEWS[0]:result=result and abs(cam.location.z-ground_z-1.7)<.01
    check(name+'_camera',result,pitch_deg=slope,eye_from_preview_ground_m=cam.location.z-ground_z,
          landmark_pixels=[[round(1280*p.x),round(720*(1-p.y))] for p in points])


def shingle_shells(meshes):
    # Count connected, closed solid shakes on the unmodified meshes: bevel tessellation is not detail evidence.
    solids=0; open_parts=0
    for obj in meshes:
        data=obj.data;slots={i for i,m in enumerate(data.materials) if m and m.name.startswith('shingle')}
        if not slots:continue
        parent={};edges={}
        def root(v):
            parent.setdefault(v,v)
            while v!=parent[v]:parent[v]=parent[parent[v]];v=parent[v]
            return v
        for poly in data.polygons:
            if poly.material_index not in slots:continue
            for a,b in poly.edge_keys:
                parent[root(a)]=root(b);edges[a,b]=edges.get((a,b),0)+1
        components={root(v) for v in parent};broken={root(a) for (a,b),n in edges.items() if n!=2}
        solids+=len(components-broken);open_parts+=len(broken)
    check('real_overlapping_shingles',solids>=100,closed_shingle_shells=solids,other_shingle_components=open_parts)


def inspect_asset():
    bpy.ops.wm.open_mainfile(filepath=str(LIB),load_ui=False)
    scene=bpy.context.scene;asset=scene.collection.children[ASSET];objects=list(asset.all_objects);meshes=[o for o in objects if o.type=='MESH']
    root=scene.objects['Church · hall floor datum']
    check('asset_collection',len(meshes)>0 and asset.instance_offset.length<1e-6 and root in objects
          and root.location.length<1e-6 and all(len(o.users_collection)==1 and (o==root or o.parent==root) for o in objects)
          and not any(o.type=='CAMERA' or o.name.startswith('Preview') for o in objects),
          collection=asset.name,mesh_objects=len(meshes),total_objects=len(objects),datum_xyz=list(root.location))
    bad=[o.name for o in scene.objects if not np.allclose(o.scale[:],(1,1,1),atol=1e-6,rtol=0)]
    check('applied_scale',not bad,nonunit_objects=bad)
    graph=bpy.context.evaluated_depsgraph_get();base=tris=0;lo=np.full(3,np.inf);hi=-lo.copy();hall=[];foundation=[]
    for obj in meshes:
        data=obj.data;data.calc_loop_triangles();base+=len(data.loop_triangles)
        ev=obj.evaluated_get(graph);data=ev.data;data.calc_loop_triangles();tris+=len(data.loop_triangles)
        p=np.empty(len(data.vertices)*3,'f');data.vertices.foreach_get('co',p);m=np.asarray(ev.matrix_world)
        p=p.reshape(-1,3) @ m[:3,:3].T+m[:3,3];lo=np.minimum(lo,p.min(0));hi=np.maximum(hi,p.max(0))
        if obj.name.startswith('Hall · masonry heart'):hall.append(np.ptp(p,axis=0).tolist())
        if obj.name.startswith('Hall · dry-laid'):foundation.append([float(p[:,2].min()),float(p[:,2].max())])
    shingle_shells(meshes)
    check('triangles',base>=8000 and tris>=8000,base_mesh_tris=base,evaluated_tris=tris,minimum=8000)
    check('metric_envelope',bool(hall and foundation) and np.isfinite([lo,hi]).all() and lo[2]<=-2.5 and abs(lo[2]+3)<.09
          and min(v[0] for v in foundation)<=-2.95 and 15<=hi[2]<=17 and 15<hall[0][0]<17 and 9<hall[0][1]<11,
          min_xyz_m=lo.tolist(),max_xyz_m=hi.tolist(),body_core_dimensions_m=hall,dry_stone_z_range_m=foundation)
    groups=[o for o in meshes if o.name.startswith('Hall · split stave')];check('separate_solid_cladding',
          bool(groups) and sum(len(o.data.polygons) for o in groups)>250,groups=[o.name for o in groups])
    # Compare the mid-pane to adjacent board stock using evaluated scene geometry (not material metadata).
    def south_hit(x,z):
        ok,p,_,_,o,_=scene.ray_cast(graph,(x,-7,z),(0,1,0),distance=4)
        if not ok:raise ValueError(f'No side facade at {x, z}')
        return o.name,p.y
    wall,wy=south_hit(-4.44,1.91);pane,py=south_hit(-5.39,1.91)
    check('side_reveal',py-wy>.09,adjacent_board=wall,inset_surface=pane,measured_recess_m=py-wy)
    hit,pt,_,_,leaf,_=scene.ray_cast(graph,(-8.92,.47,1.53),(1,0,0),distance=2)
    check('recessed_portal',hit and leaf.name=='Door_cleft_boards' and pt.x+8>.28,leaf=leaf.name if hit else None,recess_m=pt.x+8)
    obstructions=[]
    for x in np.linspace(-7.85,7.85,33):
        for y in (-4.76,-2.71,2.71,4.76):
            hit,_,_,_,o,_=scene.ray_cast(graph,(x,y,25),(0,0,-1))
            if not hit or not o.name.startswith('Roof_'):obstructions.append([float(x),y,o.name if hit else None])
    check('eave_plates_under_roof',not obstructions,vertical_probe_count=132,exposed_framing=obstructions)
    check('preview_engine',scene.render.engine=='BLENDER_EEVEE' and scene.render.resolution_percentage==100,engine=scene.render.engine)
    for i,name in enumerate(VIEWS,1):
        scene.frame_set(i);check(name+'_cut',scene.camera.name==name,camera=scene.camera.name)
        landmarks=([(-8,0,1.72),(-8,-1.52,2.38),(-5.6,-4.41,2.0)] if i==3 else [(-1.5,0,float(hi[2])),(-12,0,-.8),(7.8,4.6,.15)])
        silhouette_camera(scene,name,landmarks)
    return len(objects)


def probe_image(name):
    buf=oiio.ImageBuf(str(OUT/(name+'.png')));a=buf.get_pixels(oiio.FLOAT)
    if a is None or a.ndim!=3 or a.shape[2]<3:raise ValueError(buf.geterror() or 'RGB image missing')
    lum=a[:,:,:3] @ np.array([.2126,.7152,.0722]);lo,hi=map(float,np.percentile(lum,[1,99]));sd=float(lum.std())
    check(name+'_png',a.shape[:2]==(720,1280) and np.isfinite(lum).all() and hi-lo>.05 and sd>.02,
          size=[a.shape[1],a.shape[0]],luminance_p01=lo,luminance_p99=hi,luminance_std=sd)


def link_test(count):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    with bpy.data.libraries.load(str(LIB),link=True) as (src,dst):
        if ASSET not in src.collections:raise ValueError('No linkable collection')
        dst.collections=[ASSET]
    linked=dst.collections[0];instance=bpy.data.objects.new('Link probe',None);instance.instance_type='COLLECTION';instance.instance_collection=linked
    bpy.context.scene.collection.objects.link(instance);bpy.context.view_layer.update()
    check('link_into_empty_scene',linked.library is not None and len(linked.all_objects)==count and not bpy.data.cameras
          and not bpy.data.collections.get('Preview_Studio'),linked_members=len(linked.all_objects),studio_imported=bool(bpy.data.collections.get('Preview_Studio')))


def main():
    def run(name,fn,*args):
        try:return fn(*args)
        except Exception as e:check(name,False,error=f'{type(e).__name__}: {e}')
    count=run('open_saved_asset',inspect_asset)
    for name in VIEWS:run(name+'_png',probe_image,name)
    if count is not None:run('library_link',link_test,count)
    failures=[k for k,v in checks.items() if not v['pass']]
    status='FAIL' if failures else 'PASS'
    report=dict(stage='2A',status=status,blender=bpy.app.version_string,build_hash=bpy.app.build_hash.decode(),failed=failures,checks=checks)
    OUT.mkdir(exist_ok=True,parents=True);(OUT/'qa_stage2a.json').write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    print(f'Stage 2A {status}: {len(checks)} checks',flush=True)
    if failures:raise SystemExit('Failed QA: '+', '.join(failures))


if __name__=='__main__': main()
