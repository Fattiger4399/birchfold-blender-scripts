"""Independent, read-only FBX/PNG acceptance. Blender --background --factory-startup --python-exit-code 1 --python scripts/qa_stage8.py"""
import json
import math
from pathlib import Path
import sys

import bpy
from io_scene_fbx.parse_fbx import parse
from mathutils import Vector
from mathutils.bvhtree import BVHTree
import numpy as np
import OpenImageIO as oiio

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from unity7_assets import array, require
from stage8_preview import rotate_door
GROUPS={'EXT_Foundation_Floor','EXT_LowerWalls','EXT_UpperWalls_Roof','INT_Door_Pivot','INT_Props'}


def check(value, msg):
    if not value: raise ValueError(msg)


def load(out, name):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    file=out/name;tree,_=parse(str(file));sub=lambda e,id:next(n for n in e.elems if n.id==id)
    meta={e.props[0]:e.props[-1] for e in sub(sub(tree,b'GlobalSettings'),b'Properties70').elems}
    check(meta[b'UpAxis']==1 and meta[b'CoordAxis']==0 and meta[b'FrontAxis']==2 and meta[b'UnitScaleFactor']==1, name+': wrong FBX basis/units')
    images=set(); raw_roots={}
    for e in sub(tree,b'Objects').elems:
        if e.id==b'Video':
            rel=sub(e,b'RelativeFilename').props[0].decode().replace('\\','/');path=(out/rel).resolve()
            check(path.is_relative_to(out) and path.is_file(),f'{name}: orphan or external texture: {rel}');images.add(path.relative_to(out).as_posix())
        if e.id==b'Model': raw_roots[e.props[1].split(b'\0')[0].decode()]={p.props[0]:p.props[4:] for p in sub(e,b'Properties70').elems}
    require(bpy.ops.import_scene.fbx(filepath=str(file),use_anim=False,use_image_search=False))
    check(all(im.has_data or Path(bpy.path.abspath(im.filepath)).is_file() for im in bpy.data.images if im.source=='FILE'),name+': FBX image load')
    return raw_roots,images


def geo(ob):
    m=ob.data;M=np.array(ob.matrix_world);verts=array(m.vertices,'co',3)@M[:3,:3].T+M[:3,3];m.calc_loop_triangles();tris=array(m.loop_triangles,'vertices',3,'i');check(len(tris)>0 and np.isfinite(verts).all(),ob.name+': bad geometry');return verts,tris


def ray(ob, a, b):
    inv=ob.matrix_world.inverted();p=inv@Vector(a);d=(inv@Vector(b))-p; ok,h,_,_=ob.ray_cast(p,d.normalized(),distance=d.length)
    return ob.matrix_world@h if ok else None


def bvh(v,t): return BVHTree.FromPolygons(v.tolist(),t.tolist(),all_triangles=True)


def shingles(ob):
    v,t=geo(ob);m=ob.data; slots=[i for i,mat in enumerate(m.materials) if mat and 'shingle' in mat.name.lower()];idx=np.isin(array(m.loop_triangles,'material_index',dtype='i'),slots)
    uv=array(m.uv_layers.active.uv,'vector',2)[array(m.loop_triangles,'loops',3,'i')[idx]].reshape(-1,2);xyz=v[t[idx]].reshape(-1,3)
    # Original atlas corners identify exact roof surfaces, independently of FBX indexing and triangle order.
    order=np.lexsort((np.round(xyz[:,2],4),np.round(xyz[:,1],4),np.round(xyz[:,0],4),uv[:,1],uv[:,0]));return uv[order],xyz[order]


def check_building(out, kind, row):
    file=row['fbx'];stem=Path(file).stem;raw,images=load(out,file);s=bpy.context.scene; root=s.objects[stem]; shell=row['shell']
    check(not root.parent and {x.name for x in root.children}==GROUPS and all(x.type=='MESH' for x in root.children),f'{file}: five direct mesh groups')
    for prop,default in [(b'Lcl Rotation',[0,0,0]),(b'Lcl Translation',[0,0,0]),(b'Lcl Scaling',[1,1,1])]:check(np.allclose(raw[stem].get(prop,default),default),f'{file}: source origin/orientation')
    verts={};tri={}; counts={}
    for name in GROUPS|{'COL_StairRamp'}:
        o=s.objects[name];verts[name],tri[name]=geo(o);counts[name]=len(tri[name]);
        if name!='COL_StairRamp':
            check(bool(o.data.uv_layers) and np.isfinite(array(o.data.uv_layers.active.uv,'vector',2)).all(),name+': missing UV0')
    ramp=s.objects['COL_StairRamp'];check(ramp.parent.name=='EXT_Foundation_Floor' and ramp.active_material and ramp.active_material.name=='Mat_StairRamp_NoDraw',file+': stair proxy detached or visible')
    allv=np.vstack([verts[x] for x in GROUPS]);bbox=np.array([allv.min(0),allv.max(0)]);delta=np.max(np.abs(bbox-row['source_bounds_blender']));check(delta<=.005,f'{file}: envelope delta {delta:.5f} m')
    lo=s.objects['EXT_LowerWalls'];hi=s.objects['EXT_UpperWalls_Roof'];cap=row['section_height_m']; slot=lo.data.materials.find('Mat_CutSection_Cap');check(slot!=-1,'Missing charcoal section material')
    mask=array(lo.data.polygons,'material_index',dtype='i')==slot;q=verts[lo.name][tri[lo.name][mask]];caparea=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0])[:,2]/2
    check(len(q)>10 and np.allclose(q[:,:,2],cap,atol=.0001) and caparea.sum()>2 and np.min(caparea)>-.0001, f'{file}: missing or inverted horizontal caps')
    check(verts[lo.name][:,2].max()<=cap+.0001 and verts[hi.name][:,2].min()>=cap-.0001,f'{file}: stray wall across section')
    floor=shell['floor_z'];props=s.objects['INT_Props']; pverts=verts[props.name][tri[props.name]];plo=pverts.min(1);phi=pverts.max(1);clear=[]
    for name,(a,b,c,d) in row['furnishing']['clear_rectangles'].items():
        bad=(phi[:,0]>a+.001)&(plo[:,0]<c-.001)&(phi[:,1]>b+.001)&(plo[:,1]<d-.001)&(phi[:,2]>floor+.05)&(plo[:,2]<floor+2.0)
        check(not bad.any(),f'{file}: furniture in clear aisle {name}')
        if name!='entrance_landing': clear.append(min(c-a,d-b))
        for x,y in [(a+.09,b+.09),((a+c)*.5,(b+d)*.5),(c-.09,d-.09)]:
            hit=ray(s.objects['EXT_Foundation_Floor'],(x,y,floor+.5),(x,y,floor-.15));check(hit is not None and abs(hit.z-floor)<.06,name+': unsupported aisle')
    check(min(clear)>=2.5,file+': insufficient clear aisle')
    for n,v in row['light_anchors'].items():
        ob=s.objects[n];check(ob.type=='EMPTY' and ob in root.children_recursive and np.allclose(np.array(ob.matrix_world.translation)[[0,2,1]],v,atol=.00005),n+': anchor misplaced')
    check(bool(row['light_anchors']) and (kind!='farmhouse' or 'LightAnchor_Hearth' in row['light_anchors']),file+': missing light anchors')
    door=s.objects['INT_Door_Pivot'];pivot=np.array(door.matrix_world.translation);check(np.allclose(pivot[[0,2,1]],row['hinge_local_position'],atol=.00005),file+': hinge origin lost')
    axis=-np.asarray(door.matrix_world.col[1][:3]);axis/=np.linalg.norm(axis);check(np.allclose(axis,[0,0,1],atol=.0002),'Unity positive local Y will not rotate inward: '+file)
    opening=np.array(shell['opening_center_blender']);n=np.array(shell['inward_blender']);w=np.cross(n,[0,0,1]);width=shell['door_width_m']; solids=[s.objects[k] for k in GROUPS if k!=door.name];
    # Test a swept neighbourhood of the exported pane against actual solids, including narrow frame beads and furniture.
    radius=np.linalg.norm(verts[door.name][:,:2]-pivot[:2],axis=1).max()+.004;l=pivot.copy();h=pivot.copy();l[:2]-=radius;h[:2]+=radius;l[2]=verts[door.name][:,2].min()-.001;h[2]=verts[door.name][:,2].max()+.001
    trees=[]
    for ob in solids:
        v,t=verts[ob.name],tri[ob.name];vtri=v[t];ids=t[((vtri.max(1)>=l)&(vtri.min(1)<=h)).all(1)];
        if len(ids):vid,idx=np.unique(ids,return_inverse=True);trees.append((ob.name,bvh(v[vid],idx.reshape(-1,3))))
    swept=0;dverts=verts[door.name];theta=math.radians(shell['door_open_world_blender_deg']);
    for a in np.linspace(0.,theta,101):
        co,si=math.cos(a),math.sin(a);v=(dverts-pivot)@np.array([[co,si,0],[-si,co,0],[0,0,1]])+pivot;dt=bvh(v,tri[door.name]);
        for name,other in trees:check(not dt.overlap(other),f'{file}: door touches {name} at {math.degrees(a):.1f} degrees')
        swept+=1
    for swing_side in (-.22,.22):
        probe=opening+n*.18+w*(width*swing_side)+[0,0,1];check(ray(door,probe-n*1.15,probe+n*1.3) is not None,file+': closed door does not cover both sides of the opening')
    rotate_door(door,shell['door_open_world_blender_deg']);bpy.context.view_layer.update();rays=0
    for off in (-width*.25,0,width*.25):
        for z in (.32,.9,1.6,1.85):
            p=opening+off*w+[0,0,z];a=p-n*.85;b=p+n*1.55
            check(all(ray(o,a,b) is None for o in solids+[door]),f'{file}: blocked open doorway at {off}/{z}');rays+=1
    thick=np.array(shell['wall_thickness_range_m']);check(thick.min()>=.28 and thick.max()<=.35,file+': wall thickness')
    # Validate continuous ramp top by downward rays at the midpoints of actual slope/landing faces.
    stations=np.array(shell['ramp_stations_blender_axis_z']);glide=[]
    for a,b in zip(stations,stations[1:]):
        s0,z=(a+b)/2;x,y=(s0,0) if kind=='church' else (-1.63,s0);hit=ray(ramp,(x,y,z+1),(x,y,z-1));check(hit is not None and abs(hit.z-z)<.005,file+': discontinuous stair proxy');glide.append(abs((b[1]-a[1])/(b[0]-a[0])))
    check(max(glide)<math.tan(math.radians(35)),file+': stair slope too steep')
    for n,p in row['furnishing']['anchors'].items():check(np.allclose(np.array(p)[[0,2,1]],row['light_anchors'][n],atol=.00005),n+': anchor no longer at the physical bracket/hearth')
    atlas={r[k] for r in row['materials'] for k in ('base_color','normal','roughness','emission','metallic_map') if k in r};check(atlas<=images,f'{file}: material map(s) missing from FBX: {atlas-images}')
    src=ROOT/'05_unity_export'; original_atlas=[x for x in atlas if not x.startswith('textures/Interior/')]
    for rel in original_atlas:check((src/rel).read_bytes()==(out/rel).read_bytes(),'Exterior bake differs from original: '+rel)
    building_uv,building_xyz=shingles(hi)
    require(bpy.ops.import_scene.fbx(filepath=str(src/row['source_fbx']),use_image_search=False,use_anim=False));original,=[o for o in bpy.context.selected_objects if o.type=='MESH'];orig_uv,orig_xyz=shingles(original)
    check(len(orig_uv)>3000 and np.array_equal(building_uv,orig_uv) and np.allclose(building_xyz,orig_xyz,rtol=0,atol=.00002),file+': original roof geometry or baked UVs changed')
    return dict(fbx_triangles=counts, original_shingle_triangles_verified=len(orig_uv)//3, exterior_bounds_error_m=float(delta), section_cap_area_m2=float(caparea.sum()),section_cap_triangles=len(q), door_sweep_clear_samples=swept,door_open_clear_rays=rays,
                clear_aisle_width_m=min(clear),light_anchor_count=len(row['light_anchors']),actual_fbx_maps=len(images),original_bakes_verified=len(original_atlas),steepest_ramp_deg=math.degrees(math.atan(max(glide))))


def check_vista(out):
    _,images=load(out,'Vista_Surround_Mountains.fbx');check('vista_surround_albedo.png' in images,'Vista albedo not bound');obj,=[o for o in bpy.context.scene.objects if o.type=='MESH'];v,f=geo(obj)
    low,high=v.min(0),v.max(0);check(10000<=len(f)<=16000 and np.allclose(high[:2]-low[:2],2800,atol=.003),'Vista dimensions or triangle budget')
    m=obj.data;uv=array(m.uv_layers.active.uv,'vector',2);loop=array(m.loops,'vertex_index',dtype='i');check(np.allclose(uv,(v[loop,:2]-low[:2])/2800,atol=.00002),'Not planar north-up world UV')
    edges,count=np.unique(np.sort(np.vstack((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]])),axis=1),axis=0,return_counts=True);check(count.max()==2,'Non-manifold mountain shell');boundary=v[np.unique(edges[count==1])];inner=boundary[(boundary[:,0]>0)&(boundary[:,0]<500)&(boundary[:,1]>0)&(boundary[:,1]<325)]
    check(np.allclose(inner.min(0)[:2],[10,10],atol=.001) and np.allclose(inner.max(0)[:2],[490,315],atol=.001),'Vista inset not ten metres')
    with bpy.data.libraries.load(str(ROOT/'04_master/birchfold_master.blend'),link=False) as (_,dst):dst.objects=['Terrain_Surface']
    land=dst.objects[0];land.modifiers.clear();bpy.context.scene.collection.objects.link(land);bpy.context.view_layer.update();M=np.array(land.matrix_world);ground=array(land.data.vertices,'co',3)@M[:3,:3].T+M[:3,3]
    def seam(x):return (np.isclose(x[:,0],0,atol=.001)|np.isclose(x[:,0],500,atol=.001)|np.isclose(x[:,1],0,atol=.001)|np.isclose(x[:,1],325,atol=.001))&(x[:,0]>=-.001)&(x[:,0]<=500.001)&(x[:,1]>=-.001)&(x[:,1]<=325.001)
    def keyed(x):return {(round(p[0],2),round(p[1],2)):p for p in x[seam(x)]}
    actual,ref=keyed(v),keyed(ground);check(actual.keys()==ref.keys(),'Vista does not contain all four source edge polylines');err=max(np.linalg.norm(val-ref[k]) for k,val in actual.items());check(err<.0005,'Reimported seam differs from actual master')
    depth=[]
    for x,y,z in inner:
        hit=ray(land,(x,y,100),(x,y,-10));check(hit is not None,'Inset missed terrain');depth.append(hit.z-z)
    check(np.allclose(depth,.45,atol=.0001),'Inset depth changed on export')
    im=oiio.ImageBuf(str(out/'vista_surround_albedo.png'));check((im.spec().width,im.spec().height)==(2048,2048) and np.std(im.get_pixels(oiio.FLOAT)[:,:,:3])>.02,'Vista bake empty or wrong size')
    return dict(triangles=len(f),outer_span_m=(high[:2]-low[:2]).tolist(),boundary_vertices_compared=len(actual),max_seam_error_m=float(err),inset_depth_m=[float(min(depth)),float(max(depth))])


def verify(out,plates,data):
    out=Path(out).resolve(); buildings={k:check_building(out,k,r) for k,r in data['buildings'].items()};vista=check_vista(out);renders={}
    for p in ['01_enterable_cutaway_preview.png','02_vista_skirt_seam_check.png']:
        image=oiio.ImageBuf(str(plates/p));rgb=image.get_pixels(oiio.FLOAT);shape=rgb.shape;check(min(shape[:2])>=720 and np.isfinite(rgb).all() and np.std(rgb[:,:,:3])>.035,'Invalid preview: '+p);renders[p]=[shape[1],shape[0]]
    return dict(status='PASS',blender=bpy.app.version_string,buildings=buildings,vista=vista,previews=renders)

if __name__=='__main__':
    out=ROOT/'05_unity_export/enterable_vista';plates=ROOT/'renders/stage_8';data=json.loads((out/'enterable_manifest.json').read_text('utf8'));print(json.dumps(verify(out,plates,data),indent=2,allow_nan=False))
