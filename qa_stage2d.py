"""Check only the saved library, external collection links and rendered RGB; never save the test scene."""
import json
import sys
from pathlib import Path

import bpy
import numpy as np
import OpenImageIO as oiio
from mathutils import Vector

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(Path(__file__).resolve().parent))
import qa_stage2a as pixels
from qa_stage2b import measure,unit

LIB=ROOT/'02_assets/props/props_narrative.blend';OUT=ROOT/'renders/stage_2/props'
ASSETS=('Asset_Rain_Barrel','Asset_Blighted_Trough','Asset_Blight_Crystal','Asset_Supply_Basket','Asset_Travel_Rations','Asset_Village_Clutter')
PARTS={'Handcart','Split firewood','Grain sacks','Pine crate','Tin lantern'}
VIEWS=('01_narrative_props_hero','02_village_clutter_kit')
checks={}


def check(name,ok,**data):checks[name]={'pass':bool(ok),**data}


def saved():
    bpy.ops.wm.open_mainfile(filepath=str(LIB),load_ui=False);s=bpy.context.scene
    assets=sorted(c.name for c in bpy.data.collections if c.name.startswith('Asset_'));bad=[o.name for o in bpy.data.objects if not unit(o)];external=[i.name for i in bpy.data.images if i.users and i.source=='FILE' and not i.packed_file]
    check('library/inventory',assets==sorted(ASSETS) and not bad and not external and not bpy.data.libraries,collections=assets,nonunit_objects=bad,unpacked_images=external)
    work=bpy.data.scenes['Props · Originals'];layers={vl.name:[ch.name for ch in vl.layer_collection.children['04_Props'].children if not ch.exclude] for vl in work.view_layers};check('library/editable_sources',layers=={n:[n] for n in ASSETS},view_layers=layers)
    f=s.objects['Reference · 1.75 m'];p=measure(f);ground=s.objects['Preview ground'];error=[]
    for o in s.objects:
        if o.instance_type!='COLLECTION' or o.instance_collection.name==ASSETS[4]:continue
        ok,hit,_,_=ground.ray_cast((o.location.x,o.location.y,10),(0,0,-1));error.append(abs(hit.z-o.location.z) if ok else 1000)
    check('studio/scale_and_grade',abs(np.ptp(p[:,2])-1.75)<1.e-5 and error and max(error)<.0001,staff_height_m=float(np.ptp(p[:,2])),max_grade_error_m=max(error))
    for i,v in enumerate(VIEWS,1):
        s.frame_set(i);check(v+'/camera',s.camera and s.camera.name==v and (s.render.resolution_x,s.render.resolution_y,s.render.resolution_percentage)==(1280,720,100) and s.render.engine=='BLENDER_EEVEE',camera=s.camera.name,engine=s.render.engine)


def cast(s,start,direction,length=5.):
    hit,p,_,i,o,_=s.ray_cast(bpy.context.evaluated_depsgraph_get(),start,direction,distance=length)
    if not hit:return None,None
    return p,o.data.materials[o.data.polygons[i].material_index]


def link(name):
    bpy.ops.wm.read_factory_settings(use_empty=True);s=bpy.context.scene
    with bpy.data.libraries.load(str(LIB),link=True) as (all_data,dst):
        if name not in all_data.collections:raise KeyError(name)
        dst.collections=[name]
    col=dst.collections[0];s.collection.children.link(col);bpy.context.view_layer.update();objs=list(col.all_objects)
    imported=[c.name for c in bpy.data.collections if c.library];check(name+'/link',col.library and col.asset_data and imported==[name] and col.instance_offset.length<1.e-7 and not bpy.data.lights and not bpy.data.cameras and objs and all(o.type=='MESH' and len(o.users_collection)==1 for o in objs),source_meshes=[o.name for o in objs],imported_collections=imported)
    bounds=[];counts={};stats={};material_names=set();bad=[]
    for o in objs:
        if not unit(o) or o.parent or o.modifiers:bad.append(o.name)
        p=measure(o);bounds.append(p);m=o.data;m.calc_loop_triangles();counts[o.name]=len(m.loop_triangles);verts=np.array([v.co[:] for v in m.vertices]);lo,hi=verts.min(0),verts.max(0);center=(lo+hi)/2;center[2]=lo[2]
        if name!=ASSETS[4] and max(abs(center))>.0001:bad.append(o.name+' pivot')
        material_names.update(mat.name for mat in m.materials if mat)
    p=np.concatenate(bounds);lo,hi=p.min(0),p.max(0);size=hi-lo;bottom=(lo+hi)/2;bottom[2]=lo[2]
    check(name+'/triangles',min(counts.values())>=300,triangles=sum(counts.values()),tris_by_mesh=counts)
    if name==ASSETS[4]:
        above=p[p[:,2]>=hi[2]-.0008];mid=(above.max(0)+above.min(0))/2
        proper=len(objs)==1 and np.linalg.norm(mid)<.018 and max(np.ptp(above[:,:2],axis=0))<.065 and abs(hi[2])<.0001 and -.78<lo[2]<-.62 and objs[0].location.length<1.e-6
        stats['top_contact_m']=mid.tolist();stats['tip_z_m']=float(lo[2]);stats['pivot']='hanging loop'
    else:proper=max(abs(bottom))<.0001;stats['bottom_center_m']=bottom.tolist()
    check(name+'/origin_scale',proper and not bad and np.isfinite(p).all(),size_m=size.tolist(),bad=bad,**stats)
    if name==ASSETS[5]:check('clutter/independent_parts',set(counts)==PARTS and len({o.data.as_pointer() for o in objs})==5,parts=sorted(counts))
    else:
        axis=(2,0,2,0,2)[ASSETS.index(name)];target=(.9,2.6,1.1,.6,.7)[ASSETS.index(name)];measured=max(size[:2]) if name==ASSETS[3] else size[axis]
        check(name+'/size',abs(measured-target)<target*.12,target_m=target,measured_m=float(measured))
    if name==ASSETS[0]:
        q,water=cast(s,(0,0,hi[2]+.1),(0,0,-1));bs=water.node_tree.nodes.get('Principled BSDF') if water else None
        rough=bs.inputs['Roughness'].default_value if bs else 1;trans=bs.inputs['Transmission Weight'].default_value if bs else 0;ior=bs.inputs['IOR'].default_value if bs else 0
        wetted=q.z/hi[2] if q else -1;check('rain/half_full_water',.41<wetted<.59 and rough<=.15 and trans>=.80 and abs(ior-1.333)<.025,level_fraction=float(wetted),material=water.name if water else None,roughness=rough,transmission=trans,ior=ior)
    if name==ASSETS[1]:
        o=objs[0];m=o.data;slots=list(m.materials);idx=next(i for i,v in enumerate(slots) if v.name.startswith('Blight_Hard_Crust'));crust=slots[idx]
        patch=np.array([f.center[:] for f in m.polygons if f.material_index==idx]);span=np.ptp(patch,axis=0)
        ramp=next(n.color_ramp for n in crust.node_tree.nodes if n.label=='Weathered stock');c=np.array(ramp.elements[-1].color[:3]);swatch=''.join(f'{v:02x}' for v in np.round(np.where(c<=.0031308,12.92*c,1.055*c**(1/2.4)-.055)*255).astype(int));rough=crust.node_tree.nodes['Principled BSDF'].inputs['Roughness']
        check('trough/mineral_deposit',len(patch)>40 and span[0]>1.85 and span[1]>.40 and span[2]>.075 and swatch=='52264f' and rough.is_linked,crust_faces=len(patch),extent_xyz_m=span.tolist(),srgb_swatch=swatch)
        # Last contact in the high rear section should be an open U, not a flattened decorative beam.
        back_y=hi[1]-.21;xx=np.arange(.25,1.12,.006);hits=[(x,q.z) for x in xx for q,mat in [cast(s,(x,back_y,1.4),(0,0,-1))] if q and q.z>.72 and mat and mat.name in ('Trough_Adzed_Heartwood','Trough_Weathered_Log_Bark','Trough_Exposed_Endgrain')];xx,zz=np.transpose(hits);left=zz[xx<xx.min()+.035].max();right=zz[xx>xx.max()-.035].max();middle=zz[(xx>np.mean(xx)-.034)&(xx<np.mean(xx)+.034)].min();check('trough/open_spout',min(left,right)-middle>.035,open_bore_depth_m=float(min(left,right)-middle),width_m=float(np.ptp(xx)))
    if name==ASSETS[2]:
        o=objs[0];vein=next(m for m in o.data.materials if 'Inner_Veins' in m.name);bs=vein.node_tree.nodes['Principled BSDF'];strength=bs.inputs['Emission Strength'].default_value;ids=np.array([f.material_index for f in o.data.polygons]);n=int(np.sum(ids==list(o.data.materials).index(vein)));others=[m.node_tree.nodes['Principled BSDF'].inputs['Emission Strength'].default_value for m in o.data.materials if m!=vein]
        areas=np.asarray([f.area for f in o.data.polygons]);ratio=float(areas[ids==list(o.data.materials).index(vein)].sum()/areas.sum())
        check('crystal/recessed_emission',strength>0 and n>8 and max(others)==0 and 0<ratio<.025,vein_area_fraction=ratio,vein_faces=n,vein_strength=strength,other_emission=max(others))
    if name==ASSETS[3]:
        check('basket/weave_and_contents',all(any(t in m for m in material_names) for t in ('wicker','bandage_white_linen','herb_stem','herb_sage','hemp_rope')),materials=sorted(material_names))
    if name==ASSETS[4]:
        hole,_=cast(s,(0,-.20,-.064),(0,1,0),.35);hits=[cast(s,(x,-.20,-.064),(0,1,0),.35)[0] for x in np.arange(-.065,.066,.001)]
        left=any(q is not None and q.x<-.014 for q in hits);right=any(q is not None and q.x>.014 for q in hits)
        check('rations/open_hanging_eye',hole is None and left and right and all(any(k in m for m in material_names) for k in ('ration_sail_canvas','waterskin_oiled_leather','hemp_rope')),open_center=hole is None,cord_on_both_sides=left and right,materials=sorted(material_names))


def image(name):
    path=OUT/(name+'.png')
    with path.open('rb') as f:
        if f.read(8)!=b'\x89PNG\r\n\x1a\n':raise ValueError('Not PNG')
    pixels.OUT=OUT;pixels.probe_image(name);checks[name+'/PNG']=pixels.checks.pop(name+'_png')
    a=oiio.ImageBuf(str(path)).get_pixels(oiio.FLOAT)[:,:,:3];regions=[(26,89,798,285),(845,89,409,285)]
    panels=[(26,440,358,222),(401,440,270,222),(688,440,334,222),(1040,440,192,222)] if name==VIEWS[0] else [(26+i*311,437,293,224) for i in range(4)]
    diffs=[float(np.percentile(v,97)-np.percentile(v,3)) for x,y,w,h in regions+panels for v in [a[y+5:y+h-5,x+5:x+w-5,:]]];check(name+'/subjects',min(diffs)>.06,interpercentile_contrast=diffs)


def main():
    def run(key,fn,*args):
        try:fn(*args)
        except Exception as e:check(key,False,error=f'{type(e).__name__}: {e}')
    run('library/open',saved)
    for name in ASSETS:run(name,link,name)
    for name in VIEWS:run(name,image,name)
    failed=[k for k,v in checks.items() if not v['pass']];status='FAIL' if failed else 'PASS';report=dict(stage='2D',status=status,blender=bpy.app.version_string,build_hash=bpy.app.build_hash.decode(),failed=failed,checks=checks)
    OUT.mkdir(exist_ok=True,parents=True);(OUT/'qa_stage2d.json').write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8');print(f'Stage 2D {status}: {len(checks)} checks')
    if failed:raise SystemExit('Failed QA: '+', '.join(failed))


if __name__=='__main__':main()
