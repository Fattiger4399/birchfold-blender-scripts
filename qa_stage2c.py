"""Reopen, link and actually instance the saved meshes; this gate has no generator dependency."""
import json
import sys
import tempfile
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(Path(__file__).resolve().parent))
from qa_stage2b import measure, unit
from qa_stage2a import probe_image
import qa_stage2a as pixels

OUT=ROOT/'renders/stage_2/nature'
TREES=[f'Asset_{kind}_{variant}' for kind in ('Spruce_Healthy','Spruce_Blighted','Birch_Autumn') for variant in 'ABC']
HEIGHTS=dict(zip(TREES,(9,12,15,8,10.5,13,7,9,11)))
FLOOR=['Asset_'+name for name in ('Fern_Cluster','Forest_Grass','Hemostasis_Herb','Curled_Sedge','Wet_Boulder_A','Wet_Boulder_B','Stream_Pebbles')]
checks={}


def check(k,ok,**fields):
    checks[k]={'pass':bool(ok),**fields}


def saved(path,names,view):
    bpy.ops.wm.open_mainfile(filepath=str(path),load_ui=False);s=bpy.context.scene;s.view_layers[0].update()
    found=sorted(c.name for c in bpy.data.collections if c.name.startswith('Asset_'));bad=[o.name for o in bpy.data.objects if not unit(o)]
    missing=[im.name for im in bpy.data.images if im.source=='FILE' and im.users and not im.packed_file]
    check(path.stem+'/inventory',found==sorted(names) and not bad and not missing and not bpy.data.libraries,collections=found,nonunit=bad,unpacked_images=missing,external_libraries=len(bpy.data.libraries))
    displays=[o for o in s.objects if o.instance_collection and o.instance_type=='COLLECTION' and not o.hide_render];ref=s.objects['Reference · 1.75 m'];v=measure(ref);bottom=v[:,2].min();height=np.ptp(v[:,2]);shown=sorted(o.instance_collection.name for o in displays)
    check(path.stem+'/sheet',s.camera.name==view and s.render.engine=='BLENDER_EEVEE' and (s.render.resolution_x,s.render.resolution_y,s.render.resolution_percentage)==(1280,720,100) and shown==sorted(names) and abs(height-1.75)<.0001 and abs(bottom)<.0001,
          reference_height_m=float(height),reference_ground_m=float(bottom),camera=s.camera.name,preview_instances=shown)
    grade=s.objects['Preview ground'];errors=[]
    for o in [*displays,ref]:
        hit,place,_,_=grade.ray_cast((o.location.x,o.location.y,5),(0,0,-1),distance=8)
        if not hit:raise ValueError('No grade under '+o.name)
        errors.append(abs(place.z-o.location.z))
    check(path.stem+'/grade',max(errors)<.0001,preview_max_contact_error_m=max(errors))
    # A nonblack header must not let a missing specimen pass the PNG check.
    import OpenImageIO as oiio
    from bpy_extras.object_utils import world_to_camera_view
    image=oiio.ImageBuf(str(OUT/(view+'.png'))).get_pixels(oiio.FLOAT);contrast={}
    for j,o in enumerate(sorted(displays,key=lambda o:names.index(o.instance_collection.name))):
        if names==FLOOR:
            x=28+311*(j%4);y=92+287*(j//4);x0,x1,y0,y1=x+10,x+283,y+9,y+196
        else:
            mesh=o.instance_collection.objects[0];bounds=np.asarray([list(world_to_camera_view(s,s.camera,o.location+Vector(p))) for p in mesh.bound_box]);l,b,_=bounds.min(0);r,t,_=bounds.max(0)
            if l<=0 or r>=1 or b<=0 or t>=1:raise ValueError('Clipped silhouette: '+mesh.name)
            x0,x1,y0,y1=int(1280*l),int(1280*r),int(720*(1-t)),int(720*(1-b))
        crop=image[y0:y1,x0:x1,:3];contrast[o.instance_collection.name]=float(max(np.ptp(np.percentile(crop,[2,98],axis=(0,1)),axis=0)))
    check(view+'/specimen_detail',min(contrast.values())>.065,rgb_p98_p02_per_specimen=contrast)
    if names==FLOOR:wet_surface(s,displays)
    else:
        images={n.image for name in names for o in bpy.data.collections[name].objects for m in o.data.materials for n in m.node_tree.nodes if n.type=='TEX_IMAGE' and n.image}
        masks=[]
        for im in sorted(images,key=lambda o:o.name):
            a=np.empty(len(im.pixels),np.float32);im.pixels.foreach_get(a);alpha=a.reshape(-1,4)[:,3]
            masks.append(dict(name=im.name,size=list(im.size),packed=bool(im.packed_file),coverage=float(np.mean(alpha>.5))))
        check('canopy/shared_cutouts',0<len(masks)<=3 and all(row['packed'] and max(row['size'])<=1024 and .1<row['coverage']<.9 for row in masks),atlases=masks)


def wet_surface(s,displays):
    # Read linear roughness through the actual procedural graph. The loaded scene is discarded, never saved.
    import OpenImageIO as oiio
    cams=bpy.data.cameras.new('Roughness sampler');cam=bpy.data.objects.new(cams.name,cams);s.collection.objects.link(cam);s.camera=cam;cams.type='ORTHO'
    for o in s.objects:
        if o!=cam:o.hide_render=True
    r=s.render;r.film_transparent=True;r.resolution_x=r.resolution_y=192;r.image_settings.file_format='OPEN_EXR';r.image_settings.color_mode='RGBA';s.eevee.taa_render_samples=8
    with tempfile.TemporaryDirectory(prefix='wet-film-qa-') as td:
        for obj in displays:
            if obj.instance_collection.name not in FLOOR[-3:]:continue
            source=obj.instance_collection.objects[0];name=source.name
            for m in source.data.materials:
                t=m.node_tree;rough=t.nodes['Principled BSDF'].inputs['Roughness'];output=t.nodes['Material Output'].inputs['Surface'];emission=t.nodes.new('ShaderNodeEmission')
                if rough.is_linked:t.links.new(rough.links[0].from_socket,emission.inputs[0])
                else:emission.inputs[0].default_value=(rough.default_value,)*3+(1,)
                t.links.new(emission.outputs[0],output)
            obj.hide_render=False;target=obj.location+Vector((0,0,source.dimensions.z*.40));cam.location=target+Vector((-.32,-1,.65))*5;cam.rotation_euler=(target-cam.location).to_track_quat('-Z','Y').to_euler();cams.ortho_scale=max(source.dimensions)*1.29
            r.filepath=str(Path(td)/(name+'.exr'));bpy.ops.render.render(write_still=True);a=oiio.ImageBuf(r.filepath).get_pixels(oiio.FLOAT);v=a[:,:,0][a[:,:,3]>.98];low,med,high=map(float,np.percentile(v,[5,50,95]));obj.hide_render=True
            check(name+'/wet_roughness',len(v)>200 and .05<low<.40 and high-low>(.25 if name!=FLOOR[-1] else .045),samples=len(v),linear_p05=low,linear_median=med,linear_p95=high)


def scatter_probe(src,obj):
    # No Realize Instances. Both samples must resolve to the linked mesh ID, not just look alike.
    placements=[(3.,-7.,1.25),(-4.,2.,3.5)];m=bpy.data.meshes.new('QA points');m.from_pydata(placements,[],[]);m.update()
    host=bpy.data.objects.new('QA scattering only',m);bpy.context.scene.collection.objects.link(host)
    ng=bpy.data.node_groups.new('QA collection at two points','GeometryNodeTree')
    for way in ('INPUT','OUTPUT'):ng.interface.new_socket(name='Geometry',in_out=way,socket_type='NodeSocketGeometry')
    nodes=ng.nodes;link=ng.links.new;ci=nodes.new('GeometryNodeCollectionInfo');ci.inputs['Collection'].default_value=src
    scatter=nodes.new('GeometryNodeInstanceOnPoints');link(ci.outputs['Instances'],scatter.inputs['Instance']);link(nodes.new('NodeGroupInput').outputs['Geometry'],scatter.inputs['Points']);link(scatter.outputs['Instances'],nodes.new('NodeGroupOutput').inputs['Geometry'])
    host.modifiers.new('GN instancing smoke','NODES').node_group=ng;bpy.context.view_layer.update();graph=bpy.context.evaluated_depsgraph_get()
    places=[];sources=set();ev=None
    for inst in graph.object_instances:
        if inst.is_instance and inst.object.type=='MESH' and inst.parent and inst.parent.original==host:
            ev=inst.object;places.append(tuple(inst.matrix_world.translation));sources.add(ev.original.data.as_pointer())
    ok=sorted(places)==sorted(placements) and sources=={obj.data.as_pointer()};return ok,places,ev


def item(path,name,tree):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    with bpy.data.libraries.load(str(path),link=True) as (src,dst):
        if name not in src.collections:raise KeyError(name)
        dst.collections=[name]
    col=dst.collections[0];objects=list(col.all_objects);imported=sorted(c.name for c in bpy.data.collections if c.library)
    check(name+'/Link',len(objects)==1 and objects[0].type=='MESH' and col.asset_data and imported==[name] and not bpy.data.cameras and not bpy.data.lights and not bpy.data.worlds,
          object_count=len(objects),imported_collections=imported)
    obj,=objects;ok,placements,ev=scatter_probe(col,obj);check(name+'/GN',ok,instance_count=len(placements),same_source_mesh=ok)
    if ev is None:raise ValueError('Geometry Nodes produced no mesh instance')
    # Vertices are in the original source object's metre coordinates, not in the QA emitter's frame.
    m=ev.data;v=np.empty(len(m.vertices)*3,'f');m.vertices.foreach_get('co',v);v=v.reshape(-1,3);lo,hi=v.min(0),v.max(0);bottom=(lo+hi)/2;bottom[2]=lo[2]
    check(name+'/origin',np.isfinite(v).all() and max(abs(bottom))<.0001 and np.allclose(np.asarray(obj.matrix_basis),np.eye(4),atol=1e-7,rtol=0) and col.instance_offset.length<1e-7 and obj.parent is None,
          bottom_center_xyz_m=bottom.tolist(),height_m=float(hi[2]-lo[2]),scale=list(obj.scale))
    m.calc_loop_triangles();obj.data.calc_loop_triangles();base=len(obj.data.loop_triangles);evaluated=len(m.loop_triangles);strict=(2500,6500) if tree else (150,800)
    intervals=2000<=evaluated<=8000 if tree else evaluated>=100
    mats=[mat.name for mat in m.materials if mat and mat.node_tree and any(n.type=='BSDF_PRINCIPLED' for n in mat.node_tree.nodes)]
    check(name+'/budget',intervals and strict[0]<=base<=strict[1] and base==evaluated and not obj.modifiers and len(mats)==len(m.materials)>0,
          base_tris=base,evaluated_tris=evaluated,production_range=list(strict),material_slots=mats)
    if tree:
        foot=v[v[:,2]<lo[2]+1.e-5,:2];root=(foot.min(0)+foot.max(0))/2
        check(name+'/root_flare',np.max(np.abs(root))<.0001 and min(np.ptp(foot,axis=0))>.10,ground_contact_center_m=root.tolist(),root_spread_m=np.ptp(foot,axis=0).tolist())
        check(name+'/height',abs(hi[2]-HEIGHTS[name])<.65,target_m=HEIGHTS[name],measured_m=float(hi[2]))


def main():
    def run(key,func,*args):
        try:func(*args)
        except Exception as e:check(key,False,error=f'{type(e).__name__}: {e}')
    pixels.OUT=OUT
    for stem,names,view in (('nature_trees',TREES,'01_trees_lineup'),('nature_foliage_rocks',FLOOR,'02_foliage_and_rocks')):
        path=ROOT/'02_assets/foliage'/(stem+'.blend');run(stem,saved,path,names,view)
        for name in names:run(name,item,path,name,names is TREES)
        def image(v):
            with (OUT/(v+'.png')).open('rb') as f:
                if f.read(8)!=b'\x89PNG\r\n\x1a\n':raise ValueError('Image is not PNG')
            probe_image(v);checks[v+'/PNG']=pixels.checks.pop(v+'_png')
        run(view,image,view)
    failed=[k for k,r in checks.items() if not r['pass']];status='FAIL' if failed else 'PASS'
    OUT.mkdir(parents=True,exist_ok=True);report=dict(stage='2C',status=status,blender=bpy.app.version_string,build_hash=bpy.app.build_hash.decode(),failed=failed,checks=checks)
    (OUT/'qa_stage2c.json').write_text(json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf8');print(f'Stage 2C {status}: {len(checks)} checks')
    if failed:raise SystemExit('Failed QA: '+', '.join(failed))


if __name__=='__main__':main()
