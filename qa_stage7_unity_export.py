"""Independent read-back of the actual Stage 7 package. Run in the prescribed Blender, not normal Python."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import bpy
from io_scene_fbx.parse_fbx import parse
import numpy as np
import OpenImageIO as oiio
from mathutils import Matrix, Vector

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from asset_library_paths import migrated_path
from qa_stage5 import actual
from unity7_placements import inventory
MASTER=ROOT/'04_master/birchfold_master.blend'

def load(file):return json.loads(file.read_text('utf8'))

def check(ok,msg):
    if not ok:raise ValueError(msg)

def file(root,path,ext):
    p=(root/path).resolve();check(p.is_relative_to(root) and p.is_file() and p.suffix.lower()==ext and p.stat().st_size>0,f'Missing or unsafe {path}');return p

def pixel(p):
    b=oiio.ImageBuf(str(p));sp=b.spec();check(not b.has_error and sp.width>0,f'PNG decode: {p}');a=b.get_pixels(oiio.UINT8);check(a is not None and a.ndim==3,f'Missing PNG pixels: {p}');return a

def sub(node,key):return next(x for x in node.elems if x.id==key)

def fbx(root,p,water=False):
    tree,version=parse(str(file(root,p,'.fbx')));objects=sub(tree,b'Objects');meshes=[e for e in objects.elems if e.id==b'Geometry' and e.props[-1]==b'Mesh'];check(len(meshes)==1,'Expected flattened per-asset FBX: '+p);mesh=meshes[0]
    verts=np.asarray(sub(mesh,b'Vertices').props[0]).reshape(-1,3);xyz=verts[:,[0,2,1]]*np.array([.01,-.01,.01]);inds=np.asarray(sub(mesh,b'PolygonVertexIndex').props[0]);check(np.isfinite(xyz).all() and len(inds)>0 and np.max(np.where(inds<0,~inds,inds))<len(verts),'Invalid mesh indices '+p)
    uv=sub(mesh,b'LayerElementUV');coords=np.asarray(sub(uv,b'UV').props[0]);check(coords.size>4 and np.isfinite(coords).all() and np.ptp(coords)>.01,'Missing UV coordinates: '+p)
    mats=[e.props[1].split(b'\0')[0].decode() for e in objects.elems if e.id==b'Material'];check(bool(mats),'No real FBX materials: '+p)
    for video in [e for e in objects.elems if e.id==b'Video']:
        image=sub(video,b'RelativeFilename').props[0].decode().replace('\\','/');file(root,(Path(p).parent/image).as_posix(),'.png')
    axis={e.props[0]:e.props[-1] for e in sub(sub(tree,b'GlobalSettings'),b'Properties70').elems};check(axis[b'UpAxis']==1 and axis[b'UnitScaleFactor']==1 and axis[b'CoordAxis']==0,'Unexpected FBX basis: '+p)
    if water:
        color=sub(mesh,b'LayerElementColor');rgba=np.asarray(sub(color,b'Colors').props[0]).reshape(-1,4);r=rgba[:,0];check(np.isfinite(rgba).all() and 0<=r.min()<1e-5 and .99999<r.max()<=1 and len(np.unique(r))>8 and len(np.unique(rgba[:,1]))>256,'Invalid clear/plume vertex colors')
        indices=np.where(inds<0,~inds,inds);ci=np.asarray(sub(color,b'ColorIndex').props[0]);vcols=np.zeros((len(verts),4));vcols[indices]=rgba[ci];check(np.array_equal(vcols[indices],rgba[ci]),'Water color is not a unique point attribute');probes=load(root/'terrain/terrain_meta.json')['water']['probes'];check(vcols[probes['spring']['index'],0]==0 and vcols[probes['deepest']['index'],0]==1 and vcols[probes['outlet']['index'],0]==1 and vcols[probes['outlet']['index'],1]<.1,'Water head/peak/outlet red and source green reversed')
    return xyz,int(np.sum(inds<0)),mats

def terrain(out,s):
    raw=file(out,'terrain/terrain_carved_513.raw','.raw');check(raw.stat().st_size==526338,'RAW must be exactly 526338 bytes');m=load(out/'terrain/terrain_meta.json');check((m['width_x'],m['length_z'])==(500.,325.) and np.isclose(m['max_height']-m['min_height'],m['height_range']),'Invalid world bounds');a=np.fromfile(raw,'<u2').reshape(513,513);z=m['min_height']+a.astype('d')/65535*m['height_range'];land=s.objects['Terrain_Surface'];err=[]
    for iy in range(3,513,23):
        for ix in range(2,513,29):
            hit,p,_,_=land.ray_cast((ix*500/512,iy*325/512,160),(0,0,-1));check(hit,'Terrain grid ray missed');err.append(abs(z[iy,ix]-p.z))
    check(max(err)<=m['height_range']/65535*.51+2e-5,'Height mismatch, wrong byte order or flipped RAW')
    masks=['farmland_mask','road_mask','stream_bank_mask','blight_mask','slope_rock_mask'];ranges={}
    for n in masks:
        im=pixel(file(out,'terrain/'+n+'.png','.png'));check(im.shape==(1024,1024,1) and int(im.max())>int(im.min()),'Invalid grayscale mask: '+n);ranges[n]=[int(im.min()),int(im.max())]
        if n!='slope_rock_mask':
            src=pixel(ROOT/'01_data'/(n+'.png'))[:,:,0];h,w=src.shape;xy=np.arange(8,1024,13);yy,xx=np.meshgrid(xy,xy,indexing='ij');ref=src[np.minimum(h-1,((yy+.5)*h/1024).astype(int)),np.minimum(w-1,((xx+.5)*w/1024).astype(int))];check(np.abs(im[yy,xx,0].astype(float)-ref).mean()<2.5,'Mask orientation/alignment: '+n)
    xyz,_,_=fbx(out,'models/Stream_Water.fbx',True);o=s.objects['Stream_Water'];p=np.empty(len(o.data.vertices)*3,'f');o.data.vertices.foreach_get('co',p);points=p.reshape(-1,3)@np.asarray(o.matrix_world)[:3,:3].T+np.asarray(o.matrix_world)[:3,3];check(points.shape==xyz.shape and np.allclose(xyz,points,atol=.0002,rtol=0),'Water world coordinates differ from master')
    return dict(raw_bytes=raw.stat().st_size,max_sample_error_m=max(err),height_range_m=[m['min_height'],m['max_height']],mask_ranges=ranges,water_vertices=len(xyz))

def world(rows):
    v=np.array(rows,'d');x,y,z=v[:,3:6].T;cx,cy,cz=np.cos(x),np.cos(y),np.cos(z);sx,sy,sz=np.sin(x),np.sin(y),np.sin(z);r=np.stack((cz*cy,cz*sy*sx-sz*cx,cz*sy*cx+sz*sx,sz*cy,sz*sy*sx+cz*cx,sz*sy*cx-cz*sx,-sy,cy*sx,cy*cx),axis=1).reshape(-1,3,3);return np.concatenate((r*v[:,None,6:],v[:,:3,None]),axis=2)

def placements(out,s,keys):
    placements=load(out/'data/unity_placements.json')['placements'];cats=Counter(t['category'] for t in placements);sites=Counter(t['site_id'] for t in placements if t['site_id']);check(len({r['name'] for r in placements})==len(placements) and set(sites)=={f'{k:02}' for k in range(1,7)},'Missing station or duplicate placement');static_err=0
    for t in placements:
        original=s.objects[t['name']];row=t['position']+t['rotation_euler_xyz']+t['scale'];check(t['asset'] in keys,'Missing placement model '+t['asset']);static_err=max(static_err,float(np.max(np.abs(world([row])[0]-np.array(original.matrix_world)[:3]))))
    check(cats['architecture']==16 and cats['diorama']==358 and len(placements)==439 and static_err<5e-5,'Incorrect static counts or placement')
    blocks={o.name:b for o,b in actual(s.objects['Terrain_Surface'],bpy.context.evaluated_depsgraph_get()).items()};doc=load(out/'data/unity_scatter_instances.json');counts={};peak=0
    for g in doc['groups']:
        name=g['asset'];check(name in keys and name not in counts,'Missing or duplicate GN prototype '+name);ref=blocks[name];counts[name]=len(ref);check(len(ref)==g['count']==len(g['instances']),'Wrong group length '+name);value=world(g['instances']);peak=max(peak,float(np.max(np.abs(value-ref[:,:3,:]))));check(np.allclose(value,ref[:,:3,:],rtol=2e-6,atol=2e-6),'GN transform mismatch '+name)
    check(set(counts)==set(blocks) and sum(counts.values())==doc['header']['count']==344396,'GN inventory incomplete');return dict(static_total=len(placements),architecture=cats['architecture'],poi=sum(sites.values()),per_site=dict(sites),static_categories=dict(cats),instances=sum(counts.values()),instances_per_asset=counts,max_static_error=static_err,max_scatter_error=peak)

def assets(out,models,keys):
    cache={};leaves=0;references=set();total_tris=0
    def stats(path):
        if path not in cache:
            img=pixel(file(out,path,'.png'));cache[path]=[img.shape,list(map(int,img.min((0,1)))),list(map(int,img.max((0,1))))]
        return cache[path]
    prototypes=inventory(bpy.context.scene);dg=bpy.context.evaluated_depsgraph_get();source_bounds_error=0.
    for item in models:
        name=item['name'];src=prototypes[name];iscol=isinstance(src,bpy.types.Collection);lo=np.repeat(np.inf,3);hi=-lo;nv=nt=0
        for o in (src.all_objects if iscol else [src]):
            if o.type!='MESH':continue
            e=o.evaluated_get(dg);me=e.data;p=np.empty(len(me.vertices)*3,'f');me.vertices.foreach_get('co',p);m=np.asarray(Matrix.Translation(-src.instance_offset) @ e.matrix_world if iscol else Matrix.Identity(4));p=p.reshape(-1,3)@m[:3,:3].T+m[:3,3];lo=np.minimum(lo,p.min(0));hi=np.maximum(hi,p.max(0));nv+=len(p);me.calc_loop_triangles();nt+=len(me.loop_triangles)
        xyz,num,mats=fbx(out,item['fbx']);delta=float(np.max(np.abs(np.array([xyz.min(0),xyz.max(0)])-[lo,hi])));source_bounds_error=max(source_bounds_error,delta);check(nt==num and nv==len(xyz) and delta<.002,'FBX does not match original evaluated geometry: '+name);total_tris+=num;check(num==item['triangles'] and len(xyz)==item['vertices'] and np.allclose([xyz.min(0),xyz.max(0)],item['bounds_blender'],atol=.0005), 'FBX geometry/pivot: '+name);slots=item['materials'];check(set(mats)=={m['name'] for m in slots},'Manifest vs FBX materials: '+name);check([m['slot'] for m in slots]==list(range(len(slots))),'Material ordering: '+name)
        for m in slots:
            for field in ('base_color','roughness','normal'):check(m.get(field),'Missing '+field+' '+name)
            for key in ('base_color','roughness','normal','emission','metallic_map','alpha','alpha_map'):
                path=m.get(key)
                if not path:continue
                shape,lo,hi=stats(path);check(tuple(shape[:2])==(item['resolution'],)*2,'Texture resolution: '+path);references.add(path)
                if key=='base_color':check(max(hi[:3])>5,'Empty albedo: '+path)
                if key=='normal':check(shape[2]>=3 and hi[2]>140,'Empty tangent normals: '+path)
            if m['alpha_clip']:
                b=stats(m['base_color']);check(m.get('alpha') and b[0][2]==4 and b[1][3]<16 and b[2][3]>235,'Missing leaf opacity '+name);src=m['shader_recipe']['source'];stats(src);references.add(src);leaves+=1
            if m['emission_strength']>0:check(m.get('emission') and max(stats(m['emission'])[2][:3])>0,'Missing emissive map: '+name)
    check({i['name'] for i in models}==keys and len(models)==len(keys) and leaves==9,'Incomplete source inventory/alpha foliage');return dict(independent_assets=len(models),fbx_including_water=len(models)+1,referenced_textures=len(references),alpha_clip_slots=leaves,triangles_in_prototypes=total_tris,max_fbx_bounds_error_vs_source_m=source_bounds_error)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--package',type=Path,default=ROOT/'05_unity_export');args=parser.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []);out=args.package.resolve();data=load(out/'material_manifest.json');bpy.ops.wm.open_mainfile(filepath=str(MASTER),load_ui=False);s=bpy.context.scene;s.frame_set(21);keys=set(inventory(s));report={}
    for path,digest in data['source'].items():
        with migrated_path(path).open('rb') as handle:check(digest==hashlib.file_digest(handle,'sha256').hexdigest(),'Changed source '+path)
    report.update(terrain(out,s));report.update(placements(out,s,keys));report.update(assets(out,data['models'],keys));from unity7_preview import plate
    report['preview']=plate(out,data['models']).relative_to(ROOT).as_posix();report['status']='PASS';path=out/'data/qa_stage7.json';path.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8');print('PASS: {independent_assets} assets (+ water), {architecture} architecture, {poi} POI, {static_total} total static, {instances} GN instances, {referenced_textures} textures; RAW {raw_bytes} bytes'.format(**report),flush=True)

if __name__=='__main__':main()
