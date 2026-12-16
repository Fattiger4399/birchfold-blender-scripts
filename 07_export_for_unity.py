"""Run with the AGENTS.md Blender --background --factory-startup --python-exit-code 1 --python scripts/07_export_for_unity.py.
The default prepares, bakes, verifies, then publishes. A failed bake can resume one asset at a time.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import bpy

ROOT=Path(__file__).resolve().parents[1]; SCRIPTS=ROOT/'scripts';sys.path.insert(0,str(SCRIPTS))
from asset_library_paths import library_paths

BLENDER=Path(r'C:\Program Files\Blender Foundation\Blender 5.2\blender.exe');MASTER=ROOT/'04_master/birchfold_master.blend';OUT=ROOT/'05_unity_export';WORK=ROOT/'.unity7-work';PACKAGE=WORK/'package'

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def dump(path,data):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.writing');tmp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf8');tmp.replace(path)

def load(path):return json.loads(path.read_text('utf8'))

def source_hashes():return {p.relative_to(ROOT).as_posix():sha(p) for p in [MASTER,*sorted(library_paths('ch01'))]}

def child(script,*args,master=False):
    cmd=[str(BLENDER),'--background','--factory-startup',*([str(MASTER)] if master else []),'--threads','4','--python-exit-code','1','--python',str(SCRIPTS/script),'--',*map(str,args)];subprocess.run(cmd,check=True,cwd=ROOT)

def scene_reference(s):
    def matrix(o):return [list(row) for row in o.matrix_world]
    markers={m.camera.name:m.frame for m in s.timeline_markers if m.camera};cameras=[];lights=[]
    for o in s.objects:
        d=o.data
        if o.type=='CAMERA':cameras.append(dict(name=o.name,matrix_blender=matrix(o),frame=markers.get(o.name),type=d.type,lens_mm=d.lens,sensor_mm=[d.sensor_width,d.sensor_height],sensor_fit=d.sensor_fit,shift=[d.shift_x,d.shift_y],ortho_scale=d.ortho_scale,clip_m=[d.clip_start,d.clip_end]))
        if o.type=='LIGHT':lights.append(dict(name=o.name,matrix_blender=matrix(o),type=d.type,color_linear=list(d.color),blender_energy=d.energy,temperature_K=d.temperature if d.use_temperature else None,area_size_m=[d.size,d.size_y] if d.type=='AREA' else None,angle_rad=d.angle if d.type=='SUN' else None))
    return dict(scene=s.name,space='Blender metres; cameras look along local -Z, local Y up; Blender light energy is a reference, not a Unity intensity.',aspect=[s.render.resolution_x,s.render.resolution_y],cameras=cameras,lights=lights)

def prepare():
    from unity7_placements import inventory,export_placements
    from unity7_terrain import export_terrain
    bpy.ops.wm.open_mainfile(filepath=str(MASTER),load_ui=False);s=bpy.context.scene;s.frame_set(21);src=source_hashes();jobs=[]
    for name,item in sorted(inventory(s).items()):
        job={'name':name,'library':Path(item.library.filepath).name if item.library else ''};job['collection' if isinstance(item,bpy.types.Collection) else 'object']=item.name;jobs.append(job)
    # Publish this marker last: incomplete geometry/placements must never be reused as a complete pass.
    export_terrain(s,PACKAGE);stats=export_placements(s,PACKAGE);(PACKAGE/'README.md').write_bytes((SCRIPTS/'unity7_import_notes.md').read_bytes());dump(PACKAGE/'data/scene_reference.json',scene_reference(s));dump(WORK/'survey.json',dict(source=src,jobs=jobs,stats=stats));print('Survey complete:',stats,flush=True)

def bake(survey):
    code=sha(SCRIPTS/'unity7_assets.py');rows=[];source_key=hashlib.sha256(json.dumps(survey['source'],sort_keys=True).encode()).hexdigest();asset_cache=WORK/('bakes-'+source_key[:12]+'-'+code[:12]);asset_cache.mkdir(exist_ok=True)
    for i,job in enumerate(survey['jobs'],1):
        # A source or code change invalidates the cache; the exporter writes baked PNG/FBX before its receipt.
        receipt=asset_cache/f'{i:02}.json';request=asset_cache/f'{i:02}.jobs.json';existing=load(receipt)[0] if receipt.exists() else {};paths=[existing.get('fbx',''),*(m.get('base_color','') for m in existing.get('materials',[]))]
        if existing.get('name')!=job['name'] or not all((PACKAGE/p).is_file() for p in paths):
            print(f'[{i}/{len(survey["jobs"])}] {job["name"]}',flush=True);dump(request,[job]);child('unity7_assets.py','--jobs',request,'--out',PACKAGE,'--result',receipt,master=True)
        row=load(receipt)[0];assert row['name']==job['name'];row['source']=job;rows.append(row)
    for row in rows:
        for m in row['materials']:m['alpha_clip']=m['alpha_mode']=='CLIP'
    water=load(PACKAGE/'terrain/terrain_meta.json')['water'];dump(PACKAGE/'material_manifest.json',dict(version=1,source=survey['source'],target='Unity 6 / URP',models=rows,water=water,import_settings={'scale_factor':1,'use_file_scale':True,'bake_axis_conversion':True,'world':'Unity east +X, up +Y, north +Z; (x,y,z) Blender -> (x,z,y) Unity','base_color':'sRGB; clipping uses PNG alpha','normal':'Texture Type: Normal map, tangent space OpenGL/+Y; no green inversion','roughness':'Linear grayscale; URP smoothness = 1 - roughness','emission':'sRGB map to linear, multiplied by emission_strength unless documented otherwise','points':'Vertex Color.R supplied in linear space; see terrain/terrain_meta.json'}));assert source_hashes()==survey['source']

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=['all','prepare','bake','finish'],default='all');args=parser.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []);assert Path(bpy.app.binary_path).samefile(BLENDER)
    if OUT.exists():raise FileExistsError(f'Existing handoff is preserved: {OUT}. Move or archive it before rebuilding.')
    PACKAGE.mkdir(exist_ok=True,parents=True)
    if args.phase in ('all','prepare'):prepare()
    survey=load(WORK/'survey.json');assert survey['source']==source_hashes(), 'Source changed since survey'
    if args.phase in ('all','bake'):bake(survey)
    if args.phase in ('all','finish'):
        (PACKAGE/'README.md').write_bytes((SCRIPTS/'unity7_import_notes.md').read_bytes());child('qa_stage7_unity_export.py','--package',PACKAGE);assert survey['source']==source_hashes();os.rename(PACKAGE,OUT);print('Published',OUT,flush=True)

if __name__=='__main__':main()
