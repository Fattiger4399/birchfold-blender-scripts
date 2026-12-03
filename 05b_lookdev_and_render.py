"""Lookdev and four final Cycles plates. No args = publish; -- --preview-dir <empty temp dir> [--source <blend>] never writes the project."""
import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import bpy
import numpy as np
import OpenImageIO as oiio
from mathutils import Vector

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from stage4_site import folder,MASTER

OUT=ROOT/'renders/stage_5'
VIEWS=('01_plate02_church_ridge_vista','02_bg3_tactical_village','03_bg3_tactical_birch_gate','04_hero_rift_hollow_05')

def stamp():return datetime.now(timezone.utc).isoformat(timespec='milliseconds')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def pixels(path,w,h):
    im=oiio.ImageBuf(str(path));spec=im.spec()
    if (spec.width,spec.height)!=(w,h):raise ValueError(f'Invalid dimensions for {path}: {spec.width}x{spec.height}')
    rgb=im.get_pixels(oiio.FLOAT)[:,:,:3];std=float(rgb.std())
    if not np.isfinite(rgb).all() or std<.025:raise ValueError(f'Blank or invalid image {path}: {std}')
    return std

def device(s,backend):
    s.render.engine='CYCLES';s.cycles.device='CPU' if backend=='CPU' else 'GPU'
    p=bpy.context.preferences.addons['cycles'].preferences
    if backend=='CPU':return 'CPU'
    p.compute_device_type=backend;p.refresh_devices()
    for d in p.devices:d.use=d.type==backend
    names=[d.name for d in p.devices if d.use]
    if not names:raise RuntimeError(f'No {backend} device')
    return ', '.join(names)

def smoke(backend):
    # A factory-startup cube has both lit and unlit surfaces; enumeration alone does not run a kernel.
    s=bpy.context.scene;name=device(s,backend);s.cycles.samples=3;s.cycles.use_denoising=False
    r=s.render;r.resolution_x=64;r.resolution_y=48;r.resolution_percentage=100
    with TemporaryDirectory() as tmp:
        path=Path(tmp)/'smoke.png';r.filepath=str(path)
        if 'FINISHED' not in bpy.ops.render.render(write_still=True):raise RuntimeError('Probe failed')
        print('BIRCH_DEVICE '+json.dumps(dict(name=name,stdev=pixels(path,64,48),sha256=sha(path))),flush=True)

def choose():
    attempts=[]
    for backend in ('OPTIX','CUDA','CPU'):
        cmd=[bpy.app.binary_path,'--background','--factory-startup','--debug-cycles','--verbose','2','--python-exit-code','1','--python',str(Path(__file__).resolve()),'--','--probe',backend]
        try:
            run=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding='utf8',errors='replace',timeout=180)
            lines=run.stdout.splitlines();record=next((ln[13:] for ln in lines if ln.startswith('BIRCH_DEVICE ')),None)
            if run.returncode or not record:raise RuntimeError('\n'.join(lines[-12:]))
            verify=json.loads(record);attempts.append(dict(backend=backend,ok=True,**verify));print(f'Hardware kernel probe: {backend} {verify}',flush=True)
            return dict(backend=backend,name=verify['name'],probes=attempts)
        except (OSError,ValueError,RuntimeError,subprocess.TimeoutExpired) as e:
            attempts.append(dict(backend=backend,ok=False,error=str(e)));print(f'{backend} smoke failed: {e}',flush=True)
    raise RuntimeError(f'Every Cycles probe failed: {attempts}')

def ground_eyes(scene,positions):
    # Survey the original mesh datablock, never a GN output or a nearer tree canopy.
    land=scene.objects['Terrain_Surface'];probe=bpy.data.scenes.new('Stage 5 · temporary ground survey')
    bare=bpy.data.objects.new('Bare survey surface',land.data);probe.collection.objects.link(bare);bare.matrix_world=land.matrix_world
    try:
        with bpy.context.temp_override(scene=probe,view_layer=probe.view_layers[0]):
            graph=bpy.context.evaluated_depsgraph_get();out=[]
            for x,y in positions:
                yes,point,_,_,obj,_=probe.ray_cast(graph,(x,y,250),(0,0,-1),distance=420)
                if not yes or obj.original!=bare:raise ValueError(f'No original ground at {x,y}')
                out.append(point.z)
            return out
    finally:bpy.data.objects.remove(bare,do_unlink=True);bpy.data.scenes.remove(probe)

def camera(rig,name):
    cam=rig.objects.get(name)
    if not cam:cam=bpy.data.objects.new(name,bpy.data.cameras.new(name));rig.objects.link(cam)
    cam.data.type='PERSP';cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.clip_start=.05;cam.data.clip_end=6000;cam.data.shift_x=cam.data.shift_y=0
    return cam

def aim(cam,v):cam.rotation_euler=Vector(v).to_track_quat('-Z','Y').to_euler()

def tactical(cam,center,az,distance,points):
    a=math.radians(az);direction=Vector((math.cos(a),math.sin(a),-1)).normalized();cam.location=Vector(center)-direction*distance;aim(cam,direction)
    view=cam.rotation_euler.to_matrix().transposed();p=np.asarray([view@(Vector(pt)-cam.location) for pt in points]);assert p[:,2].max()<-8
    xy=p[:,:2]/-p[:,2,None];lo,hi=xy.min(0),xy.max(0);width=max(hi[0]-lo[0],(hi[1]-lo[1])*16/9)*1.10
    cam.data.lens=36/width;cam.data.shift_x,cam.data.shift_y=(lo+hi)*.5/width

def cameras(s,rig):
    cam=[camera(rig,n) for n in VIEWS]
    def scenic(camera,xy,height,az,dip,lens):
        z,=ground_eyes(s,[xy]);camera.location=(*xy,z+height);a,b=map(math.radians,(az,dip));aim(camera,(math.cos(a),math.sin(a),-math.tan(b)));camera.data.lens=lens
    # Below 20 m AGL the intervening terrain entirely hides the eastern meander from the west shoulder.
    scenic(cam[0],(78,141),25.5,-22.8,19,17.5);cam[0].data.shift_y=-.010
    for c,center,az,dist,roi in [
        (cam[1],(230,60,19),88,200,[(153,49,0),(166,76,4),(195,38,2),(326,40,8),(320,68,4),(325,58,1)]),
        (cam[2],(294,154,36),46,135,[(240,112,0),(249,120,5),(255,190,6),(378,179,4),(388,185,9),(375,194,12)])]:
        heights=ground_eyes(s,[(x,y) for x,y,_ in roi]);tactical(c,center,az,dist,[(x,y,z+h) for (x,y,h),z in zip(roi,heights)])
    cam[1].data.shift_y+=.016;cam[2].data.shift_y-=.018
    scenic(cam[3],(400.1,251.35),1.7,67,5.7,20)
    for i,c in enumerate(cam,21):
        m=s.timeline_markers.get(c.name) or s.timeline_markers.new(c.name,frame=i);m.frame=i;m.camera=c
    s.frame_end=max(24,s.frame_end);s.frame_set(21);s.camera=cam[0];return cam

def srgb(s):
    vals=[int(s[i:i+2],16)/255 for i in (0,2,4)];return tuple(v/12.92 if v<=.04045 else ((v+.055)/1.055)**2.4 for v in vals)

def point(rig,name,loc,watts,*,kelvin=None,color=None):
    o=rig.objects.get(name)
    if o is None:o=bpy.data.objects.new(name,bpy.data.lights.new(name,'POINT'));rig.objects.link(o)
    o.location=loc;light=o.data;light.energy=watts;light.shadow_soft_size=.24 if kelvin else .085;light.use_temperature=kelvin is not None
    if kelvin:light.temperature=kelvin
    light.color=color or (1,1,1)

def dusk(s,rig):
    world=bpy.data.worlds.get('Stage 5 · early autumn') or bpy.data.worlds.new('Stage 5 · early autumn');s.world=world;t=world.node_tree;t.nodes.clear()
    output=t.nodes.new('ShaderNodeOutputWorld');sky=t.nodes.new('ShaderNodeTexSky');sky.name='Nishita · single scattering';sky.sky_type='SINGLE_SCATTERING';sky.sun_elevation=math.radians(14.5);sky.sun_rotation=math.radians(214);sky.sun_disc=False;sky.air_density=1.10;sky.aerosol_density=1.25;sky.ozone_density=1.0
    back=t.nodes.new('ShaderNodeBackground');back.inputs['Strength'].default_value=.23;t.links.new(sky.outputs[0],back.inputs['Color']);t.links.new(back.outputs[0],output.inputs['Surface'])
    sun=s.objects['Low sun · southwest'];az=math.radians(214);sun.rotation_euler=Vector((-math.cos(az),-math.sin(az),-math.tan(sky.sun_elevation))).to_track_quat('-Z','Y').to_euler();sun.data.energy=3.35;sun.data.color=(1,1,1);sun.data.use_temperature=True;sun.data.temperature=4180;sun.data.angle=math.radians(1.8)
    s.objects['Sky bounce · northeast'].data.energy=.085
    home=s.objects['house_01'];church=s.objects['church_01'];shard=next(o for o in s.collection.children['03_Dioramas'].children['POI_05'].objects if o.instance_collection and o.instance_collection.name=='Asset_Blight_Crystal')
    point(rig,'01 · farm lantern',home.matrix_world@Vector((.76,-4.98,1.705)),30,kelvin=2600)
    point(rig,'06 · church narthex',church.matrix_world@Vector((-8.54,1.52,2.36)),38,kelvin=2600)
    point(rig,'05 · faint plum glint',shard.location+Vector((-.2,-.65,1.48)),5.5,color=srgb('7a3388'))
    # A cool canopy opening reflected by the actual water, with no change to its flow shader.
    opening=rig.objects.get('05 · rift skylight')
    if not opening:opening=bpy.data.objects.new('05 · rift skylight',bpy.data.lights.new('05 · rift skylight','AREA'));rig.objects.link(opening)
    surface=shard.location+Vector((.71,.52,.59));opening.location=surface+Vector((4,8,4));aim(opening,surface-opening.location)
    light=opening.data;light.shape='RECTANGLE';light.size=7;light.size_y=4;light.energy=480;light.color=(.66,.85,1);light.diffuse_factor=.55;light.use_shadow=False
    # A short, distance-weighted warm-grey overlay keeps close timber and the split water colours clear.
    world.mist_settings.start=20;world.mist_settings.depth=490;world.mist_settings.falloff='LINEAR';s.view_layers[0].use_pass_mist=True
    comp=bpy.data.node_groups.get('Stage 5 · aerial perspective')
    if not comp:
        comp=bpy.data.node_groups.new('Stage 5 · aerial perspective','CompositorNodeTree');comp.interface.new_socket(name='Image',in_out='OUTPUT',socket_type='NodeSocketColor')
    s.compositing_node_group=comp;comp.nodes.clear();n=comp.nodes.new;r=n('CompositorNodeRLayers');m=n('ShaderNodeMath');m.operation='MULTIPLY';m.inputs[1].default_value=.27;mix=n('ShaderNodeMix');mix.data_type='RGBA';mix.inputs[7].default_value=(*srgb('b2aa91'),1);dest=n('NodeGroupOutput')
    links=comp.links.new;links(r.outputs['Mist'],m.inputs[0]);assert (mix.inputs[6].identifier,mix.inputs[7].identifier,mix.outputs[2].identifier)==('A_Color','B_Color','Result_Color');links(m.outputs[0],mix.inputs[0]);links(r.outputs['Image'],mix.inputs[6]);links(mix.outputs[2],dest.inputs['Image'])
    s.view_settings.view_transform='AgX';s.view_settings.look='AgX - Medium High Contrast';s.view_settings.exposure=.10

def build(preview,source):
    out=(preview or OUT).resolve();src=(source or MASTER).resolve(strict=True)
    if preview and (out==ROOT or ROOT in out.parents or (out.exists() and any(out.iterdir()))):raise ValueError('Preview directory must be empty and outside the project')
    if source and not preview:raise ValueError('--source is only for isolated previews')
    hardware=choose();bpy.ops.wm.open_mainfile(filepath=str(src),load_ui=False);s=bpy.context.scene;device(s,hardware['backend']);rig=folder(s.collection.children['05_Lighting_Cam'],'Stage 5 · September')
    cams=cameras(s,rig);dusk(s,rig)
    from stage5_horizon import horizon
    horizon(s)
    w,h,spp=(640,360,8) if preview else (1920,1080,96)
    s.cycles.samples=spp;s.cycles.time_limit=0;s.cycles.use_adaptive_sampling=False;s.cycles.use_denoising=True;s.cycles.denoiser='OPENIMAGEDENOISE';s.cycles.denoising_use_gpu=False
    s.cycles.max_bounces=6;s.cycles.diffuse_bounces=3;s.cycles.glossy_bounces=3;s.cycles.transmission_bounces=4;s.cycles.transparent_max_bounces=8;s.cycles.volume_bounces=1
    r=s.render;r.use_compositing=True;r.use_persistent_data=True;r.film_transparent=False;r.resolution_x=w;r.resolution_y=h;r.resolution_percentage=100;r.image_settings.file_format='PNG';r.image_settings.color_mode='RGB';r.image_settings.color_depth='8';r.filepath=('//' if preview else '//../renders/stage_5/')+VIEWS[0]+'.png'
    out.mkdir(parents=True,exist_ok=True);dest=out/'stage5-preview.blend' if preview else MASTER;bpy.context.preferences.filepaths.save_version=0
    if 'FINISHED' not in bpy.ops.wm.save_as_mainfile(filepath=str(dest),compress=True,relative_remap=True):raise RuntimeError(f'Cannot save {dest}')
    manifest=dict(blender_version=bpy.app.version_string,master=str(dest),master_sha256=sha(dest),master_mtime_ns=dest.stat().st_mtime_ns,engine='CYCLES',width=w,height=h,samples=spp,denoising=True,denoiser='OPENIMAGEDENOISE',device=hardware,frames=[])
    with TemporaryDirectory(dir=out) as td:
        tmp=Path(td)
        for i,c in enumerate(cams,21):
            s.frame_set(i);assert s.camera==c,(i,c.name,s.camera.name);file=c.name+'.png';path=tmp/file;r.filepath=str(path);wall=stamp();t0=time.perf_counter();print(f'[{wall}] Rendering {file} at {w} × {h}, {spp} samples, {hardware["backend"]}',flush=True)
            if 'FINISHED' not in bpy.ops.render.render(write_still=True):raise RuntimeError(f'Render failed: {file}')
            seconds=time.perf_counter()-t0;end=stamp();std=pixels(path,w,h);manifest['frames'].append(dict(file=file,camera=c.name,frame=i,seconds=round(seconds,3),started_at=wall,finished_at=end,mtime_ns=path.stat().st_mtime_ns,sha256=sha(path),stdev=std,device=hardware['backend']));print(f'[{end}] {file}: {seconds:.2f}s',flush=True)
        if sha(dest)!=manifest['master_sha256']:raise RuntimeError('Master changed while rendering; refusing to publish stale frames')
        (tmp/'render_times.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
        for file in [*(v+'.png' for v in VIEWS),'render_times.json']:(tmp/file).replace(out/file)
    return manifest

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--preview-dir',type=Path);p.add_argument('--source',type=Path);p.add_argument('--probe',choices=('OPTIX','CUDA','CPU'),help=argparse.SUPPRESS);args=p.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
    if args.probe:smoke(args.probe)
    else:build(args.preview_dir,args.source)
