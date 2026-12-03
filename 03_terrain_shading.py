"""Stage 3: a clean, georeferenced master. Run with the project Blender; do not open the blockout."""
import hashlib
import json
import math
import shutil
import sys
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import bpy
import numpy as np
from mathutils import Vector

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(Path(__file__).resolve().parent))
from village_kit import craft
from qa_stage1 import png,xyz

DATA=ROOT/'01_data';OUT=ROOT/'renders/stage_3';MASTER=ROOT/'04_master/birchfold_master.blend'
VIEWS=('01_terrain_overview_45','02_village_road_stream_bg3','03_rift_hollow_05_closeup')
COLLS=('01_Terrain','02_Architecture','03_Foliage','04_Props','05_Lighting_Cam')


def elevation(land,x,y):
    hit,p,_,_=land.ray_cast((x,y,150),(0,0,-1),distance=260)
    if not hit:raise ValueError(f'No surveyed terrain at {x:.2f}, {y:.2f}')
    return p.z


def sunlight(col,name,direction,energy,tint,angle):
    data=bpy.data.lights.new(name,'SUN');data.energy=energy;data.color=tint;data.angle=math.radians(angle)
    light=craft.studio_object(name,data,col);light.rotation_euler=Vector(direction).to_track_quat('-Z','Y').to_euler();return light


def dusk(scene,col):
    scene.world=bpy.data.worlds.new('Northern slope · evening');t=scene.world.node_tree;bg=t.nodes['Background']
    sky=t.nodes.new('ShaderNodeTexSky');sky.sky_type='SINGLE_SCATTERING';sky.sun_elevation=math.radians(24);sky.sun_rotation=math.radians(222);sky.sun_disc=False;sky.air_density=1.1
    atmosphere=t.nodes.new('ShaderNodeBackground');atmosphere.label='Sky fill and reflections';atmosphere.inputs['Strength'].default_value=.14;t.links.new(sky.outputs[0],atmosphere.inputs[0])
    bg.inputs[0].default_value=craft.srgb('586462');bg.inputs[1].default_value=.63
    mix=t.nodes.new('ShaderNodeMixShader');lp=t.nodes.new('ShaderNodeLightPath');t.links.new(lp.outputs['Is Camera Ray'],mix.inputs[0]);t.links.new(atmosphere.outputs[0],mix.inputs[1]);t.links.new(bg.outputs[0],mix.inputs[2]);t.links.new(mix.outputs[0],t.nodes['World Output'].inputs['Surface'])
    sunlight(col,'Low sun · southwest',(1.,.38,-.39),3.25,(1.,.82,.63),6.0)
    sunlight(col,'Sky bounce · northeast',(-.40,-.25,-1),.34,(.64,.80,1.),45)
    scene.render.engine='BLENDER_EEVEE';scene.eevee.taa_render_samples=48;scene.eevee.use_raytracing=True;scene.eevee.use_fast_gi=True;scene.eevee.fast_gi_distance=3.0;scene.eevee.shadow_ray_count=4;bpy.context.view_layer.eevee.ambient_occlusion_distance=2.4
    scene.view_settings.view_transform='AgX';scene.view_settings.look='AgX - Medium High Contrast'
    r=scene.render;r.resolution_x=1280;r.resolution_y=720;r.resolution_percentage=100;r.image_settings.file_format='PNG';r.image_settings.color_mode='RGB';r.image_settings.color_depth='8';r.film_transparent=False


def cameras(scene,col,land,sites):
    cams=[]
    for name in VIEWS:
        d=bpy.data.cameras.new(name);d.clip_start=.05;d.clip_end=1500;d.sensor_fit='HORIZONTAL';cams.append(craft.studio_object(name,d,col))
    def ortho(cam,yaw,pitch,target,distance,width):
        a,b=map(math.radians,(yaw,pitch));eye=Vector((math.sin(a)*math.cos(b),-math.cos(a)*math.cos(b),math.sin(b)));cam.location=Vector(target)+distance*eye;craft.aim(cam,target);cam.data.type='ORTHO';cam.data.ortho_scale=width
    ortho(cams[0],-3,45,(250,162.5,36),660,550);rot=cams[0].rotation_euler.to_matrix();v=xyz(land)@np.asarray(rot);lo,hi=v.min(0),v.max(0);mid=rot@Vector((lo+hi)/2);cams[0].location=mid+(rot@Vector((0,0,660)));cams[0].data.ortho_scale=max(hi[0]-lo[0],(hi[1]-lo[1])*16/9)*1.055
    x,y=258,77;ortho(cams[1],12,45,(x,y,elevation(land,x,y)),210,181)
    sx,sy=sites['05'];eye=(sx-3.,sy-10.);target=(sx+2.4,sy-1.)
    cams[2].location=(*eye,elevation(land,*eye)+1.95);craft.aim(cams[2],(*target,elevation(land,*target)+.62));cams[2].data.lens=25
    for frame,cam in enumerate(cams,1):scene.timeline_markers.new(cam.name,frame=frame).camera=cam
    scene.frame_start=1;scene.frame_end=3;scene.frame_set(1);scene.camera=cams[0];return cams


def build():
    from terrain_channel import build_geometry
    from terrain_surface import shade
    bpy.ops.wm.read_factory_settings(use_empty=True);s=bpy.context.scene;s.name='Birchfold · watershed';s.unit_settings.system='METRIC'
    col={n:bpy.data.collections.new(n) for n in COLLS}
    for c in col.values():s.collection.children.link(c)
    land,water=build_geometry(s,col[COLLS[0]],DATA);shade(land,water,DATA);bpy.context.view_layer.update()
    sites={v['id']:v['xy'] for v in json.loads((DATA/'placements.json').read_text(encoding='utf8'))['sites']};dusk(s,col[COLLS[-1]]);cams=cameras(s,col[COLLS[-1]],land,sites)
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type=='VIEW_3D':
                space=area.spaces.active;space.region_3d.view_perspective='CAMERA';space.shading.color_type='MATERIAL';space.overlay.show_overlays=False;space.clip_end=1500
    OUT.mkdir(parents=True,exist_ok=True);MASTER.parent.mkdir(exist_ok=True);s.render.filepath='//../renders/stage_3/'+VIEWS[0]+'_v2.png'
    bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(MASTER),compress=True)
    # Empty staging directory: no old frame can pass for a render, even after an interrupted run.
    with TemporaryDirectory(dir=OUT) as tmp:
        for f,cam in enumerate(cams,1):
            s.frame_set(f);s.camera=cam;path=Path(tmp)/(cam.name+'_v2.png');s.render.filepath=str(path)
            if 'FINISHED' not in bpy.ops.render.render(write_still=True):raise RuntimeError(f'Render failed: {cam.name}')
            head,rgb=png(path)
            if head[:2]!=(1280,720) or not rgb.std()>.02:raise ValueError(f'Invalid render: {path.name}')
        for view in VIEWS:
            v2=OUT/(view+'_v2.png');(Path(tmp)/v2.name).replace(v2);shutil.copy2(v2,OUT/(view+'.png'))
            stamp=datetime.fromtimestamp(v2.stat().st_mtime).astimezone().isoformat(timespec='milliseconds')
            print(f'[render] {view}.png = {v2.name}  mtime={stamp}  sha256={hashlib.sha256(v2.read_bytes()).hexdigest()}',flush=True)


if __name__=='__main__':build()
