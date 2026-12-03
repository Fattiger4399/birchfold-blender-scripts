"""Dress the six linked field sites in the architecture master; publish two eye-level triptychs and a tactical plate."""
import json
import math
import sys
from pathlib import Path
from tempfile import TemporaryDirectory, NamedTemporaryFile

import blf
import bpy
import imbuf
import numpy as np
import OpenImageIO as oiio
from mathutils import Vector

sys.path.insert(0,str(Path(__file__).resolve().parent))
from qa_stage1 import png
from stage4_site import ROOT,MASTER,OUT,folder,owned_folder,ground,close_ground

NAMES=('01_dioramas_01_to_03','02_dioramas_04_to_06','03_village_tactical_45')
TITLES=('共用农院','牲口院','桦林牧门','湿石缺口','裂岩洼','教堂后坡')
CAPTIONS=('守门人的补给篮  /  西北望陡顶教堂','檐下清水桶  /  牧门旁的紫壳引水槽','岔口低墙与牧门  /  小图：冬草棚梁下挂粮','卷边莎草  /  溪水潜入湿石之间','天然岩台  /  清流过碎片转深紫','秋桦墓墙  /  越过教堂俯看村庄')


def camera(rig,name,eye,target,lens):
    obj=rig.objects.get(name)
    if obj is None:
        obj=bpy.data.objects.new(name,bpy.data.cameras.new(name));rig.objects.link(obj)
    obj.data.type='PERSP';obj.data.sensor_fit='HORIZONTAL';obj.data.lens=lens;obj.data.clip_start=.055;obj.data.clip_end=1400
    obj.location=eye;obj.rotation_euler=(Vector(target)-Vector(eye)).to_track_quat('-Z','Y').to_euler();return obj


def cameras(s,shots):
    rig=folder(s.collection.children['05_Lighting_Cam'],'Stage 4 • field cameras');cams={}
    for k,(eye,target,lens) in shots.items():
        x,y,h=target;cams[k]=camera(rig,'Eye_'+k,(*eye,ground(*eye)+1.7),(x,y,ground(x,y)+h),lens)
    # Frame the inhabited valley and east water, not the unoccupied northern half of the map.
    direction=Vector((-.045,-1,math.hypot(.045,1))).normalized();target=Vector((221,70,ground(221,70)))
    cam=camera(rig,'Tactical_45',target+direction*360,target,40);cam.data.type='ORTHO'
    landmarks=[]
    for obj in s.collection.children['02_Architecture'].objects:
        if not obj.get('source_id'):continue
        for dx,dy,dz in ((-5,-5,0),(5,5,8),(0,0,16 if obj.name=='church_01' else 6)):
            landmarks.append(obj.location+Vector((dx,dy,dz)))
    for x,y in [(334,34),(348,79),(177,45),(153,27)]:landmarks.append(Vector((x,y,ground(x,y))))
    rot=cam.rotation_euler.to_matrix();proj=np.asarray([rot.transposed()@p for p in landmarks]);lo,hi=proj.min(0),proj.max(0);mid=(lo+hi)*.5
    cam.data.ortho_scale=max(hi[0]-lo[0],(hi[1]-lo[1])*16/9)*1.055
    border=max((rot.transposed()@Vector((x,1,ground(x,1)))).y for x in range(75,361,5))
    mid[1]=max(mid[1],border+cam.data.ortho_scale*9/32+1);cam.location=rot@Vector(mid)+direction*360;cams['tactical']=cam
    order=['01','02','03','04','05','06','tactical']+sorted(set(shots)-{'01','02','03','04','05','06'})
    for i,k in enumerate(order,11):
        mark=s.timeline_markers.get(cams[k].name) or s.timeline_markers.new(cams[k].name,frame=i);mark.frame=i;mark.camera=cams[k]
    s.frame_end=10+len(order);s.frame_set(17);s.camera=cam
    # A sliver of reflected skylight makes the half-full water visible under the real eave.
    surface=s.objects['POI02_Eave_Rain_Barrel'].location+Vector((0,0,.45));v=(cams['02'].location-surface).normalized()
    light=rig.objects.get('02 • eave skylight')
    if light is None:
        light=bpy.data.objects.new('02 • eave skylight',bpy.data.lights.new('02 • eave skylight','AREA'));rig.objects.link(light)
    light.location=surface+Vector((-v.x,-v.y,v.z))*1.2;light.rotation_euler=(surface-light.location).to_track_quat('-Z','Y').to_euler()
    light.data.shape='RECTANGLE';light.data.size=.55;light.data.size_y=.18;light.data.energy=16;light.data.color=(.72,.88,1);light.data.diffuse_factor=.04;light.data.use_shadow=False
    return cams


def render(s,cam,path,w,h):
    # A bound timeline camera overrides scene.camera during render evaluation.
    mark=next(m for m in s.timeline_markers if m.camera==cam);s.frame_set(mark.frame)
    if s.camera!=cam:raise RuntimeError(f'Wrong active camera at frame {mark.frame}: {cam.name}')
    s.render.resolution_x=w;s.render.resolution_y=h;s.render.filepath=str(path)
    if 'FINISHED' not in bpy.ops.render.render(write_still=True):raise RuntimeError(f'Render failed: {cam.name}')
    header,pixels=png(path,oiio.UINT8)
    if header[:2]!=(w,h) or np.std(pixels)<4:raise ValueError(f'Invalid field render: {cam.name}')
    return pixels[:,:,:3]


def triptych(path,start,panels,details):
    # Keep tone-mapped render bytes untouched; draw the field-guide type only in the margins.
    w,h=416,560;sheet=np.full((720,1280,3),(28,38,36),np.uint8);xs=(8,432,856)
    for j,x in enumerate(xs):sheet[66:66+h,x:x+w]=panels[start+j]
    for index,detail in details.items():
        if not start<=index<start+3:continue
        x=xs[index-start]+w-detail.shape[1]-10;y=66+h-detail.shape[0]-12
        sheet[y-3:y+detail.shape[0]+3,x-3:x+detail.shape[1]+3]=(194,172,127);sheet[y:y+detail.shape[0],x:x+detail.shape[1]]=detail
    if not oiio.ImageBuf(sheet).write(str(path)):raise OSError(path)
    image=imbuf.load(str(path));font=blf.load('C:/Windows/Fonts/msyh.ttc');small=blf.load('C:/Windows/Fonts/arial.ttf')
    def text(f,x,top,size,body,col):
        blf.size(f,size);blf.color(f,*col,1);blf.position(f,x,720-top,0);blf.draw_buffer(f,body)
    bone=(.94,.91,.83);sage=(.72,.78,.72);gold=(.86,.70,.44)
    for fid in (font,small):
        with blf.bind_imbuf(fid,image):
            if fid==font:
                text(fid,16,46,24,'桦坡村与冬牧林',bone)
                for j,x in enumerate(xs):
                    i=start+j;text(fid,x+53,662,24,TITLES[i],bone);text(fid,x+9,696,15,CAPTIONS[i],sage)
            else:
                text(fid,232,43,15,'B I R C H F O L D     /     FIELD NOTES',gold);text(fid,987,42,13,f'SURVEY   {start+1:02d} - {start+3:02d}     /     EYE LEVEL   1.70 M',sage)
                for j,x in enumerate(xs):text(fid,x+10,660,23,f'{start+j+1:02d}',gold)
    imbuf.write(image,filepath=str(path))


def publish_pois(pois,sites):
    dest=ROOT/'03_dioramas';dest.mkdir(exist_ok=True)
    for k,col in pois.items():
        col.instance_offset=(*sites[k],ground(*sites[k]))
        # A sibling temporary file preserves relative library paths when renamed.
        with NamedTemporaryFile(dir=dest,suffix='.blend',delete=False) as f:p=Path(f.name)
        try:
            bpy.data.libraries.write(str(p),{col},fake_user=True,compress=True,path_remap='RELATIVE_ALL')
            with bpy.data.libraries.load(str(p)) as (src,_):
                if col.name not in src.collections:raise RuntimeError(f'Missing exported collection: {col.name}')
            p.replace(dest/(col.name+'.blend'))
        finally:p.unlink(missing_ok=True)


def build():
    import dioramas_village,dioramas_wild
    bpy.ops.wm.open_mainfile(filepath=str(MASTER),load_ui=False);s=bpy.context.scene
    if not s.objects.get('house_15') or not s.objects.get('church_01'):raise RuntimeError('Run 04a_place_architecture first')
    places=json.loads((ROOT/'01_data/placements.json').read_text(encoding='utf8'));sites={p['id']:p['xy'] for p in places['sites']}
    parent=folder(s.collection,'03_Dioramas');pois={k:owned_folder(parent,'POI_'+k) for k in sites}
    shots={**dioramas_village.dress(pois,sites,places),**dioramas_wild.dress(pois,sites,places)}
    cams=cameras(s,shots);OUT.mkdir(exist_ok=True,parents=True);publish_pois(pois,sites);close_ground()
    # Eye-level shots see the same evening sky already lighting the world, not the atlas backdrop.
    world=s.world.node_tree;sky=next(n for n in world.nodes if n.type=='TEX_SKY');back=world.nodes['Background']
    horizon=world.nodes.get('Distant evening haze') or world.nodes.new('ShaderNodeMixRGB');horizon.name='Distant evening haze';horizon.blend_type='LIGHTEN';horizon.inputs[0].default_value=1
    horizon.inputs[2].default_value=(.68,.84,.84,1);world.links.new(sky.outputs[0],horizon.inputs[1]);world.links.new(horizon.outputs[0],back.inputs[0]);back.inputs[1].default_value=.14
    s.render.engine='BLENDER_EEVEE';s.eevee.shadow_pool_size='1024';s.render.resolution_x=1280;s.render.resolution_y=720;s.render.resolution_percentage=100;s.render.image_settings.color_mode='RGB';s.render.image_settings.file_format='PNG'
    s.render.filepath='//../renders/stage_4/'+NAMES[2]+'.png';bpy.context.preferences.filepaths.save_version=0
    bpy.ops.wm.save_as_mainfile(filepath=str(MASTER),compress=True)
    with TemporaryDirectory(dir=OUT) as tmp:
        tmp=Path(tmp);panels=[render(s,cams[k],tmp/(k+'.png'),416,560) for k in sorted(sites)]
        details={2:render(s,cams['R3'],tmp/'R3.png',175,121)} if 'R3' in cams else {}
        for i,start in enumerate((0,3)):triptych(tmp/(NAMES[i]+'.png'),start,panels,details)
        render(s,cams['tactical'],tmp/(NAMES[2]+'.png'),1280,720)
        for name in NAMES:(tmp/(name+'.png')).replace(OUT/(name+'.png'))


if __name__=='__main__':build()
