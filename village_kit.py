"""Shared Stage 2B carpentry and display plates. Source collections always stay at local zero."""
import importlib
import math
import random
import tempfile
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

# Use the approved church's material graphs, bevels and batch builder, without running its scene build.
craft = importlib.import_module('02a_build_church')
OUT = craft.ROOT / 'renders/stage_2/village_arch'
W, H = 1280, 720
VIEWS = ('01_farmhouses_lineup', '02_farmhouses_tactical_45', '03_walls_fences_kit')


def roof_plane(label,x0,x1,outer_y,inner_y,eave_z,top_z,*,ridge=False,palette=0):
    """A sarked roof pitch with lapped, tapered, staggered split shakes; ridge faces along X."""
    r=random.Random(f'{label}/{x0}/{outer_y}'); run=inner_y-outer_y; rise=top_z-eave_z
    assert x1>x0 and run and rise>0
    length=math.hypot(run,rise);normal=np.array([0.,-math.copysign(rise,run)/length,abs(run)/length])
    def at(x,t,h):return np.array([x,outer_y+run*t/length,eave_z+rise*t/length])+normal*h
    def part(tag,base,top,material,bevel):
        if run<0:base,top=base[::-1],top[::-1]
        craft.ring_mesh(tag,[base,top],material,bevel)
    # In the tactical study only the south weather skin is lifted; the complete asset never changes.
    skin=('Lift-off skin · ' if craft.asset.name=='Asset_Hay_Shed' and run>0 else '')+label
    def slab(name,uv,z0,z1,m,b):part(name,[at(x,t,z0) for x,t in uv],[at(x,t,z1) for x,t in uv],m,b)
    slab(skin+' · underboards',[(x0,0),(x1,0),(x1,length),(x0,length)],-.080,0,'wood',.007)
    rows=max(2,round(length/.34));pitch=length/rows
    colors=('shingle','shingle_sorrel_','shingle_sage_')[palette]
    for k in range(rows):
        t=k*pitch-.025; u=x0
        while u<x1-1e-6:
            width=min(x1-u,r.uniform(.25,.43)*(.55 if k%2 and u==x0 else 1.))
            if x1-u-width<.105:width=x1-u
            l,rt=u+.004,u+width-.004;toe=t+r.uniform(-.018,.012);end=min(length+.012,toe+1.55*pitch)
            chip=min(.04,width*.11);curl=r.uniform(.006,.015)
            uv=[(l,toe+.042),(l+chip,toe+.003),(rt-chip,toe+r.uniform(-.008,.008)),(rt,toe+.022),(rt-.002,end),(l+.003,end)]
            base=[];top=[]
            for x,v in uv:
                f=(end-v)/(1.55*pitch);base.append(at(x,v,.002+.031*f));top.append(at(x,v,.014+(.05+curl)*f))
            part(skin+' · split shakes',base,top,colors+str(r.randrange(5)),.0035);u+=width
    for x in np.linspace(x0+.15,x1-.15,max(2,round((x1-x0)/.69))+1):
        # In plane of slope, rectangular rafter seats are real solids, not paint on the eave.
        slab(label+' · rafter tails',[(x-.075,-.045),(x+.075,-.045),(x+.075,length),(x-.075,length)],-.251,-.079,'frame',.012)
    for x in (x0,x1):
        slab(skin+' · bargeboards',[(x-.045,-.05),(x+.045,-.05),(x+.045,length),(x-.045,length)],-.20,.059,'trim',.012)
    slab(skin+' · fascia',[(x0,-.042),(x1,-.042),(x1,.02),(x0,.02)],-.19,.026,'trim',.01)
    if ridge:
        u=x0-.035
        while u<x1+.03:
            end=min(x1+.04,u+r.uniform(.93,1.31));prof=[(-.16,-.044),(0,.12),(.16,-.044),(.16,.009),(0,.184),(-.16,.009)]
            craft.ring_mesh(label+' · saddle caps',[[(a,inner_y+d,top_z+h) for d,h in prof] for a in (u,end)],'ridge',.009);u=end+.006


def start_materials():
    craft.mats=craft.materials()
    for base,pairs in [('shingle_sorrel_', [('3d302a','776353'),('42372e','796a56'),('443831','806a57'),('3c342f','776351'),('39352d','716650')]),
                       ('shingle_sage_', [('373b31','636859'),('383e35','626b60'),('414239','6b6d5f'),('353b33','626858'),('3c4038','677160')])]:
        for i,(a,b) in enumerate(pairs):
            k=base+str(i);craft.mats[k]=craft.piece_material(k,'shingle',a,b)


def studio(scene,grade):
    col=bpy.data.collections.new('Preview_Studio');scene.collection.children.link(col)
    mesh=bpy.data.meshes.new('Registration ground');mesh.from_pydata([(-150,-150,grade),(150,-150,grade),(150,150,grade),(-150,150,grade)],[],[(0,1,2,3)]);mesh.update()
    floor=craft.studio_object('Preview ground',mesh,col);m=bpy.data.materials.new('Preview · warm grey');floor.data.materials.append(m)
    bs=m.node_tree.nodes['Principled BSDF'];bs.inputs['Base Color'].default_value=craft.srgb('85857a');bs.inputs['Roughness'].default_value=.94
    world=bpy.data.worlds.new('Village · dusk studio');scene.world=world;bg=world.node_tree.nodes['Background'];bg.inputs['Color'].default_value=craft.srgb('c4ced6');bg.inputs['Strength'].default_value=.65
    sun=bpy.data.lights.new('West light','SUN');sun.color=(1,.83,.67);sun.energy=2.45;sun.angle=math.radians(16)
    o=craft.studio_object('West light',sun,col);o.rotation_euler=Vector((.64,.52,-.80)).to_track_quat('-Z','Y').to_euler()
    craft.light(col,'Blue sky fill','AREA',(1,-14,19),(.71,.84,1.),4900,18,(0,0,1))
    scene.render.engine='BLENDER_EEVEE';scene.eevee.taa_render_samples=48;scene.eevee.shadow_ray_count=4
    scene.eevee.use_raytracing=True;scene.eevee.use_fast_gi=True;scene.eevee.fast_gi_distance=1.6
    bpy.context.view_layer.eevee.ambient_occlusion_distance=1.4
    scene.view_settings.view_transform='AgX';scene.view_settings.look='AgX - Medium High Contrast'
    scene.render.resolution_x=W;scene.render.resolution_y=H;scene.render.resolution_percentage=100
    scene.render.image_settings.file_format='PNG';scene.render.image_settings.color_mode='RGB'
    return col,floor


def instance(col,source):
    o=craft.studio_object('Display · '+source.name,None,col);o.instance_type='COLLECTION';o.instance_collection=source;o.empty_display_size=.30
    return o


def camera(studio,name,yaw,pitch):
    data=bpy.data.cameras.new(name);data.type='ORTHO';data.clip_end=400;data.sensor_fit='HORIZONTAL'
    cam=craft.studio_object(name,data,studio);yaw,pitch=map(math.radians,(yaw,pitch))
    cam.location=80*Vector((-math.sin(yaw)*math.cos(pitch),-math.cos(yaw)*math.cos(pitch),math.sin(pitch)));craft.aim(cam,(0,0,0))
    return cam


def arrange(scene,cam,frame,instances,clouds,boxes,grade,ground):
    # Orthographic projection preserves one scale for every asset in a plate. Solve XY only; never scale stock to fit a cell.
    rot=cam.rotation_euler.to_matrix();right=rot@Vector((1,0,0));up=rot@Vector((0,1,0));up.z=0
    bbs=[];scales=[]
    for xyz,(l,t,r,b) in zip(clouds,boxes):
        p=xyz[xyz[:,2]>=grade-.04] @ np.asarray(rot);lo,hi=p[:,:2].min(0),p[:,:2].max(0);bbs.append((lo,hi));scales.extend([(r-l)/(hi[0]-lo[0]),(b-t)/(hi[1]-lo[1])])
    ppm=min(scales);cam.data.ortho_scale=W/ppm
    for inst,(lo,hi),(l,t,r,b) in zip(instances,bbs,boxes):
        x,y=(lo+hi)/2; px=(l+r)/2;py=(t+b)/2
        v=right*((px-W/2)/ppm-x)+up*(((H/2-py)/ppm-y)/up.length_squared)
        hit,loc,_,_=ground.ray_cast((v.x,v.y,20),(0,0,-1))
        if not hit:raise ValueError(f'No studio grade under {inst.name}')
        inst.location=(v.x,v.y,loc.z-grade);inst.keyframe_insert('location',frame=frame)
    scene.frame_set(frame);scene.camera=cam;bpy.context.view_layer.update()
    return ppm


def ink(name,color):
    m=bpy.data.materials.new(name);m.diffuse_color=craft.srgb(color);t=m.node_tree;n=t.nodes.new('ShaderNodeEmission');n.inputs[0].default_value=m.diffuse_color;t.links.new(n.outputs[0],t.nodes['Material Output'].inputs[0]);return m


def plate(col,cam,idx,ppm,captions,tiles=()):
    # Pixel typesetting belongs to the preview cameras, never to the linkable asset collection.
    gl=cam.data.ortho_scale/W;frame=idx+1 if idx<2 else 1
    dark=ink('Sheet · ink','25322f');paper=ink('Sheet · vellum','e7e1cf');muted=ink('Sheet · muted','b7bda9');copper=ink('Sheet · ochre','cc995c')
    def mark(o,x,y,layer):
        o.parent=cam;o.location=((x-W/2)*gl,(H/2-y)*gl,-1.2+layer*.024);o.visible_shadow=False;o.hide_select=True
        if idx<2:
            for f in (1,2):
                o.hide_render=o.hide_viewport=(f!=frame)
                for p in ('hide_render','hide_viewport'):o.keyframe_insert(p,frame=f)
    def patch(name,x,y,w,h,material,layer=0,uv=False):
        d=bpy.data.meshes.new(name);d.from_pydata([(0,-h*gl,0),(w*gl,-h*gl,0),(w*gl,0,0),(0,0,0)],[],[(0,1,2,3)]);d.update()
        if uv:
            d.uv_layers.new().data.foreach_set('uv',np.array([0,0,1,0,1,1,0,1],'f'))
        o=craft.studio_object(name,d,col);o.data.materials.append(material);mark(o,x,y,layer)
    def text(body,x,y,size,material=paper,tracking=1.):
        d=bpy.data.curves.new('Type · '+body,'FONT');d.body=body;d.size=size*gl;d.space_character=tracking
        o=craft.studio_object('Type · '+body,d,col);o.data.materials.append(material);mark(o,x,y,3)
    title=('Village dwellings','Roof & timber study','Boundaries & grave markers')[idx]
    note=('ELEVATION REGISTER    /    COMMON GROUND','TACTICAL REGISTER    /    45 DEG','MODULAR REGISTER    /    3 M BAYS')[idx]
    patch('Header field',0,0,W,80,dark);patch('Brass rule',32,20,3,39,copper,1)
    text('B I R C H F O L D     /     F I E L D   A T L A S',47,26,12,muted);text(title,45,60,33)
    text(note,835,37,15,muted);text('A S S E T   S T U D I E S      /      0 2 B',835,59,11,copper)
    text('0'+str(idx+1),1207,55,35)
    for x,y,tag,label in captions:
        width=max(85,29+len(label)*7.5);patch('Index tag',x,y,width,24,dark,1);text(tag,x+5,y+16,13,copper);text(label,x+29,y+16,14,paper)
    if idx==1:
        patch('Section note',761,231,478,59,dark,1)
        text('D     /     OPEN FRAME STUDY',783,254,18,copper)
        text('Near roof skin removed for inspection only.',783,276,16,paper)
    if tiles:
        patch('Detail register',0,450,W,270,dark)
        text('FABRIC NOTES   /   FOUR CONSTRUCTION DETAILS',32,479,16,paper);text('ENLARGED VIEWS',1095,479,13,muted)
        for i,(mat,label) in enumerate(tiles):
            x=32+i*313;patch('Detail illustration',x,493,277,168,mat,1,True);text(f'0{i+1}',x,686,14,copper);text(label,x+29,686,17,paper)
    else:
        patch('Folio foot',0,678,W,42,dark);text(('SOUTH ROOF SKIN LIFTED ON D   /   COMPLETE ROOF RETAINED IN THE ASSET' if idx==1 else '03   /   BIRCH GATE         06   /   KIRKYARD         02   /   STOCKYARD'),32,704,14,muted)
        bar_m=3 if idx==2 else 5;bar_w=ppm*bar_m
        text('0',1196-bar_w,704,13,paper);patch('Metric bar',1212-bar_w,697,bar_w,3,copper,2);text(f'{bar_m} m',1220,704,13,paper)


def detail_image(scene,studio,point,offset,width,name,tempdir):
    cam=camera(studio,'Detail capture',0,0);cam.location=Vector(point)+Vector(offset);craft.aim(cam,point);cam.data.ortho_scale=width
    scene.camera=cam;scene.render.resolution_x=554;scene.render.resolution_y=336;scene.render.image_settings.file_format='OPEN_EXR';scene.render.image_settings.color_depth='16'
    filepath=str(Path(tempdir)/(name+'.exr'));scene.render.filepath=filepath;bpy.ops.render.render(write_still=True)
    image=bpy.data.images.load(filepath);image.pack();image.filepath='//'+name+'.exr';image.name='Atlas detail · '+name
    m=ink('Plate detail · '+name,'ffffff');t=m.node_tree;tex=t.nodes.new('ShaderNodeTexImage');tex.image=image;t.links.new(tex.outputs['Color'],t.nodes['Emission'].inputs['Color'])
    bpy.data.objects.remove(cam,do_unlink=True);return m


def make_library(stem,entries):
    bpy.ops.wm.read_factory_settings(use_empty=True);scene=bpy.context.scene;scene.unit_settings.system='METRIC'
    is_house=stem=='arch_farmhouses';grade=-.36 if is_house else -.018
    OUT.mkdir(parents=True,exist_ok=True);dest=craft.ROOT/'02_assets/architecture'/(stem+'.blend');dest.parent.mkdir(exist_ok=True)
    start_materials();sources=[];clouds=[]
    for name,description,build in entries:
        src=bpy.data.collections.new(name);src.asset_mark();src.asset_data.description=description;src.asset_data.tags.new('Birchfold');src.use_fake_user=True
        craft.asset=src;craft.datum=craft.studio_object(name+' · ground datum',None,src);craft.datum.empty_display_size=.27
        build()
        # The first rough stone course is hewn to the library footing plane, not allowed to jitter below it.
        for (vs,_,_,_,_) in craft.batches.values():
            for v in vs:v[2]=max(v[2],-1.5 if is_house else -.5)
        cloud=np.concatenate([np.asarray(b[0]) for b in craft.batches.values()]);assert np.isfinite(cloud).all() and abs(cloud[:,2].min()+ (1.5 if is_house else .5))<.055,(name,cloud[:,2].min())
        clouds.append(cloud);sources.append(src);craft.finish_meshes()
    col,ground=studio(scene,grade);instances=[instance(col,s) for s in sources];bpy.context.view_layer.update()
    if is_house:
        # The cutaway duplicates object transforms and references the SAME meshes; Link on D always gives the complete shed.
        cut=bpy.data.collections.new('Preview · shed cutaway')
        for original in sources[3].objects:
            if original.type=='MESH' and not original.name.startswith('Lift-off skin'):
                o=original.copy();o.parent=None;cut.objects.link(o)
        assert 0<len(cut.objects)<len(sources[3].objects)-1,'Missing detachable near roof skin on the shed'
        exposed=instance(col,cut)
        first=camera(col,VIEWS[0],27,17);second=camera(col,VIEWS[1],29,45);cams=[first,second]
        panels=[(22+314*i,105+9*i,315+314*i,370+9*i) for i in range(4)]
        ppm=arrange(scene,first,1,instances,clouds,panels,grade,ground);exposed.hide_render=exposed.hide_viewport=True
        # A common-scale group elevation leaves room to inspect a detail of each asset, photographed from the same geometry.
        details=[('Porch and joinery',(-1.53,-5.60,1.50),(-3,-11,1.15),5.1),('Wood store',(-2.76,-4.90,1.06),(-2,-10,1.15),5.65),
                 ('Stonework and sill',(1.15,-3,1.32),(-3,-11,1.95),4.60),('Winter fodder',(-.52,-1.82,1.39),(-1.5,-12,1.45),5.25)]
        tiles=[]
        with tempfile.TemporaryDirectory(prefix='birchfold-detail-') as td:
            for i,(label,target,delta,w) in enumerate(details):
                mat=detail_image(scene,col,instances[i].location+Vector(target),delta,w,'ABCD'[i],td);tiles.append((mat,label))
        scene.render.resolution_x=W;scene.render.resolution_y=H;scene.render.image_settings.file_format='PNG';scene.render.image_settings.color_depth='8'
        plate(col,first,0,ppm,[(32+i*313,412,'ABCD'[i],n) for i,n in enumerate(('Farmstead','Long barn','Stone cottage','Winter hay shed'))],tiles)
        panels=[(38,102,376,474),(414,145,745,552),(160,424,416,633),(763,302,1238,602)]
        ppm=arrange(scene,second,2,instances,clouds,panels,grade,ground);exposed.location=instances[3].location
        for f in (1,2):
            for obj,visible in ((exposed,f==2),(instances[3],f==1)):
                obj.hide_render=obj.hide_viewport=not visible
                for p in ('hide_render','hide_viewport'):obj.keyframe_insert(p,frame=f)
        plate(col,second,1,ppm,[(135,96,'A','Farmstead'),(503,155,'B','Long barn'),(235,642,'C','Stone cottage'),(944,618,'D','Frame section')])
    else:
        cam=camera(col,VIEWS[2],16,20);cams=[cam]
        panels=[(38,99,417,296),(470,102,704,295),(800,101,1130,295),(20,365,480,603),(514,365,849,603),(889,365,1245,603)]
        ppm=arrange(scene,cam,1,instances,clouds,panels,grade,ground)
        names=('Kirkyard wall','Headstone I','Headstone II','Birch pasture gate','Stock fence','Impact break')
        plate(col,cam,2,ppm,[((l+r)/2-50,b+13,str(i+1).zfill(2),n) for i,((l,t,r,b),n) in enumerate(zip(panels,names))])
    scene.frame_end=len(cams)
    for f,cam in enumerate(cams,1):scene.timeline_markers.new(cam.name,frame=f).camera=cam
    scene.frame_set(1);scene.camera=cams[0];scene.render.filepath='//../renders/stage_2/village_arch/'+cams[0].name+'.png'
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type=='VIEW_3D':
                v=area.spaces.active;v.region_3d.view_perspective='CAMERA';v.shading.color_type='MATERIAL';v.overlay.show_overlays=False;v.clip_end=350
    bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(dest),compress=True)
    for f,cam in enumerate(cams,1):
        scene.frame_set(f);scene.camera=cam;scene.render.filepath=str(OUT/(cam.name+'.png'));bpy.ops.render.render(write_still=True)
