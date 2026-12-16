"""Ground-centred mesh libraries and the Birchfold natural-history contact sheets."""
import math
import tempfile
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from village_kit import camera, craft, ink, instance, studio

srgb=craft.srgb
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'renders/stage_2/nature'


def points(mesh):
    p=np.empty(len(mesh.vertices)*3,'f');mesh.vertices.foreach_get('co',p);return p.reshape(-1,3)


def reference(col):
    # A life-size surveyor silhouette and graduated staff share one physical ground plane.
    vs=[];fs=[];slots=[]
    def solid(outline,y,thickness,mat):
        n=len(outline);i=len(vs)
        vs.extend((x,d,z) for d in (y,y+thickness) for x,z in outline)
        faces=[tuple(range(n)),tuple(reversed(range(n,2*n)))]+[(a,a+n,(a+1)%n+n,(a+1)%n) for a in range(n)]
        fs.extend(tuple(i+j for j in f) for f in faces);slots.extend([mat]*len(faces))
    def rect(x,z,w,h,m):solid([(x,z),(x+w,z),(x+w,z+h),(x,z+h)],-.02 if m==0 else -.033,.035,m)
    body=[(-.20,0),(-.035,0),(-.046,.09),(-.024,.43),(.025,.74),(.082,.42),(.107,.095),(.09,0),(.254,0),(.257,.041),(.191,.099),(.164,.53),(.14,.89),(.141,1.05),(.19,1.21),(.235,1.01),(.22,.85),(.263,.807),(.297,.85),(.307,1.09),(.242,1.38),(.156,1.454),(.089,1.48),(.086,1.52),(.132,1.555),(.151,1.653),(.127,1.713),(.078,1.750),(.006,1.739),(-.041,1.706),(-.055,1.641),(-.039,1.553),(-.002,1.529),(-.012,1.477),(-.15,1.425),(-.217,1.298),(-.276,1.043),(-.262,.824),(-.222,.784),(-.198,.844),(-.211,.999),(-.143,1.195),(-.118,1.033),(-.14,.885),(-.13,.55),(-.146,.102),(-.199,.056)]
    solid(body,-.02,.07,0);rect(.38,0,.063,1.75,0)
    for i in (1,3,5):rect(.38,i*.25,.063,.25,1)
    for z in (0,.5,1.,1.5,1.733):rect(.36,z,.10,.017,1)
    mesh=bpy.data.meshes.new('Reference profile · actual metres');mesh.from_pydata(vs,[],fs);mesh.update();obj=craft.studio_object('Reference · 1.75 m',mesh,col)
    for name,c in [('Reference · umber','3f4e49'),('Reference · brass','e4bd77')]:
        mat=bpy.data.materials.new(name);mat.diffuse_color=srgb(c);p=mat.node_tree.nodes['Principled BSDF'];p.inputs['Base Color'].default_value=mat.diffuse_color;mesh.materials.append(mat)
    mesh.polygons.foreach_set('material_index',np.asarray(slots,np.int32));return obj


def cove(ground):
    # The curved back removes the horizon; the front edge must stay behind the camera's label planes.
    sweep=[(-30,0),(7,0)]+[(7+13*math.sin(a),13*(1-math.cos(a))) for a in np.linspace(0,math.pi/2,32)[1:]]+[(20,48)]
    mesh=bpy.data.meshes.new('Field cyclorama');mesh.from_pydata([(x,y,z) for y,z in sweep for x in (-150,150)],[],[(2*j,2*j+1,2*j+3,2*j+2) for j in range(len(sweep)-1)]);mesh.update()
    mat=ground.data.materials[0];ground.data=mesh;mesh.materials.append(mat);mesh.polygons.foreach_set('use_smooth',np.ones(len(mesh.polygons),bool))
    p=mat.node_tree.nodes['Principled BSDF'];p.inputs['Base Color'].default_value=srgb('a8ada4');p.inputs['Emission Color'].default_value=srgb('abb6ae');p.inputs['Emission Strength'].default_value=.29


def capture(scene,col,obj,aim,offset,width,size,path,others):
    cam=camera(col,'Isolated macro',0,0);target=obj.location+Vector(aim);cam.location=target+Vector(offset);craft.aim(cam,target);cam.data.ortho_scale=width
    scene.camera=cam;r=scene.render;r.resolution_x,r.resolution_y=size;r.image_settings.file_format='OPEN_EXR';r.image_settings.color_depth='16';r.filepath=str(path)
    for o in others:o.hide_render=True
    bpy.ops.render.render(write_still=True)
    for o in others:o.hide_render=False
    im=bpy.data.images.load(str(path));im.pack();im.filepath='//'+path.name;im.name='Field plate · '+path.stem
    m=ink('Study · '+path.stem,'ffffff');t=m.node_tree;node=t.nodes.new('ShaderNodeTexImage');node.image=im;t.links.new(node.outputs[0],t.nodes['Emission'].inputs[0]);bpy.data.objects.remove(cam,do_unlink=True)
    return m


class Sheet:
    def __init__(self,col,cam,tree):
        self.col=col;self.cam=cam;self.g=cam.data.ortho_scale/1280
        self.dark=ink('Ink · spruce','263831');self.cream=ink('Ink · bone','eee9d7');self.dust=ink('Ink · sage','c1c7b2');self.accent=ink('Ink · brass','e3b779')
        self.patch(0,0,1280,77,self.dark);self.patch(29,17,3,44,self.accent,2)
        self.text('B I R C H F O L D    /    F I E L D   A T L A S',44,24,12,self.dust)
        self.text('The northern canopy' if tree else 'Understory & streambed',43,62,37,self.cream)
        self.text('VEGETATION REGISTER   /   EARLY AUTUMN',792,32,15,self.dust);self.text('STUDIES FROM THE NORTHERN SLOPE     /     02 C',792,55,12,self.accent);self.text('01' if tree else '02',1204,56,32,self.cream)
    def mount(self,obj,x,y,z):
        obj.parent=self.cam;obj.location=((x-640)*self.g,(360-y)*self.g,-1.2+z*.013);obj.visible_shadow=False;obj.hide_select=True
    def patch(self,x,y,w,h,mat,layer=0,photo=False):
        g=self.g;m=bpy.data.meshes.new('Folio');m.from_pydata([(0,-h*g,0),(w*g,-h*g,0),(w*g,0,0),(0,0,0)],[],[(0,1,2,3)]);m.update()
        if photo:m.uv_layers.new().data.foreach_set('uv',np.asarray([0,0,1,0,1,1,0,1],'f'))
        o=craft.studio_object('Plate illustration' if photo else 'Folio',m,self.col);m.materials.append(mat);self.mount(o,x,y,layer)
    def text(self,s,x,y,size,mat,align='LEFT'):
        c=bpy.data.curves.new('Inscription','FONT');c.body=s;c.size=size*self.g;c.align_x=align;o=craft.studio_object('Legend · '+s,c,self.col);c.materials.append(mat);self.mount(o,x,y,5)


def tree_sheet(scene,col,cam,objs,data,ref,tmp):
    widths=[np.ptp(p[:,0]) for p in data]
    left=[0,.5,.48,1.1,.48,.48,1.1,.48,.48];total=sum(widths)+sum(left);h=max(np.max(p[:,2]) for p in data);ppm=min(1160/total,373/h);cam.data.ortho_scale=1280/ppm
    pitch=math.radians(4.);foot=495;xc=-(total)/2+28/ppm;coords=[]
    for w,space in zip(widths,left):xc+=space+w/2;coords.append((xc,0));xc+=w/2
    refx=coords[0][0]-widths[0]/2-.6-20/ppm
    place(scene,[*objs,ref],[*coords,(refx,0)]);cam.location=(0,-65,(foot-360)/ppm/math.cos(pitch)+65*math.tan(pitch));craft.aim(cam,(0,0,(foot-360)/ppm/math.cos(pitch)))
    details=[]
    for i,part,aim,w in [(2,'spruce',(.246,-1.772,7.306),2.1),(5,'blight',(.015,-2.165,6.315),2.),(8,'birch',(-.035,.046,1.915),1.30)]:
        details.append(capture(scene,col,objs[i],aim,(-.8,-8,1.2),w,(760,205),tmp/(part+'.exr'),[o for o in [*objs,ref] if o!=objs[i]]))
    s=Sheet(col,cam,True);s.patch(0,535,1280,185,s.dark)
    for i,p in enumerate(data):
        px=640+coords[i][0]*ppm;s.text(f'{"ABC"[i%3]}   {p[:,2].max():.1f} m',px,522,14,s.dark,'CENTER')
    s.text('1.75 m',640+refx*ppm,523,12,s.dark,'CENTER')
    for i,(title,caption) in enumerate([('01    /    Healthy spruce','Cold forest   /   needled bough'),('02    /    Blighted spruce','Rift hollow   /   withered sprays'),('03    /    Autumn birch','Sunlit shoulder   /   lenticel marks')]):
        x=32+419*i;s.text(title,x,567,22,s.cream);s.patch(x,578,380,102.5,details[i],2,True);s.text(caption,x,704,16,s.dust)
    s.text('COMMON METRIC ELEVATION     /     NINE INDIVIDUALS',32,104,15,s.dark)
    for h in (5,10,15):
        y=foot-h*ppm*math.cos(pitch);s.text(f'{h} m',28,y-6,12,s.dark);s.patch(28,y,22,1,s.dark,1)


def place(scene,objects,coords):
    # Survey the clear preview grade before showing the instances. Terrain placement remains a master-scene task.
    for o in objects:o.hide_set(True)
    bpy.context.view_layer.update();graph=bpy.context.evaluated_depsgraph_get();locations=[]
    for x,y in coords:
        hit,point,_,_,obj,_=scene.ray_cast(graph,(x,y,50),(0,0,-1),distance=51)
        if not hit or obj.name!='Preview ground':raise ValueError(f'No clear studio ground at {x,y}: {obj}')
        locations.append(point[:])
    for o,p in zip(objects,locations):o.location=p;o.hide_set(False)
    bpy.context.view_layer.update()


def floor_sheet(scene,col,cam,objs,data,ref,tmp):
    locations=[(-6+4*(i%4),-3-i//4*4) for i in range(7)]
    place(scene,[*objs,ref],[*locations,(6,-7)]);cam.data.ortho_scale=22
    images=[];widths=[]
    for i,obj in enumerate([*objs,ref]):
        p=data[i] if i<len(data) else points(ref.data)
        off=Vector((-.32,-1,.48 if i<4 else .57)) if i<7 else Vector((0,-1,.12));off.normalize();rot=(-off).to_track_quat('-Z','Y').to_matrix();a=p@np.asarray(rot)
        lo,hi=a.min(0),a.max(0);look=rot@Vector((lo+hi)*.5);w=max((hi-lo)[0],(hi-lo)[1]*293/205)/(.89 if i<7 else .87)
        images.append(capture(scene,col,obj,look,off*7,w,(586,410),tmp/(f'{i+1:02}.exr'),[o for o in [*objs,ref] if o!=obj]));widths.append(w)
    s=Sheet(col,cam,False);s.patch(0,77,1280,643,s.dark)
    names=['Fern rosette','Forest grass','Hemostasis herb','Curled sedge','Moss boulder A','Moss boulder B','Stream pebbles','Human scale'];micro=['DIVIDED FRONDS','MEADOW / SLOPE','R2   /   SUNNY BANK','04   /   WET GAP','FRACTURED FACE','WATER-WORN FACE','STREAMBED GROUP','1.75 M   /   FIELD STAFF']
    for i,(m,w) in enumerate(zip(images,widths)):
        x=28+311*(i%4);y=92+(i//4)*287;s.patch(x,y,293,205,m,2,True)
        s.text(f'{i+1:02}',x,y+232,15,s.accent);s.text(names[i],x+27,y+232,22,s.cream);s.text(micro[i],x,y+254,12,s.dust)
        # Each macro has its own world-space bar, including the life-size figure panel.
        length=max(v for v in (.01,.02,.05,.1,.2,.5,1.,2.) if v/w<.30);bar=293*length/w
        s.patch(x+291-bar,y+252,bar,2,s.accent,2);s.text(f'{length*100:g} cm',x+290,y+246,12,s.dust,'RIGHT')
    s.patch(28,655,1224,1,s.dust,2);s.text('BOTANICAL & MINERAL STUDIES',28,688,17,s.cream);s.text('ISOLATED SPECIMENS    /    LOCAL SCALE BAR IN EACH IMAGE',1222,688,14,s.dust,'RIGHT')


def make_library(stem,entries):
    if stem not in ('nature_trees','nature_foliage_rocks'):raise ValueError(stem)
    tree=stem=='nature_trees';view='01_trees_lineup' if tree else '02_foliage_and_rocks';limit=(2500,6500) if tree else (150,800)
    bpy.ops.wm.read_factory_settings(use_empty=True);scene=bpy.context.scene;scene.unit_settings.system='METRIC'
    sources=[];data=[]
    for name,desc,build in entries:
        mesh=build()
        if mesh.validate(verbose=False):raise ValueError('Invalid geometry: '+name)
        p=points(mesh)
        if not len(p) or not np.isfinite(p).all():raise ValueError('Invalid coordinates: '+name)
        lo,hi=p.min(0),p.max(0);bottom=(lo+hi)/2;bottom[2]=lo[2];p-=bottom
        if tree:
            # A lopsided crown must not move the planting point off its root flare when an instance rotates.
            feet=p[:,2]<1.e-5;u=np.clip(1-p[:,2]/(.20*(hi[2]-lo[2])),0,1);u=(u*u*(3-2*u))[:,None]
            for _ in range(48):
                root=(p[feet,:2].min(0)+p[feet,:2].max(0))/2;p[:,:2]-=u*root
                center=(p[:,:2].min(0)+p[:,:2].max(0))/2;p[:,:2]-=center
                if max(abs(center))<1.e-6:break
            else:raise ValueError(f'{name}: crown and root flare could not share a planting datum')
        mesh.vertices.foreach_set('co',p.ravel());mesh.update();mesh.calc_loop_triangles()
        n=len(mesh.loop_triangles)
        if not limit[0]<=n<=limit[1]:raise ValueError(f'{name}: {n} tris outside {limit}')
        src=bpy.data.collections.new(name);obj=craft.studio_object(name,mesh,src);src.asset_mark();src.asset_data.description=desc;src.asset_data.tags.new('Birchfold');src.asset_data.tags.new('Canopy' if tree else 'Forest floor');src.use_fake_user=True
        sources.append(src);data.append(points(mesh));print(f'{name}: {n} tris, height {hi[2]-lo[2]:.3f} m')
    col,ground=studio(scene,0);cove(ground);ref=reference(col);objs=[instance(col,src) for src in sources]
    if not tree:
        surface=ground.data.materials[0].node_tree.nodes['Principled BSDF'];surface.inputs['Base Color'].default_value=srgb('73796f');surface.inputs['Emission Strength'].default_value=.065
    cam=camera(col,view,0,4 if tree else 22);scene.render.image_settings.color_mode='RGB'
    # Give the wet stones a long, soft reflection, like the bright sky visible across a stream.
    craft.light(col,'Northeast sky strip','AREA',(1,5,11),(.83,.91,1.),3600,11,(0,-2,0))
    with tempfile.TemporaryDirectory(prefix='birchfold-naturalist-') as td:
        (tree_sheet if tree else floor_sheet)(scene,col,cam,objs,data,ref,Path(td))
    scene.camera=cam;r=scene.render;r.engine='BLENDER_EEVEE';r.resolution_x=1280;r.resolution_y=720;r.resolution_percentage=100;r.image_settings.file_format='PNG';r.image_settings.color_depth='8';r.filepath='//../renders/stage_2/nature/'+view+'.png'
    for screen in bpy.data.screens:
        for a in screen.areas:
            if a.type=='VIEW_3D':
                v=a.spaces.active;v.region_3d.view_perspective='CAMERA';v.shading.color_type='MATERIAL';v.overlay.show_overlays=False;v.clip_end=350
    dest=ROOT/'02_assets/foliage'/(stem+'.blend');dest.parent.mkdir(exist_ok=True);OUT.mkdir(exist_ok=True,parents=True);bpy.context.preferences.filepaths.save_version=0
    bpy.ops.wm.save_as_mainfile(filepath=str(dest),compress=True);r.filepath=str(OUT/(view+'.png'));bpy.ops.render.render(write_still=True)
