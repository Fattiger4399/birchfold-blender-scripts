"""Render the two delivered FBXs separately so each cutaway can be inspected at a useful scale."""
import math
from pathlib import Path
import tempfile


def rotate_door(door, degrees):
    from mathutils import Matrix, Vector
    pivot = door.matrix_world.translation.copy()
    door.matrix_world = Matrix.Translation(pivot) @ Matrix.Rotation(math.radians(degrees), 4, 'Z') @ Matrix.Translation(-pivot) @ door.matrix_world


def render_one(out, row, church, width, dest):
    import bpy
    import numpy as np
    from mathutils import Vector
    from unity7_assets import array, require, configure
    bpy.ops.wm.read_factory_settings(use_empty=True); s = bpy.context.scene
    require(bpy.ops.import_scene.fbx(filepath=str(out/row['fbx']), use_image_search=False, use_anim=False))
    meshes = [o for o in s.objects if o.type=='MESH' and o.name not in ('EXT_UpperWalls_Roof','COL_StairRamp')]
    for name in ('EXT_UpperWalls_Roof','COL_StairRamp'): s.objects[name].hide_render=True
    rotate_door(s.objects['INT_Door_Pivot'],row['shell']['door_open_world_blender_deg']); bpy.context.view_layer.update()
    # Preview a continuous earth apron at the original lowest tread, not the buried foundation raft.
    ramp=s.objects['COL_StairRamp']; ground=min((ramp.matrix_world @ v.co).z for v in ramp.data.vertices)-.025
    bpy.ops.mesh.primitive_plane_add(size=400,location=(0,0,ground)); m=bpy.data.materials.new('QA / heath'); tree=m.node_tree
    b=tree.nodes['Principled BSDF']; b.inputs['Roughness'].default_value=.99
    n=tree.nodes.new('ShaderNodeTexNoise'); n.inputs['Scale'].default_value=2.4; n.inputs['Detail'].default_value=3
    tree.links.new(tree.nodes.new('ShaderNodeNewGeometry').outputs['Position'],n.inputs['Vector']); rampnode=tree.nodes.new('ShaderNodeValToRGB');rampnode.color_ramp.elements[0].color=(.042,.052,.043,1);rampnode.color_ramp.elements[1].color=(.091,.101,.076,1);tree.links.new(n.outputs['Fac'],rampnode.inputs[0]);tree.links.new(rampnode.outputs[0],b.inputs['Base Color']);bpy.context.object.data.materials.append(m)
    s.world=bpy.data.worlds.new('QA / skylight');sky=s.world.node_tree.nodes['Background'];sky.inputs['Color'].default_value=(.44,.53,.63,1);sky.inputs['Strength'].default_value=.7
    bpy.ops.object.light_add(type='SUN');sun=bpy.context.object;sun.rotation_euler=Vector((.55,.63,-.95)).to_track_quat('-Z','Y').to_euler();sun.data.energy=3.25;sun.data.angle=.22;sun.data.color=(1,.84,.69)
    # Fit actual visible vertices, not tower bounds; exact 45-degree elevation in both frames.
    side=-1 if church else 1; view=Vector((side*.50,side*math.sqrt(.75),1)).normalized(); q=(-view).to_track_quat('-Z','Y'); basis=np.array(q.to_matrix()); projected=[]
    for ob in meshes:
        a=array(ob.data.vertices,'co',3); mat=np.array(ob.matrix_world); xyz=a@mat[:3,:3].T+mat[:3,3];xyz=xyz[xyz[:,2]>=ground-.01];projected.append(xyz@basis)
    v=np.concatenate(projected); lo,hi=v.min(0),v.max(0); mid=Vector(basis@((lo+hi)/2));bpy.ops.object.camera_add(location=mid+view*45);cam=bpy.context.object;cam.rotation_euler=q.to_euler();cam.data.type='ORTHO';cam.data.ortho_scale=max(hi[0]-lo[0],(hi[1]-lo[1])*width/720)*1.09;s.camera=cam
    backend=configure(s);s.cycles.samples=28;s.cycles.use_denoising=True;s.cycles.time_limit=0;s.render.resolution_x=width;s.render.resolution_y=720;s.render.resolution_percentage=100;s.render.image_settings.file_format='PNG';s.render.image_settings.color_mode='RGB';s.render.filepath=str(dest)
    print(f'Reimported cutaway {row["fbx"]}: {backend}, {width}x720, 45 deg',flush=True);require(bpy.ops.render.render(write_still=True))


def cutaway(out, plates, buildings):
    with tempfile.TemporaryDirectory(prefix='stage8-views-') as tmp:
        d=Path(tmp); files=[]
        for kind,width in [('church',1104),('farmhouse',800)]:
            path=d/(kind+'.png');render_one(out,buildings[kind],kind=='church',width,path);files.append(path)
        plate(*files,plates/'01_enterable_cutaway_preview.png')


def plate(church, farm, out):
    import blf, imbuf, numpy as np, OpenImageIO as oiio
    page=np.empty((950,2000,3),'uint8');page[:]=(21,36,33);page[111,40:1960]=(88,112,104)
    for x,f in [(40,church),(1160,farm)]:
        rgb=oiio.ImageBuf(str(f)).get_pixels(oiio.UINT8)[:,:,:3];page[125:845,x:x+rgb.shape[1]]=rgb
    if not oiio.ImageBuf(page).write(str(out)): raise OSError(out)
    image=imbuf.load(str(out)); fonts=[blf.load('C:/Windows/Fonts/'+face+'.ttf') for face in ('segoeuib','consola')]
    def text(x,y,t,sz,font=0,gold=False):
        f=fonts[font]
        with blf.bind_imbuf(f,image):
            blf.size(f,sz);blf.position(f,x,950-y,0);blf.color(f,*((.84,.73,.52) if gold else (.91,.93,.88)),1);blf.draw_buffer(f,t)
    text(40,39,'B I R C H F O L D    /    E N V I R O N M E N T   S T U D I E S',17,1,True);text(38,92,'The inhabited section',49)
    text(1534,57,'STAGE 08    /    PLATE 01',21,1,True);text(1534,88,'45° ORTHOGRAPHIC   /   FBX READBACK',16,1)
    for x,label,title,details in [(40,'A','Timber church','WEST ENTRY   /   FOUR PAIRED PEW ROWS'),(1160,'B','Gatekeeper farmhouse','SOUTH PORCH   /   HEARTH & SLEEPING BAY')]:
        text(x,886,label,28,1,True);text(x+43,888,title,34);text(x+44,926,details,17,1)
    imbuf.write(image,filepath=str(out))

