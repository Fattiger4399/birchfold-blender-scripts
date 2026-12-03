"""Stage 7 QA plate: render only reimported FBX + delivered textures, never the source .blend."""
from pathlib import Path
import bpy
from mathutils import Vector


def plate(out,models):
    bpy.ops.wm.read_factory_settings(use_empty=True);s=bpy.context.scene;s.render.engine='CYCLES';s.cycles.samples=16;s.cycles.use_denoising=True
    from importlib import import_module
    look=import_module('05b_lookdev_and_render');lib={m['name']:m for m in models}
    try:look.device(s,'OPTIX')
    except (RuntimeError,TypeError):look.device(s,'CPU')
    showcase=[('Asset_Farmhouse_A',0,1,1),('Asset_Birch_Autumn_A',-8,3,1),('Asset_Spruce_Blighted_A',10,6,.86),('Asset_Wet_Boulder_A',-4,-5,2),('Asset_Blighted_Trough',3,-5,1.25)]
    for name,x,y,k in showcase:
        item=lib[name];assert 'FINISHED' in bpy.ops.import_scene.fbx(filepath=str(out/item['fbx']),use_anim=False,colors_type='LINEAR');o,=[q for q in bpy.context.selected_objects if q.type=='MESH'];o.location=(x,y,-item['bounds_blender'][0][2]*k);o.scale*=k
        for mat in o.data.materials:
            row=next(m for m in item['materials'] if m['name']==mat.name);t=mat.node_tree;t.nodes.clear();bs=t.nodes.new('ShaderNodeBsdfPrincipled');t.links.new(bs.outputs[0],t.nodes.new('ShaderNodeOutputMaterial').inputs['Surface'])
            for key,sock in [('base_color','Base Color'),('roughness','Roughness'),('normal','Normal'),('emission','Emission Color')]:
                if key not in row:continue
                tex=t.nodes.new('ShaderNodeTexImage');tex.image=bpy.data.images.load(str(out/row[key]),check_existing=True);tex.image.colorspace_settings.name='Non-Color' if key in ('normal','roughness') else 'sRGB';color=tex.outputs['Color']
                if key=='base_color' and row['alpha_clip']:t.links.new(tex.outputs['Alpha'],bs.inputs['Alpha'])
                if key=='normal':normal=t.nodes.new('ShaderNodeNormalMap');t.links.new(color,normal.inputs['Color']);color=normal.outputs[0]
                t.links.new(color,bs.inputs[sock])
            bs.inputs['Metallic'].default_value=row['metallic'];bs.inputs['Emission Strength'].default_value=row['emission_strength'];bs.inputs['Alpha'].default_value=row['opacity']
    bpy.ops.mesh.primitive_plane_add(size=400);ground=bpy.context.object;mat=bpy.data.materials.new('Studio: lichen');bs=mat.node_tree.nodes['Principled BSDF'];bs.inputs['Base Color'].default_value=(.12,.15,.102,1);bs.inputs['Roughness'].default_value=.95;ground.data.materials.append(mat);ground.location.z=-.04
    bpy.ops.object.camera_add(location=(21,-40,20));c=bpy.context.object;c.rotation_euler=(Vector((0,1,5))-c.location).to_track_quat('-Z','Y').to_euler();c.data.type='ORTHO';c.data.ortho_scale=37;s.camera=c
    bpy.ops.object.light_add(type='SUN');light=bpy.context.object;light.rotation_euler=Vector((.5,.8,-.85)).to_track_quat('-Z','Y').to_euler();light.data.energy=3.2;light.data.angle=.12;light.data.color=(1,.89,.74);s.world=bpy.data.worlds.new('Neutral blue fill');s.world.color=(.42,.46,.55)
    s.render.resolution_x=1200;s.render.resolution_y=675;s.render.resolution_percentage=100;s.render.image_settings.file_format='PNG';path=Path(__file__).resolve().parents[1]/'renders/stage_7/baked_fbx_preview.png';path.parent.mkdir(exist_ok=True,parents=True);s.render.filepath=str(path);assert bpy.ops.render.render(write_still=True)=={'FINISHED'};look.pixels(path,1200,675);return path
