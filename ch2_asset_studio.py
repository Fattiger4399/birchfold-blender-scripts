"""Linkable production collections and an isolated, three-camera EEVEE review rig."""
import json
import subprocess
import tempfile
from pathlib import Path
from ch2_asset_geometry import *
from asset_library_paths import library_path
from ch2_asset_board import system_python

ROOT = Path(__file__).resolve().parents[1]

RENDERS = ROOT/'renders'/'ch2_stage_2'


class Studio:
    def __init__(self,slug):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        if bpy.app.version[:2] != (5,2):
            raise RuntimeError('WO-009 requires Blender 5.2')
        rng.seed(900+sum(map(ord,slug)))
        self.slug = 'ch2_'+slug
        self.scene = bpy.context.scene
        self.scene.unit_settings.system = 'METRIC'
        self.scene.render.engine = 'BLENDER_EEVEE'
        self.scene.eevee.taa_render_samples = 32
        self.scene.eevee.use_raytracing = True
        self.scene.eevee.fast_gi_method = 'AMBIENT_OCCLUSION_ONLY'
        self.scene.eevee.fast_gi_distance = 2.5
        bpy.context.view_layer.eevee.ambient_occlusion_distance = 2.5
        self.scene.render.image_settings.file_format = 'PNG'
        self.scene.render.image_settings.color_mode = 'RGB'
        self.scene.render.resolution_percentage = 100
        self.scene.view_settings.view_transform = 'AgX'
        self.scene.view_settings.look = 'AgX - Medium High Contrast'
        self.scene.world = bpy.data.worlds.new('Dusk skylight')
        self.scene.world.use_nodes = True
        bg = self.scene.world.node_tree.nodes.get('Background')
        bg.inputs[0].default_value = (.113,.158,.18,1)
        bg.inputs[1].default_value = .35
        self.library = group(self.slug,self.scene.collection)
        self.library.asset_mark()
        self.arch = group('02_Architecture',self.library)
        self.props = group('04_Props',self.library)
        self.light = group('05_Lighting_Cam',self.scene.collection)
        self.stands = []
        self.local_lights = []
        self.scene.frame_end = 61
        bpy.context.preferences.filepaths.save_version = 0
        library_path(self.slug).parent.mkdir(parents=True,exist_ok=True)
        RENDERS.mkdir(parents=True,exist_ok=True)

    def mount(self,module,position):
        """Source unit stays at origin; only the kit's display instance is moved."""
        offset = center_objects(list(module.all_objects))
        module.asset_mark()
        inst = bpy.data.objects.new('KIT_'+module.name,None)
        self.arch.objects.link(inst)
        inst.instance_type = 'COLLECTION'
        inst.instance_collection = module
        inst.empty_display_size = .4
        inst.location = Vector(position)+offset
        self.stands.append(inst)

    def warm_pool(self,pos,power,color=(1,.19,.035)):
        self.local_lights.append((pos,power,color))

    def camera(self,name,position,target):
        data = bpy.data.cameras.new(name)
        ob = bpy.data.objects.new(name,data)
        self.light.objects.link(ob)
        ob.location = position
        ob.rotation_euler = (Vector(target)-Vector(position)).to_track_quat('-Z','Y').to_euler()
        data.clip_start,data.clip_end = .06,600
        return ob

    def illuminated(self,points,offset):
        low,high = (Vector([f(p[i] for p in points) for i in range(3)]) for f in (min,max))
        span = max(high-low)
        focus = (high+low)/2
        for name,delta,col,intensity,size in (
                ('Snow sky',(-.85,-1.10,1.55),(.66,.83,1),41,.64),
                ('Forge bounce',(1.25,-.42,.72),(1,.51,.23),20,.66),
                ('Ice rim',(.35,1.16,1.43),(.59,.83,1),53,.58)):
            data = bpy.data.lights.new(name,'AREA')
            data.energy = intensity*span**2
            data.shape = 'DISK'
            data.size = size*span
            data.color = col
            ob = bpy.data.objects.new(name,data)
            self.light.objects.link(ob)
            ob.location = focus+Vector(delta)*span
            ob.rotation_euler = (focus-ob.location).to_track_quat('-Z','Y').to_euler()
        for i,(point,power,color) in enumerate(self.local_lights):
            light = bpy.data.lights.new('Firelight %02d'%i,'POINT')
            light.energy,light.color,light.shadow_soft_size = power,color,.52
            ob = bpy.data.objects.new(light.name,light)
            self.light.objects.link(ob)
            ob.location = Vector(point)-offset
        data = bpy.data.meshes.new('Review cyclorama')
        data.from_pydata([(-300,-300,-.025),(300,-300,-.025),(300,300,-.025),(-300,300,-.025)],[],[(0,1,2,3)])
        floor = bpy.data.objects.new('Review floor',data)
        self.light.objects.link(floor)
        mat = bpy.data.materials.new('Studio | smoked blue')
        mat.diffuse_color = (.037,.047,.052,1)
        mat.use_nodes = True
        bs = mat.node_tree.nodes.get('Principled BSDF')
        bs.inputs['Base Color'].default_value = mat.diffuse_color
        bs.inputs['Roughness'].default_value = .95
        bs.inputs['Emission Color'].default_value = (.113,.158,.18,1)
        bs.inputs['Emission Strength'].default_value = .33
        data.materials.append(mat)

    def save_and_render(self,metadata,azimuth,eye,detail):
        model = [o for o in self.library.all_objects if o.type=='MESH']
        if self.stands:
            bpy.context.view_layer.update()
            bounds = []
            for inst in self.stands:
                for ob in inst.instance_collection.all_objects:
                    bounds.extend(inst.location+ob.location+v.co for v in ob.data.vertices)
            low = [min(p[i] for p in bounds) for i in range(3)]
            high = [max(p[i] for p in bounds) for i in range(3)]
            offset = Vector(((low[0]+high[0])/2,(low[1]+high[1])/2,low[2]))
            for inst in self.stands:
                inst.location -= offset
            points = [p-offset for p in bounds]
        else:
            offset = center_objects(model)
            points = [o.location+v.co for o in model for v in o.data.vertices]
        self.illuminated(points,offset)
        # Fit the silhouette itself, including open spans and outlying equipment.
        direction = Vector((cos(azimuth),sin(azimuth),1)).normalized()
        hero = self.camera('01 | 45 degree tactical',direction*65,(0,0,0))
        inv = hero.rotation_euler.to_quaternion().inverted()
        projected = [inv@p for p in points]
        lo,hi = (Vector([f(p[i] for p in projected) for i in range(3)]) for f in (min,max))
        focus = hero.rotation_euler.to_quaternion()@((lo+hi)/2)
        hero.location = focus+direction*65
        hero.data.type = 'ORTHO'
        def ortho(aspect):
            return max(hi.x-lo.x,(hi.y-lo.y)*aspect)*1.105
        cameras = [hero]
        for name,(pos,target,lens) in zip(('02 | Eye 1.70 m','03 | Craft detail'),(eye,detail)):
            position=Vector(pos)-offset
            if name.startswith('02'):
                position.z=1.70
            cam = self.camera(name,position,Vector(target)-offset)
            cam.data.lens = lens
            cameras.append(cam)
        self.scene.camera = hero
        self.scene.render.resolution_x,self.scene.render.resolution_y = 1280,720
        hero.data.ortho_scale = ortho(1280/720)
        self.scene.render.filepath = '//'
        self.scene['review_eye_height_m'] = float(eye[0][2])
        self.scene['review_hero_elevation_deg'] = 45.
        self.library.asset_data.description = metadata['zh']
        for screen in bpy.data.screens:
            for area in screen.areas:
                if area.type == 'VIEW_3D':
                    area.spaces.active.region_3d.view_rotation = hero.rotation_euler.to_quaternion()
                    area.spaces.active.region_3d.view_location = focus
                    area.spaces.active.region_3d.view_distance = hero.data.ortho_scale*.82
                    area.spaces.active.overlay.show_overlays = False
                    area.spaces.active.shading.color_type = 'MATERIAL'
        self.scene.frame_set(19)
        bpy.ops.wm.save_as_mainfile(filepath=str(library_path(self.slug)),compress=True)
        with tempfile.TemporaryDirectory(prefix=self.slug+'_',dir=RENDERS) as tmp:
            for i,(cam,(width,height)) in enumerate(zip(cameras,((788,584),(450,278),(450,278)))):
                self.scene.camera = cam
                self.scene.render.resolution_x,self.scene.render.resolution_y = width*2,height*2
                if i==0:
                    hero.data.ortho_scale = ortho(width/height)
                self.scene.render.filepath = str(Path(tmp)/('%d.png'%i))
                bpy.ops.render.render(write_still=True)
            subprocess.run([system_python(),'-B',str(ROOT/'scripts'/'ch2_asset_board.py'),tmp,
                           str(RENDERS/(self.slug+'.png')),json.dumps(metadata,ensure_ascii=True)],check=True)

