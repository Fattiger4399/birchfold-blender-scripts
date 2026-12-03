"""Stage 5.5: refine a separate copy of the accepted master. Run with Blender 5.2 --background."""
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))


def sheet(tmp):
    from PIL import Image,ImageDraw,ImageFont
    from json import loads
    rows=loads((tmp/'qa_stage55.json').read_text('utf8'))['frames'];out=Image.new('RGB',(1920,1160),'#19211e');d=ImageDraw.Draw(out);font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',24)
    labels=('PLATE 02　教堂后坡','共用农院与牲口院','桦林牧门 · 高低岔路','裂岩洼 · 上清下紫')
    for i,(row,label) in enumerate(zip(rows,labels,strict=True)):
        x=12+954*(i%2);y=12+572*(i//2)
        with Image.open(tmp/row['file']) as im:
            assert im.size==(1920,1080);out.paste(im.resize((940,529),Image.Resampling.LANCZOS),(x,y))
        d.text((x,y+533),f'{i+1:02d}    {label}',font=font,fill='#ebe4cf')
    out.save(tmp/'four_views_v2.jpg',quality=94,subsampling=0)


def warm_windows(scene):
    import bpy
    from math import isclose
    houses=[scene.objects['church_01'],*[scene.objects[f'house_{i:02}'] for i in range(1,16)]];warm={};counts={}
    for src in {o.instance_collection for o in houses}:
        variant=None;slots=0
        for obj in src.objects:
            targets=[(i,slot.material) for i,slot in enumerate(obj.material_slots) if slot.material and slot.material.name in {'glass','glass_smoke','glass_honey'}]
            if not targets:continue
            if variant is None:variant=src.copy();variant.name=src.name+' · 5.5 glazing'
            # Only override slots on copies of the panes. All meshes, and every non-glass piece, stay linked.
            pane=obj.copy();variant.objects.unlink(obj);variant.objects.link(pane)
            for i,mat in targets:
                if mat not in warm:
                    copy=mat.copy();copy.name='5.5 · '+mat.name+' · '+src.library.name;bs=next(n for n in copy.node_tree.nodes if n.type=='BSDF_PRINCIPLED');power=bs.inputs['Emission Strength'];assert not power.is_linked and power.default_value>0;power.default_value*=1.8;warm[mat]=copy
                pane.material_slots[i].link='OBJECT';pane.material_slots[i].material=warm[mat];slots+=1
            assert pane.data==obj.data and pane.parent==obj.parent and pane.matrix_local==obj.matrix_local
        if variant:
            assert len(variant.objects)==len(src.objects);counts[src.name]=slots
            for o in houses:
                if o.instance_collection==src:o.instance_collection=variant
    assert set(counts)=={'Asset_Wooden_Church','Asset_Farmhouse_A','Asset_Farmhouse_C'}
    watts={}
    for name,expected in [('01 · farm lantern',30),('06 · church narthex',38)]:
        data=scene.objects[name].data;assert isclose(data.energy,expected) and data.use_temperature and data.temperature==2600;data.energy*=1.8;watts[name]=round(data.energy,2)
    return {'glass_slots_per_asset':counts,'window_strength_multiplier':1.8,'porch_watts':watts}


def main():
    import bpy,json,math,numpy as np,subprocess,shutil,time
    from tempfile import TemporaryDirectory
    from importlib import import_module
    from stage4_site import MASTER
    import qa_stage5 as qa
    from stage55_fields import fields
    from stage55_bank import bank
    look=import_module('05b_lookdev_and_render');out=look.OUT/'v2';out.mkdir(exist_ok=True);dest=MASTER.with_name('birchfold_master_v2.blend');hardware=look.choose()
    bpy.ops.wm.open_mainfile(filepath=str(MASTER),load_ui=False);s=bpy.context.scene;s.frame_set(21);cam=s.objects[look.VIEWS[0]];assert s.camera==cam
    original=look.sha(MASTER);poses={o.name:np.array(o.matrix_world) for o in s.objects if o!=cam};source_cam_location=cam.location.copy();source_cam_angles=np.array(cam.rotation_euler);source_lens=cam.data.lens
    def geometry():
        from hashlib import sha256
        result={}
        for name in ('Terrain_Surface','Stream_Water'):
            mesh=s.objects[name].data;h=sha256()
            for seq,attr,dtype,size in [(mesh.vertices,'co','f',3),(mesh.loops,'vertex_index','i',1)]:
                a=np.empty(len(seq)*size,dtype);seq.foreach_get(attr,a);h.update(a.tobytes())
            result[name]=h.hexdigest()
        return result
    before=geometry();changes=warm_windows(s);changes['fields']=fields(s);added=bank(s);changes['left_bank_objects']=[o.name for o in added];cam.rotation_euler.z+=math.radians(10);bpy.context.view_layer.update()
    s.render.filepath='//../renders/stage_5/v2/'+look.VIEWS[0]+'.png';bpy.context.preferences.filepaths.save_version=0
    assert bpy.ops.wm.save_as_mainfile(filepath=str(dest),compress=True)=={'FINISHED'};bpy.ops.wm.open_mainfile(filepath=str(dest),load_ui=False);s=bpy.context.scene;cam=s.objects[look.VIEWS[0]];land=s.objects['Terrain_Surface'];assert before==geometry() and all(np.array_equal(m,s.objects[k].matrix_world) for k,m in poses.items()) and cam.location==source_cam_location and cam.data.lens==source_lens and look.sha(MASTER)==original
    assert np.allclose(np.degrees(np.array(cam.rotation_euler)-source_cam_angles),(0,0,10),atol=.0001)
    # Reopening makes stale overrides or missing library links visible, not just the current in-memory render.
    assert all(s.objects[n].instance_collection for n in changes['left_bank_objects'])
    for name in ('house_01','church_01'):
        panes=[slot.material for o in s.objects[name].instance_collection.all_objects for slot in o.material_slots if slot.material and slot.material.name.startswith('5.5 · ')];assert panes and all(p.library is None for p in panes)
    look.device(s,hardware['backend']);qa.CHECK.clear();blocks=qa.actual(land,bpy.context.evaluated_depsgraph_get());qa.crown(s,cam,blocks);qa.composition(s,land,blocks);assert all(v['通过'] for v in qa.CHECK.values())
    manifest=dict(source_sha256=original,master_sha256=look.sha(dest),preserved_object_transforms=len(poses),terrain_and_stream_sha256=before,left_pan_degrees=10,look_changes=changes,checks=qa.CHECK,device=hardware['backend'],samples=s.cycles.samples,frames=[])
    assert (s.render.resolution_x,s.render.resolution_y,s.render.resolution_percentage,s.cycles.samples)==(1920,1080,100,96)
    with TemporaryDirectory(dir=out) as work:
        tmp=Path(work)
        for i,name in enumerate(look.VIEWS,21):
            s.frame_set(i);assert s.camera.name==name;p=tmp/(name+'.png');s.render.filepath=str(p);t=time.monotonic();assert bpy.ops.render.render(write_still=True)=={'FINISHED'};look.pixels(p,1920,1080);manifest['frames'].append(dict(file=p.name,seconds=round(time.monotonic()-t,3),sha256=look.sha(p),finished=look.stamp()))
        (tmp/'qa_stage55.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf8');subprocess.run([shutil.which('py') or 'python',str(Path(__file__).resolve()),'--sheet',str(tmp)],check=True)
        for row in manifest['frames']:(tmp/row['file']).replace(out/row['file'])
        (tmp/'qa_stage55.json').replace(out/'qa_stage55.json');(tmp/'four_views_v2.jpg').replace(look.OUT/'four_views_v2.jpg')
    print('Stage 5.5:',look.OUT/'four_views_v2.jpg',flush=True)


if __name__=='__main__':
    if sys.argv[1:2]==['--sheet']:sheet(Path(sys.argv[2]))
    else:main()
