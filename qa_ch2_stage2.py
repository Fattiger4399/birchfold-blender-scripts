"""Reopen the deliverables and test the actual external collection links in a blank scene.

Run with Blender 5.2 --background --python-exit-code 1 --python scripts/qa_ch2_stage2.py.
The standalone form also dispatches to the locked Blender executable.
"""
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from datetime import datetime,timezone

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
BIN=Path(r'C:\Program Files\Blender Foundation\Blender 5.2\blender.exe')
OUT=ROOT/'renders'/'ch2_stage_2'
if __name__=='__main__' and 'bpy' not in sys.modules:
    try:
        import bpy
    except ImportError:
        sys.exit(subprocess.call([str(BIN),'--background','--factory-startup','--python-exit-code','1','--python',str(Path(__file__))]))

import bpy
import numpy as np
from mathutils import Vector
sys.path.insert(0,str(HERE))
from asset_library_paths import library_path
from ch2_asset_board import system_python

ASSETS={
    'ch2_mine_headframe':6000,
    'ch2_broken_bridge':8000,
    'ch2_hydro_foundry':10000,
    'ch2_main_furnace':12000,
    'ch2_town_kit':None,
}
MODULES={'BA_Hewer':3500,'BA_Washer':3500,'BA_Foreman':3500,'BA_Inn':3500,'BA_Chapel':8000,'BA_Cliff_Winch':None}


def rounded(values):
    return [round(float(v),7) for v in values]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def saved_scene(slug,path,checks,report):
    bpy.ops.wm.open_mainfile(filepath=str(path),load_ui=False)
    scene=bpy.context.scene
    rig=bpy.data.collections.get('05_Lighting_Cam')
    cams=sorted((o for o in rig.all_objects if o.type=='CAMERA'),key=lambda o:o.name) if rig else []
    checks['saved_eevee_scene']=scene.render.engine=='BLENDER_EEVEE'
    checks['saved_preview_resolution']=(scene.render.resolution_x,scene.render.resolution_y,scene.render.resolution_percentage)==(1280,720,100)
    checks['three_distinct_cameras']=len(cams)==3 and len({tuple(o.location) for o in cams})==3
    if len(cams)==3:
        back=cams[0].rotation_euler.to_quaternion()@Vector((0,0,1))
        report['tactical_angle_deg']=round(math.degrees(math.asin(back.z)),4)
        report['eye_height_m']=round(cams[1].location.z,5)
        checks['orthographic_45_degree_view']=cams[0].data.type=='ORTHO' and abs(report['tactical_angle_deg']-45)<.01
        checks['eye_camera_at_1_70_m']=cams[1].data.type=='PERSP' and abs(cams[1].location.z-1.70)<.001
    checks['external_dependencies_packed_or_absent']=all(im.packed_file or im.source not in {'FILE','TILED','MOVIE','SEQUENCE'} for im in bpy.data.images)
    if slug=='ch2_main_furnace':
        mat=bpy.data.materials['MAT_BA_sigil']
        strength=mat.node_tree.nodes.get('Principled BSDF').inputs['Emission Strength']
        readings=[]
        for frame in (1,19,61,79):
            scene.frame_set(frame)
            readings.append(round(strength.default_value,4))
        report['wrath_emission_frames_1_19_61_79']=readings
        checks['wrath_pulse_repeats']=readings[1]>2*readings[0] and abs(readings[0]-readings[2])<.001 and abs(readings[1]-readings[3])<.001
    if slug=='ch2_mine_headframe':
        clue=bpy.data.objects.get('SM_C2_07_Shaft_Sealed_Wedge')
        checks['separate_C2_07_prop']=clue is not None and clue.get('clue_id')=='C2_07'


def evaluate_link(collection,instance,minimum):
    instance.instance_collection=collection
    bpy.context.view_layer.update()
    graph=bpy.context.evaluated_depsgraph_get()
    lo=np.full(3,np.inf)
    hi=-lo.copy()
    max_pivot=0.
    max_scale=0.
    finite=True
    meshes={}
    types=set()
    for item in graph.object_instances:
        ob=item.object
        types.add(ob.type)
        mat=np.array(item.matrix_world)
        max_scale=max(max_scale,float(abs(np.linalg.norm(mat[:3,:3],axis=0)-1).max()),max(abs(s-1) for s in ob.scale))
        if ob.type!='MESH':
            continue
        mesh=ob.data
        mesh.calc_loop_triangles()
        coords=np.empty(len(mesh.vertices)*3,dtype=np.float32)
        mesh.vertices.foreach_get('co',coords)
        xyz=coords.reshape((-1,3))
        finite=finite and bool(np.isfinite(xyz).all())
        a,b=xyz.min(axis=0),xyz.max(axis=0)
        pivot=max(abs((b[0]+a[0])*.5),abs((b[1]+a[1])*.5),abs(a[2]))
        max_pivot=max(max_pivot,float(pivot))
        world=xyz@mat[:3,:3].T+mat[:3,3]
        lo=np.minimum(lo,world.min(axis=0))
        hi=np.maximum(hi,world.max(axis=0))
        name=ob.original.name
        if name in meshes:
            raise ValueError('Unexpected duplicate mesh instance: '+name)
        meshes[name]=dict(tris=len(mesh.loop_triangles),extent_m=rounded(b-a))
    if not meshes:
        raise ValueError('Empty link: '+collection.name)
    total=sum(p['tris'] for p in meshes.values())
    axis_error=max(abs((lo[0]+hi[0])/2),abs((lo[1]+hi[1])/2))
    checks=dict(nonempty_link=bool(meshes),asset_browser_collection=collection.asset_data is not None,
        geometry_only=types.issubset({'EMPTY','MESH'}),finite_mesh_coordinates=finite,
        collection_instance_offset_zero=max(map(abs,collection.instance_offset))<.00001,
        origin_at_floor=abs(lo[2])<.01,origin_centered_xy=axis_error<.01,
        every_mesh_bottom_centered=max_pivot<.01,unit_scale=max_scale<.00001)
    if minimum is not None:
        checks['triangle_minimum']=total>=minimum
    return dict(checks={k:bool(v) for k,v in checks.items()},tris=total,required_tris=minimum,mesh_count=len(meshes),
        min_m=rounded(lo),max_m=rounded(hi),max_local_pivot_error_m=round(max_pivot,7),
        max_scale_error=round(max_scale,7),mesh_parts=meshes)


def audit_asset(slug,minimum,python):
    path=library_path(slug)
    board=OUT/(slug+'.png')
    checks={'blend_exists':path.is_file(),'board_exists':board.is_file()}
    record=dict(checks=checks,blend=path.relative_to(ROOT).as_posix(),preview=board.relative_to(ROOT).as_posix())
    try:
        if board.is_file():
            cmd=[python,'-B',str(HERE/'ch2_asset_board.py'),'--inspect',str(board)]
            image=json.loads(subprocess.check_output(cmd,text=True))
            record['image']=image
            record['board_sha256']=digest(board)
            checks['png_1280x720']=image['size']==[1280,720] and image['format']=='PNG'
            for name,stats in image['panels'].items():
                p05,p95=stats['p05_p95']
                checks['nonempty_render_'+name]=stats['stdev']>7 and stats['mean']>12 and p95-p05>20
        if path.is_file():
            record['blend_sha256']=digest(path)
            saved_scene(slug,path,checks,record)
            bpy.ops.wm.read_factory_settings(use_empty=True)
            units=MODULES if slug=='ch2_town_kit' else {}
            with bpy.data.libraries.load(str(path),link=True) as (source,target):
                names=[slug,*units]
                if not set(names).issubset(source.collections):
                    raise ValueError('Missing link target: '+str(set(names)-set(source.collections)))
                target.collections=names
            links={c.name:c for c in target.collections}
            obj=bpy.data.objects.new('QA external collection instance',None)
            bpy.context.scene.collection.objects.link(obj)
            obj.instance_type='COLLECTION'
            root=evaluate_link(links[slug],obj,minimum)
            record['library']=root
            checks['library_checks']=all(root['checks'].values())
            for name in ('02_Architecture','04_Props'):
                group=bpy.data.collections.get(name)
                checks[name+'_nonempty']=bool(group and len(group.all_objects))
            parts=root['mesh_parts']
            if slug=='ch2_town_kit':
                record['modules']={name:evaluate_link(links[name],obj,limit) for name,limit in units.items()}
                checks['six_linkable_modules']=all(all(m['checks'].values()) for m in record['modules'].values())
                checks['town_total_equals_sum']=sum(m['tris'] for m in record['modules'].values())==root['tris']
                graves=sorted(p for p in record['modules']['BA_Chapel']['mesh_parts'] if p.startswith('SM_Nameless_Grave_'))
                checks['thirteen_named_graves']=graves==['SM_Nameless_Grave_%02d'%i for i in range(1,14)]
                record['grave_count']=len(graves)
                church_parts=record['modules']['BA_Chapel']['mesh_parts']
                church_tris=sum(p['tris'] for n,p in church_parts.items() if n not in graves)
                record['chapel_building_only_tris']=church_tris
                checks['chapel_without_graves_at_least_8000']=church_tris>=8000
            if slug=='ch2_hydro_foundry':
                dims=parts['SM_Overshot_Waterwheel_8m']['extent_m']
                checks['waterwheel_8m']=max(abs(dims[i]-8) for i in (0,2))<.01
                record['wheel_diameter_m']=dims[0]
            if slug=='ch2_main_furnace':
                h=parts['SM_Ten_Metre_Basalt_Furnace']['extent_m'][2]
                checks['furnace_10m']=abs(h-10)<.001
                record['furnace_height_m']=h
            if slug=='ch2_broken_bridge':
                checks['two_surviving_vaults']=all('SM_'+shore+'_Riven_Voussoirs' in parts for shore in ('East','West'))
    except Exception as error:
        checks['read_and_validate']=False
        record['error']=repr(error)
    record['status']='PASS' if all(checks.values()) else 'FAIL'
    return record


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    python=system_python()
    assets={slug:audit_asset(slug,minimum,python) for slug,minimum in ASSETS.items()}
    checks=dict(locked_binary=Path(bpy.app.binary_path).resolve()==BIN.resolve(),blender_5_2=bpy.app.version[:2]==(5,2),
                background=bpy.app.background,five_libraries_and_five_boards=len(assets)==5 and all(v['status']=='PASS' for v in assets.values()))
    status='PASS' if all(checks.values()) else 'FAIL'
    report=dict(work_order='WO-009',status=status,checked_utc=datetime.now(timezone.utc).isoformat(),
        blender=bpy.app.version_string,executable=bpy.app.binary_path,engine='BLENDER_EEVEE',checks=checks,
        thresholds=dict(pivot_m_strictly_below=.01,scale_tolerance=.00001),assets=assets)
    if status=='PASS':
        report['handoff']=[
            {'route':'[CR] 02-blender -> 03-world','contracts':['00_studio/contracts/ch2_poi_registry.json','00_studio/contracts/ch2_vfx_surface_registry.json'],
             'request':'复用已验收资产、POI 与既有线索 ID。矿口铁楔可独立选取，熔渣石槽携带 MoltenSlag 标记。',
             'acceptance':'核对 POI 02、04、05、06、09、12、14、16、17 的剪影，保留 C2_07、C2_04、C2_03 及墓牌数量。'},
            {'route':'[CR] 02-blender -> 02-blender (Stage 3 组装)','contracts':['00_studio/contracts/ch2_poi_registry.json'],
             'collections':list(ASSETS),'town_modules':list(MODULES),
             'request':'从同名 Collection 外链；西坡六模块按需单独 Link，使用注册表的 Blender XY 并在实际地形上射线取高。',
             'acceptance':'使用实际地形复验接地，建筑与石墙下沉 0.10–0.12 m，误差 < 0.15 m；保留断桥缺口、暖窗与水轮视线。'}]
    output=OUT/'qa_ch2_stage2.json'
    output.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    for name,item in assets.items():
        failed=[k for k,v in item['checks'].items() if not v]
        print(name,item['status'],item.get('library',{}).get('tris'),failed,item.get('error',''))
    print(status,output)
    if status!='PASS':
        raise AssertionError('WO-009 Stage 2 did not pass. See '+str(output))


if __name__=='__main__':
    main()

