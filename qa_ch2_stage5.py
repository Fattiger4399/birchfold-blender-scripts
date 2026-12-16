"""Audit the saved WO-011 master in Blender; use system Python for decoded PNG checks."""
import hashlib
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'renders/ch2_stage_5'
VERIFY=OUT/'verification'
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def pixels(paths):
    from PIL import Image
    import numpy as np
    results={}
    for p in paths:
        path=Path(p)
        with Image.open(path) as im:
            im.load()
            rgb=np.asarray(im.convert('RGB'))
            luma=rgb@np.array([.2126,.7152,.0722])
            pct=np.percentile(luma,[1,5,50,95,99])
            results[path.stem]=dict(format=im.format,size=list(im.size),bytes=path.stat().st_size,
                                    mean=round(float(luma.mean()),3),stdev=round(float(luma.std()),3),
                                    p01_p05_p50_p95_p99=pct.round(3).tolist(),
                                    illuminated_fraction=round(float((luma>5).mean()),5),
                                    sha256=digest(path),passed=bool(im.format=='PNG' and im.width>=1280 and
                                    im.height>=720 and im.width*9==im.height*16 and luma.std()>7 and
                                    pct[3]-pct[1]>20 and (luma>5).mean()>.28))
    return results
if __name__=='__main__' and '--images' in sys.argv:
    print(json.dumps(pixels(sys.argv[sys.argv.index('--images')+1:])))
    sys.exit(0)

sys.dont_write_bytecode=True
sys.path.insert(0,str(ROOT/'scripts'))
from ch2_04_assemble_master import *
from ch2_asset_board import system_python
from datetime import datetime,timezone
from collections import Counter
import subprocess
import traceback

def linked_parts(root):
    if root.instance_type=='COLLECTION':
        for ob in root.instance_collection.all_objects:
            if ob.type=='MESH':yield ob
            elif ob.instance_type=='COLLECTION':yield from linked_parts(ob)

def main(report):
    checks=report['checks']
    checks['locked_blender_5_2_background']=bpy.app.background and bpy.app.version[:2]==(5,2) and Path(bpy.app.binary_path).resolve()==Path('C:/Program Files/Blender Foundation/Blender 5.2/blender.exe').resolve()
    checks['master_exists']=MASTER.is_file()
    bpy.ops.wm.open_mainfile(filepath=str(MASTER))
    scene=bpy.context.scene
    checks['saved_cycles_denoising']=scene.render.engine=='CYCLES' and scene.cycles.use_denoising
    cols={c.name:c for c in scene.collection.children}
    report['collection_objects']={k:len(c.all_objects) for k,c in cols.items()}
    checks['five_root_collections_nonempty']=set(cols)==set(NAMES) and all(report['collection_objects'].values())
    inputs=json.loads((ROOT/'renders/ch2_stage_2/qa_ch2_stage2.json').read_text('utf8'))['assets']
    digest_master=digest(MASTER);report['master_sha256']=digest_master
    live={};reached=set()
    dg=bpy.context.evaluated_depsgraph_get()
    host=next(o for o in cols['03_Foliage'].objects if any(m.type=='NODES' for m in o.modifiers))
    scatter_xy=[];scatter_counts=Counter()
    for inst in dg.object_instances:
        source=inst.object.original
        if inst.is_instance and source.library and source.type=='MESH':reached.add(source)
        if inst.is_instance and inst.parent and inst.parent.original==host:
            scatter_counts[source.name]+=1;scatter_xy.append(tuple(inst.matrix_world.translation))
    for lib in bpy.data.libraries:
        path=Path(bpy.path.abspath(lib.filepath)).resolve()
        meshes={o.data for o in reached if o.library==lib}
        total=0
        for mesh in meshes:
            mesh.calc_loop_triangles();total+=len(mesh.loop_triangles)
        live[path.stem]=dict(path=str(path.relative_to(ROOT)),relative=lib.filepath.startswith('//'),
                             mesh_count=len(meshes),evaluated_source_triangles=total,sha256=digest(path),
                             source_unchanged=digest(path)==inputs[path.stem]['blend_sha256'],
                             matches_stage2_geometry=total==inputs[path.stem]['library']['tris'])
    report['linked_libraries']=live
    report['unique_linked_triangles']=sum(v['evaluated_source_triangles'] for v in live.values())
    checks['five_live_relative_libraries']=set(live)==set(inputs) and all(v['relative'] and v['mesh_count'] for v in live.values())
    report['linked_collections']={lib.name:[c.name for c in bpy.data.collections if c.library==lib and c.users>0]
                                  for lib in bpy.data.libraries}
    checks['linked_collections_from_all_five_libraries']=all(report['linked_collections'].values())
    checks['both_bridge_banks_reference_linked_collection']=all(
        scene.objects[side+' | fractured arch and cart'].instance_collection['source_collection'].library.name=='ch2_broken_bridge.blend'
        for side in ('West','East'))
    checks['stage2_source_hashes_intact']=all(v['source_unchanged'] for v in live.values())
    checks['all_accepted_source_geometry_reached']=all(v['matches_stage2_geometry'] for v in live.values())
    land=next(o for o in cols['01_Terrain'].objects if 'surveyed relief' in o.name)
    report['terrain']=inspect_terrain(land)
    checks['surveyed_185m_field']=abs(land.dimensions.x-1000)<.002 and abs(land.dimensions.y-650)<.002 and report['terrain']['range_m']==[10,195]
    gr=Ground(land)
    actual={o.get('building_id'):o for o in cols['02_Architecture'].objects if o.get('building_id')}
    checks['all_44_mapped_buildings']=len(actual)==44 and set(actual)=={b['id'] for b in places['buildings']}
    rows=[]
    for b in places['buildings']:
        ob=actual[b['id']];x,y=b['blender_xy'];floor=gr(x,y)
        parts=list(linked_parts(ob))
        transform=ob.matrix_world@Matrix.Translation(-ob.instance_collection.instance_offset)
        base=min((transform@part.matrix_local@Vector(v)).z for part in parts for v in part.bound_box)
        dz=floor-base
        rows.append(dict(id=ob.name,group=ob.instance_collection.name,ray_z=round(floor,5),mesh_base_z=round(base,5),
                         embed_m=round(dz,6),xy_error=round(math.hypot(ob.location.x-x,ob.location.y-y),6),
                         collection_link=all(p.library is not None for p in parts)))
    report['building_contacts']=rows
    checks['linked_mesh_bases_embedded_0_12m']=all(abs(r['embed_m']-.12)<.003 and abs(r['embed_m'])<.15 and r['xy_error']<.002 and r['collection_link'] for r in rows)
    report['maximum_absolute_contact_error_m']=max(abs(r['embed_m']) for r in rows)
    checks['town_variants_and_civic_landmarks']={r['group'] for r in rows}>={'BA_Hewer','BA_Washer','BA_Foreman','BA_Inn','BA_Chapel','BA_Cliff_Winch'}
    comp=host.modifiers[0].node_group
    kinds=Counter(n.bl_idname for n in comp.nodes)
    core={'Road distance','River distance','Foundation distance','Pit boundary','Sightline distance'}
    attr={n.inputs['Name'].default_value for n in comp.nodes if n.bl_idname=='GeometryNodeInputNamedAttribute'}
    traces=set()
    def walk(node):
        if node in traces:return
        traces.add(node)
        for s in node.inputs:
            for l in s.links:walk(l.from_node)
    walk(next(n for n in comp.nodes if n.type=='GROUP_OUTPUT'))
    checks['gn_output_and_all_exclusion_fields_wired']=core<=attr and all(n in traces for n in comp.nodes if n.bl_idname in ('GeometryNodeInputNamedAttribute','GeometryNodeInstanceOnPoints')) and not kinds['GeometryNodeRealizeInstances']
    checks['three_evaluated_species_over_500']=len(scatter_counts)==3 and min(scatter_counts.values())>0 and sum(scatter_counts.values())>500
    frames=np.array(scatter_xy)
    xy=frames[:,:2]
    rd=distances(xy,roads);rv=distances(xy,river);si=distances(xy,sight)
    pit=(np.hypot((xy[:,0]-516)/100,(xy[:,1]-285)/126)-1)*100
    heights=np.fromiter((gr(x,y) for x,y in xy),float,count=len(xy))
    err=np.abs(heights-frames[:,2])
    # The authoritative footprint distance already includes rotated bounds and bridge approaches.
    # Sample the four neighboring grid values, measuring metres at the live instance centres.
    nx,ny=601,391;field=np.empty(nx*ny,np.float32);land.data.attributes['Foundation distance'].data.foreach_get('value',field)
    field=field.reshape(ny,nx);gx=xy[:,0]*(nx-1)/1000;gy=xy[:,1]*(ny-1)/650
    ix=np.minimum(gx.astype(int),nx-2);iy=np.minimum(gy.astype(int),ny-2);u=gx-ix;v=gy-iy
    fd=(1-v)*((1-u)*field[iy,ix]+u*field[iy,ix+1])+v*((1-u)*field[iy+1,ix]+u*field[iy+1,ix+1])
    report['scatter']={'counts':dict(scatter_counts),'total':len(frames),'sightline_POIs':len(sight_targets),
                       'max_surface_error_m':round(float(err.max()),5),
                       'minimum_distance_m':{k:round(float(np.min(v)),4) for k,v in [('road',rd),('river',rv),('sightline',si),('pit_boundary',pit),('foundation',fd)]}}
    checks['all_scatter_origins_grounded']=bool(err.max()<.15)
    checks['measured_clearances_at_live_instances']=bool(rd.min()>4 and rv.min()>8 and si.min()>5.7 and pit.min()>1.8 and fd.min()>3 and len(sight_targets)==18)
    checks['13_copper_lamps_and_13_graves']=sum(o.get('memorial_index',0)>0 for o in cols['04_Props'].objects)==13 and sum('Nameless_Grave_' in o.name for o in linked_parts(actual['chapel_25']))==13 and sum('Memorial wick' in o.name for o in cols['05_Lighting_Cam'].objects)==13
    contacts={}
    for ob in cols['04_Props'].objects:
        if 'memorial_index' in ob:
            i=ob['memorial_index']-1;cx,cy=sites['10']
            x,y=cx+(i-6)*1.42,cy+1.2*math.cos((i-6)*.35)
        elif 'heated anvil' in ob.name:
            side,i=map(int,ob.name.split()[-2:]);cx,cy=sites['16']
            x,y=cx+side*4.2,cy+(i-2.5)*3.25
        else:continue
        xyz=np.array([ob.matrix_world@v.co for v in ob.data.vertices])
        foot=xyz[np.hypot(xyz[:,0]-x,xyz[:,1]-y)<.95,2].min()
        contacts[ob.name]=round(float(gr(x,y)-foot),5)
    report['memorial_and_court_embed_m']=contacts
    checks['25_narrative_footings_grounded']=len(contacts)==25 and all(0<d<.15 for d in contacts.values())
    checks['C2_07_wedge_at_primary_shaft']=any('C2_07' in p.name for p in linked_parts(actual['minehead_27']))
    checks['two_haul_lines_six_tubs_and_court']=sum('catenary_m' in o for o in cols['02_Architecture'].objects)==4 and sum('Suspended coal tub' in o.name for o in cols['04_Props'].objects)==6 and sum('heated anvil' in o.name for o in cols['04_Props'].objects)==12
    tips=[routes['bridge_stubs'][0][1],routes['bridge_stubs'][1][0]]
    pit_z=gr(*np.mean(tips,axis=0));clear=[]
    for side in ('West','East'):
        ob=scene.objects[side+' | fractured arch and cart']
        deck=next(o for o in linked_parts(ob) if 'Setts' in o.name)
        levels=Counter()
        for f in deck.data.polygons:
            if f.normal.z>.995:
                h=(ob.matrix_world@deck.matrix_local@f.center).z
                levels[round(h,2)]+=f.area
        height=max(levels,key=levels.get)
        clear.append(round(height-pit_z,3))
    report['bridge_deck_clearance_m']=clear
    checks['measured_broken_bridge_decks_45m']=all(abs(z-45)<.15 for z in clear)
    report['main_furnace_ground_z']=round(gr(*actual['furnace_42'].location.xy),3)
    checks['192m_peak_and_10m_furnace']=abs(report['main_furnace_ground_z']-192)<.05 and abs(max((actual['furnace_42'].matrix_world@o.matrix_local@Vector(v)).z for o in linked_parts(actual['furnace_42']) for v in o.bound_box)-actual['furnace_42'].location.z-10)<.02
    gr.close()
    cams=[scene.objects.get(n) for n in SHOT_NAMES]
    checks['six_bound_survey_cameras']=all(o and o.type=='CAMERA' for o in cams) and {m.camera for m in scene.timeline_markers}==set(cams)
    paths=[OUT/(n+'.png') for n in SHOT_NAMES]
    preview_names=('stage3_terrain','stage4_linked_town','stage4_furnace_detail')
    paths.extend(VERIFY/(name+'.png') for name in preview_names)
    decoded=json.loads(subprocess.check_output([system_python(),'-B',str(Path(__file__).resolve()),'--images',*map(str,paths)],text=True))
    report['previews']={n:decoded[n] for n in preview_names}
    checks['stage3_stage4_previews']=all(v['passed'] for v in report['previews'].values())
    report['renders']={}
    for name in SHOT_NAMES:
        record=json.loads((VERIFY/(name+'.json')).read_text('utf8'))
        record['pixels']=decoded[name];report['renders'][name]=record
        checks[name]=record['camera']==name and record['engine']=='CYCLES' and record['denoised'] and record['backend'] in ('OPTIX','CUDA','CPU') and record['master_sha256']==digest_master and record['png_sha256']==decoded[name]['sha256'] and decoded[name]['passed']
    checks['six_distinct_final_frames']=len({decoded[n]['sha256'] for n in SHOT_NAMES})==6
    report['checks']={k:bool(v) for k,v in checks.items()}

if __name__=='__main__':
    report={'work_order':'WO-011','checked_utc':datetime.now(timezone.utc).isoformat(),
            'blender':bpy.app.version_string,'executable':bpy.app.binary_path,'checks':{}}
    try:main(report)
    except Exception:report['exception']=traceback.format_exc()
    failed=[k for k,v in report['checks'].items() if not v]
    report['failed']=failed
    report['status']='FAIL' if failed or 'exception' in report else 'PASS'
    (OUT/'qa_ch2_stage5.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),'utf8')
    print('WO-011',report['status'],len(report['checks']),'checks',failed,report.get('exception',''))
    if report['status']!='PASS':raise RuntimeError('Stage 5 QA failed')
