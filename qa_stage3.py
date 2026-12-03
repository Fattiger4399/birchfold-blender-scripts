"""Stage 3 acceptance: decode source & exported PNGs, reopen master, cast rays at actual wet cross-sections."""
import hashlib
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(Path(__file__).resolve().parent))
from qa_stage1 import png,sample,world,xyz

DATA=ROOT/'01_data';OUT=ROOT/'renders/stage_3';MASTER=ROOT/'04_master/birchfold_master.blend'
VIEWS=('01_terrain_overview_45','02_village_road_stream_bg3','03_rift_hollow_05_closeup')
MASKS=('road_mask','stream_bed_mask','stream_bank_mask','farmland_mask')
checks={}


def check(name,ok,**metrics):
    try:json.dumps(metrics,allow_nan=False)
    except (TypeError,ValueError) as exc:ok=False;metrics={'error':str(exc)}
    checks[name]={'pass':bool(ok),**metrics}
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {json.dumps(metrics,ensure_ascii=False)}",flush=True)


def traverse(path):
    p=np.array(path);s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    if np.any(np.diff(s)<=0):raise ValueError('Non-increasing source chainage')
    def point(d):return np.array([np.interp(d,s,p[:,i]) for i in (0,1)]).T
    return s,point


def masks(routes):
    a={}
    for n in MASKS:
        (w,h,b,c),im=png(DATA/(n+'.png'));v=im[:,:,0];a[n]=v
        check('masks/'+n,(w,h)==(2048,1332) and c==0 and b in (8,16) and v.max()>.95 and v.min()<.01 and np.mean((v>.03)&(v<.97))>.0005,size_px=[w,h],bit_depth=b,range=[float(v.min()),float(v.max())],coverage_over_half=float((v>.5).mean()))
    fields=np.array([np.mean(poly,axis=0) for poly in routes['farmlands']]);strength=sample(a['farmland_mask'],*fields.T)
    check('masks/all_eight_parcels',len(fields)==8 and np.min(strength)>.9,centroid_weights=strength.tolist())
    for key,im,expected,tol in [('walklow','road_mask',3.2,.33),('walkhigh','road_mask',2.6,.32),('walkspur','road_mask',2.2,.32),('waterway','stream_bed_mask',4.25,.90),('waterway','stream_bank_mask',8.5,1.70)]:
        s,xy=traverse(routes['paths'][key]);widths=[];core=[];d=np.arange(-6.5,6.51,.025)
        for v in np.linspace(s[-1]*.08,s[-1]*.88,37):
            p=xy(v);t=xy(v+.15)-xy(v-.15);n=np.array([-t[1],t[0]])/np.linalg.norm(t);uv=p+d[:,None]*n
            if not np.all((uv[:,0]>=0)&(uv[:,0]<=500)&(uv[:,1]>=0)&(uv[:,1]<=325)):continue
            val=sample(a[im],*uv.T);k=len(d)//2;core.append(val[k]);positive=np.flatnonzero(val[k:]<.5);negative=np.flatnonzero(val[k::-1]<.5)
            if positive.size and negative.size:widths.append(float(d[k+positive[0]]-d[k-negative[0]]-.025))
        med=float(np.median(widths));check('masks/cross_section/'+key+'/'+im,len(widths)>=30 and abs(med-expected)<tol and min(core)>.93,n=len(widths),p10_m=float(np.percentile(widths,10)),median_fwhm_m=med,p90_m=float(np.percentile(widths,90)))


def ray(obj,x,y):
    hit,pos,_,_=obj.ray_cast((float(x),float(y),150),(0,0,-1),distance=230);return pos.z if hit else np.nan


PROCEDURAL={'TEX_NOISE','TEX_VORONOI'}
OBJECT='Texture Coordinate.Object'
LAYERS={'01 Meadow','02 Stubble','03 Cartway','04 Wet shingle','05 Bedding','06 Blight litter'}


def source(s):
    return next((l.from_socket for l in s.links if l.is_valid and not l.is_muted and l.from_socket.enabled),None) if s and s.enabled else None


def socket_id(sockets,identifier):
    return next((s for s in sockets if s.identifier==identifier),None)


def upstream(s,path=()):
    """Walk output sockets, not nodes: different outputs/instances of a group have different inputs."""
    seen=set();pending=[(path,source(s))]
    while pending:
        path,out=pending.pop()
        if out is None or (path,out) in seen: continue
        seen.add((path,out));n=out.node
        if n.mute:
            inputs=[link.from_socket for link in n.internal_links if link.to_socket==out]
        elif n.type=='GROUP' and n.node_tree:
            group_out=next((g for g in n.node_tree.nodes if g.type=='GROUP_OUTPUT' and g.is_active_output),None)
            inputs=[socket_id(group_out.inputs,out.identifier)] if group_out else [];path=(*path,n)
        elif n.type=='GROUP_INPUT' and path:
            inputs=[socket_id(path[-1].inputs,out.identifier)];path=path[:-1]
        else:
            inputs=[i for i in n.inputs if i.enabled]
            if n.type=='MIX' and inputs and not source(inputs[0]) and inputs[0].type=='VALUE':
                fac=inputs[0].default_value
                if fac==0 or fac==1: inputs=[i for i in inputs if i.name!=('B' if fac==0 else 'A')]
            elif n.type in ('MATH','VECT_MATH') and n.operation in ('MULTIPLY','MULTIPLY_ADD','SCALE'):
                if any(not i.is_linked and not np.any(i.default_value) for i in inputs[:2]): inputs=inputs[2:]
        pending.extend((path,source(i)) for i in inputs)
    return seen


def describe(out): return f'{out.node.name}.{out.name}' if out else 'UNCONNECTED'


def coordinates(s,path=()):
    refs=upstream(s,path);roots=set();trail=[]
    for frame,out in refs:
        n=out.node;trail.append('/'.join([*(g.name for g in frame),describe(out)]))
        if n.mute: continue
        if n.type=='TEX_COORD': roots.add('Texture Coordinate.'+out.name)
        elif n.type=='UVMAP': roots.add('UVMap.'+n.uv_map)
        elif n.type=='ATTRIBUTE': roots.add('Attribute.'+n.attribute_name+'.'+out.name)
        elif n.type=='NEW_GEOMETRY': roots.add('Geometry.'+out.name)
        elif n.type in PROCEDURAL:
            if not source(n.inputs['Vector']): roots.add('UNCONNECTED '+n.name+'.Vector')
        elif n.type=='GROUP_INPUT':
            if not frame or not source(socket_id(frame[-1].inputs,out.identifier)): roots.add('UNCONNECTED '+describe(out))
        elif n.type not in {'GROUP','VECT_MATH','MATH','MAP_RANGE','SEPXYZ','COMBXYZ','MAPPING','MIX','REROUTE','VALUE','RGB'}:
            roots.add(describe(out))
    return sorted(roots) or ['UNCONNECTED / constant'],sorted(trail)


def slot0(obj,expected):
    mats=obj.data.materials;mat=mats[0] if len(mats) else None
    indices=np.empty(len(obj.data.polygons),np.int32);obj.data.polygons.foreach_get('material_index',indices)
    ids,counts=np.unique(indices,return_counts=True)
    ok=len(mats)==1 and mat and mat.name==expected and mat.node_tree and obj.material_slots[0].link=='DATA' and obj.active_material==mat and ids.tolist()==[0]
    check('material/'+obj.name+'/slot0',ok,expected=expected,mesh_slots=[m.name if m else None for m in mats],active=obj.active_material.name if obj.active_material else None,slot_links=[s.link for s in obj.material_slots],faces_by_index=dict(zip(map(str,ids),map(int,counts))))
    return mat


def linked(s,kind,op=None):
    out=source(s);n=out.node if out else None
    if not n or n.mute or n.type!=kind or (op and n.operation!=op):
        raise ValueError(f'{s.node.name}.{s.name} <- {describe(out)}; expected {op or kind}')
    return n


def constant(s,value): return not s.is_linked and np.allclose(s.default_value,value,rtol=1e-6,atol=1e-8)


def mask_mapping(image,warped):
    s=image.inputs['Vector'];out=source(s)
    if out and out.node.type=='VECT_MATH' and out.node.operation=='MULTIPLY_ADD':
        align=linked(s,'VECT_MATH','MULTIPLY_ADD');w,h=image.image.size
        if not (constant(align.inputs[1],((w-1)/w,(h-1)/h,1)) and constant(align.inputs[2],(.5/w,.5/h,0))):
            raise ValueError('Texel-centre adjustment differs from the surveyed atlas')
        s=align.inputs[0]
    if not warped:
        if linked(s,'UVMAP').uv_map!='MapUV': raise ValueError('Expected original MapUV')
        return None,{}
    add=linked(s,'VECT_MATH','ADD')
    if linked(add.inputs[0],'UVMAP').uv_map!='MapUV': raise ValueError('Expected MapUV + XY offset')
    convert=linked(add.inputs[1],'VECT_MATH','MULTIPLY')
    if not constant(convert.inputs[1],(1/500,1/325,0)): raise ValueError('Wrong conversion of metres to the 500 × 325 m MapUV')
    if Path(image.image.filepath).stem=='road_mask':
        offset=linked(convert.inputs[0],'VECT_MATH','MULTIPLY');normal=linked(offset.inputs[0],'ATTRIBUTE');r=linked(offset.inputs[1],'MAP_RANGE');n=linked(r.inputs['Value'],'TEX_NOISE')
        bounds=[r.inputs[k] for k in ('From Min','From Max','To Min','To Max')]
        if not (normal.attribute_name=='CartwayNormalXY' and source(offset.inputs[0]).name=='Vector' and source(r.inputs['Value']).name=='Factor'
                and r.clamp and r.interpolation_type=='SMOOTHSTEP' and all(constant(s,v) for s,v in zip(bounds,(.32,.68,-.30,.30)))
                and constant(n.inputs['Scale'],.95) and coordinates(n.inputs['Vector'])[0]==[OBJECT]):
            raise ValueError('Road needs high-frequency Object noise limited to ±0.30 m across the shoulder')
        return add,{'noise_scale_per_m':n.inputs['Scale'].default_value,'road_normal':normal.attribute_name,'offset_m':[s.default_value for s in bounds[2:]]}
    xy=linked(convert.inputs[0],'COMBXYZ')
    if not constant(xy.inputs['Z'],0): raise ValueError('Unexpected vertical field offset')
    noises=[];ranges={}
    for axis in 'XY':
        r=linked(xy.inputs[axis],'MAP_RANGE');bounds=[r.inputs[k] for k in ('From Min','From Max','To Min','To Max')]
        if not (r.clamp and r.interpolation_type=='SMOOTHSTEP' and all(constant(s,v) for s,v in zip(bounds,(.32,.68,-2.5,2.5)))):
            raise ValueError(axis+' needs a varying, clamped ±2.5 metre offset')
        split=linked(r.inputs['Value'],'SEPXYZ');n=linked(split.inputs[0],'TEX_NOISE')
        if source(r.inputs['Value']).name!=axis or source(split.inputs[0]).name!='Color' or not constant(n.inputs['Scale'],.071) or coordinates(n.inputs['Vector'])[0]!=[OBJECT]:
            raise ValueError(axis+' offset does not vary with Object-space noise colour')
        noises.append(n);ranges[axis]=[k.default_value for k in bounds]
    if noises[0]!=noises[1]: raise ValueError('Expected XY channels of the shared meander')
    return add,{'offset_noise':noises[0].name,'noise_scale_per_m':noises[0].inputs['Scale'].default_value,'clamped_ranges_in_out_m':ranges,'uv_per_m':list(convert.inputs[1].default_value)[:2]}


def terrain_shader(mat,live):
    nodes={out.node for path,out in live if not path and not out.node.mute};groups=[n for n in nodes if n.type=='GROUP'];images=[n for n in nodes if n.type=='TEX_IMAGE' and n.image]
    targets={*MASKS,'blight_mask'};by_image={Path(n.image.filepath).stem:n for n in images}
    files={Path(n.image.filepath).name for n in images};missing={name+'.png' for name in targets}-files
    pbr=(not missing and len(images)==len(targets) and {n.name for n in groups}==LAYERS and all(((),s) in live for n in groups for s in n.outputs)
         and all(n.image.packed_file and n.image.colorspace_settings.name=='Non-Color' for n in images)
         and any(n.type=='BUMP' for n in nodes) and any(out.node.type=='NEW_GEOMETRY' and out.name=='Normal' for _,out in live))
    check('terrain/live_pbr_inputs',pbr,material=mat.name,layers=sorted(n.name for n in groups),linked_images=sorted(files),missing=sorted(missing),linked_nodes=len(nodes))
    trees=[((),mat.node_tree)];active={(p,o.node) for p,o in live if not o.node.mute}
    while trees:
        path,t=trees.pop();layer='/'.join(n.name for n in path) or 'master';rows={}
        for n in t.nodes:
            if n.type=='GROUP' and n.node_tree: trees.append(((*path,n),n.node_tree))
            if n.type not in PROCEDURAL: continue
            vec=n.inputs['Vector'];roots,trail=coordinates(vec,path)
            rows[n.name]={'type':n.bl_idname,'active':(path,n) in active,'vector_from':describe(source(vec)),'roots':roots,'upstream_sockets':trail}
        if rows or not path or layer in LAYERS:
            check('terrain/noise/'+layer,bool(rows) and all(r['active'] and r['roots']==[OBJECT] for r in rows.values()),textures=rows)
    warps=[]
    for name in sorted(targets):
        image=by_image.get(name);warped=name in ('road_mask','farmland_mask');metrics={}
        try:
            if not image: raise ValueError('Missing active image')
            s=image.inputs['Vector'];roots,trail=coordinates(s);metrics.update(vector_from=describe(source(s)),roots=roots,upstream_sockets=trail)
            warp,details=mask_mapping(image,warped);metrics.update(details)
            if warped: warps.append(warp)
            expected={'UVMap.MapUV',OBJECT} if warped else {'UVMap.MapUV'}
            if name=='road_mask': expected.add('Attribute.CartwayNormalXY.Vector')
            ok=set(roots)==expected
        except ValueError as e: ok=False;metrics['error']=str(e)
        check('terrain/image/'+name,ok,**metrics)
    check('terrain/independent_road_and_field_warp',len(set(warps))==2,warp_nodes=[n.name for n in warps])
    lane=next((n for n in groups if n.name=='03 Cartway'),None);offset=source(lane.inputs['Offset']) if lane else None
    check('terrain/surveyed_wheel_tracks',bool(offset and offset.node.type=='ATTRIBUTE' and offset.node.attribute_name=='CartwayOffset_m' and offset.name=='Factor'),offset_from=describe(offset))


def water_shader(mat,output,live):
    nodes={o.node for _,o in live if not o.node.mute};maps={n.uv_map for n in nodes if n.type=='UVMAP'}
    check('water/flow_shading',maps=={'Flow'} and any(n.type=='ATTRIBUTE' and n.attribute_name=='BlightFlow' for n in nodes) and any(n.type=='BUMP' for n in nodes),material=mat.name,uv_maps=sorted(maps),linked_nodes=len(nodes))
    metrics={}
    try:
        bs=linked(output.inputs['Surface'],'BSDF_PRINCIPLED');r=linked(bs.inputs['Roughness'],'MAP_RANGE');b=linked(bs.inputs['Normal'],'BUMP')
        ranges=[r.inputs[k] for k in ('From Min','From Max','To Min','To Max')]
        optics={'IOR':1.333,'Metallic':0,'Specular IOR Level':.5,'Coat Weight':.42,'Coat Roughness':.065,'Coat IOR':1.333}
        drivers={k:upstream(s) for k,s in [('roughness',r.inputs['Value']),('bump',b.inputs['Height'])]}
        flow={k:any(o.node.type=='UVMAP' and o.node.uv_map=='Flow' for _,o in refs) for k,refs in drivers.items()}
        metrics.update(bsdf=bs.name,roughness_map=[s.default_value for s in ranges],roughness_from=describe(source(r.inputs['Value'])),flow_reaches=flow,
                       optics={k:bs.inputs[k].default_value for k in optics},normal=describe(source(bs.inputs['Normal'])),coat_normal=describe(source(bs.inputs['Coat Normal'])),
                       bump_distance_m=b.inputs['Distance'].default_value,bump_strength=b.inputs['Strength'].default_value)
        ok=(r.clamp and r.interpolation_type=='SMOOTHSTEP' and all(constant(s,v) for s,v in zip(ranges,(.24,.77,.055,.115))) and all(flow.values())
            and all(constant(bs.inputs[k],v) for k,v in optics.items()) and source(bs.inputs['Coat Normal'])==source(bs.inputs['Normal'])
            and constant(b.inputs['Distance'],.17) and constant(b.inputs['Strength'],.8) and all(source(bs.inputs[k]) for k in ('Base Color','Alpha','Transmission Weight')))
    except ValueError as e: ok=False;metrics['error']=str(e)
    check('water/reflection_v2',ok,**metrics)


def shaders(land,water):
    for obj,expected in [(land,'Birchfold • Terrain | early fall v2'),(water,'Birchfold • Stream | runoff v2')]:
        mat=slot0(obj,expected)
        if not mat or not mat.node_tree: continue
        output=mat.node_tree.get_output_node('EEVEE')
        if not output:
            check('material/'+obj.name+'/surface',False,error='No active EEVEE material output');continue
        live=upstream(output.inputs['Surface'])
        if obj==land: terrain_shader(mat,live)
        else: water_shader(mat,output,live)


def master():
    s=bpy.context.scene;expected={'01_Terrain','02_Architecture','03_Foliage','04_Props','05_Lighting_Cam'};cols={c.name for c in s.collection.children};folder=bpy.data.collections['01_Terrain'];land=s.objects['Terrain_Surface'];w=s.objects['Stream_Water']
    check('scene/clean_master',cols==expected and set(folder.objects)=={land,w} and set(s.objects)==set(folder.objects)|set(s.collection.children['05_Lighting_Cam'].objects) and len(bpy.data.libraries)==0 and not bpy.data.collections.get('99_Presentation') and not any(o.type=='FONT' for o in bpy.data.objects),collections=sorted(cols),terrain_objects=list(folder.objects.keys()),libraries=len(bpy.data.libraries))
    vertices=world(land,xyz(land));n=len(vertices);lo=vertices.min(0);hi=vertices.max(0);poly=land.data.polygons;smooth=np.empty(len(poly),bool);poly.foreach_get('use_smooth',smooth)
    for obj in (land,w):
        if not np.allclose(np.asarray(obj.matrix_world),np.eye(4),atol=2.e-6):raise ValueError('Terrain ray coordinates require surveyed metres: '+obj.name)
    check('terrain/surveyed_grid',n>=512*333 and len(poly)>=511*332 and np.isfinite(vertices).all() and np.allclose(lo[:2],(0,0),atol=.002) and np.allclose(hi[:2],(500,325),atol=.002) and smooth.all() and 'MapUV' in land.data.uv_layers,vertices=n,faces=len(poly),bbox_m=[lo.tolist(),hi.tolist()],smooth_faces=int(smooth.sum()))
    xs=np.unique(vertices[:,0]);ys=np.unique(vertices[:,1]);grid=vertices[np.lexsort((vertices[:,0],vertices[:,1])),2].reshape(len(ys),len(xs));g=grid[1:-1,1:-1];neighbours=[grid[:-2,1:-1],grid[2:,1:-1],grid[1:-1,:-2],grid[1:-1,2:]];spike=float(max(0,np.max(g-np.maximum.reduce(neighbours)),np.max(np.minimum.reduce(neighbours)-g)))
    check('terrain/no_isolated_spikes',spike<.40,sample_grid_xy=[len(xs),len(ys)],max_isolated_spike_m=spike)
    coords=xyz(w);minxy=coords[:,:2].min(0);maxxy=coords[:,:2].max(0)
    import bmesh
    mesh=bmesh.new();mesh.from_mesh(w.data);stack=[next(iter(mesh.verts))];seen=set(stack)
    while stack:
        vertex=stack.pop()
        for e in vertex.link_edges:
            other=e.other_vert(vertex)
            if other not in seen:seen.add(other);stack.append(other)
    connected=len(seen);mesh.free();w.data.calc_loop_triangles();indices=np.empty(len(w.data.loop_triangles)*3,np.int32);w.data.loop_triangles.foreach_get('vertices',indices);t=coords[indices.reshape(-1,3),:2];a,b=t[:,1]-t[:,0],t[:,2]-t[:,0];cross=a[:,0]*b[:,1]-a[:,1]*b[:,0];flipped=int(np.count_nonzero(cross<=0))
    check('water/continuous_mesh',len(coords)>1000 and connected==len(coords) and flipped==0 and np.isfinite(coords).all() and minxy[1]>=-.025 and minxy[1]<.1 and 'Flow' in w.data.uv_layers and 'BlightFlow' in w.data.attributes and len(w.data.polygons)>500,vertices=len(coords),reachable_vertices=connected,folded_or_degenerate_tris=flipped,faces=len(w.data.polygons),xy_extent_m=[minxy.tolist(),maxxy.tolist()])
    shaders(land,w)


def hydraulic(routes,sites):
    s=bpy.context.scene;l=s.objects['Terrain_Surface'];w=s.objects['Stream_Water'];chain,xy=traverse(routes['paths']['waterway']);p=np.array(routes['paths']['waterway']);ix=np.flatnonzero(p[:,1]<=0)[0];end=float(np.interp(0,p[ix-1:ix+1,1][::-1],chain[ix-1:ix+1][::-1]))
    meta=json.loads((DATA/'terrain_meta.json').read_text());dem=meta['min_z']+png(DATA/'heightmap_16bit.png')[1][:,:,0]*(meta['max_z']-meta['min_z']);ss=np.linspace(2,end-5,142);mid=xy(ss);orig=sample(dem,*mid.T);cw=np.array([ray(w,*q) for q in mid]);cz=np.array([ray(l,*q) for q in mid]);cuts=orig-cz;dep=cw-cz
    check('water/bed_incision',np.isfinite(dep).all() and np.quantile(cuts,.02)>.75 and np.quantile(cuts,.98)<1.86 and np.min(dep)>.03,n=len(ss),cut_min_m=float(cuts.min()),cut_median_m=float(np.median(cuts)),cut_max_m=float(cuts.max()),min_centre_water_depth_m=float(dep.min()),median_centre_water_depth_m=float(np.median(dep)))
    check('water/downhill',np.max(np.diff(cw))<=.045,source_to_mouth_fall_m=float(cw[0]-cw[-1]),max_uphill_step_m=float(max(0,np.max(np.diff(cw)))))
    seams=[];shoulders=[];crests=[];half_width=[];dry=0;total=0;bedmask=png(DATA/'stream_bed_mask.png')[1][:,:,0]
    shoulder_radius=np.linspace(.25,5.75,80)
    for v,centre,z in zip(ss,mid,cw):
        t=xy(v+.18)-xy(v-.18);normal=np.array([-t[1],t[0]])/np.linalg.norm(t)
        for sign in (-1,1):
            n=sign*normal;low=0.;high=5.8
            for _ in range(13):
                dist=(low+high)*.5
                if np.isfinite(ray(w,*(centre+n*dist))):low=dist
                else:high=dist
            half_width.append(low);edge=centre+n*low;seams.append(ray(l,*edge)-ray(w,*edge))
            shoulders.append(ray(l,*(edge+n*.58))-z)
            h=sample(bedmask,*(centre+shoulder_radius[:,None]*n).T);j=np.flatnonzero(h<.245)[0];d=np.interp(.245,h[j-1:j+1][::-1],shoulder_radius[j-1:j+1][::-1]);crests.append(ray(l,*(centre+d*n))-z)
            for u in (.2,.4,.6,.8,.93):
                q=centre+n*low*u;dry+=int(ray(l,*q)>ray(w,*q)+.02);total+=1
    seams,shoulders=np.asarray(seams),np.asarray(shoulders)
    check('water/wet_contact',np.isfinite(seams).all() and np.quantile(abs(seams),.99)<.13 and min(half_width)>.15 and dry==0,half_width_range_m=[min(half_width),max(half_width)],sections=len(ss),both_edges_max_gap_m=float(max(0,-seams.min())),p99_abs_edge_residual_m=float(np.percentile(abs(seams),99)),dry_interior_samples=dry,interior_samples=total)
    check('water/actual_banks',np.quantile(shoulders,.02)>.15 and np.median(shoulders)>.29 and np.median(shoulders)<.67,n=len(shoulders),distance_outside_mesh_m=.58,min_m=float(shoulders.min()),p10_m=float(np.percentile(shoulders,10)),median_m=float(np.median(shoulders)),p90_m=float(np.percentile(shoulders,90)),max_m=float(shoulders.max()))
    check('water/shoulder_freeboard',min(crests)>=.30 and max(crests)<=.60,samples=len(crests),min_m=float(min(crests)),median_m=float(np.median(crests)),max_m=float(max(crests)),shoulder='outer bank, stream_bed_mask = 0.245')
    uvs=w.data.uv_layers['Flow'];uv=np.empty(len(w.data.loops)*2,'f');uvs.data.foreach_get('uv',uv);vi=np.empty(len(w.data.loops),np.int32);w.data.loops.foreach_get('vertex_index',vi);attr=w.data.attributes['BlightFlow'];weight=np.empty(len(attr.data),'f');attr.data.foreach_get('value',weight);dist=uv.reshape(-1,2)[:,1];wgt=weight[vi];chain05=chain[np.argmin(np.linalg.norm(p-np.array(sites['05']),axis=1))];chain02=chain[np.argmin(np.linalg.norm(p-np.array(sites['02']),axis=1))]
    # UV distance starts at the wetted spring cap, slightly upstream of the first surveyed vertex.
    wet_xy=xyz(w)[vi,:2];central=np.isclose(uv.reshape(-1,2)[:,0],.5);origin=float(dist[central][np.argmin(np.linalg.norm(wet_xy[central]-p[0],axis=1))]);route_dist=dist-origin
    clear=float(np.median(wgt[dist<2]));peak=float(np.max(wgt[(route_dist>chain05)&(route_dist<chain05+20)]));tail=float(np.median(wgt[np.abs(route_dist-chain02)<1.]));check('water/source_and_decay',clear<.10 and peak>.83 and .12<tail<.48 and dist.max()>end-1,clear=clear,peak_below_05=peak,weight_at_02=tail,site05_survey_chain_m=float(chain05),site02_survey_chain_m=float(chain02),surveyed_reach_to_map_edge_m=float(end),water_uv_reach_m=float(dist.max()))
    # Compare the rift against the original survey, not just against a normal map in the material.
    sx,sy=sites['05'];x,y=np.meshgrid(np.arange(sx-9,sx+9,.4),np.arange(sy-7,sy+8,.4));z=np.array([ray(l,i,j) for i,j in zip(x.ravel(),y.ravel())]).reshape(x.shape);diff=z-sample(dem,x,y);maxs=float(np.max(np.hypot(*np.gradient(z,.4))));check('rift/sculpted_relief',np.ptp(diff)>1.0 and maxs>.75,local_relief_vs_dem_m=float(np.ptp(diff)),steepest_grade=maxs)


def render_pairs():
    master_ns=MASTER.stat().st_mtime_ns
    for name in VIEWS:
        files={}
        for suffix in ('.png','_v2.png'):
            p=OUT/(name+suffix)
            if p.is_file():
                with p.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
                files[p.name]={'sha256':digest,'mtime_ns':p.stat().st_mtime_ns}
            else: files[p.name]=None
        a,b=files.values()
        check('render/v2/'+name,a and b and a==b and a['mtime_ns']>master_ns,master_mtime_ns=master_ns,files=files)


def views(sites):
    s=bpy.context.scene;l=s.objects['Terrain_Surface'];w=s.objects['Stream_Water']
    for i,name in enumerate(VIEWS,1):
        s.frame_set(i);c=s.camera;down=c.matrix_world.to_quaternion()@Vector((0,0,-1));pitch=math.degrees(math.asin(-down.z));head,a=png(OUT/(name+'.png'));rgb=a[:,:,:3];lum=rgb@[.2126,.7152,.0722];lo,hi=np.percentile(lum,[2,98])
        ids=(('01','02','05') if i==1 else ('01','02') if i==2 else ('05',));framing={}
        for n in ids:
            x,y=sites[n];v=world_to_camera_view(s,c,Vector((x,y,ray(l,x,y))));framing[n]=list(map(float,v[:2]))
        proof=all(0<x<1 and 0<y<1 for x,y in framing.values());extra={}
        if i==3:
            height=c.location.z-ray(l,c.location.x,c.location.y);extra['camera_above_ground_m']=height;proof=proof and .95<height<5
        check('render/'+name,c.name==name and s.render.engine=='BLENDER_EEVEE' and head[:2]==(1280,720) and np.std(lum)>.045 and hi-lo>.16 and proof and (i==3 or abs(pitch-45)<.1),size_px=list(head[:2]),pitch_deg=pitch,luminance_p02_p98=[float(lo),float(hi)],site_frame_uv=framing,**extra)


def main():
    routes=json.loads((DATA/'roads_water.json').read_text(encoding='utf8'));sites={n['id']:n['xy'] for n in json.loads((DATA/'placements.json').read_text(encoding='utf8'))['sites']}
    def run(name,fn,*args):
        try:fn(*args)
        except Exception as e:check(name,False,error=f'{type(e).__name__}: {e}')
    run('masks/decode',masks,routes);bpy.ops.wm.open_mainfile(filepath=str(MASTER),load_ui=False);run('scene/structure',master);run('water/cross_sections',hydraulic,routes,sites);run('render/cameras_and_images',views,sites);run('render/canonical_pairs',render_pairs)
    failed=[k for k,v in checks.items() if not v['pass']];report={'stage':3,'status':'FAIL' if failed else 'PASS','blender':bpy.app.version_string,'failed':failed,'checks':checks};OUT.mkdir(exist_ok=True,parents=True);(OUT/'qa_stage3.json').write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8');print(f"Stage 3 {report['status']} / {len(checks)} checks")
    if failed:raise SystemExit('Failed: '+', '.join(failed))


if __name__=='__main__':main()
