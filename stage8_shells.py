"""Retain the shipped atlas and exterior; cut its actual solids, not a substitute house."""
from collections import defaultdict, namedtuple
from pathlib import Path
import math

import bpy
import numpy as np
from mathutils import Vector, geometry, kdtree
from stage8_interior_pbr import materials as stock
from unity7_assets import array

ROOT = Path(__file__).resolve().parents[1]
CUT = 1.25
# Positions are building-local metres in the original, unrotated Blender coordinates.
ASSETS = {
    'church': ('Asset_Wooden_Church', 'arch_wooden_church', 'Asset_Timber_Church_Enterable', 8., 4.65),
    'farmhouse': ('Asset_Farmhouse_A', 'arch_farmhouses', 'Asset_Farmhouse_A_Enterable', 4., 5.),
}
Part = namedtuple('Part', 'xyz tri mat uv normal')


def take(p, mask):
    ids, tri = np.unique(p.tri[mask], return_inverse=True)
    return Part(p.xyz[ids], tri.reshape(-1, 3), p.mat[mask], p.uv[mask], p.normal[mask])


def obj(name, data, parent=None):
    o = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(o); o.parent = parent
    return o


def mesh(name, parts, materials, parent):
    offsets = np.cumsum([0] + [len(p.xyz) for p in parts[:-1]])
    verts = np.concatenate([p.xyz for p in parts]).astype('f')
    tris = np.concatenate([p.tri+i for p,i in zip(parts,offsets)]).astype('i')
    data = bpy.data.meshes.new(name)
    data.vertices.add(len(verts)); data.vertices.foreach_set('co', verts.ravel())
    data.loops.add(tris.size); data.loops.foreach_set('vertex_index', tris.ravel())
    data.polygons.add(len(tris)); data.polygons.foreach_set('loop_start', np.arange(0,tris.size,3,dtype='i'))
    data.polygons.foreach_set('use_smooth', np.ones(len(tris),bool))
    slots, indices = np.unique(np.concatenate([p.mat for p in parts]),return_inverse=True)
    for i in slots: data.materials.append(materials[i])
    data.polygons.foreach_set('material_index', indices.astype('i'))
    data.uv_layers.new(name='UV0').uv.foreach_set('vector', np.concatenate([p.uv for p in parts]).astype('f').ravel())
    data.update(calc_edges=True)
    data.normals_split_custom_set(np.concatenate([p.normal for p in parts]).reshape(-1,3))
    return obj(name,data,parent)


def components(m):
    """The source builder batches bevelled but disconnected pieces of timber/stone."""
    adj = [[] for _ in m.vertices]
    for a,b in array(m.edges,'vertices',2,'i'):
        adj[a].append(b); adj[b].append(a)
    seen = set()
    for i in range(len(adj)):
        if i in seen: continue
        ids=[]; stack=[i]; seen.add(i)
        while stack:
            j=stack.pop(); ids.append(j)
            for k in adj[j]:
                if k not in seen: seen.add(k); stack.append(k)
        yield np.array(ids)


DOOR, BASE, DECK, TREAD, STONE = 1,2,4,8,16
CHURCH_LEAF = {'Door_leaf_cores','Door_cleft_boards','Door_forged_straps','Door_hammered_rivets','Door_pintles','Door_escutcheons','Door_pull_staples','Door_ring_pulls'}


def tag_source(kind, p):
    """Index authored component names against the exact bevelled Stage 7 vertex positions."""
    asset, lib, _, hx, hy = ASSETS[kind]; church=kind=='church'
    tree=kdtree.KDTree(len(p.xyz))
    for i,v in enumerate(p.xyz): tree.insert(v,i)
    tree.balance(); tags=np.zeros(len(p.xyz),'B'); rear=np.zeros_like(p.xyz)
    treads=[]; stones=[]; thickness=[]
    libs=set(bpy.data.libraries)
    with bpy.data.libraries.load(str(ROOT/'02_assets/architecture'/(lib+'.blend')),link=True) as (_,dst): dst.collections=[asset]
    col=dst.collections[0]; scene=bpy.context.scene.collection
    linked=col not in scene.children[:]
    if linked: scene.children.link(col)
    try:
        graph=bpy.context.evaluated_depsgraph_get()
        for o in col.all_objects:
            n=o.name
            if o.type!='MESH': continue
            flag=0; wall=n in {'Hall · split stave boards','Walls · lapped weatherboards'}
            if n in CHURCH_LEAF or (not church and n.startswith('Door ·')): flag=DOOR
            elif n in {'Hall · floor datum','Floor · hewn deck'}: flag=BASE|DECK
            elif not church and n=='Stair · oak tread': flag=TREAD
            elif n.startswith(('Stair ·','Foundation ·')) or n in {'Chimney · hearth foundation','Porch · stone shoe','Porch · deck bearer','Porch · oak decking','Door_oak_threshold','Porch · threshold flagstones'} or n.endswith((' · coping stones',' · dry-laid fieldstone',' · masonry heart')): flag=BASE
            if not flag and not wall: continue
            e=o.evaluated_get(graph); m=e.to_mesh(); mat=np.asarray(e.matrix_world)
            xyz=array(m.vertices,'co',3)@mat[:3,:3].T+mat[:3,3]-np.asarray(col.instance_offset)
            hits=[]
            for v in xyz:
                ids=[j for _,j,_ in tree.find_range(v,.00010)]
                if not ids: raise ValueError(f'{asset}/{n}: Stage 7 geometry differs from source at {v}')
                hits.append(ids); tags[ids]|=flag
            if wall or flag==TREAD or (not church and n=='Hall · coping stones'):
                for grp in components(m):
                    vs=xyz[grp]; lo=vs.min(0); hi=vs.max(0); span=hi-lo
                    if wall:
                        axis=int(np.argmin(abs(span[:2]-(.19 if church else .177))))
                        sign=np.sign((lo+hi)[axis]); d=sign*vs[:,axis]
                        delta=.130 if church else .166
                        for i in grp[d.max()-d>span[axis]*.55]: rear[hits[i],axis]=-sign*delta
                        thickness.append(float(span[axis]+delta))
                    elif flag==TREAD: treads.append((lo,hi))
                    elif len(stones)<6:
                        ids=np.unique([j for i in grp for j in hits[i]])
                        stones.append(ids)
            e.to_mesh_clear()
    finally:
        if linked: scene.children.unlink(col)
        for lib in set(bpy.data.libraries)-libs: bpy.data.libraries.remove(lib)
    assert min(thickness)>.28 and max(thickness)<.35,(min(thickness),max(thickness))
    return np.bitwise_and.reduce(tags[p.tri],axis=1),rear,treads,stones,[min(thickness),max(thickness)]


def split_shell(p, cap):
    # All uncut triangles are copied directly. Only a section edge interpolates original loop UV/normals.
    zz=p.xyz[:,2]; zz[abs(zz-CUT)<2e-6]=CUT; z=zz[p.tri]
    lo=z.max(1)<=CUT; hi=(z.min(1)>=CUT)&~lo
    pieces=[]
    extra=[]; edge_id={}; polys=[[],[]]; uv=[[],[]]; nrm=[[],[]]; mat=[[],[]]
    for f in np.flatnonzero(~(lo|hi)):
        tri=p.tri[f]; vals=np.concatenate((p.uv[f],p.normal[f]),axis=1); sides=[[],[]]
        for i,a in enumerate(tri):
            j=(i+1)%3; b=tri[j]
            if zz[a]<=CUT: sides[0].append((a,vals[i]))
            if zz[a]>=CUT: sides[1].append((a,vals[i]))
            if (zz[a]<CUT<zz[b]) or (zz[b]<CUT<zz[a]):
                t=(CUT-zz[a])/(zz[b]-zz[a]); k=(min(a,b),max(a,b))
                if k not in edge_id:
                    v=p.xyz[a]+(p.xyz[b]-p.xyz[a])*t; v[2]=CUT
                    edge_id[k]=len(p.xyz)+len(extra); extra.append(v)
                pt=(edge_id[k],vals[i]+(vals[j]-vals[i])*t)
                for side in sides: side.append(pt)
        for s,poly in enumerate(sides):
            for i in range(1,len(poly)-1):
                ids,attrs=zip(poly[0],poly[i],poly[i+1]); attrs=np.array(attrs)
                polys[s].append(ids); uv[s].append(attrs[:,:2]); nrm[s].append(attrs[:,2:]); mat[s].append(p.mat[f])
    xyz=np.vstack((p.xyz,extra)); planes=xyz[:,2]==CUT
    # Identify actual one-sided section edges on the LOWER mesh. Never fill across rooms/window openings.
    edges=defaultdict(int)
    for fs in [p.tri[lo & (z.max(1)==CUT)],np.array(polys[0])]:
        for a,b,c in fs:
            for x,y in ((a,b),(b,c),(c,a)):
                if planes[x] and planes[y]: edges[min(x,y),max(x,y)]+=1
    links=defaultdict(set)
    for (a,b),count in edges.items():
        if count==1: links[a].add(b); links[b].add(a)
    assert all(len(v)==2 for v in links.values()),'Source plane has an unclosed cut boundary'
    rings=0
    while links:
        start=next(iter(links)); ring=[]; prev=None; v=start
        while True:
            ring.append(v); nextv=next(w for w in links[v] if w!=prev); del links[v]
            prev,v=v,nextv
            if v==start: break
        pts=xyz[ring]; area=np.sum(pts[:,0]*np.roll(pts[:,1],-1)-pts[:,1]*np.roll(pts[:,0],-1))
        if area<0: ring.reverse()
        for inds in geometry.tessellate_polygon([[Vector(xyz[i]) for i in ring]]):
            tri=[ring[i] for i in inds]; a,b,c=xyz[tri]
            if np.cross(b-a,c-a)[2]<0: tri.reverse()
            for s,ids in enumerate((tri,tri[::-1])):
                polys[s].append(ids); uv[s].append(xyz[ids,:2]); nrm[s].append([(0,0,1-2*s)]*3); mat[s].append(cap)
        rings+=1
    for s,mask in enumerate((lo,hi)):
        n=np.array(nrm[s]); n/=np.maximum(np.linalg.norm(n,axis=2,keepdims=True),1e-12)
        section=Part(xyz,np.vstack((p.tri[mask],polys[s])),np.r_[p.mat[mask],mat[s]],
                     np.concatenate((p.uv[mask],uv[s])),np.concatenate((p.normal[mask],n)))
        pieces.append([take(section,slice(None))])
    return *pieces,rings


def solid(xyz,faces,slot,offset=0.):
    xyz=np.asarray(xyz); tri=np.array([t for a,b,c,d in faces for t in ((a,b,c),(a,c,d))]); vs=xyz[tri]
    normals=np.cross(vs[:,1]-vs[:,0],vs[:,2]-vs[:,0]); normals/=np.linalg.norm(normals,axis=1)[:,None]
    axes=((1,2),(0,2),(0,1)); uv=np.array([v[:,axes[np.argmax(abs(n))]] for v,n in zip(vs,normals)])/1.04+offset
    return Part(xyz,tri,np.full(len(tri),slot),uv,np.repeat(normals[:,None,:],3,axis=1))


FACES=((0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7))


def floorboards(hx,hy,slot):
    # Solid planks with planed shoulders; a recessed original deck closes the 3 mm live joints.
    rng=np.random.default_rng(8641); rows=round(2*hy/.25); parts=[]
    for i in range(rows):
        y0=-hy+i*2*hy/rows+.0015; y1=y0+2*hy/rows-.003
        x=-hx
        while x<hx-1e-5:
            end=min(hx,x+rng.uniform(2.7,4.6)); end=hx if hx-end<.8 else end
            a,b=x+.0015,end-.0015; e=.003
            xyz=[(u,v,z) for z,d in ((-.047,0),(-.004,0),(0,e)) for u,v in ((a+d,y0+d),(b-d,y0+d),(b-d,y1-d),(a+d,y1-d))]
            faces=[FACES[0],(8,9,10,11),*FACES[2:],*[tuple(k+4 for k in f) for f in FACES[2:]]]
            parts.append(solid(xyz,faces,slot,rng.random(2))); x=end
    return parts


def ramp(kind,foundation):
    # Top profile includes the original porch and threshold descent into the finished interior.
    church=kind=='church'
    stations=[(-12.64,-1.215),(-10.09,.06),(-8.37,.068),(-8.14,.164),(-7.55,.164),(-7.13,.0)] if church else [(-7.71,-.445),(-6.755,.124),(-5.48,.124),(-5.22,.225),(-4.78,.225),(-4.26,.0)]
    width=2.60 if church else 1.34; verts=[]; faces=[]
    for i,(s,z) in enumerate(stations):
        for h in (-.11,0):
            for t in (-width/2,width/2): verts.append((s,t,z+h) if church else (-1.63-t,s,z+h))
        if i:
            k=4*(i-1); faces.extend(tuple(k+j for j in f) for f in ((0,1,5,4),(2,6,7,3),(0,4,6,2),(1,3,7,5)))
    k=4*(len(stations)-1); faces.extend(((0,2,3,1),(k,k+1,k+3,k+2)))
    m=bpy.data.meshes.new('COL_StairRamp'); m.from_pydata(verts,[],[(f[0],f[i],f[i+1]) for f in faces for i in (1,2)]); m.update()
    invisible=bpy.data.materials.get('Mat_StairRamp_NoDraw') or bpy.data.materials.new('Mat_StairRamp_NoDraw')
    invisible.diffuse_color=(0.,0.,0.,0.); invisible.node_tree.nodes['Principled BSDF'].inputs['Alpha'].default_value=0.
    m.materials.append(invisible)
    o=obj('COL_StairRamp',m,foundation); o.hide_render=True; o.visible_shadow=False; o.display_type='WIRE'; o['is_collision_proxy']=True
    return o,stations


def build(kind, output):
    """Create one root in the active collection; return live mesh handles and a JSON-safe report. No export."""
    asset,lib,name,hx,hy=ASSETS[kind]; church=kind=='church'
    path=ROOT/'05_unity_export/models'/(asset+'.fbx')
    bpy.ops.import_scene.fbx(filepath=str(path),use_image_search=False)
    src,=bpy.context.selected_objects; m=src.data; matrix=np.asarray(src.matrix_world)
    assert len(m.polygons)*3==len(m.loops) and m.has_custom_normals and len(m.uv_layers)==1
    xyz=array(m.vertices,'co',3)@matrix[:3,:3].T+matrix[:3,3]
    norm=array(m.corner_normals,'vector',3)@np.linalg.inv(matrix[:3,:3]); norm/=np.maximum(np.linalg.norm(norm,axis=1)[:,None],1e-12)
    uv=array(m.uv_layers.active.uv,'vector',2).reshape(-1,3,2)
    p=Part(xyz,array(m.loops,'vertex_index',dtype='i').reshape(-1,3),array(m.polygons,'material_index',dtype='i'),uv,norm.reshape(-1,3,3))
    mats=list(m.materials); bpy.data.objects.remove(src,do_unlink=True); bpy.data.meshes.remove(m)
    tag,offset,treads,stones,thick=tag_source(kind,p)
    cap=bpy.data.materials.get('Mat_CutSection_Cap') or bpy.data.materials.new('Mat_CutSection_Cap')
    cap.diffuse_color=(.015,.017,.018,1); bs=cap.node_tree.nodes['Principled BSDF'];bs.inputs['Base Color'].default_value=cap.diffuse_color; bs.inputs['Roughness'].default_value=.94
    cap_id=len(mats); mats.extend([cap,stock(Path(output)/'textures/Interior',{'walnut'})['walnut']]); floor_id=cap_id+1
    root=obj(name,None); root.empty_display_size=.5
    isbase=tag&BASE!=0; isdoor=tag&DOOR!=0; istread=tag&TREAD!=0
    assert all(np.any(mask) for mask in (isbase,isdoor,tag&DECK!=0)) and np.any(istread)!=church
    deck_ids=np.unique(p.tri[tag&DECK!=0]); p.xyz[deck_ids,2]=p.xyz[deck_ids,2]*.68-.043
    foundation_parts=[take(p,isbase),*floorboards(hx-.18,hy-.18,floor_id)]
    for i,(lo,hi) in enumerate(treads):
        for j,ids in enumerate(stones[2*i:2*i+2]):
            q=take(p,np.isin(p.tri,ids).all(1)); size=np.ptp(q.xyz,axis=0); l=lo.copy(); h=hi.copy()
            split=lo[0]+(hi[0]-lo[0])*(.46 if i%2 else .57)
            if j: l[0]=split+.002
            else: h[0]=split-.002
            scale=(h-l)/size; q.xyz[:]=(q.xyz-q.xyz.min(0))*scale+l; q.normal[:]/=scale; q.normal[:]/=np.linalg.norm(q.normal,axis=2,keepdims=True)
            foundation_parts.append(q)
    base=mesh('EXT_Foundation_Floor',foundation_parts,mats,root)
    p.xyz[:]+=offset
    shell=take(p,~(isbase|isdoor|istread)); low,high,rings=split_shell(shell,cap_id)
    lower=mesh('EXT_LowerWalls',low,mats,root); upper=mesh('EXT_UpperWalls_Roof',high,mats,root)
    upper['cutaway_shadow_mode']='ShadowsOnly'; upper['cutaway_renderer_visible']=False
    # Rehang the authentic panel/hardware just inside the rebate. A pointed arch cannot swing in its own reveal.
    leaf=take(p,isdoor); leafparts=[leaf]
    if church:
        leaf.xyz[:,0]+=.14; leaf.xyz[:,2]+=.031; pivot=np.array([-7.475,.887,.182]); width=1.776
        # Rear astragal and two ledges turn the retained double-leaf boards into one rigid historic panel.
        for y,z,w,h in ((0,1.60,.073,2.82),(0,.69,1.57,.095),(0,1.75,1.57,.095)):
            yz=[(y-w/2,z-h/2),(y+w/2,z-h/2),(y+w/2,z+h/2),(y-w/2,z+h/2)]
            x0,x1=(-7.427,-7.390) if w<.1 else (-7.425,-7.369)
            leafparts.append(solid([(x,u,v) for x in (x0,x1) for u,v in yz],FACES,floor_id))
    else:
        leaf.xyz[:,1]+=.20; leaf.xyz[:,2]=.237+(leaf.xyz[:,2]-.165)*.925; pivot=np.array([-2.196,-4.615,.237]); width=1.031
    # Asset +Z is up. A down-oriented hinge gives inward rotation for POSITIVE Unity local Y after handedness conversion.
    invert=np.array([1.,-1.,-1.])
    for part in leafparts: part.xyz[:]=(part.xyz-pivot)*invert; part.normal[:]*=invert
    door=mesh('INT_Door_Pivot',leafparts,mats,root); door.location=pivot; door.rotation_euler.x=math.pi
    door['unity_local_y_open_deg']=100.; door['blender_local_z_open_deg']=-100.
    collider,stations=ramp(kind,base)
    bound=[hx-(.332 if church else .34),hy-(.332 if church else .34)]
    report=dict(source_asset=asset, source_blend=f'02_assets/architecture/{lib}.blend',source_fbx=f'05_unity_export/models/{asset}.fbx',floor_z=0.,cap_z=CUT,
                interior_bounds_blender=[[-bound[0],-bound[1],0.],[*bound,3.35 if not church else 3.95]],
                door_open_blender_deg=-100.,door_open_axis_blender_local=[0,0,1],door_open_axis_blender_world=[0,0,1],door_open_world_blender_deg=100.,
                door_width_m=width,door_hinge_blender=pivot.tolist(),door_hinge_rest_euler_blender_deg=[180.,0.,0.],door_open_unity_local_y_deg=100.,
                inward_blender=[1,0,0] if church else [0,1,0], opening_center_blender=[-8.,0.,0.] if church else [-1.68,-5.,0.],
                wall_thickness_m=round(float(np.mean(thick)),4),wall_thickness_range_m=thick, section_closed_loops=rings,
                ramp_stations_blender_axis_z=stations, original_faces=len(p.tri), source_hinged_faces=int(sum(isdoor)))
    bpy.context.view_layer.update()
    samples=[]
    for x,z in ((.45,.48),(.55,.57),(.65,.94)):
        inside=lower.ray_cast((x,hy-.7,z),(0,1,0),distance=1.)
        outside=lower.ray_cast((x,hy+.3,z),(0,-1,0),distance=1.)
        if inside[0] and outside[0]:
            distance=outside[1].y-inside[1].y
            assert .28<=distance<=.35, (kind,'wall thickness',x,z,distance)
            samples.append(dict(inner=list(inside[1]),outer=list(outside[1]),width_m=distance))
    assert samples and max(abs((b[1]-a[1])/(b[0]-a[0])) for a,b in zip(stations,stations[1:]))<.7
    report['measured_north_wall_blender']=samples
    observed=thick+[s['width_m'] for s in samples]; report['wall_thickness_range_m']=[min(observed),max(observed)]
    return dict(root=root,foundation=base,lower=lower,upper=upper,door=door,collider=collider,report=report)
