"""Stage 5a: terrain-native, non-realized woodland and understory. Blender [-- master-copy.blend]."""
import json
import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from qa_stage1 import xyz
from stage4_site import MASTER, ROOT, _asset, close_ground
from stage5_mask import bake, seats

NAME='05a • Birchfold living ground'
DRY='Eco_Dry_Stubble'


def habitats(land,scene,atlas):
    """Ecological massing fields; only GN distributes points. Surveyed footprints/water stay immutable."""
    x,y,z=xyz(land).T
    def ramp(a):
        a=np.clip(a,0.,1.);return a*a*(3-2*a)
    ripple=3.5*np.sin(x*.057+y*.022)+2.7*np.cos(y*.073-x*.029)+1.3*np.sin(x*.18-y*.08)
    def wood(shapes):
        return np.maximum.reduce([ramp((1-np.hypot((x-a+ripple*.75)/w,(y-b+ripple)/h)) * 4.2) for a,b,w,h in shapes])
    # Different hill shapes break the uniform 'trees at a single contour' silhouette.
    pine=wood([(409,252,93,72),(327,224,52,66),(258,301,95,54),(139,308,82,45),(481,207,50,65)])
    water=xyz(scene.objects['Stream_Water']).reshape(-1,5,3)[:,2];order=np.argsort(water[:,1]);dist=np.abs(x-np.interp(y,water[order,1],water[order,0]))
    brook=ramp((28-dist+ripple*.6)/12)*ramp((y-72)/43)*ramp((302-y)/30)
    fir=np.maximum(pine*(z>32),brook*.78)
    birch=wood([(82,105,64,45),(128,172,64,36),(157,96,44,34),(235,143,53,34),
                (267,87,37,27),(283,54,27,18),(193,61,25,23),(52,40,34,40)])*(1-fir)*ramp((53-z)/8)
    village=np.zeros(len(x),'f');placements=json.loads((ROOT/'01_data/placements.json').read_text(encoding='utf8'))
    for house in placements['houses']:
        if house['id']=='house_15':continue
        a,b=house['xy'];village=np.maximum(village,ramp((23-np.hypot(x-a,y-b))/3.5))
    nx=len(np.unique(x));ny=len(np.unique(y));assert nx*ny==len(x) and np.all(np.diff(x[:nx])>0)
    pitch=500/(nx-1);anywood=np.maximum(fir,birch);core=(anywood>.36).reshape(ny,nx)
    def erode(a,diagonal):
        pad=np.pad(a,1,mode='edge');neighbours=((0,1),(1,0),(2,1),(1,2))+(((0,0),(0,2),(2,0),(2,2)) if diagonal else ())
        return np.logical_and.reduce([a]+[pad[i:i+ny,j:j+nx] for i,j in neighbours])
    # A continuous mantle follows both sides of every woodland boundary, in metres instead of UV space.
    interior=erode(core,True)|erode(~core,True);dist=np.zeros((ny,nx),'f')
    for j in range(39):
        dist+=pitch*interior;interior=erode(interior,j%3!=0)
    fringe=ramp((18.-dist.ravel())/8.);canopy=1-.76*ramp((anywood-.73)/.25)
    clumps=.5+.22*np.sin(x*.145+y*.12)+.18*np.cos(x*.081-y*.13)+.10*np.sin(y*.33+x*.14)
    # A soft, wind-broken verge beyond the exact no-grow boundary prevents a rectangular cut-out at every house.
    import OpenImageIO as oiio
    rgb=oiio.ImageBuf(str(atlas)).get_pixels(oiio.UINT8);h,w=rgb.shape[:2];tex=rgb[np.rint((1-y/325)*(h-1)).astype(int),np.rint(x/500*(w-1)).astype(int)]
    clear=(tex[:,1]==0).reshape(ny,nx);field_rim=np.zeros(len(x),bool)
    for ring in json.loads((ROOT/'01_data/roads_water.json').read_text('utf8'))['farmlands']:
        for a,b in zip(np.asarray(ring),np.roll(ring,-1,axis=0)):
            delta=b-a
            if not np.any(delta):continue
            ix=(tex[:,2]>127)&(x>=min(a[0],b[0])-3)&(x<=max(a[0],b[0])+3)&(y>=min(a[1],b[1])-3)&(y<=max(a[1],b[1])+3)
            u=x[ix]-a[0];v=y[ix]-a[1];t=np.clip((u*delta[0]+v*delta[1])/(delta@delta),0,1);field_rim[ix]|=np.hypot(u-t*delta[0],v-t*delta[1])<3.
    distance=np.zeros_like(clear,dtype='f');pitch=500/(nx-1)
    for _ in range(11):
        distance+=clear*pitch;clear=erode(clear,True)
    verge=.12+.88*ramp(distance.ravel()/(2.5+1.8*clumps))
    margin=verge*(.72+.62*clumps);dens=(.16+.27*clumps+(.35+.6*clumps)*anywood)*verge+np.maximum(6.5*village,4.9*fringe*canopy)*margin
    for name,a in [('05_FirHabitat',fir),('05_Riparian',brook),('05_BirchHabitat',birch),('05_HerbDensity_m2',dens),('05_VergeWear',margin*canopy),('05_FieldRim',field_rim)]:
        attr=land.data.attributes.get(name) or land.data.attributes.new(name,'FLOAT','POINT')
        assert (attr.data_type,attr.domain)==('FLOAT','POINT');attr.data.foreach_set('value',np.ascontiguousarray(a,dtype='f'))
    # A smooth shading normal can hide a cliff on the other half of a nonplanar quad.
    zz=z.reshape(ny,nx);dx=np.abs(np.diff(zz,axis=1))/pitch;dy=np.abs(np.diff(zz,axis=0))/(325/(ny-1))
    steep=1/np.sqrt(1+np.maximum(dx[1:],dx[:-1])**2+np.maximum(dy[:,1:],dy[:,:-1])**2)
    loops=np.empty(len(land.data.loops),'i');land.data.loops.foreach_get('vertex_index',loops);quads=loops.reshape(-1,4)
    face=quads.min(1);assert len(face)==len(land.data.polygons) and np.all(quads.max(1)-face==nx+1)
    name='05_SteepestFacetZ';a=land.data.attributes.get(name) or land.data.attributes.new(name,'FLOAT','FACE')
    assert a.domain=='FACE' and a.data_type=='FLOAT';a.data.foreach_set('value',np.ascontiguousarray(steep[face//nx,face%nx],dtype='f'))
    land.data.update()


def source(name):
    col=_asset('Asset_'+name);meshes=list(col.all_objects)
    if len(meshes)!=1 or meshes[0].type!='MESH' or meshes[0].name!=col.name or not meshes[0].library:
        raise ValueError(f'{name}: expected one complete ground-centred linked mesh')
    return meshes[0]


def straw():
    old=bpy.data.objects.get((DRY,None));grass=source('Forest_Grass')
    if old:
        if old.get('source_asset')!=grass.name or old.data!=grass.data:raise ValueError('Foreign dry-stubble prototype')
        return old
    o=bpy.data.objects.new(DRY,grass.data);o['source_asset']=grass.name
    mat=grass.material_slots[0].material.copy();mat.name='05 • harvested straw, ochre at the leaf tips'
    t=mat.node_tree;bs=next(n for n in t.nodes if n.type=='BSDF_PRINCIPLED');base=bs.inputs['Base Color'];linked=base.links[0].from_socket
    ramp=t.nodes.new('ShaderNodeValToRGB');ramp.label='Standing ochre stubble';r=ramp.color_ramp.elements
    r[0].position=.02;r[0].color=(.115,.061,.014,1);r[1].position=.29;r[1].color=(.53,.36,.121,1)
    t.links.new(linked,ramp.inputs[0]);t.links.new(ramp.outputs[0],base)
    o.material_slots[0].link='OBJECT';o.material_slots[0].material=mat;return o


def graph(land,path):
    tree=bpy.data.node_groups.new(NAME,'GeometryNodeTree')
    for io in ('INPUT','OUTPUT'):tree.interface.new_socket(name='Geometry',in_out=io,socket_type='NodeSocketGeometry')
    def node(kind,label):
        n=tree.nodes.new(kind);n.label=label;n.width=195;return n
    def put(socket,v):
        if isinstance(v,bpy.types.NodeSocket):tree.links.new(v,socket)
        else:socket.default_value=v
    def calc(op,a,b,label):
        n=node('ShaderNodeMath',label);n.operation=op;put(n.inputs[0],a);put(n.inputs[1],b);return n.outputs[0]
    def cmp(op,a,b,label):
        n=node('FunctionNodeCompare',label);n.data_type='FLOAT';n.operation=op;put(n.inputs['A'],a);put(n.inputs['B'],b);return n.outputs['Result']
    def attr(name):
        n=node('GeometryNodeInputNamedAttribute',name);n.data_type='FLOAT';n.inputs['Name'].default_value=name;return n.outputs['Attribute']
    land_in=node('NodeGroupInput','Original surveyed terrain').outputs['Geometry'];pos=node('GeometryNodeInputPosition','Surface position, metres').outputs[0]
    uv=node('ShaderNodeVectorMath','World XY → 500 × 325 m atlas');uv.operation='MULTIPLY';put(uv.inputs[0],pos);put(uv.inputs[1],(1/500,1/325,0))
    def sample(file,label):
        file=Path(file);img=bpy.data.images.get(file.name)
        if img is None:
            img=bpy.data.images.load(str(file));img.colorspace_settings.name='Non-Color';img.filepath=bpy.path.relpath(str(file));img.pack()
        elif file==path:
            # Reuse the datablock so any other users see the regenerated, rather than stale, packed atlas.
            img.filepath=bpy.path.relpath(str(file));img.reload();img.pack(data=file.read_bytes(),data_len=file.stat().st_size)
        if img.colorspace_settings.name!='Non-Color':raise ValueError(f'{file.name}: expected linear mask')
        n=node('GeometryNodeImageTexture',label);n.extension='EXTEND';n.interpolation='Linear';put(n.inputs['Vector'],uv.outputs['Vector']);n.inputs['Image'].default_value=img
        ch=node('FunctionNodeSeparateColor',label+' · channels');put(ch.inputs[0],n.outputs['Color']);return ch.outputs
    ex=sample(path,'Survey exclusion: roads, bed, eaves, clues, sightlines');blight=sample(ROOT/'01_data/blight_mask.png','Blight, continuous upstream → core')['Red'];bank=sample(ROOT/'01_data/stream_bank_mask.png','Measured creek-bank ribbon')['Red']
    no_tree=cmp('LESS_THAN',ex['Red'],.01,'Tree clearance');no_cover=cmp('LESS_THAN',ex['Green'],.01,'Green understory clearance');only_field=cmp('GREATER_THAN',ex['Blue'],.99,'Exclusive harvest ground')
    altitude=node('ShaderNodeSeparateXYZ','Altitude above datum');put(altitude.inputs[0],pos)
    normal=node('GeometryNodeInputNormal','Surface normal');slope=node('ShaderNodeSeparateXYZ','Slope, vertical cosine');put(slope.inputs[0],normal.outputs['Normal'])
    soilnormal=calc('MINIMUM',slope.outputs['Z'],attr('05_SteepestFacetZ'),'Conservative slope across both triangles')
    stable=cmp('GREATER_THAN',soilnormal,.705,'Tree roots: slopes below 45°');herbal=cmp('GREATER_THAN',soilnormal,.60,'Keep herbs off exposed cliff faces')
    tree_ground=calc('MULTIPLY',no_tree,stable,'Stable unreserved tree roots');green_ground=calc('MULTIPLY',no_cover,herbal,'Stable unreserved herbaceous ground')
    high=cmp('GREATER_THAN',altitude.outputs['Z'],32.,'Above 32 m');riparian=cmp('GREATER_THAN',attr('05_Riparian'),.01,'Lower alluvial east-creek woodland')
    tall=calc('MAXIMUM',high,riparian,'High woods or stream-side exception');fir_ground=calc('MULTIPLY',tree_ground,tall,'Conifer rooting habitat')
    fir_root=calc('MULTIPLY',no_tree,tall,'Recheck actual root against elevation and atlas')
    diseased=cmp('GREATER_THAN',blight,.35,'Diseased only above 0.35');healthy=cmp('LESS_EQUAL',blight,.35,'Healthy up to 0.35')
    bank_ok=calc('MULTIPLY',no_cover,cmp('GREATER_THAN',bank,.09,'Inside wet-bank habitat'),'Only exposed and unreserved shore');sedge_ok=calc('MULTIPLY',bank_ok,diseased,'Curled sedge only on polluted banks')
    end=node('GeometryNodeJoinGeometry','Terrain + true instances, never realized');put(end.inputs[0],land_in)
    def distribute(label,density,allowed,seed,spacing=0):
        n=node('GeometryNodeDistributePointsOnFaces',label);n.distribute_method='POISSON' if spacing else 'RANDOM';put(n.inputs['Mesh'],land_in);put(n.inputs['Selection'],allowed);put(n.inputs['Seed'],seed)
        if spacing:
            rate,mask=density;put(n.inputs['Distance Min'],spacing);put(n.inputs['Density Max'],rate);put(n.inputs['Density Factor'],mask)
        else:put(n.inputs['Density'],density)
        return n.outputs['Points']
    def random(kind,low,high,seed,label):
        n=node('FunctionNodeRandomValue',label);n.data_type=kind;put(n.inputs['Min'],low);put(n.inputs['Max'],high);put(n.inputs['Seed'],seed);return n.outputs[0]
    yaw=random('FLOAT_VECTOR',(0,0,0),(0,0,math.tau),301,'Independent 0–360° heading')
    def instance(label,points,mask,names,sizes,seed):
        pool=node('GeometryNodeJoinGeometry',label+' • whole-mesh palette') if len(names)>1 else None
        for name in names:
            o=straw() if name==DRY else source(name);info=node('GeometryNodeObjectInfo',o.name);info.transform_space='ORIGINAL';info.inputs['Object'].default_value=o;info.inputs['As Instance'].default_value=True
            ref=info.outputs['Geometry']
            if pool:put(pool.inputs[0],ref)
        heading=yaw
        if names[0] in ('Stream_Pebbles','Wet_Boulder_A'):
            rot=node('FunctionNodeRotateRotation','Lay stones flat against the real bank');rot.rotation_space='LOCAL';put(rot.inputs['Rotation'],points.node.outputs['Rotation']);put(rot.inputs['Rotate By'],yaw);heading=rot.outputs['Rotation']
        n=node('GeometryNodeInstanceOnPoints',label);put(n.inputs['Points'],points);put(n.inputs['Selection'],mask);put(n.inputs['Instance'],pool.outputs[0] if pool else ref);put(n.inputs['Rotation'],heading)
        if pool:
            n.inputs['Pick Instance'].default_value=True;put(n.inputs['Instance Index'],random('INT',0,len(names)-1,seed,label+' • variant'))
        lo,hi=sizes;put(n.inputs['Scale'],random('FLOAT' if isinstance(lo,(int,float)) else 'FLOAT_VECTOR',lo,hi,seed+101,label+' • biological scale'));put(end.inputs[0],n.outputs['Instances'])
    fir=distribute('Northern ridge + eastern riparian fir',(.048,attr('05_FirHabitat')),fir_ground,2903,3.65)
    for family,ok in [('Spruce_Healthy',healthy),('Spruce_Blighted',diseased)]:
        instance(family,fir,calc('MULTIPLY',fir_root,ok,'Check individual root, not face centre'),[family+'_'+k for k in 'ABC'],(.8,1.35),110)
    birch=distribute('Orchard margins + western shoulders',(.036,attr('05_BirchHabitat')),tree_ground,845,4.4)
    instance('Autumn birch',birch,no_tree,['Birch_Autumn_'+k for k in 'ABC'],(.78,1.16),245)
    roots=node('GeometryNodeJoinGeometry','Actual birch and conifer root points');put(roots.inputs[0],fir);put(roots.inputs[0],birch)
    prox=node('GeometryNodeProximity','Live distance to the closest woodland root');prox.target_element='POINTS';put(prox.inputs['Geometry'],roots.outputs[0]);put(prox.inputs['Sample Position'],pos)
    halo=node('ShaderNodeMapRange','Understory follows actual open woodland to 19 m');halo.interpolation_type='SMOOTHERSTEP';put(halo.inputs['Value'],prox.outputs['Distance'])
    for key,value in [('From Min',8.),('From Max',19.),('To Min',5.55),('To Max',0.)]:put(halo.inputs[key],value)
    live=calc('MULTIPLY',halo.outputs['Result'],attr('05_VergeWear'),'Retain the soft worked verges even near tree roots')
    green=distribute('Groundcover, plants per real square metre',calc('MAXIMUM',attr('05_HerbDensity_m2'),live,'Woodland mantle and understory'),green_ground,2221)
    instance('Living ground',green,no_cover,['Forest_Grass','Fern_Cluster'],((1.38,1.38,.72),(1.78,1.78,.99)),501)
    dry_rim=calc('MULTIPLY',only_field,cmp('GREATER_THAN',attr('05_FieldRim'),.51,'Only the outer harvested rows'),'Harvested field edge')
    gravel=calc('MULTIPLY',bank_ok,cmp('GREATER_THAN',soilnormal,.76,'Loose stones settle below the steep ledge'),'Stable shingle')
    for label,refs,rate,ok,sz,seed in [('Creek shingle',['Stream_Pebbles'],1.3,gravel,(.53,1.25),3561),('Washed cobbles',['Wet_Boulder_A','Wet_Boulder_B'],.19,gravel,(.15,.39),7041),('Toxic rush',['Curled_Sedge'],.13,sedge_ok,(.76,1.27),5641),('Harvest remnants',[DRY],.034,dry_rim,((.62,.61,.40),(.95,.91,.75)),6551)]:
        # The mesh-face slope has no meaning on a point cloud; recheck only the atlas there.
        instance(label,distribute(label,rate,ok,seed),bank_ok if ok==gravel else ok,refs,sz,seed+1)
    put(node('NodeGroupOutput','Survey mesh and living scatter').inputs['Geometry'],end.outputs['Geometry'])
    # Topological columns leave the actual routing inspectable in the Geometry Nodes editor.
    columns={};heights={}
    def depth(n):
        if n not in columns:columns[n]=max((depth(e.from_node)+1 for s in n.inputs for e in s.links),default=0)
        return columns[n]
    for n in tree.nodes:
        d=depth(n);n.location=(d*260,heights.get(d,0));heights[d]=n.location.y-250 if n.type!='DISTRIBUTE_POINTS_ON_FACES' else n.location.y-330
    mod=land.modifiers.new(NAME,'NODES');mod.node_group=tree;return mod


def build(path=MASTER):
    start=time.monotonic();path=Path(path).resolve(strict=True);bpy.ops.wm.open_mainfile(filepath=str(path),load_ui=False)
    scene=bpy.context.scene;land=scene.objects['Terrain_Surface'];mod=land.modifiers.get(NAME)
    if mod:
        if mod.type!='NODES' or mod.node_group.name!=NAME:raise ValueError('Unrecognized terrain modifier')
        old=mod.node_group;land.modifiers.remove(mod)
        if not old.users:bpy.data.node_groups.remove(old)
    if bpy.data.node_groups.get(NAME):raise ValueError('Refusing to overwrite a shared ecology graph')
    close_ground();seats(scene);atlas=Path(bake(scene));habitats(land,scene,atlas);graph(land,atlas)
    foliage=scene.collection.children['03_Foliage'];assert land.name in scene.collection.children['01_Terrain'].objects
    if land.name not in foliage.objects:foliage.objects.link(land)
    bpy.context.view_layer.update();ev=land.evaluated_get(bpy.context.evaluated_depsgraph_get()).evaluated_geometry();pc=ev.instances_pointcloud();refs=ev.instance_references()
    if pc is None or len(pc.points)<8000 or len(refs)<15 or len(ev.mesh.vertices)!=len(land.data.vertices):raise AssertionError('Missing real scatter, intact ground or prototypes')
    ids=np.empty(len(pc.points),'i');pc.attributes['.reference_index'].data.foreach_get('value',ids);counts=dict(zip([r.name for r in refs],np.bincount(ids,minlength=len(refs)).tolist()))
    print('Native instances',counts,flush=True);fir=sum(counts[f'Asset_Spruce_{kind}_{v}'] for kind in ('Healthy','Blighted') for v in 'ABC');birch=sum(counts['Asset_Birch_Autumn_'+v] for v in 'ABC')
    assert len(counts)==16 and min(counts.values())>0 and 600<=fir<=1200 and 180<=birch<=300 and counts['Asset_Forest_Grass']+counts['Asset_Fern_Cluster']>=8000, counts
    bpy.context.preferences.filepaths.save_version=0
    if 'FINISHED' not in bpy.ops.wm.save_as_mainfile(filepath=str(path),compress=True):raise RuntimeError('Ecology save failed')
    print(f'Saved {path}; {len(ids):,} real instances; {time.monotonic()-start:.1f}s',flush=True)


if __name__=='__main__':
    args=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
    if len(args)>1:raise SystemExit('Usage: [-- <master-copy.blend>]')
    build(args[0] if args else MASTER)
