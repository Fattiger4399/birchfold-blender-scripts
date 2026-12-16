"""WO-011. Survey terrain, physical-distance fields and procedural surface lookdev."""
import json
import math
import sys
from pathlib import Path
import bpy
import numpy as np
from mathutils import Vector, kdtree

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
DATA = ROOT/'01_data/ch2_blackanvil'
OUT = ROOT/'renders/ch2_stage_5'
VERIFY = OUT/'verification'
MASTER = ROOT/'04_master/ch2_blackanvil_master.blend'
BLOCK = ROOT/'04_master/ch2_blackanvil_blockout.blend'
NAMES = ('01_Terrain','02_Architecture','03_Foliage','04_Props','05_Lighting_Cam')
def load(name):
    return json.loads((DATA/(name+'.json')).read_text('utf8'))
places, routes, meta = map(load, ('placements','roads_water','terrain_meta'))
sites = {s['site_id']: s['blender_xy'] for s in places['sites']}
# The start of each corridor is the authored POI. Targets follow registry sightlines.
sight_targets = {'01':'17','02':'04','03':'17','04':'02','05':'15','06':'12',
                '07':'09','08':'09','09':'05','10':'09','11':'13','12':'06',
                '13':'14','14':'15','15':'09','16':'17','17':'16','18':'09'}
sight = [[sites[k],sites[v]] for k,v in sight_targets.items()]
# Protect the furnace silhouette from both the pit and the east works approach.
sight_framing = [*sight,[(867,198),(907.5,542.5)],[sites['09'],(907.5,542.5)]]
high = routes['walkhigh'][0]
roads = [*routes['walklow'],high[:high.index(sites['05'])+1],high[high.index(sites['18']):],*routes['walkspur'][1:]]
river = routes['waterway']
# Discharge follows the fall line from the summit tapping yard through POI 15.
slag = [[(907,542),(888,525),(873,510),(860,483),(842,465),(836,443),(815,420),
         (804,398),(784,388),sites['15'],(758,361),(752,346),(730,337),
         (711,322),(689,318),(669,301),(649,294),(638,278),(613,268)]]
def samples(line, spacing=1):
    pts=[]
    for a,b in zip(line,line[1:]):
        a,b=np.asarray(a),np.asarray(b)
        pts.extend(np.linspace(a,b,max(1,math.ceil(np.linalg.norm(b-a)/spacing)),endpoint=False))
    return [*pts,line[-1]]
def distances(xy, lines):
    points=[p for line in lines for p in samples(line)]
    kd=kdtree.KDTree(len(points))
    for i,(x,y) in enumerate(points): kd.insert((x,y,0),i)
    kd.balance()
    return np.fromiter((kd.find((x,y,0))[2] for x,y in xy),np.float32,count=len(xy))

def mesh_obj(name,verts,faces,coll,mat=None):
    me=bpy.data.meshes.new(name)
    me.from_pydata(verts,[],faces)
    me.update()
    ob=bpy.data.objects.new(name,me)
    coll.objects.link(ob)
    if mat: me.materials.append(mat)
    return ob

def grid_mesh(name,x,y,z,coll,mat=None):
    ids=np.arange(z.size).reshape(z.shape)
    faces=np.stack((ids[:-1,:-1],ids[:-1,1:],ids[1:,1:],ids[1:,:-1]),-1)
    return mesh_obj(name,np.stack((x,y,z),-1).reshape(-1,3).tolist(),faces.reshape(-1,4).tolist(),coll,mat)

class Graph:
    def __init__(self,name):
        self.mat=bpy.data.materials.new(name)
        self.mat.use_nodes=True
        self.tree=self.mat.node_tree
        self.bs=self.tree.nodes.get('Principled BSDF')
        self.pos=self.node('ShaderNodeNewGeometry').outputs['Position']
    def node(self,t,label=None):
        n=self.tree.nodes.new(t)
        if label:n.label=label
        return n
    def plug(self,sock,value):
        if isinstance(value,bpy.types.NodeSocket): self.tree.links.new(value,sock)
        else: sock.default_value=value
    def bsdf(self,**values):
        for key,v in values.items(): self.plug(self.bs.inputs[key.replace('_',' ')],v)
    def math(self,op,a,b=0):
        n=self.node('ShaderNodeMath');n.operation=op
        self.plug(n.inputs[0],a); self.plug(n.inputs[1],b)
        return n.outputs[0]
    def noise(self,scale,detail=4,vec=None,dist=0):
        n=self.node('ShaderNodeTexNoise');self.plug(n.inputs['Vector'],self.pos if vec is None else vec)
        n.inputs['Scale'].default_value=scale;n.inputs['Detail'].default_value=detail;n.inputs['Distortion'].default_value=dist
        return n.outputs[0]
    def ramp(self,value,stops,label=''):
        n=self.node('ShaderNodeValToRGB',label)
        for i,(t,c) in enumerate(stops):
            e=n.color_ramp.elements[i] if i<2 else n.color_ramp.elements.new(t)
            e.position=t
            e.color=(*(c if isinstance(c,(list,tuple)) else (c,)*3),1)
        self.plug(n.inputs[0],value)
        return n.outputs[0]
    def mix(self,f,a,b):
        n=self.node('ShaderNodeMixRGB')
        for sock,v in zip(n.inputs,(f,a,b)): self.plug(sock,v)
        return n.outputs[0]
    def attr(self,name):
        n=self.node('ShaderNodeAttribute',name);n.attribute_name=name
        return n.outputs['Fac']
    def deform(self,scale,amount,stretch):
        n=self.node('ShaderNodeTexNoise');self.plug(n.inputs['Vector'],self.pos)
        n.inputs['Scale'].default_value=scale;n.inputs['Detail'].default_value=3.5
        warp=self.node('ShaderNodeVectorMath');warp.operation='SCALE'
        self.plug(warp.inputs[0],n.outputs['Color']);warp.inputs['Scale'].default_value=amount
        move=self.node('ShaderNodeVectorMath');move.operation='ADD'
        self.plug(move.inputs[0],self.pos);self.plug(move.inputs[1],warp.outputs[0])
        shaped=self.node('ShaderNodeVectorMath');shaped.operation='MULTIPLY'
        self.plug(shaped.inputs[0],move.outputs[0]);self.plug(shaped.inputs[1],stretch)
        return shaped.outputs[0]
    def bump(self,h,distance,strength):
        n=self.node('ShaderNodeBump')
        self.plug(n.inputs['Height'],h);n.inputs['Distance'].default_value=distance;n.inputs['Strength'].default_value=strength
        self.plug(self.bs.inputs['Normal'],n.outputs[0])
    def mask(self,value,lo,hi,inv=False):
        n=self.node('ShaderNodeMapRange')
        for k,v in [('Value',value),('From Min',lo),('From Max',hi),('To Min',float(inv)),('To Max',float(not inv))]:self.plug(n.inputs[k],v)
        return n.outputs[0]

def rock_snow():
    g=Graph('BA | rime, fractured basalt, coal mud and incandescent scoria')
    coarse=g.noise(.053,5,dist=.36);fine=g.noise(1.15,4);grain=g.noise(7.8,2)
    separate=g.node('ShaderNodeSeparateXYZ');g.plug(separate.inputs[0],g.pos)
    z=separate.outputs['Z']
    slope=g.node('ShaderNodeSeparateXYZ');g.plug(slope.inputs[0],g.node('ShaderNodeNewGeometry').outputs['Normal'])
    strata=g.math('SINE',g.math('ADD',g.math('MULTIPLY',z,1.9),g.math('MULTIPLY',coarse,15)))
    shale=g.ramp(g.math('ADD',fine,g.math('MULTIPLY',strata,.17)),[(.18,(.020,.033,.046)),(.58,(.093,.128,.154)),(.82,(.20,.233,.237))],'Basalt bedding')
    snow=g.ramp(fine,[(.12,(.25,.32,.34)),(.50,(.54,.63,.65)),(.9,(.79,.86,.85))])
    aspect=g.math('ADD',g.math('MULTIPLY',slope.outputs['Z'],.40),g.math('MULTIPLY',g.attr('Escarpment normal Z'),.60))
    drift=g.math('ADD',g.math('MULTIPLY',g.math('SUBTRACT',g.noise(.015,4,dist=.6),.5),.82),
                 g.math('MULTIPLY',g.math('SUBTRACT',coarse,.5),.79))
    snowline=g.math('ADD',aspect,drift)
    snowline=g.math('ADD',snowline,g.math('MULTIPLY',g.mask(z,30,165),.035))
    coverage=g.mask(snowline,math.cos(math.radians(32))-.035,.95)
    ground=g.mix(coverage,shale,snow)
    cinder=g.attr('Cinder'); bed=g.attr('Slag distance')
    hotzone=g.math('MAXIMUM',g.math('MULTIPLY',cinder,g.math('ADD',.55,coarse)),g.mask(bed,3,13,True))
    scoria=g.ramp(fine,[(.18,(.013,.010,.016)),(.50,(.066,.042,.042)),(.8,(.18,.088,.063))])
    ground=g.mix(g.math('MAXIMUM',hotzone,g.math('MULTIPLY',g.attr('Industrial yard'),.81)),ground,scoria)
    road=g.mask(g.math('ADD',g.attr('Road distance'),g.math('MULTIPLY',coarse,2.2)),2.1,4.3,True)
    mud=g.ramp(fine,[(.21,(.048,.040,.038)),(.75,(.25,.212,.181))])
    ground=g.mix(road,ground,mud)
    bank=g.mask(g.math('ADD',g.attr('River distance'),g.math('MULTIPLY',fine,2)),6,12,True)
    ground=g.mix(bank,ground,g.mix(fine,shale,snow))
    vor=g.node('ShaderNodeTexVoronoi','Fissures through clinker')
    vor.feature='DISTANCE_TO_EDGE';vor.inputs['Scale'].default_value=.67
    g.plug(vor.inputs['Vector'],g.deform(.23,4.8,(.72,1.8,.82)))
    cracks=g.mask(vor.outputs['Distance'],.008,.083,True)
    shore=g.mask(g.math('ADD',bed,g.math('MULTIPLY',coarse,6)),3.6,7,True)
    fuel=g.math('MAXIMUM',shore,g.math('MULTIPLY',g.mask(cinder,.52,.82),g.mask(coarse,.53,.71)))
    molten=g.math('MULTIPLY',g.mask(bed,.4,3.6,True),g.mask(g.noise(.55,3,dist=1.7),.44,.72))
    heat=g.math('MAXIMUM',g.math('MULTIPLY',cracks,fuel),molten)
    fire=g.ramp(heat,[(0,(.21,.004,.001)),(.58,(.88,.021,.002)),(.94,(1,.133,.006))])
    g.bsdf(Base_Color=ground,Roughness=g.mix(road,(.78,.78,.78,1),(.59,.59,.59,1)),
           Emission_Color=fire,Emission_Strength=g.math('MULTIPLY',heat,5))
    g.bump(g.math('ADD',fine,g.math('ADD',g.math('MULTIPLY',grain,.23),g.math('MULTIPLY',strata,.13))),.22,.36)
    return g.mat

def ice_material():
    g=Graph('BA | blue glacial ice, trapped air and frost seams')
    v=g.node('ShaderNodeTexVoronoi');v.feature='DISTANCE_TO_EDGE';v.inputs['Scale'].default_value=.36
    g.plug(v.inputs['Vector'],g.deform(.15,3.3,(1.30,.59,1.72)))
    vein=g.math('MULTIPLY',g.mask(v.outputs['Distance'],.004,.038,True),g.noise(.39))
    n=g.noise(.25,5,dist=1.3)
    blue=g.ramp(n,[(.15,(.015,.068,.105)),(.6,(.067,.245,.32)),(.82,(.24,.45,.5))])
    shore=g.mask(g.math('ADD',g.attr('Ice margin'),g.math('MULTIPLY',n,.26)),.90,1.12)
    white=g.math('MAXIMUM',vein,shore)
    slope=g.node('ShaderNodeSeparateXYZ');g.plug(slope.inputs[0],g.node('ShaderNodeNewGeometry').outputs['Normal'])
    cascade=g.mask(slope.outputs['Z'],.62,.94,True)
    streak=g.noise(1.23,3,g.deform(.045,3.1,(1.6,.16,.075)))
    white=g.math('MAXIMUM',white,g.math('MULTIPLY',cascade,g.mask(streak,.37,.67)))
    g.bsdf(Base_Color=g.mix(white,blue,(.52,.73,.76,1)),Roughness=g.mix(white,(.15,.15,.15,1),(.45,.45,.45,1)),Metallic=.18,Transmission_Weight=.22,IOR=1.31,Coat_Weight=.36)
    g.bump(g.math('ADD',g.math('MULTIPLY',vein,.5),g.noise(1.8)),.065,.19)
    return g.mat

def add_attr(mesh,name,values):
    attr=mesh.attributes.new(name,'FLOAT','POINT')
    attr.data.foreach_set('value',np.ascontiguousarray(values,dtype=np.float32))

def terrain_scene():
    assert bpy.app.background and bpy.app.version[:2]==(5,2)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version=0
    VERIFY.mkdir(parents=True,exist_ok=True)
    scene=bpy.context.scene
    scene.unit_settings.system='METRIC'
    colls=[bpy.data.collections.new(n) for n in NAMES]
    for c in colls:scene.collection.children.link(c)
    with bpy.data.libraries.load(str(BLOCK),link=False) as (src,dst):
        dst.objects=['Blackanvil | surveyed terrain']
    land=dst.objects[0];colls[0].objects.link(land)
    land.name='Blackanvil | 185 m surveyed relief'
    mesh=land.data;mesh.materials.clear()
    for a in list(mesh.color_attributes):mesh.color_attributes.remove(a)
    co=np.empty(len(mesh.vertices)*3,np.float32);mesh.vertices.foreach_get('co',co);co=co.reshape(-1,3)
    xy=co[:,:2]
    regional=co[:,2].reshape(391,601).copy()
    for i in range(14):
        q=np.pad(regional,1,mode='edge')
        regional=(q[1:-1,1:-1]*4+q[:-2,1:-1]+q[2:,1:-1]+q[1:-1,:-2]+q[1:-1,2:])/8
    dy,dx=np.gradient(regional,650/390,1000/600)
    add_attr(mesh,'Escarpment normal Z',(1/np.sqrt(1+dx*dx+dy*dy)).ravel())
    mask=bpy.data.images.load(str(DATA/'cinder_mask.png'));mask.colorspace_settings.name='Non-Color'
    w,h=mask.size;p=np.empty(w*h*4,np.float32);mask.pixels.foreach_get(p)
    ix=np.rint(xy[:,0]*(w-1)/1000).astype(int);iy=np.rint(xy[:,1]*(h-1)/650).astype(int)
    cinder=p.reshape(h,w,4)[iy,ix,0]
    bpy.data.images.remove(mask)
    for name,lines in [('Road distance',roads),('River distance',river),('Sightline distance',sight_framing),('Slag distance',slag)]:
        add_attr(mesh,name,distances(xy,lines))
    add_attr(mesh,'Cinder',cinder)
    yard=np.zeros(len(xy))
    for b in places['buildings']:
        if b['type'] in ('foundry','watermill','furnace'):
            radial=np.linalg.norm(xy-np.array(b['blender_xy']),axis=1)
            yard=np.maximum(yard,np.clip((40-radial)/28,0,1))
    add_attr(mesh,'Industrial yard',yard)
    # A signed distance from a conservatively expanded rotated foundation rectangle.
    footprint=np.full(len(xy),1e6)
    for b in places['buildings']:
        dx,dy=(xy-np.array(b['blender_xy'])).T
        ang=math.radians(b['rotation_deg']);c,s=math.cos(ang),math.sin(ang)
        wx,wy=({'house':(5.3,5.6),'chapel':(9,9),'minehead':(6.0,8.1),
                'foundry':(9,7),'watermill':(9,7),'furnace':(7,8)}[b['type']])
        scale=b['scale']
        footprint=np.minimum(footprint,np.hypot(np.maximum(0,abs(dx*c+dy*s)-wx*scale),
                                                 np.maximum(0,abs(dy*c-dx*s)-wy*scale)))
    # Include the bridge abutments and the memorial / judgement grounds.
    for path,clear in [([sites['06'],sites['12']],6),([sites['16'],sites['16']],14),([sites['10'],sites['10']],12)]:
        footprint=np.minimum(footprint,np.maximum(0,distances(xy,[path])-clear))
    add_attr(mesh,'Foundation distance',footprint)
    dx=(xy[:,0]-516)/100;dy=(xy[:,1]-285)/126
    add_attr(mesh,'Pit boundary',(np.hypot(dx,dy)-1)*100)
    mesh.materials.append(rock_snow())
    mesh.polygons.foreach_set('use_smooth',np.ones(len(mesh.polygons),dtype=bool))
    bpy.context.view_layer.update()
    return scene,colls,land

class Ground:
    """A terrain-only scene lets every ray resolve geology beneath completed buildings."""
    def __init__(self,land):
        self.scene=bpy.data.scenes.new('Temporary ray survey')
        self.scene.collection.objects.link(land)
        self.layer=self.scene.view_layers[0]
        with bpy.context.temp_override(scene=self.scene,view_layer=self.layer):
            self.deps=bpy.context.evaluated_depsgraph_get()
    def __call__(self,x,y):
        ok,p,_,_,_,_=self.scene.ray_cast(self.deps,(float(x),float(y),400),(0,0,-1),distance=600)
        if not ok:raise ValueError(('Outside surveyed ground',x,y))
        return p.z
    def close(self):bpy.data.scenes.remove(self.scene)

def channel(coll,ground):
    xy=np.array(samples(river[0],1.3));d=np.gradient(xy,axis=0)
    norm=np.stack((-d[:,1],d[:,0]),1)/np.linalg.norm(d,axis=1)[:,None]
    rows=[]
    for i,(p,n) in enumerate(zip(xy,norm)):
        width=6.1+1.22*math.sin(i*.055)+.62*math.sin(i*.132)
        row=np.clip(p+np.linspace(-width,width,11)[:,None]*n,(.02,.02),(999.98,649.98))
        rows.append([(x,y,ground(x,y)+.14) for x,y in row])
    arr=np.array(rows)
    obj=grid_mesh('Iceanvil | fractured blue channel',*np.moveaxis(arr,2,0),coll,ice_material())
    add_attr(obj.data,'Ice margin',np.tile(np.abs(np.linspace(-1,1,11)),len(rows)))
    return obj

def inspect_terrain(land):
    co=np.empty(len(land.data.vertices)*3,np.float32);land.data.vertices.foreach_get('co',co)
    z=co.reshape(391,601,3)[:,:,2]
    jumps=max(np.abs(np.diff(z,axis=i)).max() for i in (0,1))
    report={'range_m':[float(z.min()),float(z.max())],'largest_adjacent_step_m':float(jumps),
            'finite':bool(np.isfinite(z).all()),'vertices':int(z.size)}
    assert report['finite'] and jumps<15 and np.ptp(z)>184.9
    return report

if __name__=='__main__':
    from ch2_04_assemble_master import cameras, sky_light, preview
    scene,cols,land=terrain_scene()
    survey=Ground(land);channel(cols[0],survey)
    cams=cameras(cols,survey);sky_light(scene,cols)
    preview(scene,cams[1],'stage3_terrain')
    (VERIFY/'terrain.json').write_text(json.dumps(inspect_terrain(land),indent=2),'utf8')
    survey.close()
