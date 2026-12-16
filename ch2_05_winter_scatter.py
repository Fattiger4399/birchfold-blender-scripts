"""Meter-scale rime boughs, blasted pine and schist. Socket IDs from the 5.2 probe."""
import sys
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
from ch2_03_terrain_shading import *
from ch2_blockout_mesh import Mesh
from math import sin,cos,tau
import random
rng=random.Random(30117)

def prototypes():
    lib=bpy.data.collections.new('Winter | source meshes')
    colors=[('Bark',(.073,.049,.037)),('Evergreen needles',(.031,.091,.091)),
            ('Pine faces',(.061,.142,.131)),('Rime in shade',(.27,.376,.393)),
            ('Wind-packed snow',(.68,.776,.77)),('Charcoal',(.041,.033,.032)),
            ('Cleft schist',(.113,.142,.151)),('Oxidised cleavage',(.220,.189,.149))]
    mats=[]
    for idx in range(len(colors)):
        g=Graph('BA | weathered '+colors[idx][0])
        base=np.array(colors[idx][1])
        n=g.noise(2.4 if idx<6 else 1.25,4,dist=.27)
        val=g.ramp(n,[(.22,tuple(base*.47)),(.74,tuple(np.minimum(1,base*1.45+.018)))])
        g.bsdf(Base_Color=val,Roughness=.75 if idx<6 else .68)
        g.bump(g.noise(6.9,3),.040 if idx<6 else .16,.29)
        mats.append(g.mat)
    fir=Mesh()
    fir.rod((0,0,0),(.12,0,10.8),.275,0,9,.035)
    def spray(center,angle,length,width,zdrop,mat):
        root=Vector(center);along=Vector((cos(angle),sin(angle),0));side=Vector((-sin(angle),cos(angle),0))
        stations=[(0,.04,.06),(.26,.70,.28),(.50,1,.17),(.72,.69,-.06),(.86,.50,-.19),(1,.02,-.05)]
        points=[]
        for i,(t,w,lift) in enumerate(stations):
            middle=root+along*(t*length)+Vector((0,0,lift-zdrop*t))
            for sign in (-1,0,1):
                p=middle+side*(sign*w*width*(.83+.28*rng.random()))
                p.z+= (.18*w*length if sign==0 else -.11*w*length)
                points.append(tuple(p))
        faces=[];ids=[]
        for j in range(len(stations)-1):
            for k in range(2):
                a=j*3+k
                faces.extend([(a,a+4,a+1),(a,a+3,a+4)])
                ids.extend([mat,mat])
        start=len(fir.verts);fir.verts.extend(points);fir.faces.extend(tuple(start+i for i in f) for f in faces);fir.ids.extend(ids)
        if mat in (1,2):
            for sign in (-1,1):
                for j in range(1,5):
                    k=j*3+(2 if sign>0 else 0)
                    edge=Vector(points[k]);spine=Vector(points[j*3+1])
                    tip=edge+along*(length*rng.uniform(.12,.23))+side*(width*.53*sign)-Vector((0,0,length*rng.uniform(.09,.17)))
                    fir.solid([edge.lerp(spine,.27),edge-along*(length*.11),tip,edge+along*(length*.07)],
                              [(0,1,2),(0,2,3)],mat)
    for j in range(12):
        z=1.5+j*.79
        r=3.02*(1-j/13)**.78
        n=11-j//3
        for k in range(n):
            angle=k*tau/n+j*2.31+rng.uniform(-.23,.23)
            L=r*rng.uniform(.78,1.17);p=(.07,0,z+rng.uniform(-.18,.18))
            spray(p,angle,L,L*.238,.26*L,1+(k+j)%2)
            for sign in (-1,1):
                t=rng.uniform(.24,.38)
                start=(p[0]+L*t*cos(angle),p[1]+L*t*sin(angle),p[2]-.06*L)
                spray(start,angle+sign*.42,L*.66,L*.17,.19*L,1)
                if rng.random()<.60:
                    spray((start[0],start[1],start[2]+.16),angle+sign*.42,L*.52,L*.104,.15*L,3 if k%5==0 else 4)
            if rng.random()<.79:
                spray((p[0],p[1],p[2]+.18),angle,L*.78,L*.177,.13*L,4 if k%4 else 3)
    fir.rod((.10,0,10.23),(.12,0,11.14),.20,4,7,.01)
    trees=[fir.finish('Prototype | rime spruce',lib,mats)]
    pine=Mesh();axis=[Vector((0,0,0)),Vector((.14,-.03,2.7)),Vector((-.12,.08,5.9)),Vector((.30,.15,8.2)),Vector((.61,-.10,9.55))]
    for j,(p,q) in enumerate(zip(axis,axis[1:])):pine.rod(p,q,.39-j*.084,5,8,max(.024,.31-j*.094))
    for j in range(21):
        z=1.6+j*.34;a=j*2.36+rng.uniform(-.5,.5);L=rng.uniform(1.1,2.75)*(1-j/32)
        root=Vector((.09,0,z));bend=root+Vector((L*.57*cos(a),L*.57*sin(a),-.29))
        end=bend+Vector((L*.54*cos(a+.18),L*.54*sin(a+.18),rng.uniform(.4,1.05)))
        pine.rod(root,bend,.142*(1-j/40),5,6,.085);pine.rod(bend,end,.088,5,5,.022)
        twig=bend.lerp(end,.42)
        pine.rod(twig,twig+Vector((L*.32*cos(a-.72),L*.32*sin(a-.72),.66)),.047,5,5,.009)
    trees.append(pine.finish('Prototype | burnt pine',lib,mats))
    rock=Mesh()
    for j,(x,y,s) in enumerate([(0,0,1),(.66,-.15,.49),(-.59,.27,.35),(.28,.61,.24)]):
        rings=[];n=8
        radius=[rng.uniform(.72,1.2)*s for _ in range(n)]
        for h,f,shift in [(0,.77,0),(.22,1,0),(.51,.79,.10),(.69,.42,.19)]:
            rings.append([(x+cos(i*tau/n)*radius[i]*f+shift*s,y+sin(i*tau/n)*radius[i]*f*.64,
                           (h+rng.uniform(-.065,.065))*s if h else 0) for i in range(n)])
        rock.prism(rings[0],rings[1],6);rock.prism(rings[1],rings[2],7 if j==2 else 6)
        rock.prism(rings[2],rings[3],3 if j%2==0 else 6)
    trees.append(rock.finish('Prototype | frost-split schist',lib,mats))
    # Keep source meshes in the blend via GN Object Info. Centre their origin on the basal bounds.
    for ob in trees:
        verts=ob.data.vertices;co=np.array([v.co[:] for v in verts])
        center=(co.min(axis=0)+co.max(axis=0))*.5;center[2]=co[:,2].min()
        for v in verts:v.co-=Vector(center)
    return trees

def scatter(land,col):
    probe=json.loads((VERIFY/'geometry_sockets.json').read_text('utf8'))
    assert probe['version']==bpy.app.version_string
    obs=prototypes()
    host=bpy.data.objects.new('Winter cover | surveyed exclusions',land.data);col.objects.link(host)
    g=bpy.data.node_groups.new('Blackanvil | winter stands and scree','GeometryNodeTree')
    for io in ('INPUT','OUTPUT'):g.interface.new_socket(name='Geometry',in_out=io,socket_type='NodeSocketGeometry')
    def node(t,label,x,y):
        n=g.nodes.new(t);n.label=label;n.location=(x,y);return n
    def sock(sockets,ident):
        return next(s for s in sockets if s.identifier==ident and s.enabled)
    def put(n,ident,value):
        slot=sock(n.inputs,ident)
        if isinstance(value,bpy.types.NodeSocket):g.links.new(value,slot)
        else:slot.default_value=value
    def named(name,y):
        n=node('GeometryNodeInputNamedAttribute',name,-1250,y);n.data_type='FLOAT';put(n,'Name',name)
        return sock(n.outputs,'Attribute')
    def cmp(label,v,op,b,x,y):
        n=node('FunctionNodeCompare',label,x,y);n.data_type='FLOAT';n.operation=op;put(n,'A',v);put(n,'B',b)
        return n.outputs['Result']
    def both(label,a,b,x,y):
        n=node('FunctionNodeBooleanMath',label,x,y);n.operation='AND';put(n,'Boolean',a);put(n,'Boolean_001',b)
        return n.outputs[0]
    inp=node('NodeGroupInput','Survey surface',-1150,430)
    output=node('NodeGroupOutput','Live instances',1450,150)
    join=node('GeometryNodeJoinGeometry','Three winter communities',1200,150);put(output,'Socket_1',join.outputs[0])
    pos=node('GeometryNodeInputPosition','World metres',-1250,-1080)
    xyz=node('ShaderNodeSeparateXYZ','Elevation',-1040,-1050);put(xyz,'Vector',pos.outputs[0])
    norm=node('GeometryNodeInputNormal','Surface normal',-1250,-1290)
    nz=node('ShaderNodeSeparateXYZ','Slope cosine',-1040,-1260);put(nz,'Vector',norm.outputs[0])
    clear=None
    for i,(name,lim) in enumerate([('Road distance',5.7),('River distance',9.6),('Foundation distance',4.2),('Pit boundary',3.2),('Sightline distance',7.0)]):
        y=200-i*177
        good=cmp(name+' clearance',named(name,y),'GREATER_THAN',lim,-1020,y)
        clear=good if clear is None else both('Intersect clearances',clear,good,-830+i*112,y)
    cinder=named('Cinder',-792)
    noise=node('ShaderNodeTexNoise','Patch scale, 55 m',-370,680);noise.inputs['Scale'].default_value=.018;noise.inputs['Detail'].default_value=3
    put(noise,'Vector',pos.outputs[0])
    works=named('Industrial yard',-925)
    distribution=[('Snow forest',.0084,.40,.68,.63,1.36,17),('Burn halo',.0062,.33,.60,.62,1.47,32),
                  ('Mineral scree',.024,.30,.46,.21,1.34,53),('Basalt outcrops',.0064,.48,.855,1.4,3.1,67),
                  ('Frost-pebble bank',.38,.26,.40,.13,.65,96)]
    for i,(label,density,patch,slope,lo,hi,seed) in enumerate(distribution):
        y=540-i*630
        slope_ok=cmp('Slope',nz.outputs['Z'],'LESS_THAN' if i==3 else 'GREATER_THAN',slope,-210,y-120)
        mask=both(label+' | snowline',clear,cmp('Height above river bed',xyz.outputs['Z'],'GREATER_THAN',24 if i<2 else 12,-210,y-230),140,y-145)
        mask=both(label+' | stand density',mask,cmp('Cluster interior',noise.outputs[0],'GREATER_THAN',patch,-210,y-340),320,y-160)
        if i<2:
            mask=both(label+' | heat boundary',mask,cmp('Thermal reach',cinder,('LESS_THAN','GREATER_THAN')[i],(.29,.215)[i],-210,y-450),495,y-170)
            mask=both(label+' | open works yard',mask,cmp('Machinery clearance',works,'LESS_THAN',.28,-210,y-535),650,y-435)
        if i==4:
            bank=cmp('Outer ice margin',named('River distance',y-450),'LESS_THAN',13.8,-210,y-455)
            mask=both('Narrow gravel shore',mask,bank,490,y-275)
        dis=node('GeometryNodeDistributePointsOnFaces',label+' seedlings',300,y+40)
        put(dis,'Mesh',inp.outputs['Geometry']);put(dis,'Density',density);put(dis,'Seed',seed)
        put(dis,'Selection',slope_ok)
        inst=node('GeometryNodeInstanceOnPoints',label,960,y+55)
        put(inst,'Points',dis.outputs['Points']);put(inst,'Selection',mask)
        source=obs[min(i,2)]
        info=node('GeometryNodeObjectInfo',source.name,610,y+105);put(info,'Object',source);put(info,'As Instance',True)
        put(inst,'Instance',info.outputs['Geometry'])
        size=node('FunctionNodeRandomValue','Natural size',630,y-72);size.data_type='FLOAT'
        put(size,'Min',lo);put(size,'Max',hi);put(size,'Seed',seed+3)
        put(inst,'Scale',sock(size.outputs,'Value'))
        rot=node('FunctionNodeRandomValue','Azimuth and wind lean',630,y-270);rot.data_type='FLOAT_VECTOR'
        put(rot,'Min',(-.095,-.095,0));put(rot,'Max',(.095,.095,tau));put(rot,'Seed',seed+5)
        put(inst,'Rotation',sock(rot.outputs,'Value') if i<2 else dis.outputs['Rotation'])
        put(join,'Geometry',inst.outputs['Instances'])
    host.modifiers.new('Exclusion fields and instance distribution','NODES').node_group=g
    return host
