"""Birchfold stage 3. shade(land, water, DATA) only assigns materials and two point attributes."""
import json
import math
from pathlib import Path

import bpy
import numpy as np


LAND = 'Birchfold • Terrain | early fall v2'
WATER = 'Birchfold • Stream | runoff v2'
MASKS = ('road_mask', 'stream_bed_mask', 'stream_bank_mask', 'farmland_mask', 'blight_mask')
GOLD, PLUM, MAUVE = 'd3bd86', '52264f', '855180'
CLEAR, INK, SILT = '437e80', '281b30', '827985'


def rgb(hex_value):
    values = np.frombuffer(bytes.fromhex(hex_value), np.uint8) / 255.
    return (*np.where(values <= .04045, values/12.92, ((values+.055)/1.055)**2.4), 1.)


class Graph:
    """Small shader-socket vocabulary; layout follows the actual upstream links."""
    def __init__(self, tree):
        self.t = tree

    def node(self, kind, label='', **props):
        n = self.t.nodes.new(kind if kind.startswith('Node') else 'ShaderNode'+kind)
        if label:
            n.label = n.name = label
        for key, value in props.items():
            setattr(n, key, value)
        return n

    def put(self, value, socket):
        if isinstance(value, bpy.types.NodeSocket):
            self.t.links.new(value, socket)
        else:
            socket.default_value = rgb(value) if isinstance(value, str) else value

    def fn(self, kind, op, args, label=''):
        n = self.node(kind, label, operation=op)
        for s, v in zip(n.inputs, args): self.put(v, s)
        return n.outputs['Value'] if kind == 'VectorMath' and op in ('DOT_PRODUCT', 'DISTANCE') else n.outputs[0]

    def m(self, op, a, b=None, c=None, label=''):
        return self.fn('Math', op, [v for v in (a,b,c) if v is not None], label)

    def v(self, op, *args, label=''):
        return self.fn('VectorMath', op, args, label)

    def noise(self, vec, scale, detail, label, distortion=0):
        n = self.node('TexNoise', label)
        for key, value in [('Vector',vec),('Scale',scale),('Detail',detail),('Distortion',distortion)]: self.put(value,n.inputs[key])
        return n.outputs['Factor']

    def rng(self, value, a, b, lo=0., hi=1., label=''):
        n = self.node('MapRange', label, interpolation_type='SMOOTHSTEP', clamp=True)
        for s, v in zip(n.inputs, (value,a,b,lo,hi)): self.put(v,s)
        return n.outputs[0]

    def mix(self, weight, a, b, color=False, label=''):
        n = self.node('Mix', label, data_type='RGBA' if color else 'FLOAT')
        self.put(weight,n.inputs[0]); i = 6 if color else 2
        self.put(a,n.inputs[i]); self.put(b,n.inputs[i+1]); return n.outputs[2 if color else 0]

    def ramp(self, factor, stops, label):
        n = self.node('ValToRGB', label); self.put(factor,n.inputs[0]); r = n.color_ramp
        for i,(pos,color) in enumerate(stops):
            e = r.elements[i] if i < 2 else r.elements.new(pos)
            e.position=pos; e.color=rgb(color)
        return n.outputs[0]

    def parts(self, vector):
        n = self.node('SeparateXYZ'); self.put(vector,n.inputs[0]); return n.outputs

    def attr(self, name):
        return self.node('Attribute', name, attribute_name=name).outputs['Factor']

    def bump(self, height, distance, strength, label):
        n = self.node('Bump', label)
        self.put(height,n.inputs['Height']); self.put(distance,n.inputs['Distance']); self.put(strength,n.inputs['Strength'])
        return n.outputs[0]

    def layout(self, root):
        depth = {}
        def walk(n, d):
            if depth.get(n,-1) >= d: return
            depth[n] = d
            for s in n.inputs:
                for link in s.links: walk(link.from_node,d+1)
        walk(root,0); rows={}
        for n,d in depth.items():
            y=rows.get(d,0); n.location=(-245*d,y); n.width=200
            rows[d]=y-(360 if n.type in ('TEX_NOISE','VALTORGB','TEX_IMAGE','TEX_VORONOI','BSDF_PRINCIPLED') else 235)


def material(name, swatch):
    mat = bpy.data.materials.new(name); mat.diffuse_color=rgb(swatch)
    return mat,Graph(mat.node_tree),mat.node_tree.nodes['Principled BSDF']


def point_coords(mesh, survey):
    p=np.empty((len(mesh.vertices),3),np.float32); mesh.vertices.foreach_get('co',p.ravel()); xy=p[:,:2]
    order=xy[:,0].argsort(); xs=xy[order,0]
    def box(lo,hi):
        a,b=np.searchsorted(xs,[lo[0],hi[0]],side='left'); sub=order[a:b]
        return sub[(xy[sub,1]>=lo[1]) & (xy[sub,1]<=hi[1])]
    def d2(q,a,b):
        d=b-a; t=np.clip(((q-a)*d).sum(axis=1)/max(float(d@d),1e-12),0,1)
        return ((q-a-t[:,None]*d)**2).sum(axis=1)
    dist=np.full(len(p),49.,np.float32); side=np.ones(len(p),np.float32); normal=np.zeros_like(p)
    for key in ('walklow','walkhigh','walkspur'):
        pts=np.asarray(survey['paths'][key])
        for a,b in zip(pts,pts[1:]):
            ids=box(np.minimum(a,b)-7,np.maximum(a,b)+7); dd=d2(xy[ids],a,b); closer=dd<dist[ids]
            take=ids[closer]; d=b-a; dist[take]=dd[closer]
            normal[take,:2]=np.array([-d[1],d[0]])/np.linalg.norm(d)
            side[take]=np.sign(d[0]*(xy[take,1]-a[1])-d[1]*(xy[take,0]-a[0]))
    attr=mesh.attributes.get('CartwayNormalXY') or mesh.attributes.new('CartwayNormalXY','FLOAT_VECTOR','POINT')
    attr.data.foreach_set('vector',normal.ravel())
    # The mask feathers beyond the polygon. Extend row bearings to the nearest field, not its box.
    cross=np.zeros(len(p),np.float32); nearest=np.full(len(p),np.inf,np.float32)
    for poly in survey['farmlands']:
        poly=np.asarray(poly); center=poly.mean(axis=0)
        ids=box(poly.min(axis=0)-6,poly.max(axis=0)+6); q=xy[ids]
        inside=np.zeros(len(ids),bool); edge=np.full(len(ids),np.inf)
        for a,b in zip(poly,np.roll(poly,-1,axis=0)):
            edge=np.minimum(edge,d2(q,a,b))
            if a[1]!=b[1]: inside ^= ((a[1]>q[:,1])!=(b[1]>q[:,1])) & (q[:,0]<(b[0]-a[0])*(q[:,1]-a[1])/(b[1]-a[1])+a[0])
        edge[inside]=0; keep=edge<nearest[ids]; take=ids[keep]
        short_axis=np.linalg.eigh((poly-center).T@(poly-center))[1][:,0]
        cross[take]=(xy[take]-center)@short_axis; nearest[take]=edge[keep]
    for name,values in [('CartwayOffset_m',side*np.sqrt(dist)),('StubbleCross_m',cross)]:
        attr=mesh.attributes.get(name) or mesh.attributes.new(name,'FLOAT','POINT')
        if attr.data_type!='FLOAT' or attr.domain!='POINT': raise ValueError('Incompatible terrain attribute: '+name)
        attr.data.foreach_set('value',np.asarray(values,'f'))


def layer(master,name,inputs,build):
    tree=bpy.data.node_groups.new('Birchfold • '+name,'ShaderNodeTree'); g=Graph(tree)
    for k,v in inputs.items():
        tree.interface.new_socket(name=k,in_out='INPUT',socket_type='NodeSocketVector' if v.type=='VECTOR' else 'NodeSocketFloat')
    for k,typ in [('Albedo','Color'),('Roughness','Float'),('Relief (m)','Float')]:
        tree.interface.new_socket(name=k,in_out='OUTPUT',socket_type='NodeSocket'+typ)
    data=g.node('NodeGroupInput'); out=g.node('NodeGroupOutput'); values=build(g,*(data.outputs[k] for k in inputs))
    for i,v in enumerate(values): g.put(v,out.inputs[i])
    g.layout(out); node=master.node('Group',name,node_tree=tree)
    for k,v in inputs.items(): master.put(v,node.inputs[k])
    return tuple(node.outputs)


def meadow(g,p,macro,patch,grain):
    cool=g.rng(g.v('DOT_PRODUCT',p,(.42,.87,0)),74,405,0,.84,'SW straw → NE moss')
    palette=g.mix(.27,macro,patch)
    dry=g.ramp(palette,[(.23,'525e40'),(.48,'74824c'),(.69,'989b61'),(.82,'a9a36e')],'Worn turf, oat grass, seed heads')
    moss=g.ramp(palette,[(.25,'333e36'),(.47,'536548'),(.68,'828756')],'Sphagnum and sage')
    base=g.mix(cool,dry,moss,True)
    blades=g.noise(g.v('MULTIPLY',p,(25,7,9)),1,1.5,'Fine broken grass blades',.34)
    tuft=g.rng(g.mix(.26,blades,grain),.48,.67,0,.28,'Dry fibrils')
    return g.mix(tuft,base,'b7aa74',True),g.rng(patch,.25,.77,.76,.94),g.m('MULTIPLY_ADD',blades,.032,g.m('MULTIPLY',patch,.065))


def stubble(g,p,cross,patch,grain):
    drift=g.noise(p,.105,2,'Wandering drill widths'); across=g.m('MULTIPLY_ADD',drift,1.06,cross)
    def row(period): return g.m('SINE',g.m('MULTIPLY',across,math.tau/period))
    furrow=g.rng(row(1.78),-.9,.65,.10,.76,'Cut swaths · 1.78 m')
    tips=g.rng(g.m('MULTIPLY_ADD',row(.29),.15,grain),.49,.70,0,.45,'Short broken stalks · 29 cm drills')
    laid=g.noise(g.v('MULTIPLY',p,(.062,.17,.11)),1,2,'Interrupted windrows and lodged patches'); intact=g.rng(laid,.31,.64,.16,.66)
    wash=g.mix(.32,g.mix(intact,.52,furrow),patch); dry=g.ramp(wash,[(.18,'a78d58'),(.42,'c0a36c'),(.61,GOLD),(.83,'deca94')],'Harvest gold • #d3bd86')
    return g.mix(tips,dry,'dfcb92',True),g.rng(grain,.25,.73,.76,.94),g.m('MULTIPLY_ADD',g.m('MULTIPLY',intact,furrow),.060,g.m('MULTIPLY',tips,.04))


def shingle(g,p):
    n=g.node('TexVoronoi','Water-rounded cobbles · 5–17 cm'); g.put(p,n.inputs['Vector']); n.inputs['Scale'].default_value=6.2
    pebble=g.rng(n.outputs['Distance'],.17,.53,1,0,'Variable 3D sections through gravel')
    mineral=g.ramp(n.outputs['Color'],[(.16,'5c5b55'),(.46,'77736b'),(.74,'a19b8e')],'Granite, flint and feldspar')
    return pebble,mineral


def cartway(g,p,offset,patch,grain):
    wobble=g.m('MULTIPLY_ADD',patch,.14,-.07); lane=g.m('ABSOLUTE',g.m('ADD',offset,wobble)); d=g.m('ABSOLUTE',g.m('SUBTRACT',lane,.68))
    rut=g.rng(d,.08,.26,1,0,'Wheel wear • 1.36 m gauge')
    rut=g.m('MULTIPLY',rut,g.rng(g.noise(p,.29,2,'Interrupted traffic wear'),.27,.62,.28,.98))
    mud=g.ramp(g.mix(.29,patch,grain),[(.2,'796247'),(.50,'a68965'),(.80,'bca585')],'Dust, ochre fines and tamped silt')
    peb,mineral=shingle(g,p); stone=g.m('MULTIPLY',peb,g.mix(rut,.62,.22))
    albedo=g.mix(stone,g.mix(rut,mud,'76634c',True),mineral,True)
    return albedo,g.mix(rut,g.rng(grain,.3,.72,.67,.9),.49),g.m('MULTIPLY_ADD',rut,-.05,g.m('MULTIPLY',stone,.065))


def wet(g,p,bed,blight,patch,grain):
    peb,mineral=shingle(g,p); cobbles=g.m('MULTIPLY',peb,g.mix(bed,.9,.45))
    mud=g.ramp(g.mix(.32,patch,grain),[(.24,'403c34'),(.49,'5c5243'),(.78,'776a53')],'Wet alluvium')
    mud=g.mix(g.m('MULTIPLY',blight,.73),mud,'4a3549',True)
    return g.mix(cobbles,mud,mineral,True),g.mix(cobbles,g.mix(bed,.31,.21),.24),g.m('MULTIPLY_ADD',cobbles,.078,g.m('MULTIPLY',grain,.008))


def bedding(g,p,blight,patch,grain):
    datum=g.v('DOT_PRODUCT',p,(.095,-.18,1.),label='Tilted geological datum • world Z')
    phase=g.m('MULTIPLY_ADD',g.noise(p,.34,2,'Fold and fault displacement'),.59,datum)
    wave=g.m('SINE',g.m('MULTIPLY',phase,math.tau/.79)); seam=g.rng(wave,-1,-.58,1,0,'Recessed shale parting')
    lamina=g.noise(g.v('MULTIPLY',p,(1.,1.,2.0)),3.1,2,'Thin bands of silt and mica')
    fracture=g.noise(p,2.75,3,'Broken rock grain • 3D',.36)
    texture=g.rng(g.mix(.24,fracture,g.mix(.46,lamina,grain)),.23,.77)
    beds=g.ramp(texture,[(.13,'4a4b4e'),(.46,'656b69'),(.74,'83837d'),(.91,'97948b')],'Stratified greywacke')
    base=g.mix(g.m('MULTIPLY',blight,.39),beds,'74556e',True)
    warp=g.node('TexNoise','Joint offsets'); g.put(p,warp.inputs[0]); warp.inputs['Scale'].default_value=1.15; warp.inputs['Detail'].default_value=1.7
    joints=g.v('MULTIPLY_ADD',warp.outputs['Color'],(.32,.27,.36),p)
    cracks=g.node('TexVoronoi','Fractured plates',feature='DISTANCE_TO_EDGE'); g.put(joints,cracks.inputs['Vector']); cracks.inputs['Scale'].default_value=.76
    joint=g.rng(cracks.outputs['Distance'],.003,.026,.56,0); broken=g.rng(patch,.34,.62,.08,.85)
    parting=g.m('MULTIPLY',g.m('MAXIMUM',g.m('MULTIPLY',seam,.70),joint),broken)
    return g.mix(parting,base,'49434a',True),g.rng(fracture,.26,.73,.55,.87),g.m('MULTIPLY_ADD',parting,-.045,g.m('MULTIPLY_ADD',fracture,.049,g.m('MULTIPLY',lamina,.019)))


def litter(g,p,macro,patch,grain):
    # Isotropic clods carry the colour and bump on vertical faces; only sparse litter flecks are directional.
    clods=g.noise(p,3.8,2.5,'Peat aggregates • 3D',.38);tone=g.rng(g.mix(.33,clods,g.mix(.26,patch,macro)),.28,.72)
    peat=g.ramp(tone,[(.10,'352933'),(.40,PLUM),(.66,MAUVE),(.90,'82665f')],'Humus • #52264f → #855180')
    flake=g.noise(g.v('MULTIPLY',p,(17,11,14)),1,1.4,'Broken forest litter');flecks=g.rng(g.mix(.30,flake,grain),.55,.70,0,.39)
    return g.mix(flecks,peat,'937a76',True),g.rng(clods,.24,.78,.62,.90),g.m('MULTIPLY_ADD',clods,.071,g.m('MULTIPLY',grain,.018))


def edge_warp(g,p,uv):
    noise=g.node('TexNoise','Meander in metres');g.put(p,noise.inputs['Vector']);noise.inputs['Scale'].default_value=.071;noise.inputs['Detail'].default_value=.8;noise.inputs['Distortion'].default_value=.14
    channels=g.parts(noise.outputs['Color']);offset=g.node('CombineXYZ','XY offset • metres')
    for axis,label in [('X','East'),('Y','North')]:
        g.put(g.rng(channels[axis],.32,.68,-2.5,2.5,label+' offset ±2.5 m'),offset.inputs[axis])
    field=offset.outputs[0]
    grit=g.noise(p,.95,1.2,'Fine road shoulder wear');distance=g.rng(grit,.32,.68,-.30,.30,'Road shoulder ±0.30 m')
    normal=g.node('Attribute','Surveyed road normal',attribute_name='CartwayNormalXY').outputs['Vector']
    road=g.v('MULTIPLY',normal,distance)
    return {name:g.v('ADD',uv,g.v('MULTIPLY',metres,(1/500,1/325,0)),label=name+' • warped MapUV')
            for name,metres in [('farmland_mask',field),('road_mask',road)]}


def maps(g,data,uv,warped):
    loaded={}; by_size={}
    for name in MASKS:
        image=bpy.data.images.load(str(data/(name+'.png')),check_existing=False)
        size=tuple(image.size); want=(1024,666) if name=='blight_mask' else (2048,1332)
        if size!=want: raise ValueError(f'{name}: {size}, expected {want}')
        image.colorspace_settings.name='Non-Color'; image.pack(); image.filepath='//../01_data/'+name+'.png'
        coords=warped.get(name,uv);key=(size,coords)
        if key not in by_size:
            w,h=size; by_size[key]=g.v('MULTIPLY_ADD',coords,((w-1)/w,(h-1)/h,1),(.5/w,.5/h,0),label=f'Texel centres • {w} × {h}')
        tex=g.node('TexImage',name,image=image,extension='EXTEND',interpolation='Linear'); g.put(by_size[key],tex.inputs['Vector']); loaded[name]=tex.outputs['Color']
    return (loaded[k] for k in MASKS)


def terrain(data,site):
    mat,g,bs=material(LAND,'84824e');p=g.node('TexCoord','Terrain object • XYZ metres').outputs['Object'];nz=g.parts(g.node('NewGeometry').outputs['Normal'])['Z']
    uv=g.node('UVMap','MapUV • geographic weights',uv_map='MapUV').outputs['UV']
    road,bed,bank,farm,blight=maps(g,data,uv,edge_warp(g,p,uv))
    macro=g.noise(p,.047,3.0,'Landscape variation • 21 m'); patch=g.noise(p,.72,2.5,'Mottled soil • 1.4 m'); grain=g.noise(p,15.,1.6,'Mineral and fibre grain • 7 cm')
    inputs=dict(Position=p,Macro=macro,Patch=patch,Grain=grain)
    base=layer(g,'01 Meadow',inputs,meadow)
    def lay(weight,name,inputs,func):
        nonlocal base
        over=layer(g,name,inputs,func)
        base=tuple(g.mix(weight,a,b,i==0,label=name+' • '+('albedo','roughness','relief')[i]) for i,(a,b) in enumerate(zip(base,over)))
    stain=g.rng(g.m('MULTIPLY',blight,g.rng(g.mix(.45,macro,patch),.26,.72,.58,1.42)),.045,.86,label='Localized and feathered blight')
    lay(stain,'06 Blight litter',inputs,litter)
    verge=g.rng(g.m('MULTIPLY',farm,g.rng(patch,.29,.71,.70,1.12)),.035,.82,label='Grass tufts through the furrow ends')
    lay(verge,'02 Stubble',dict(Position=p,Cross=g.attr('StubbleCross_m'),Patch=patch,Grain=grain),stubble)
    # Break up the apron within its distance envelope; the darker bed remains continuous under the water.
    shore=g.rng(g.m('MULTIPLY',bank,g.rng(patch,.22,.72,.82,1.15)),.10,.78,label='Wet bank / apron')
    lay(shore,'04 Wet shingle',dict(Position=p,Bed=bed,Blight=stain,Patch=patch,Grain=grain),wet)
    slope=g.rng(nz,.946,.775,label='Normal.Z • slope outcrop')
    xy=g.v('MULTIPLY',p,(1.,1.37,0.)); radius=g.v('DISTANCE',xy,(site[0],site[1]*1.37,0.))
    rift=g.m('MULTIPLY',g.rng(radius,23,5,label='05 • exposed rift ledges'),g.rng(patch,.25,.74,.47,.97))
    footing=g.rng(nz,.64,.93,label='Loose material rests on slope, not cliff')
    rock=g.m('MAXIMUM',g.m('SUBTRACT',1.,footing),g.m('MAXIMUM',g.m('MULTIPLY',slope,g.rng(macro,.28,.73,.40,.95)),rift))
    lay(rock,'05 Bedding',dict(Position=p,Blight=stain,Patch=patch,Grain=grain),bedding)
    wear=g.rng(g.m('MULTIPLY',road,g.rng(patch,.26,.71,.90,1.12)),.20,.76,label='Grass / worn road shoulders')
    dry_footing=g.m('MULTIPLY',footing,g.rng(bed,.58,.94,1,0,label='Road ends at wet bed'))
    # Roughen only the painted shoulder; the wheel gauge follows the surveyed centreline.
    lay(g.m('MULTIPLY',wear,dry_footing),'03 Cartway',dict(Position=p,Offset=g.attr('CartwayOffset_m'),Patch=patch,Grain=grain),cartway)
    for key,v in zip(('Base Color','Roughness','Normal'),(*base[:2],g.bump(base[2],1.,.65,'Relief in metres'))): g.put(v,bs.inputs[key])
    g.layout(g.t.nodes['Material Output']); return mat


def stream():
    mat,g,bs=material(WATER,SILT); uv=g.node('UVMap','Flow • V is surveyed distance',uv_map='Flow').outputs[0]; u,v,_=g.parts(uv)
    dye=g.noise(g.v('MULTIPLY',uv,(5.1,.39,0)),1.0,2.4,'Advected dye filaments',.41)
    edge=g.rng(g.m('ABSOLUTE',g.m('MULTIPLY_ADD',u,2,-1)),.51,1,label='Translucent shallows')
    flow_weight=g.attr('BlightFlow'); mid=g.m('MULTIPLY',flow_weight,g.m('SUBTRACT',1.,flow_weight))
    # Perturb only intermediate concentrations: the surveyed clear/peak endpoints remain exact.
    plume=g.m('MULTIPLY_ADD',dye,3.8,-1.9); plume=g.m('MULTIPLY_ADD',edge,-.49,plume)
    b=g.rng(g.m('MULTIPLY_ADD',mid,plume,flow_weight),.10,.96); tail=g.rng(v,8,59,label='Grey-purple carrier below the source')
    seep=g.mix(g.rng(dye,.28,.72,0,.26),CLEAR,'798e7c',True,'Submerged stone showing through')
    water=g.mix(tail,seep,SILT,True,'Clear seep → sediment tail')
    ink=g.mix(g.rng(dye,.26,.75,.16,.63),INK,'71324d',True,'Deep plum suspension')
    water=g.mix(b,water,ink,True,'Dissolved blight • purple-black')
    # Only the ripples drift; the surveyed plume stays put.
    scroll=g.node('VectorMath','Downstream drift • 0.013 m/frame',operation='ADD'); g.put(uv,scroll.inputs[0]); scroll.inputs[1].driver_add('default_value',1).driver.expression='-frame * 0.013'
    moving=scroll.outputs[0]; oblique=g.v('ADD',moving,g.v('MULTIPLY',u,(0,2.8,0)))
    facets=g.noise(g.v('MULTIPLY',oblique,(3.8,1.9,0)),1.,1.25,'Deflected riffles',.46)
    wave=g.noise(g.v('MULTIPLY',moving,(9.5,2.2,0)),1.,1.35,'Broken capillary riffles',.31)
    g.put(water,bs.inputs['Base Color']); g.put(g.rng(facets,.24,.77,.055,.115),bs.inputs['Roughness'])
    normal=g.bump(g.mix(.23,facets,wave),.17,.80,'Water • sky-reflecting facets')
    g.put(normal,bs.inputs['Normal']); g.put(normal,bs.inputs['Coat Normal'])
    bs.inputs['Coat Weight'].default_value=.42; bs.inputs['Coat Roughness'].default_value=.065; bs.inputs['Coat IOR'].default_value=1.333
    bs.inputs['IOR'].default_value=1.333; trans=g.mix(b,g.mix(tail,.59,.24),.08,label='Clear head / turbid reach')
    trans=g.m('MULTIPLY_ADD',edge,.13,trans); g.put(trans,bs.inputs['Transmission Weight'])
    # A single open water sheet must reveal the actual streambed even when screen-space refraction misses it.
    g.put(g.m('MULTIPLY_ADD',trans,-.76,1.,label='Optical cover over actual bed'),bs.inputs['Alpha'])
    mat.surface_render_method='BLENDED'; mat.thickness_mode='SLAB'; g.t.nodes['Material Output'].inputs['Thickness'].default_value=.10
    g.layout(g.t.nodes['Material Output']); return mat


def check_surface(land_mat,water_mat):
    """Test the live graphs, not just file presence or the number of labeled nodes."""
    for mat in (land_mat,water_mat):
        t=mat.node_tree; bs=t.nodes['Principled BSDF']; out=t.nodes['Material Output']
        assert out.inputs['Surface'].links[0].from_node==bs
        assert all(bs.inputs[s].is_linked for s in ('Base Color','Roughness','Normal'))
        assert bs.inputs['Normal'].links[0].from_node.type=='BUMP'
    t=land_mat.node_tree
    for name in MASKS:
        n=t.nodes[name]; size=tuple(n.image.size)
        assert n.outputs['Color'].is_linked and n.inputs['Vector'].is_linked and n.image.packed_file and n.image.colorspace_settings.name=='Non-Color'
        assert size==((1024,666) if name=='blight_mask' else (2048,1332))
    groups=[n for n in t.nodes if n.type=='GROUP']; assert len(groups)==6
    assert all(all(s.is_linked for s in n.outputs) for n in groups)
    gold=t.nodes['02 Stubble'].node_tree.nodes['Harvest gold • #d3bd86'].color_ramp.elements[2].color
    plum=t.nodes['06 Blight litter'].node_tree.nodes['Humus • #52264f → #855180'].color_ramp.elements[1].color
    w=water_mat.node_tree.nodes; clear=w['Submerged stone showing through'].inputs[6].default_value
    ink=w['Deep plum suspension'].inputs[6].default_value; silt=w['Clear seep → sediment tail'].inputs[7].default_value
    assert np.allclose(gold,rgb(GOLD)) and np.allclose(plum,rgb(PLUM)) and gold[0]>gold[1]>gold[2] and plum[0]>plum[1]<plum[2]
    assert clear[1]>clear[0]*2 and ink[1]<ink[2] and silt[2]>silt[1] and sum(ink[:3])*3<sum(silt[:3])
    rough=w['Principled BSDF'].inputs['Roughness'].links[0].from_node
    assert np.allclose([rough.inputs[k].default_value for k in ('To Min','To Max')],[.055,.115]) and w['Principled BSDF'].inputs['Transmission Weight'].is_linked


def materials(data):
    site=next(s['xy'] for s in json.loads((data/'placements.json').read_text(encoding='utf8'))['sites'] if s['id']=='05')
    mats=terrain(data,site),stream(); check_surface(*mats); return mats


def shade(land,water,DATA):
    """Changed meshes belong to the caller. No scene setup, file save, or render side effects."""
    data=Path(DATA).resolve(); mesh=water.data; b=mesh.attributes.get('BlightFlow')
    if not land.data.uv_layers.get('MapUV') or not mesh.uv_layers.get('Flow') or not b or (b.data_type,b.domain)!=('FLOAT','POINT'):
        raise ValueError('Expected terrain MapUV and water Flow UV + POINT FLOAT BlightFlow')
    mats=materials(data)
    point_coords(land.data,json.loads((data/'roads_water.json').read_text(encoding='utf8')))
    for obj,mat in zip((land,water),mats):
        old=[slot.name for slot in obj.material_slots];obj.data.materials.clear();obj.data.materials.append(mat)
        obj.material_slots[0].link='DATA';obj.data.polygons.foreach_set('material_index',np.zeros(len(obj.data.polygons),np.int32))
        assert len(obj.material_slots)==1 and obj.material_slots[0].material==obj.data.materials[0]==mat
        print(f'[bind] {obj.name}: cleared {old}; materials[0] = {mat.name} ({len(obj.data.polygons)} faces)',flush=True)
    return mats


if __name__=='__main__':
    materials(Path(__file__).resolve().parents[1]/'01_data')
    print('PASS • six PBR layers, five packed Non-Color masks, calibrated palette and water sockets')
