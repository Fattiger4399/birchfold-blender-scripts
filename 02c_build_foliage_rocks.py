"""Birchfold understory and streambed. Local coordinates are in metres; Blender 5.2.5 LTS."""
import sys
from math import cos, pi, sin, tau
from pathlib import Path
from random import Random

import bpy
from mathutils import Vector


UP = Vector((0, 0, 1))
NAMES = ('Asset_Fern_Cluster', 'Asset_Forest_Grass', 'Asset_Hemostasis_Herb', 'Asset_Curled_Sedge',
         'Asset_Wet_Boulder_A', 'Asset_Wet_Boulder_B', 'Asset_Stream_Pebbles')


def axis(a):
    return Vector((cos(a), sin(a), 0))


def rgba(hexcode):
    return tuple(int(hexcode[i:i+2], 16) / 255 for i in (0, 2, 4)) + (1.,)


def linear(code):
    return tuple(s/12.92 if s <= .04045 else ((s+.055)/1.055)**2.4 for s in rgba(code)[:3]) + (1.,)


class Geometry:
    def __init__(self, name, *materials):
        self.name, self.materials = name, materials
        self.points, self.faces, self.colors, self.slots = [], [], [], []
        self.slot = 0

    def v(self, point, color=None):
        self.points.append(tuple(point))
        if color is not None:
            self.colors.append(color)
        return len(self.points)-1

    def f(self, *indices):
        self.faces.append(indices)
        self.slots.append(self.slot)

    def finish(self, smooth=False):
        data = bpy.data.meshes.new(self.name)
        dz = min(p[2] for p in self.points)
        data.from_pydata([(x,y,z-dz) for x,y,z in self.points], [], self.faces)
        for mat in self.materials:
            data.materials.append(mat)
        data.polygons.foreach_set('material_index', self.slots)
        if smooth:
            data.polygons.foreach_set('use_smooth', [True]*len(self.faces))
        if self.colors:
            assert len(self.colors) == len(self.points)
            attr = data.color_attributes.new(name='Pigment', type='BYTE_COLOR', domain='POINT')
            for elt, col in zip(attr.data, self.colors):
                elt.color_srgb = rgba(col)
        data.update()
        return data

    def bridge(self, a, b, wrap=False):
        for i in range(len(a) if wrap else len(a)-1):
            j = (i+1) % len(a)
            self.f(a[i], a[j], b[j], b[i])

    def stalk(self, path, radii, color):
        side = (path[-1]-path[0]).cross(UP)
        if side.length < .001:
            side = axis(0)
        side.normalize()
        rows = []
        for i, (p, r) in enumerate(zip(path, radii)):
            tangent = (path[min(i+1,len(path)-1)]-path[max(i-1,0)]).normalized()
            along = tangent.cross(side).normalized()
            rows.append([self.v(p+r*(side*cos(a)+along*sin(a)), color) for a in (0,tau/3,2*tau/3)])
        self.f(*reversed(rows[0]))
        for a,b in zip(rows,rows[1:]):
            self.bridge(a,b,True)
        self.f(*rows[-1])

    def lance(self, root, tip, across, rise, colors):
        middle = root.lerp(tip,.44)
        rim = [self.v(root,colors[0]), self.v(middle-across,colors[1]), self.v(tip,colors[2]), self.v(middle+across,colors[1])]
        spine = self.v(middle+rise,colors[2])
        for i,p in enumerate(rim):
            self.f(p,rim[(i+1)%4],spine)


def leaf_stock(name, swatch, rough):
    key = 'BF · '+name
    mat = bpy.data.materials.get(key)
    if mat is not None:
        return mat
    mat = bpy.data.materials.new(key)
    mat.diffuse_color = linear(swatch)
    tree = mat.node_tree
    pigment = tree.nodes.new('ShaderNodeVertexColor'); pigment.layer_name = 'Pigment'; pigment.location=(-650,180)
    uv = tree.nodes.new('ShaderNodeTexCoord'); uv.location=(-870,-140)
    grain = tree.nodes.new('ShaderNodeTexNoise'); grain.location=(-630,-110)
    grain.inputs['Scale'].default_value=260.; grain.inputs['Detail'].default_value=2.
    tree.links.new(uv.outputs['Object'],grain.inputs['Vector'])
    tint = tree.nodes.new('ShaderNodeMixRGB'); tint.location=(-350,190); tint.blend_type='MULTIPLY'; tint.inputs[0].default_value=.23
    tree.links.new(pigment.outputs['Color'],tint.inputs[1]); tree.links.new(grain.outputs[0],tint.inputs[2])
    bump = tree.nodes.new('ShaderNodeBump'); bump.location=(-340,-100); bump.inputs['Strength'].default_value=.15; bump.inputs['Distance'].default_value=.00032
    tree.links.new(grain.outputs[0],bump.inputs['Height'])
    bs = tree.nodes.get('Principled BSDF'); bs.inputs['Roughness'].default_value=rough; bs.inputs['IOR'].default_value=1.35; bs.inputs['Sheen Weight'].default_value=.025
    tree.links.new(bump.outputs[0],bs.inputs['Normal']); tree.links.new(tint.outputs[0],bs.inputs['Base Color'])
    return mat


def fern():
    g = Geometry(NAMES[0], leaf_stock('Bracken · divided pinnae','618757',.51)); rng=Random(4715)
    for j in range(7):
        a=j*2.39996+rng.uniform(-.21,.21); u,v=axis(a),axis(a+pi/2)
        reach = rng.uniform(.31,.47)*(1 if j<5 else .64)
        h = rng.uniform(.23,.37)*(1 if j<5 else 1.22)
        base = u*rng.uniform(.004,.022); sweep=rng.uniform(-.09,.09)
        def arch(t):
            return base+u*reach*(.16*t+.84*t*t)+v*sweep*t*t+UP*h*(2.40*t-1.63*t*t)
        steps=[i/7 for i in range(8)]
        g.stalk([arch(t) for t in steps], [.0039*(1-.86*t) for t in steps], '91a365')
        for i in range(8):
            t=.21+i*.096
            for handed in (-1,1):
                s=t+.012*(handed==1)
                p=arch(s); tang=(arch(s+.01)-p).normalized()
                span=reach*.34*(1-.65*(i/7)**1.2)*rng.uniform(.93,1.05)
                d=(handed*v+tang*(.44+.29*s)).normalized()
                end=p+d*span+UP*(.015-.035*s)
                w=UP.cross(d).normalized()*span*.27
                edge=rng.choice(('315a42','406b45','4c743e','3c663e'))
                g.lance(p,end,w,UP*span*.054,('264733',edge,'65854b'))
        t=arch(.93); tip=arch(1.)+(arch(1.)-t)*.26
        g.lance(t,tip,v*.008,UP*.003,('5a8050','668e54','9bad72'))
    return g.finish()


def grass():
    g=Geometry(NAMES[1],leaf_stock('Sward · blade and glume','7d884d',.56)); rng=Random(918)
    groups=[(-.075,.040,10),(.055,.006,8),(.105,.088,5),(-.126,-.058,5),(-.008,-.086,7)]
    for gx,gy,count in groups:
        for j in range(count):
            a=2.40*j+rng.uniform(-1,1); u,v=axis(a),axis(a+pi/2)
            p=Vector((gx+rng.uniform(-.022,.022),gy+rng.uniform(-.022,.022),0))
            h,lean=rng.uniform(.135,.36),rng.uniform(.065,.205); w=rng.uniform(.007,.015)
            blade=rng.choice(('72894f','637b49','a49e5a','849352','5a7651')); drift=rng.uniform(-.08,.08)
            rows=[]
            for t,ws in ((0,.5),(.30,1),(.67,.70)):
                c=p+u*lean*t**1.55+v*drift*t*t+UP*h*(1.58*t-.55*t*t)
                rows.append([g.v(c-v*w*ws,blade),g.v(c+u*w*ws*.44,'999f63'),g.v(c+v*w*ws,blade)])
            for r,s in zip(rows,rows[1:]): g.bridge(r,s)
            apex=g.v(p+u*lean+v*drift+UP*h,'baae75')
            for i in range(2): g.f(rows[-1][i],rows[-1][i+1],apex)
    for j in range(5):
        gx,gy,_=groups[j]; a=j*2.40+.62; u,v=axis(a),axis(a+pi/2); h=rng.uniform(.32,.48)
        def culm(t): return Vector((gx,gy,0))+u*.095*t*t+UP*h*t
        g.stalk([culm(t) for t in (0,.45,.76,1)], [.0029,.0024,.0016,.0006], '929652')
        for k in range(8):
            t=.72+k*.036; side=(-1)**k; scale=(1.05-.48*k/7)
            p=culm(t); end=p+(v*(.025*side)+UP*.047+u*.012)*scale
            g.lance(p,end,(u+v*.28*side)*.006*scale,v*(.0028*side),('827641','b19d5b','cbb678'))
    return g.finish()


def herb():
    g=Geometry(NAMES[2], leaf_stock('R2 · sawtooth lamina','284c37',.54), leaf_stock('R2 · corolla and pollen','c9e2df',.53))
    rng=Random(213)
    def toothed(base,a,reach,h,width,teeth):
        u,v=axis(a),axis(a+pi/2); drift=reach*rng.uniform(-.14,.14)
        def blade(t): return base+u*(reach*t)+v*(drift*t*t)+UP*(h*t+reach*.23*sin(pi*t))
        stem=g.v(base,'203b2b'); tip=g.v(blade(1),'33553b')
        ridges=[[g.v(blade(t)+UP*z*width, color) for t in (.18,.48,.79)]
                for z,color in ((.17,'355f43'),(-.10,'1c392b'))]
        for side in (-1,1):
            rim=[stem]+[g.v(blade(t)+side*v*width*w,'204831' if side<0 else '264c37') for t,w in teeth]+[tip]
            positions=[0]+[t for t,w in teeth]+[1]
            for underside,mids in enumerate(ridges):
                section=0
                for i,(t,t1) in enumerate(zip(positions,positions[1:])):
                    faces=[(rim[i],rim[i+1],mids[section])]
                    if section<2 and t<(.32,.68)[section]<=t1:
                        faces.append((rim[i+1],mids[section+1],mids[section])); section+=1
                    for face in faces:g.f(*(face if (side<0) != underside else reversed(face)))
    teeth=[(.15,.46),(.30,.89),(.31,.66),(.48,1.04),(.49,.78),(.68,.90),(.69,.60),(.84,.62),(.85,.39)]
    for j in range(7):
        a=j*2.40+rng.uniform(-.20,.20)
        toothed(axis(a)*.004+UP*.003,a,rng.uniform(.15,.203),.047 if j<5 else .106,rng.uniform(.029,.043),teeth)
    for j in range(3):
        a=.52+j*2.11; u,v=axis(a),axis(a+pi/2); h=(.275,.201,.226)[j]
        head=u*(.088 if j!=1 else .126)+UP*h
        shoulder=head*.72+v*.009
        g.slot=0; g.stalk([Vector((0,0,.008)), shoulder,head], [.0042,.0030,.0021], '54724c')
        toothed(shoulder*.79+UP*.002,a+.61,.061,.052,.014,teeth[1:-2])
        for k in range(3):
            rot=a+k*tau/3+.25; delta=axis(rot)*(.035+.007*k)
            p=head+delta+UP*(.009+.010*(k%2)); g.slot=0
            g.stalk([head,p], [.0019,.0013], '668155')
            g.slot=1
            # A tilted corolla opens to the sky, not towards a predetermined camera.
            normal=(UP+axis(rot)*.72).normalized(); first=normal.cross(v).normalized(); second=normal.cross(first)
            radius=(.030,.033,.029)[k]; gold=[]
            for n in range(5):
                theta=n*tau/5+rot; outward=first*cos(theta)+second*sin(theta); side=normal.cross(outward)
                st=p+outward*radius*.13; tail=p+outward*radius+normal*radius*.29
                skirt=[g.v(st,'668aa8'),g.v(tail-side*radius*.41,'afcbdb'),g.v(tail+outward*radius*.17,'e9ecdf'),g.v(tail+side*radius*.41,'c5dce6')]
                fold=g.v(st.lerp(tail,.60)-normal*.0009,'86afce')
                for b,idx in enumerate(skirt): g.f(idx,skirt[(b+1)%4],fold)
                gold.append(g.v(p+outward*radius*.34+normal*.003,'99702e'))
            crown=g.v(p+normal*.009,'e6b751')
            for n,b in enumerate(gold): g.f(b,gold[(n+1)%5],crown)
    return g.finish()


def sedge():
    g=Geometry(NAMES[3],leaf_stock('Seep sedge · rolled margins','7d8060',.46)); rng=Random(4104)
    # A rising basal fan flows into an open spiral; the dying distal half thins as it dries.
    for j in range(10):
        a=2.40*j+rng.uniform(-.23,.23); u,v=axis(a),axis(a+pi/2)
        adult=j<7; sx=rng.uniform(.65,1.18); sz=(.54,.73,.94,1.19,.63,1.01,.78,.72,.54,.89)[j]
        width=rng.uniform(.034,.049) if adult else .014; drift=rng.uniform(-.12,.12); origin=u*rng.uniform(.006,.036)
        span=rng.uniform(.8,1.17); turns=(4.75,3.55,4.35,5.12,2.75,4.22,3.06)[j%7]; radius=rng.uniform(.047,.084); twist=rng.uniform(-1.3,1.3)
        def mid(t):
            if not adult: return origin+u*(.030*t+.120*t*t)+v*drift*t*t+UP*(.39*t-.085*t*t)*sz
            if t<.50:
                k=t*2; x=.048*k+.098*k*k; z=.35*k-.093*k*k
            else:
                theta=(t-.5)*2*turns; start=.52
                x=.146+radius*(sin(start)-sin(start-theta)); z=.257+radius*(cos(start-theta)-cos(start))
            return origin+u*(x*sx*span)+UP*(z*sz)+v*(drift*t*t)
        stations=(0,.13,.28,.42,.50,.565,.63,.69,.75,.81,.87,.925,.968) if adult else (0,.24,.49,.71,.86)
        widths=(-1,-.66,0,.66,1) if adult else (-1,0,1); rows=[]
        for s in stations:
            c=mid(s); tangent=(mid(s+.002)-mid(max(0,s-.002))).normalized(); back=tangent.cross(v).normalized()
            roll=.48+1.87*sin(.72*pi*s); skew=.44*sin(5.2*s+j)+twist*s
            ws=(.37+.69*sin(min(1,s/.30)*pi/2))*(1-.94*s**1.43)
            k=min(6,int(s*7)); ridge=('425d43','54764b','668256','757c51','776a4c','744e4a','683747')[k]
            margin=('617a4a','788b55','879664','978a68','98796b','8d6268','7d4a58')[k]
            section=[]
            for w in widths:
                # A broad central web stays open while just its margins roll up, then inward.
                bend=roll*(1+.25*w)
                if abs(w)==1 and adult: y=w*(.66+.40*cos(bend)); n=.09+.46*sin(bend)
                else: y=w; n=.13*abs(w)
                section.append(g.v(c+width*ws*(v*(y*cos(skew)-n*sin(skew))+back*(y*sin(skew)+n*cos(skew))),margin if abs(w)==1 else ridge))
            rows.append(section)
        for r,s in zip(rows,rows[1:]): g.bridge(r,s)
        tip=g.v(mid(1),'53313f' if adult else '969160')
        for i in range(len(widths)-1):g.f(rows[-1][i],rows[-1][i+1],tip)
    data=g.finish(smooth=True); data.set_sharp_from_angle(angle=.70); return data


def mineral(name, rock, moss=False, gravel=False):
    key='BF · '+name
    mat=bpy.data.materials.get(key)
    if mat is not None: return mat
    mat=bpy.data.materials.new(key); mat.diffuse_color=linear(rock[1]); tree=mat.node_tree
    def node(kind,xy,label):
        n=tree.nodes.new('ShaderNode'+kind); n.label=label; n.location=xy; return n
    def feed(source,n,port):
        if isinstance(source,bpy.types.NodeSocket): tree.links.new(source,n.inputs[port])
        else: n.inputs[port].default_value=source
    def noise(xy,label,coords,scale,detail,warp=0):
        n=node('TexNoise',xy,label); feed(coords,n,'Vector'); feed(scale,n,'Scale'); feed(detail,n,'Detail'); feed(warp,n,'Distortion'); return n.outputs[0]
    def ramp(xy,label,source,stops):
        n=node('ValToRGB',xy,label); feed(source,n,0); r=n.color_ramp
        for i,(t,c) in enumerate(stops):
            e=r.elements[i] if i<2 else r.elements.new(t); e.position=t
            e.color=linear(c) if isinstance(c,str) else (c,c,c,1.)
        return n.outputs[0]
    def mix(xy,label,f,a,b):
        n=node('MixRGB',xy,label); feed(f,n,0); feed(a,n,1); feed(b,n,2); return n.outputs[0]
    def bump(xy,label,h,dist,strength,normal=None):
        n=node('Bump',xy,label); feed(h,n,'Height'); feed(dist,n,'Distance'); feed(strength,n,'Strength')
        if normal is not None: feed(normal,n,'Normal')
        return n.outputs[0]
    coords=node('TexCoord',(-1660,230),'Mineral coordinates / m').outputs['Object']
    stretch=node('VectorMath',(-1430,300),'Compressed bedding'); stretch.operation='MULTIPLY'; feed(coords,stretch,0); feed((1.7,2.4,7.5 if moss else 5.2),stretch,1)
    beds=noise((-1200,330),'Folded mineral seams',stretch.outputs[0],2.8 if moss else 6.4,3.4,.65)
    color=ramp((-960,390),'Matrix / pale seams',beds,[(.15,rock[0]),(.47,rock[1]),(.57,rock[0]),(.62,rock[2]),(.67,rock[1]),(.86,rock[2])])
    grain=noise((-1190,-335),'Pits and mineral grains',coords,95. if moss else 260.,2.3)
    rough=ramp((-945,-285),'Polished / exposed mineral',beds,[(.20,.17 if moss else .32),(.82,.41 if moss else .54)])
    normal=bump((-705,-420),'Microtopography',grain,.005 if moss else .0008,.29)
    if gravel:
        distort=node('TexNoise',(-2100,850),'Clast deformation'); feed(coords,distort,'Vector'); feed(5.5,distort,'Scale'); feed(2.,distort,'Detail')
        warp=node('VectorMath',(-1870,820),'Rounded clast variation'); warp.operation='SCALE'; feed(distort.outputs['Color'],warp,0); feed(.095,warp,'Scale')
        drift=node('VectorMath',(-1640,850),'Compacted bed'); drift.operation='ADD'; feed(coords,drift,0); feed(warp.outputs[0],drift,1)
        cell=node('TexVoronoi',(-1420,780),'Cemented gravel / clast shapes'); feed(drift.outputs[0],cell,'Vector'); feed(14.,cell,'Scale')
        inclusions=ramp((-1185,780),'Section through rounded clasts',cell.outputs['Distance'],[(.26,.77),(.42,.55),(.53,.0)])
        clast=ramp((-948,780),'Gravel mineral diversity',cell.outputs['Color'],[(.20,'595951'),(.45,'797b73'),(.65,'938b7a'),(.86,'566564')])
        color=mix((-615,566),'Water-worn aggregate',inclusions,color,clast)
        normal=bump((-486,-480),'Proud clasts',inclusions,.010,.42,normal)
    if moss:
        growth=noise((-1190,10),'Patch islands / drainage',coords,3.1,4.8,.32)
        geom=node('NewGeometry',(-1660,-700),'Slope and light reach'); slope=node('VectorMath',(-1420,-680),'Moist sky-facing ledges'); slope.operation='DOT_PRODUCT'
        feed(geom.outputs['Normal'],slope,0); feed((-.25,-.15,.957),slope,1)
        mask=node('Math',(-930,-60),'Aspect-weighted drainage'); mask.operation='MULTIPLY_ADD'; feed(slope.outputs['Value'],mask,0); feed(.24,mask,1); feed(growth,mask,2)
        islands=ramp((-662,18),'Broken moss boundaries',mask.outputs[0],[(.695,0.),(.780,1.)])
        tufts=noise((-1200,540),'Cushions and moss tips',coords,21.,3.5)
        pile=ramp((-644,239),'Shade / moss tips',tufts,[(.18,'364d36'),(.48,'62774d'),(.80,'959763')])
        color=mix((-365,380),'Rough moss on wet host',islands,color,pile)
        rough=mix((-350,85),'Velvet / water film',islands,rough,(.90,.90,.90,1.))
        normal=bump((-120,-198),'Moss cushion relief',islands,.019,.39,normal)
    bs=tree.nodes['Principled BSDF']; bs.location=(180,240); tree.nodes['Material Output'].location=(520,230)
    feed(color,bs,'Base Color'); feed(rough,bs,'Roughness'); feed(normal,bs,'Normal'); feed(1.46 if moss else 1.38,bs,'IOR'); return mat


def fractured():
    g=Geometry(NAMES[4],mineral('Wet gneiss · fractured ledges',('424a4e','606e70','959991'),True)); rng=Random(499)
    outline=[(-1,-.08),(-.89,-.48),(-.66,-.73),(-.30,-.85),(.12,-.80),(.45,-.71),(.76,-.53),(.96,-.24),
             (1.04,.02),(.89,.36),(.60,.60),(.19,.74),(-.20,.73),(-.59,.54),(-.88,.35)]
    rows=[]; crown=[rng.uniform(-.079,.079) for _ in outline]
    for k,(rad,z,dx,dy) in enumerate(((.73,0,0,0),(.96,.11,-.02,0),(1.,.31,0,0),(.92,.41,-.01,.015),
            (.96,.48,-.024,.024),(.82,.69,-.051,.067),(.64,.79,-.13,.09),(.30,.88,-.20,.16))):
        row=[]
        for j,(x,y) in enumerate(outline):
            broken=1+(.05*sin(j*1.7+k*.55)+rng.uniform(-.020,.020)) if k not in (0,7) else 1
            shelf=.5+.5*cos((j-3)*tau/len(outline))
            if k==3: broken+=.09-.13*shelf**4
            height=z*(1-.25*x+.06*y)+crown[j]*(.25+.75*z) if k else 0
            if 2<=k<=4: height+=.085*x-.05*y+.045*sin(j*.40)
            row.append(g.v((x*rad*broken+dx, y*rad*broken+dy, height)))
        rows.append(row)
    for a,b in zip(rows,rows[1:]): g.bridge(a,b,True)
    g.f(*reversed(rows[0])); cap=g.v((-.23,.16,.925))
    for i,pt in enumerate(rows[-1]): g.f(pt,rows[-1][(i+1)%len(outline)],cap)
    data=g.finish(smooth=True); data.set_sharp_from_angle(angle=.49); return data


def cobble(g, template, xy, size, angle, phase, worn):
    verts,faces=template; start=len(g.points); u,v=axis(angle),axis(angle+pi/2)
    shaped=[]
    for x,y,z in verts:
        surface=1+.062*sin(3.8*x+1.7*y+phase)*cos(3.3*z-2.4*y)+.032*sin(5.5*y-2.3*z+phase)
        # A shallow heel seats the water-worn stone without chopping its flanks off at the ground.
        rz=(max(z,-.72)+.07*min(0,z+.72))*size[2]
        if worn>1: rz-=size[2]*(.51*max(0,z-.52+.33*x)+.10*x*y)
        px=(x*(1-.10*z)+worn*.19*z)*size[0]*surface; py=(y+.055*x*z)*size[1]*surface
        shaped.append(u*px+v*py+UP*((rz+.075*size[2]*x)*surface))
    base=Vector((xy[0],xy[1],-min(p.z for p in shaped)))
    for p in shaped:g.v(base+p)
    for face in faces:g.f(*(start+i for i in face))


def geodesic(subdivisions):
    import bmesh
    b=bmesh.new()
    try:
        bmesh.ops.create_icosphere(b,subdivisions=subdivisions,radius=1)
        b.verts.index_update()
        return [tuple(v.co) for v in b.verts], [tuple(v.index for v in f.verts) for f in b.faces]
    finally:
        b.free()


def conglomerate():
    g=Geometry(NAMES[5],mineral('Wet tillite · clast and matrix',('4b4945','666862','8b8d80'),True,True))
    cobble(g,geodesic(3),(0,0),(.71,.58,.65),-.53,2.2,1.1)
    return g.finish(smooth=True)


def pebbles():
    g=Geometry(NAMES[6],mineral('Stream · chlorite',('485556','5c6c68','7d867a')),
               mineral('Stream · ochre quartzite',('655a4c','84755e','aa9478')),
               mineral('Stream · banded slate',('393e44','515e61','818b88')))
    template=geodesic(2)
    # Long stone axes share the current, with smaller lag gravel stranded behind the two big stones.
    bed=[(-.17,.067,.139,.100,.060,.10,0),(.065,.137,.105,.069,.051,-.23,1),(.230,.105,.070,.043,.031,.48,2),
         (.135,-.023,.094,.066,.039,.29,0),(-.066,-.074,.081,.059,.033,-.39,2),(-.223,-.090,.052,.034,.026,.62,1),
         (.007,.008,.042,.032,.021,-.43,1),(.267,-.002,.038,.028,.017,-.16,0),(.030,-.124,.029,.023,.015,.24,2)]
    for i,(x,y,l,w,h,a,g.slot) in enumerate(bed):
        cobble(g,template,(x,y),(l,w,h),a,i*1.9,.55)
    return g.finish(smooth=True)


entries=[(NAMES[0], 'Arched bracken rosette; opposing pinnae shorten towards each frond tip.', fern),
         (NAMES[1], 'Forest grass tussocks of mixed ages with nodding oatlike seed spikes.', grass),
         (NAMES[2], 'R2 medicinal herb: toothed dark rosette, pale blue-white petals and golden pollen.', herb),
         (NAMES[3], 'Station 04 seep indicator: involute blades hooked under, drying to prune-brown.', sedge),
         (NAMES[4], 'Low fractured gneiss ledge, wet bedding seams and moss on sheltered shelves.', fractured),
         (NAMES[5], 'Glacial stream boulder with exposed gravel clasts and discontinuous moss cushions.', conglomerate),
         (NAMES[6], 'Water-smoothed chlorite, quartzite and banded slate lag pebbles.', pebbles)]

if __name__ == '__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from nature_kit import make_library
    make_library('nature_foliage_rocks',entries)
