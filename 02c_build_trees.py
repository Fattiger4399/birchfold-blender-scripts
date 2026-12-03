"""Birchfold tree library. Each builder returns a single materialized mesh, in metres."""
from functools import partial
from math import cos, pi, sin, tau
from pathlib import Path
from random import Random
import sys

import bpy
import numpy as np
from mathutils import Vector

Z = Vector((0, 0, 1))
O = Vector((0, 0, 0))

def radial(a):
    return Vector((cos(a), sin(a), 0))

def linear(h):
    rgb = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return tuple(x / 12.92 if x <= .04045 else ((x + .055) / 1.055) ** 2.4 for x in rgb) + (1,)


def foliage_atlas(birch):
    """One branchlet per tightly trimmed UV island, shared by every tree of its family."""
    name = 'BFtree • Silver birch long shoot' if birch else 'BFtree • Spruce comb shoot'
    if image := bpy.data.images.get(name):
        return image
    n = 512
    pixels = np.zeros((n, n, 4), np.float32)
    r = Random(420 if birch else 679)

    def polygon(pts, value):
        # Small convex facets: rasterize only their pixel bounds, in lower-left UV coordinates.
        pts = np.array(pts) * n
        x, y = np.maximum(0, np.floor(pts.min(0)).astype(int))
        X, Y = np.minimum(n, np.ceil(pts.max(0)).astype(int) + 1)
        if X <= x or Y <= y:
            return
        yy, xx = np.ogrid[y:Y, x:X]; xx = xx + .5; yy = yy + .5
        lo = np.ones((Y-y, X-x), bool); hi = lo.copy()
        for (ax, ay), (bx, by) in zip(pts, np.roll(pts, -1, axis=0)):
            side = (bx-ax)*(yy-ay) - (by-ay)*(xx-ax)
            lo &= side >= 0; hi &= side <= 0
        area = pixels[y:Y, x:X]; mask = lo | hi
        area[mask] = (value, value, value, 1)

    def stroke(a, b, w, tip, val):
        d = b-a; normal = np.array((-d[1], d[0])) / max(.00001, np.linalg.norm(d))
        polygon((a-w*normal, a+w*normal, b+tip*normal, b-tip*normal), val)

    def spine(v):
        return np.array((.5 + .021*sin(7*v) * sin(pi*v), v))

    def blade(a, d, w, val):
        # A birch blade has asymmetric serrations, a short petiole and two tilted lamina halves.
        e = np.array((-d[1], d[0])); e *= w/np.linalg.norm(e)
        for s in (-1, 1):
            edge = a
            for t, f in ((.17,.65),(.29,.96),(.32,.83),(.45,1),(.48,.85),(.61,.85),(.64,.69),(.78,.56),(1,0)):
                p = a + t*d + s*f*e
                polygon((a + .46*d, edge, p), min(1, val + s*.055 + t*.045)); edge = p
        stroke(a + .07*d, a + .86*d, w*.05, .0006, min(.96, val+.18))

    v0 = (.012 if birch else .004)
    for v in np.linspace(v0, .995, 24):
        a, b = spine(v0), spine(v)
        stroke(a,b,.009*(1-v0)+.001,.009*(1-v)+.001,.20 if birch else .31); v0 = v
    for s in (-1, 1):
        count = 9 if birch else 15
        for j in range(count):
            v = .035 + j*(.85/count) + (.019 if s == 1 else 0) + r.uniform(-.008,.008)
            a = spine(v); breadth = sin(pi*(v+.06))**.70
            d = np.array((s*r.uniform(.32,.40)*breadth, (.105 if birch else .16) + .08*(1-v)))
            b = a+d
            if birch:
                stroke(a,b,.0045,.0015,.27)
                for k in range(1, 7):
                    t = k/7 + r.uniform(-.03,.03); origin = a+t*d
                    vdir = np.array((s*r.uniform(.025,.092), (.072 if k%2 else -.086)*r.uniform(.76,1.12)))
                    origin2 = origin + vdir*.22
                    stroke(origin,origin2,.002,.0015,.29)
                    blade(origin2, vdir, r.uniform(.028,.044), r.uniform(.24,.86))
                blade(b, d*.25, .034, r.uniform(.35,.84))
            else:
                previous = a
                for k in range(20):
                    t = (k+.2+r.uniform(-.27,.27))/20
                    # Each twig curves independently; irregular bristles emerge around the shaft.
                    origin = a+t*d + np.array((0,-.015*sin(pi*t)))
                    stroke(previous,origin,.006-.004*t,.006-.004*t,.32); previous = origin
                    for f in (-1,1):
                        h = r.uniform(.045,.103)*(1-.51*t)*(.64+.36*breadth)
                        tip = origin + np.array((s*h*r.uniform(.51,1.13), h*(r.uniform(.74,1.39) if f==1 else -r.uniform(.41,.90))))
                        stroke(origin,tip,r.uniform(.0037,.0069),.0005,r.uniform(.23,.78)+.08*t)
    if birch: blade(spine(.89),spine(.993)-spine(.89),.032,.72)
    else: stroke(spine(.89),spine(.999),.014,0,.74)
    # Prevent black fringes where a packed image mip mixes opaque texels with transparent ones.
    pixels[:, :, :3][pixels[:, :, 3] == 0] = .53
    image = bpy.data.images.new(name, width=n, height=n, alpha=True)
    image.colorspace_settings.name = 'Non-Color'; image.alpha_mode = 'CHANNEL_PACKED'
    image.pixels.foreach_set(pixels.ravel()); image.update(); image.pack()
    return image


BARK = {
    'spruce': ((8.5,8.5,.9), ((.16,'211e1b'),(.39,'39312a'),(.47,'665347'),(.57,'4d433a'),(.71,'807267'),(.85,'ac9d82'))),
    'blight': ((8.5,8.5,.9), ((.16,'211d22'),(.39,'382e35'),(.47,'62515a'),(.57,'534650'),(.71,'85757a'),(.85,'ac968d'))),
    'birch': ((2.5,2.5,31), ((.16,'242527'),(.33,'343133'),(.382,'5b554e'),(.399,'aeaa98'),(.455,'cccbbb'),(.56,'e5e1d0'),(.70,'bbb9ab'),(.83,'f1edda'))),
    'twig': ((7,7,6), ((.1,'392b29'),(.4,'59463b'),(.6,'836e56'),(.9,'a28f75'))),
}
CROWN = {
    'spruce': ((0,'0e2424'),(.27,'1d3932'),(.49,'2d5043'),(.70,'436653'),(1,'678572')),
    'blight': ((0,'463449'),(.27,'653e69'),(.55,'846783'),(.83,'a08a9f'),(1,'b4a0ae')),
    'birch': ((0,'73643c'),(.22,'958046'),(.39,'b7b275'),(.54,'c7bb7b'),(.71,'d3aa55'),(.86,'d7ba73'),(1,'e4cc92')),
}

def material(kind, leaf=False):
    name = f'BFtree • {kind} • ' + ('foliage' if leaf else 'bark')
    if m := bpy.data.materials.get(name):
        return m
    m = bpy.data.materials.new(name); nt = m.node_tree; bs = nt.nodes.get('Principled BSDF')
    new, link = nt.nodes.new, nt.links.new
    palette = CROWN[kind] if leaf else BARK[kind][1]
    m.diffuse_color = linear(palette[len(palette)//2][1]); bs.inputs['Roughness'].default_value = .71 if leaf else .87
    ramp = new('ShaderNodeValToRGB'); stops = ramp.color_ramp.elements; stops.remove(stops[1])
    for i, (pos, color) in enumerate(palette):
        e = stops.new(pos) if i else stops[0]; e.position = pos; e.color = linear(color)
    link(ramp.outputs['Color'], bs.inputs['Base Color'])
    if leaf:
        tex = new('ShaderNodeTexImage'); tex.image = foliage_atlas(kind == 'birch'); tex.extension = 'CLIP'
        tone = new('ShaderNodeAttribute'); tone.attribute_name = 'shoot_tone'
        mul = new('ShaderNodeMath'); mul.operation = 'MULTIPLY_ADD'; mul.inputs[1].default_value = .67
        link(tex.outputs['Color'],mul.inputs[0]); link(tone.outputs['Fac'],mul.inputs[2]); link(mul.outputs[0], ramp.inputs[0])
        alpha = new('ShaderNodeMath'); alpha.operation = 'MULTIPLY_ADD'; alpha.use_clamp = True
        alpha.inputs[1].default_value = 2.8; alpha.inputs[2].default_value = -.27
        link(tex.outputs['Alpha'],alpha.inputs[0]); link(alpha.outputs[0],bs.inputs['Alpha'])
        bs.inputs['Specular IOR Level'].default_value = .27
    else:
        coords = new('ShaderNodeTexCoord'); scale = new('ShaderNodeVectorMath'); scale.operation = 'MULTIPLY'
        link(coords.outputs['Object'],scale.inputs[0]); scale.inputs[1].default_value = BARK[kind][0]
        noise = new('ShaderNodeTexNoise'); noise.inputs['Scale'].default_value = 2; noise.inputs['Detail'].default_value = 3.4
        noise.inputs['Distortion'].default_value = .25 if kind == 'birch' else .44
        link(scale.outputs[0],noise.inputs['Vector']); link(noise.outputs[0],ramp.inputs[0]); bump = new('ShaderNodeBump')
        bump.inputs['Strength'].default_value = .23; bump.inputs['Distance'].default_value = .005 if kind == 'birch' else .015
        link(noise.outputs[0],bump.inputs['Height']); link(bump.outputs[0],bs.inputs['Normal'])
        if kind == 'birch':
            knot = new('ShaderNodeTexNoise'); link(coords.outputs['Object'],knot.inputs['Vector'])
            knot.inputs['Scale'].default_value=5.5; knot.inputs['Detail'].default_value=1.6
            freckles=new('ShaderNodeValToRGB'); freckles.color_ramp.elements[0].position=.61; freckles.color_ramp.elements[1].position=.69
            mix=new('ShaderNodeMixRGB'); mix.inputs[2].default_value=linear('484340')
            link(knot.outputs[0],freckles.inputs[0]); link(freckles.outputs[0],mix.inputs[0]); link(ramp.outputs[0],mix.inputs[1]); link(mix.outputs[0],bs.inputs['Base Color'])
    return m


class Tree:
    def __init__(self, kind, seed, height):
        self.kind = kind; self.clearance = height*(.050 if kind=='blight' else .037)
        self.r = Random(seed); self.v = []; self.uv = []; self.tone = []; self.f = []; self.slots = []

    def vert(self, co, uv=(0,0), tone=0):
        self.v.append(co); self.uv.append(uv); self.tone.append(tone); return len(self.v)-1

    def face(self, indices, slot):
        self.f.append(indices); self.slots.append(slot)

    def wood(self, path, radii, sides, slot=0, base=False):
        # Transport one frame along the axis: rings don't flip where curved forks turn vertical.
        side = radial(self.r.uniform(0,tau)); last = []
        for k,(p,rad) in enumerate(zip(path,radii)):
            if rad == 0:
                tip = self.vert(p)
                for j in range(sides): self.face((last[j],last[(j+1)%sides],tip),slot)
                break
            axis = (path[min(k+1,len(path)-1)]-path[max(0,k-1)]).normalized()
            if base and k == 0: axis = Z
            side = (side-axis*axis.dot(side)).normalized(); mid = axis.cross(side)
            ring = []
            for j in range(sides):
                a = tau*j/sides; flute = 1 + (.16 if base and k <= 1 else .035)*cos(5*a + k*.2)
                ring.append(self.vert(p+rad*flute*(side*cos(a)+mid*sin(a))))
            if last:
                for j in range(sides): self.face((last[j],last[(j+1)%sides],ring[(j+1)%sides],ring[j]),slot)
            elif base:
                self.face(tuple(reversed(ring)),slot)
            last = ring

    def roots(self,h,stem):
        for i in range(7):
            a = tau*i/7 + self.r.uniform(-.24,.24); d = radial(a); side = Z.cross(d)
            le = h*self.r.uniform(.048,.105); shift = self.r.uniform(-.29,.29); last = None
            for k,(t,w,z) in enumerate(((0,.68,1.75),(.26,.57,.91),(.61,.31,.34),(1,.025,.032))):
                p = d*(stem*.42+le*t) + side*(le*shift*t*t); ring = []
                for j in range(5):
                    phi = pi*j/4; ring.append(self.vert(p - side*(stem*w*cos(phi)) + Z*(stem*z*sin(phi))))
                if last:
                    for j in range(4): self.face((last[j],ring[j],ring[j+1],last[j+1]),0)
                last = ring

    def spray(self, a, b, width, sag, roll, hue):
        d = b-a; side = Z.cross(d).normalized(); normal = d.normalized().cross(side)
        side = side*cos(roll) + normal*sin(roll); normal = d.normalized().cross(side)
        tip = self.vert(a,(.5,0),hue); rows = []
        for t,w in ((.29,.96),(.67,.95)):
            p = a+t*d + Z*(sin(pi*t)*sag)
            row = []
            for j in (-1,0,1):
                pos = p+side*(width*w*j)-normal*(abs(j)*width*.29)
                row.append(self.vert(pos,(.5+j*w*.5,t),hue+t*.034))
            rows.append(row)
        end = self.vert(b,(.5,1),hue+.045); near,far = rows
        # Open the bend of the lowest hanging twigs near the ground; never bury a card or lift the roots.
        lowest = min(p.z for p in self.v[tip:end+1])
        if lowest < self.clearance < a.z:
            lift = (a.z-self.clearance)/(a.z-lowest)
            for p in self.v[tip+1:end+1]: p.z = a.z+(p.z-a.z)*lift
        for j in range(2):
            self.face((tip,near[j],near[j+1]),1)
            self.face((near[j],far[j],far[j+1],near[j+1]),1)
            self.face((far[j],end,far[j+1]),1)

    def mesh(self,name,h):
        assert abs(min(p.z for p in self.v)) < 1e-5, f'{name}: foliage or branch below the root plate'
        k = h/max(p.z for p in self.v); mesh = bpy.data.meshes.new(name)
        mesh.from_pydata([p*k for p in self.v],[],self.f); mesh.update()
        mesh.materials.append(material(self.kind)); mesh.materials.append(material(self.kind,True))
        if self.kind=='birch': mesh.materials.append(material('twig'))
        mesh.polygons.foreach_set('material_index',np.array(self.slots,np.int32))
        mesh.polygons.foreach_set('use_smooth',np.array(self.slots)!=1)
        indices = np.empty(len(mesh.loops),np.int32); mesh.loops.foreach_get('vertex_index',indices)
        mesh.uv_layers.new(name='Shoot UV').uv.foreach_set('vector',np.array(self.uv,np.float32)[indices].ravel())
        mesh.attributes.new('shoot_tone','FLOAT','POINT').data.foreach_set('value',np.array(self.tone,np.float32))
        mesh.calc_loop_triangles(); assert 2500 <= len(mesh.loop_triangles) <= 6500, (name,len(mesh.loop_triangles))
        return mesh


def sample(path,t):
    u = max(0,min(1,t))*(len(path)-1); i = min(int(u),len(path)-2)
    return path[i].lerp(path[i+1],u-i)


def spruce(tree,h,variant):
    r = tree.r; sick = tree.kind == 'blight'; crown = (.23,.26,.205)[variant] * (1.08 if sick else 1)
    lean = radial(r.uniform(0,tau))*((.023,.013,.037)[variant] + .022*sick)*h
    swing = Z.cross(lean); phase = r.uniform(0,tau); stem = h*(.021 if sick else .024)
    def trunk(t):
        return Z*(h*t)+lean*(t*t+.32*sin(6.5*t)*t)+swing*(.51*sin(t*6+phase)*t)
    ticks = (0,.022,.075,.18,.33,.47,.61,.74,.85,.94,1)
    tree.wood([trunk(t) for t in ticks],[stem*(1-t)**.83 * (1.68 if t==0 else 1.22 if t==.022 else 1) for t in ticks],12,base=True)
    tree.roots(h,stem); levels = (10,11,12)[variant]; low = (.205,.235,.205)[variant] + .027*sick
    for level in range(levels):
        t0 = low + (.963-low)*(1-(1-level/(levels-1))**1.24); turn = phase + 2.40*level + r.uniform(-.25,.25)
        count = (5 if sick else (6,6,5)[variant]) - (1 if level >= levels-2 else 0)
        for j in range(count):
            t = t0+r.uniform(-.024,.024)*(1-.5*t0); a = turn+tau*(j+r.uniform(-.18,.18))/count
            d = radial(a); side = Z.cross(d); start = trunk(t)
            L = h*crown*((1-t)/(.99-low))**.75*r.uniform(.83,1.14)*(1+.10*sin(a+phase))
            twist = r.uniform(-.32,.32) * (1.95 if sick else 1); dip = r.uniform(.19,.39) + .08*sick
            def branch(s):
                return start + L*(d*s + side*(twist*s*s) + Z*(-dip*(.60*s+.72*sin(s*pi*.87))+(.038+.12*t)*s*s))
            bare = sick and (r.random() < (.21 if t<.80 else .14) or (.29<t<.79 and cos(a+1.16+variant*.42)>.83))
            tree.wood([branch(s) for s in (0,.40,.74,1.02)],[L*.031,L*.019,L*.009,0],4)
            hue = (-.12 if sick else .025)+(.30 if sick else .17)*t+r.uniform(-.065,.09)
            pairs = 3 if (sick or level==levels-1) else 4
            for m in range(pairs):
                for sign in (-1,1):
                    s = .07 + m*.77/pairs + r.uniform(-.025,.045)
                    ang = a + sign*r.uniform(.63,1.11) + twist*s
                    q = branch(s); reach = L*(.75-.39*s)*r.uniform(.84,1.12)
                    v = radial(ang)*reach + Z*(reach*(-r.uniform(.37,.84) - .14*sick + t*.29))
                    if bare or (sick and r.random()<.10):
                        e = q+v*.86; tip = e + .23*v + Z*(reach*.20)
                        tree.wood([q,e,tip],[reach*.035,reach*.014,0],3)
                    else:
                        tree.spray(q,q+v,reach*r.uniform(.32,.46),-reach*.075,r.uniform(-.70,.70),hue+r.uniform(-.055,.055))
            if not bare:
                tree.spray(branch(.09),branch(1.13),L*.26,-L*.13,r.uniform(-.46,.46),hue+.035)
        # Inter-whorl shoots fill the cool interior without piling full-size alpha cards together.
        inner = 1 if sick else (4,2,4)[variant]
        for j in range(inner):
            t=t0+.025*(1-t0); a=turn+tau*(j+.46)/inner
            length=h*crown*(1-t)**.80*(.70+.13*cos(level+j)); p=trunk(t)
            tree.spray(p,p+length*(radial(a)-Z*.57),length*.37,-length*.075,.28*sin(a),-.03+.14*t)
    if sick:
        for i in range(3):
            a=phase+i*2.4; d=radial(a); side=Z.cross(d); p=trunk(.12+.037*i); length=h*crown*(.56+.075*i)
            elbow=p+length*(d*.43-Z*.17); outer=elbow+length*(d*.42+side*.11+Z*.14)
            tree.wood([p,elbow,outer,outer+length*(d*.17+Z*.19)],[length*.038,length*.027,length*.013,0],5)
            for sign in (-1,1):
                q=elbow.lerp(outer,.39+.24*sign); v=length*(d*.27+side*sign*.21-Z*.09)
                tree.wood([q,q+v,q+v+length*(d*.11+Z*.13)],[length*.018,length*.009,0],3)
    # An upright leader closes the crown, surrounded by progressively shorter angled shoots.
    for i in range(11):
        t=.917+i*.0080; d=radial(phase+i*2.4); length=h*(1.012-t)
        tree.spray(trunk(t),trunk(t)+length*(d*.53+Z*(.04+.63*(i/10)**1.8)),length*.19,-length*.07,r.uniform(-.7,.7),.33)


def birch(tree,h,variant):
    r=tree.r; phase=r.uniform(0,tau); lean=radial(phase); side=Z.cross(lean); stem=h*(.019,.018,.021)[variant]
    def central(t):
        return h*(Z*t + lean*(.065*t*t+.026*sin(6*t)*t) + side*(.034*sin(8*t)*t))
    trunk=[central(t) for t in (0,.03,.12,.25,.38,.53,.68,.82,.93,1)]
    tree.wood(trunk,[stem*x for x in (1.64,1.12,1,.91,.78,.64,.49,.32,.17,0)],11,base=True); tree.roots(h,stem)
    # Each leader forks from real wood; different fork heights, crown aspect and lean per variant.
    leaders=[([central(t) for t in (.39,.54,.70,.85,1)], .235)]
    zfork=((.24,.39,.54,.64),(.19,.28,.44,.59),(.31,.40,.51,.67))[variant]
    spread=(.275,.31,.228)[variant]; top=(.82,.94,.87,.96)
    for i,t in enumerate(zfork):
        a=phase+i*2.40+r.uniform(-.33,.33); d=radial(a); cross=Z.cross(d); base=central(t)
        width=h*spread*r.uniform(.67,.94)*(1-.28*i/3); sway=r.uniform(-.31,.31)
        rise=h*(top[(i+variant)%4]-t); path=[]
        for s in (0,.21,.46,.72,1):
            path.append(base + d*(width*(s*1.58-s*s*.58)) + cross*(width*sway*sin(pi*s*.88)) + Z*(rise*s))
        tree.wood(path,[stem*(1-t)**.75*v for v in (.83,.58,.39,.20,0)],7); leaders.append((path,.204))
    for n,(path,span) in enumerate(leaders):
        count=(6,6,7,5,5)[n]; start_angle=phase+2.4*(n-1)
        for i in range(count):
            t=(i+r.uniform(.02,.48))/count; start=sample(path,t)
            a=start_angle+2.4*i+r.uniform(-.30,.30) if n==0 else start_angle+1.25*sin(2.4*i+.4)+r.uniform(-.45,.45)
            d=radial(a); cross=Z.cross(d); L=h*span*r.uniform(.76,1.16)*(1-.48*t); bend=r.uniform(-.35,.35)
            up=r.uniform(.10,.62)+.35*t
            def branch(u):
                return start + L*(d*u+cross*(bend*u*u)+Z*(up*u+.20*sin(u*pi)))
            tree.wood([branch(s) for s in (0,.35,.71,1.05)],[L*.043,L*.028,L*.014,0],5,0 if L>.147*h else 2)
            hue=r.uniform(-.029,.39)+start.z/h*.085
            for j in range(5):
                u=.19+.16*j+r.uniform(-.045,.045); base=branch(u); sign=1 if j%2 else -1
                angle=a+bend*u+sign*r.uniform(.63,1.18); outward=radial(angle)
                reach=L*r.uniform(.42,.67)*(1-.22*u); rise=r.uniform(.08,.48)
                mid=base+reach*(outward*.52+Z*(.23+rise*.48)); end=base+reach*(outward+Z*(rise-.12))
                tree.wood([base,mid,end],[reach*.034,reach*.016,0],3,2)
                for v,sgn in ((.27,-1),(.59,1),(.94,0)):
                    p=sample((base,mid,end),v); al=angle+sgn*r.uniform(.51,1.19)
                    length = h*r.uniform(.089,.136)*(1-.22*t); droop=r.uniform(-.55,.26) - .16*v
                    tree.spray(p,p+length*(radial(al)+Z*droop),length*r.uniform(.32,.44),length*r.uniform(.07,.14),r.uniform(-.87,.87),hue+r.uniform(-.085,.11))


def build(kind,variant,h,name):
    tree=Tree(kind,7113 + 867*variant + (370 if kind=='blight' else 88 if kind=='birch' else 0),h)
    (birch if kind=='birch' else spruce)(tree,h,variant)
    return tree.mesh(name,h)


entries = []
for kind,family,heights,description in (
        ('spruce','Spruce_Healthy',(9,12,15),'Cold spruce • fluted roots, comb-like descending boughs'),
        ('blight','Spruce_Blighted',(8,10.5,13),'Blighted spruce • exposed crooked wood and plum-to-lichen tips'),
        ('birch','Birch_Autumn',(7,9,11),'Autumn silver birch • forked stems, lenticels, pendant golden long shoots')):
    for i,h in enumerate(heights):
        name=f'Asset_{family}_{"ABC"[i]}'
        entries.append((name,f'{description} • {h:g} m',partial(build,kind,i,h,name)))

if __name__ == '__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from nature_kit import make_library
    make_library('nature_trees',entries)
