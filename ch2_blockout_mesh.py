"""Small mesh construction kit for the Blackanvil survey maquette (Blender Python)."""
import math
import bpy
from mathutils import Vector


def material(name, rgb, emission=0, metal=0):
    m = bpy.data.materials.new(name)
    m.diffuse_color = (*rgb, 1)
    m.use_nodes = True
    shader = m.node_tree.nodes.get("Principled BSDF")
    for key, value in {"Base Color": (*rgb,1), "Roughness": .72, "Metallic": metal,
                       "Emission Color": (*rgb,1), "Emission Strength": emission}.items():
        shader.inputs[key].default_value = value
    return m


class Mesh:
    def __init__(self):
        self.verts, self.faces, self.ids = [], [], []

    def solid(self, vertices, faces, mat):
        start = len(self.verts)
        self.verts.extend(tuple(p) for p in vertices)
        self.faces.extend(tuple(start+i for i in f) for f in faces)
        self.ids.extend([mat]*len(faces))

    def prism(self, bottom, top, mat):
        n = len(bottom)
        faces = [tuple(reversed(range(n))), tuple(range(n,n*2))]
        faces.extend((i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n))
        self.solid([*bottom,*top], faces, mat)

    def box(self, x,y,z, w,d,h, mat):
        p = [(x+i*w/2,y+j*d/2,z) for i,j in ((-1,-1),(1,-1),(1,1),(-1,1))]
        self.prism(p,[(a,b,z+h) for a,b,_ in p],mat)

    def rod(self, a,b,r,mat,sides=8,top=None):
        a,b = Vector(a), Vector(b)
        axis = (b-a).normalized()
        u = axis.cross(Vector((0,1,0)) if abs(axis.y)<.9 else Vector((1,0,0))).normalized()
        v = axis.cross(u)
        ring = [u*math.cos(i*math.tau/sides)+v*math.sin(i*math.tau/sides) for i in range(sides)]
        self.prism([a+r*p for p in ring],[b+(r if top is None else top)*p for p in ring],mat)

    def roof(self,x,y,z,w,d,rise,mat):
        p = [(x-w/2,y-d/2,z),(x,y-d/2,z+rise),(x+w/2,y-d/2,z)]
        self.prism(p,[(a,y+d/2,c) for a,_,c in p],mat)

    def finish(self,name,collection,materials,bevel=0):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(self.verts,[],self.faces)
        mesh.materials.clear()
        for m in materials:
            mesh.materials.append(m)
        mesh.polygons.foreach_set("material_index",self.ids)
        mesh.update()
        obj = bpy.data.objects.new(name,mesh)
        collection.objects.link(obj)
        if bevel:
            m = obj.modifiers.new("Edge catches","BEVEL")
            m.width, m.segments = bevel, 1
        return obj


# Shared palette indices
STONE,TIMBER,ROOF,SNOW,IRON,LAMP,COPPER,ASH,LAVA,ICE,PATH,GREEN,RED,INK,IVORY = range(15)


def palette():
    return [material(n,c,e,mt) for n,c,e,mt in [
        ("Limestone | plinth",(.34,.33,.29),0,0),("Larch | structural",(.21,.116,.064),0,0),
        ("Slate | blue black",(.070,.116,.15),0,.15),("Rime | roof edges",(.51,.64,.64),0,.05),
        ("Gunmetal",(.053,.074,.084),0,.55),("Amber | furnace windows",(1,.37,.043),1.8,.05),
        ("Oxidised bronze",(.42,.205,.085),0,.4),("Fired brick",(.28,.135,.094),0,0),
        ("Molten core",(1,.105,.012),2,.05),("Glacial water",(.082,.31,.42),.13,.38),
        ("Compacted gravel",(.36,.30,.23),0,0),("Resource survey | jade",(.10,.57,.48),.22,.1),
        ("Encounter survey | ochre",(.76,.24,.105),.2,.1),("Sign enamel",(.024,.057,.072),0,.22),
        ("Survey lettering",(1,.91,.67),.65,0)]]


def dwelling(m,w=9,d=13,h=4.7):
    m.box(0,0,0,w+.6,d+.6,1,STONE)
    m.box(0,0,1,w,d,h,TIMBER)
    m.roof(0,0,h+.8,w+1.4,d+1.4,w*.39,ROOF)
    m.box(0,0,h+.8+w*.39-.13,.42,d+1.5,.26,SNOW)
    m.box(-w*.27,d*.20,h,1.25,1.4,4.6,ASH)
    m.box(-w*.27,d*.20,h+4.45,1.52,1.66,.38,STONE)
    for side in (-1,1):
        for frac in (-.34,0,.34):
            y = d*frac
            m.box(side*w/2,y,2.1,.2,1.8,1.65,IRON)
            m.box(side*(w/2+.11),y,2.32,.09,1.38,1.15,LAMP)
            m.box(side*(w/2+.16),y,2.30,.06,.12,1.2,TIMBER)
        m.box(0,side*d/2,.8,2.25,.22,3.15,IRON)
        for x in (-w*.32,w*.32):
            m.box(x,side*d/2,2.6,1.2,.28,1.4,LAMP)
    for x in (-w/2,w/2):
        for y in (-d/2,d/2):
            m.box(x,y,1,.35,.35,h,STONE)


def shaft(m,winch=False):
    h = 14 if winch else 23
    for x in (-1,1):
        for y in (-1,1):
            a,b = (x*4,y*4,0),(x*2.3,y*2.3,h)
            m.box(x*4,y*4,0,1.8,1.8,1.8,STONE)
            m.rod(a,b,.52,TIMBER,4)
    for j in range(3):
        a,b = j/3,(j+1)/3
        u,v = 4-1.7*a,4-1.7*b
        for side in (-1,1):
            for axis in (0,1):
                def p(x,y,z):
                    return (y,x,z) if axis else (x,y,z)
                for sign in (-1,1):
                    m.rod(p(sign*u,side*u,h*a+1),p(-sign*v,side*v,h*b),.22,TIMBER,4)
                m.rod(p(-v,side*v,h*b),p(v,side*v,h*b),.32,IRON,4)
    m.box(0,0,h,7.4,6.6,.7,IRON)
    m.rod((0,-1.4,h+2),(0,1.4,h+2),2,COPPER,16)
    m.roof(0,0,h+4,8.3,7.4,2,ROOF)
    for x in (-3,3):
        for y in (-2.5,2.5):
            m.rod((x,y,h),(x,y,h+4),.23,TIMBER,4)
    m.box(0,0,.25,3.3,3.3,2.7,IRON)
    for x in (-1.3,1.3):
        m.rod((x,0,2.7),(x,0,h+1),.085,COPPER,6)


def wheel(m,x,y,z):
    r = 4.1
    for side in (-.75,.75):
        points = [(x+side,y+r*math.cos(i*math.tau/18),z+r*math.sin(i*math.tau/18)) for i in range(18)]
        for i,p in enumerate(points):
            m.rod(p,points[i-1],.27,TIMBER,5)
            if i%3==0:
                m.rod((x+side,y,z),p,.17,IRON,5)
            if side>0:
                m.box(x,p[1],p[2],1.9,.52,.5,COPPER)
    m.rod((x-1.3,y,z),(x+1.3,y,z),.58,IRON)


def factory(m,b):
    # Long, vented casting hall with masonry piers and loading doors.
    m.box(0,0,0,14,19,1.2,STONE)
    m.box(0,0,1.2,13.4,18.4,5.7,ASH)
    m.roof(0,0,6.85,15,20,2.7,ROOF)
    m.box(0,0,8.7,3.8,13,1.3,IRON)
    m.roof(0,0,9.8,4.8,14,.8,COPPER)
    for side in (-1,1):
        for y in (-7,-3.5,0,3.5,7):
            m.box(side*6.8,y,1.2,.65,.62,5.8,STONE)
            m.box(side*6.78,y+1.25,4.6,.19,1.7,.85,LAMP)
        m.box(0,side*9.25,1.1,4.7,.3,4.4,IRON)
    for x,h in ((-3.2,15),(3.2,12)):
        m.rod((x,5,3),(x,5,h),1.42,ASH,10,1.0)
        for z in (h-3,h-.55):
            m.rod((x,5,z),(x,5,z+.55),1.18,IRON,10)
    if b["type"]=="watermill" or b["blender_xy"]==[832.5,242.5]:
        wheel(m,-8.0,-1,4.65)
    if b["blender_xy"]==[752.5,172.5]:
        # Twin elevated launders at the washery, carried on timber bents.
        for side in (-1,1):
            x=side*4.0
            for y in (-18,-13,-9):
                h=2+(y+18)*.32
                m.rod((x,y,0),(x,y,h),.3,TIMBER,4)
            for dx in (-1,0,1):
                m.rod((x+dx,-19,2+abs(dx)*.4),(x+dx,-8,5.7+abs(dx)*.4),.46,COPPER,4)


def model(b):
    m = Mesh()
    kind = b["type"]
    if kind == "house":
        dwelling(m)
    elif kind == "chapel":
        dwelling(m,10,18,7)
        m.box(0,-6,7,4.6,5,7.4,STONE)
        for x in (-1.6,1.6):
            for y in (-7.7,-4.3):
                m.rod((x,y,14.4),(x,y,17.5),.28,TIMBER,4)
        m.rod((0,-6,14.7),(0,-6,16.6),1.05,COPPER,10,.55)
        m.rod((0,-6,17.4),(0,-6,24.5),3.7,ROOF,4,.08)
    elif kind == "minehead":
        shaft(m,b["blender_xy"][0]<350)
    elif kind in ("foundry","watermill"):
        factory(m,b)
    else:
        # Built in world metres so the landmark crown is exactly 10 m tall.
        m.box(0,0,0,13,13,1.4,STONE)
        for lo,hi,r,s,mat in [(1.4,3,6.5,5.3,IRON),(3,6.1,5.3,4.3,ASH),
                               (6.1,6.6,4.6,4.6,IRON),(6.6,9.55,4.3,3.2,ASH),
                               (9.55,10,3.55,3.55,IRON)]:
            m.rod((0,0,lo),(0,0,hi),r,mat,12,s)
        m.rod((0,0,9.85),(0,0,9.99),2.85,LAVA,16)
        for i in range(8):
            a=i*math.tau/8
            x,y=5.1*math.cos(a),5.1*math.sin(a)
            m.rod((x,y,1.6),(.9*x,.9*y,4.9),.53,IRON,6)
            m.rod((x,y,2.45),(x,y,3.5),.7,LAVA,8)
    return m
