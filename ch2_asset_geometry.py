"""Meter-scale hard surface primitives, batched by named, linkable feature."""
import math
import random
from contextlib import contextmanager
from math import cos, sin, pi
import bpy
import bmesh
from mathutils import Matrix, Vector

TAU = 2*pi
rng = random.Random(902)
IDENT = Matrix.Identity(4)


def move(x, y, z):
    return Matrix.Translation((x, y, z))


def rot(axis, angle):
    return Matrix.Rotation(angle, 4, axis)


def basis(a, b):
    a, b = Vector(a), Vector(b)
    return move(*((a+b)/2)) @ (b-a).to_track_quat('Z', 'Y').to_matrix().to_4x4()


# Values are linear-light swatches. Variation is sampled in member-local meters.
# Timber grain follows the length of each beam, even after mesh aggregation.
PALETTE = {
    'oak': ((.043,.023,.014),(.31,.162,.073),'wood'),
    'tar': ((.02,.014,.011),(.135,.077,.044),'wood'),
    'cut': ((.071,.035,.016),(.43,.252,.118),'wood'),
    'stone': ((.065,.078,.085),(.32,.33,.292),'rock'),
    'basalt': ((.025,.032,.036),(.158,.154,.133),'rock'),
    'soot': ((.009,.008,.009),(.071,.048,.035),'rock'),
    'brick': ((.085,.038,.022),(.34,.17,.092),'rock'),
    'slate': ((.033,.049,.06),(.18,.215,.226),'rock'),
    'snow': ((.31,.383,.40),(.79,.84,.81),'frost'),
    'iron': ((.023,.025,.028),(.198,.167,.132),'metal'),
    'edge': ((.055,.062,.069),(.335,.321,.261),'metal'),
    'rust': ((.043,.022,.016),(.33,.135,.051),'metal'),
    'bronze': ((.115,.053,.016),(.51,.312,.104),'metal'),
    'lead': ((.088,.093,.104),(.404,.396,.344),'metal'),
    'blue': ((.014,.048,.056),(.084,.166,.16),'wood'),
    'red': ((.063,.014,.013),(.254,.057,.03),'wood'),
    'bone': ((.18,.146,.081),(.66,.56,.36),'rock'),
    'earth': ((.028,.018,.012),(.16,.107,.068),'rock'),
    'ice': ((.069,.236,.285),(.47,.72,.744),'ice'),
    'water': ((.009,.044,.049),(.077,.22,.221),'water'),
    'glass': ((.16,.035,.005),(.88,.409,.079),'lamp'),
    'lava': ((.014,.001,.0003),(1,.235,.002),'fire'),
    'sigil': ((.055,.001,.0003),(.81,.026,.001),'wrath'),
}


def material(key):
    name = 'MAT_BA_' + key
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    low, high, kind = PALETTE[key]
    m = bpy.data.materials.new(name)
    m.diffuse_color = (*high,1)
    m.use_nodes = True
    tree = m.node_tree
    n, link = tree.nodes.new, tree.links.new
    bs = tree.nodes.get('Principled BSDF')
    coord = n('ShaderNodeAttribute')
    coord.attribute_name = 'craft_space'
    coarse = n('ShaderNodeTexNoise')
    coarse.inputs['Scale'].default_value = 2.8 if kind != 'wood' else 2.15
    coarse.inputs['Detail'].default_value = 4.5
    coarse.inputs['Distortion'].default_value = .38 if kind == 'wood' else .23
    link(coord.outputs['Vector'], coarse.inputs['Vector'])
    ramp = n('ShaderNodeValToRGB')
    ramp.color_ramp.elements[0].position = .23
    ramp.color_ramp.elements[0].color = (*low,1)
    ramp.color_ramp.elements[1].position = .76
    ramp.color_ramp.elements[1].color = (*high,1)
    if kind == 'wood':
        mid = ramp.color_ramp.elements.new(.49)
        mid.color = (*(a*.68+b*.32 for a,b in zip(low,high)),1)
    if kind == 'fire':
        for t,col in ((.425,(.065,.001,.0003)),(.495,(.48,.011,.0003)),(.61,(.97,.092,.001))):
            ramp.color_ramp.elements.new(t).color = (*col,1)
    link(coarse.outputs['Fac'],ramp.inputs[0])
    link(ramp.outputs[0],bs.inputs['Base Color'])
    if kind == 'rock':
        stain=n('ShaderNodeAttribute')
        stain.attribute_name='blast_soot'
        variation=n('ShaderNodeMath')
        variation.operation='MULTIPLY_ADD'
        variation.inputs[1].default_value=.42
        variation.inputs[2].default_value=.73
        link(coarse.outputs['Fac'],variation.inputs[0])
        factor=n('ShaderNodeMath')
        factor.operation='MULTIPLY'
        link(stain.outputs['Fac'],factor.inputs[0])
        link(variation.outputs[0],factor.inputs[1])
        wash=n('ShaderNodeMixRGB')
        wash.inputs[2].default_value=(.011,.010,.009,1)
        link(factor.outputs[0],wash.inputs[0])
        link(ramp.outputs[0],wash.inputs[1])
        link(wash.outputs[0],bs.inputs['Base Color'])
    fine = n('ShaderNodeTexNoise')
    fine.inputs['Scale'].default_value = 23 if kind != 'wood' else 9
    fine.inputs['Detail'].default_value = 2.5
    link(coord.outputs['Vector'],fine.inputs['Vector'])
    bump = n('ShaderNodeBump')
    bump.inputs['Strength'].default_value = .24 if kind in ('wood','rock') else .12
    bump.inputs['Distance'].default_value = .045 if kind == 'rock' else .022
    link(fine.outputs['Fac'],bump.inputs['Height'])
    link(bump.outputs[0],bs.inputs['Normal'])
    bs.inputs['Roughness'].default_value = {'metal':.48,'ice':.23,'water':.18,'wood':.73}.get(kind,.83)
    if kind == 'metal':
        bs.inputs['Metallic'].default_value = .74
        link(coarse.outputs['Fac'],bs.inputs['Roughness'])
    if kind in ('ice','water'):
        bs.inputs['Metallic'].default_value = .19
        bs.inputs['Coat Weight'].default_value = .55
    if kind in ('lamp','fire','wrath'):
        link(ramp.outputs[0],bs.inputs['Emission Color'])
        strength = bs.inputs['Emission Strength']
        strength.default_value = {'lamp':1.35,'fire':1.55,'wrath':2.4}[kind]
        if kind == 'wrath':
            for frame,value in ((1,.9),(19,2.9),(31,1.3),(43,2.2),(61,.9)):
                strength.default_value = value
                strength.keyframe_insert(data_path='default_value',frame=frame)
            action = tree.animation_data.action
            for layer in action.layers:
                for strip in layer.strips:
                    for bag in strip.channelbags:
                        for curve in bag.fcurves:
                            curve.modifiers.new('CYCLES')
    return m


class Mesh:
    def __init__(self, name, collection):
        self.name, self.collection = name, collection
        self.verts, self.faces, self.indices, self.coords = [], [], [], []
        self.keys, self.smooth = [], []
        self.matrix = IDENT

    @contextmanager
    def transform(self, matrix):
        old = self.matrix
        self.matrix = old @ matrix
        try:
            yield self
        finally:
            self.matrix = old

    def piece(self, verts, faces, mat, matrix=IDENT, grain='Z', smooth=False):
        base = len(self.verts)
        if mat not in self.keys:
            self.keys.append(mat)
        slot = self.keys.index(mat)
        tr = self.matrix @ matrix
        self.verts.extend(tuple(tr @ Vector(p)) for p in verts)
        offset = rng.uniform(-150,150)
        wood = PALETTE[mat][2] == 'wood'
        for p in verts:
            self.coords.append(tuple(offset + val*(.34 if i == 'XYZ'.index(grain) else 6.5)
                                     if wood else offset+val for i,val in enumerate(p)))
        self.faces.extend(tuple(base+i for i in face) for face in faces)
        self.indices.extend([slot]*len(faces))
        self.smooth.extend([smooth]*len(faces))

    def finish(self):
        if not self.verts:
            raise ValueError(self.name)
        low = [min(p[i] for p in self.verts) for i in range(3)]
        high = [max(p[i] for p in self.verts) for i in range(3)]
        pivot = Vector(((low[0]+high[0])/2,(low[1]+high[1])/2,low[2]))
        data = bpy.data.meshes.new(self.name)
        data.from_pydata([Vector(p)-pivot for p in self.verts],[],self.faces)
        for key in self.keys:
            data.materials.append(material(key))
        data.polygons.foreach_set('material_index',self.indices)
        data.polygons.foreach_set('use_smooth',self.smooth)
        uvw = data.attributes.new('craft_space','FLOAT_VECTOR','POINT')
        uvw.data.foreach_set('vector',[v for p in self.coords for v in p])
        bm=bmesh.new()
        bm.from_mesh(data)
        bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces))
        bm.to_mesh(data)
        bm.free()
        data.update()
        ob = bpy.data.objects.new('SM_'+self.name,data)
        self.collection.objects.link(ob)
        ob.location = pivot
        return ob

    def box(self, c, dims, mat, bevel=.035, matrix=IDENT, grain=None, rough=0):
        """Four octagonal rings give a true chipped arris on all twelve edges."""
        x,y,z = [d/2 for d in dims]
        b = min(bevel,x*.42,y*.42,z*.42)
        k = min(max(b,rough),x*.45,y*.45)
        uv = [(-x+k,-y),(x-k,-y),(x,-y+k),(x,y-k),(x-k,y),(-x+k,y),(-x,y-k),(-x,-y+k)]
        if rough:
            uv = [(u+rng.uniform(-rough,rough)*.3,v+rng.uniform(-rough,rough)*.3) for u,v in uv]
        rings = []
        for level, sh in ((-z,b),(-z+b,0),(z-b,0),(z,b)):
            rings.append([(u*(1-sh/x),v*(1-sh/y),level) for u,v in uv])
        self.loft(rings,mat,move(*c)@matrix,grain=grain or 'XYZ'[list(dims).index(max(dims))])

    def loft(self,rings,mat,matrix=IDENT,grain='Z',smooth=False):
        count = len(rings[0])
        faces = [tuple(range(count-1,-1,-1))]
        for j in range(len(rings)-1):
            for i in range(count):
                k = (i+1)%count
                faces.append((j*count+i,j*count+k,(j+1)*count+k,(j+1)*count+i))
        faces.append(tuple(range((len(rings)-1)*count,len(rings)*count)))
        self.piece([p for r in rings for p in r],faces,mat,matrix,grain,smooth)

    def beam(self,a,b,w,d,mat='oak',bevel=.032):
        length = (Vector(b)-Vector(a)).length
        self.box((0,0,0),(w,d,length),mat,bevel,basis(a,b),'Z')

    def turned(self,c,profile,mat,n=24,matrix=IDENT,phase=0):
        rings = [[(r*cos(TAU*i/n+phase),r*sin(TAU*i/n+phase),z) for i in range(n)] for z,r in profile]
        self.loft(rings,mat,move(*c)@matrix)

    def rod(self,a,b,r,mat='iron',n=12,r2=None):
        length = (Vector(b)-Vector(a)).length
        r2 = r if r2 is None else r2
        h, edge = length/2,min(.024,length*.12,min(r,r2)*.2)
        self.turned((0,0,0),[(-h,max(.001,r-edge)),(-h+edge,r),(h-edge,r2),(h,max(.001,r2-edge))],
                    mat,n,basis(a,b))

    def hoop(self,c,r,t,mat='iron',matrix=IDENT,stretch=1,n=28,sides=8):
        verts,faces = [],[]
        for i in range(n):
            a = TAU*i/n
            for j in range(sides):
                b = TAU*j/sides
                verts.append(((r+t*cos(b))*cos(a),(r+t*cos(b))*sin(a)*stretch,t*sin(b)))
                k = i*sides+j
                faces.append((k,((i+1)%n)*sides+j,((i+1)%n)*sides+(j+1)%sides,i*sides+(j+1)%sides))
        self.piece(verts,faces,mat,move(*c)@matrix,smooth=True)

    def brick(self,c,dims,mat='stone',matrix=IDENT):
        self.box(c,dims,mat,min(.065,min(dims)*.14),matrix,rough=min(.105,min(dims)*.18))

    def sector(self,c,angles,radii,zs,mat,matrix=IDENT):
        """One individual dressed voussoir between two radial planes."""
        a,b = angles
        r,R = radii
        z,Z = zs
        # CCW in the XY plane
        mid = (a+b)/2
        outline = [(rad*cos(t),rad*sin(t)) for rad,t in ((r,a),(R,a),(R,mid),(R,b),(r,b),(r,mid))]
        cx,cy = (sum(p[i] for p in outline)/len(outline) for i in (0,1))
        bevel = min(.034,(Z-z)*.15,(R-r)*.11)
        rings = [[(cx+(x-cx)*(1-sh),cy+(y-cy)*(1-sh),h) for x,y in outline]
                 for h,sh in ((z,.056),(z+bevel,0),(Z-bevel,0),(Z,.056))]
        self.loft(rings,mat,move(*c)@matrix,grain='X' if abs(sin(mid))>abs(cos(mid)) else 'Y')

    def chain(self,a,b,width=.18,mat='iron'):
        a,b = Vector(a),Vector(b)
        length = (b-a).length
        count = max(2,round(length/(width*1.14)))
        axis = (b-a).to_track_quat('Z','Y').to_matrix().to_4x4()
        for i in range(count):
            self.hoop(tuple(a.lerp(b,(i+.5)/count)),width*.53,width*.125,mat,
                      axis@rot('Z',(i%2)*pi/2+.18)@rot('X',pi/2),1.65,16,7)


def group(name,parent=None):
    col = bpy.data.collections.new(name)
    if parent:
        parent.children.link(col)
    return col


def extent(objects):
    coords = [ob.matrix_world@Vector(v) for ob in objects for v in ob.bound_box]
    return Vector([min(p[i] for p in coords) for i in range(3)]), Vector([max(p[i] for p in coords) for i in range(3)])


def center_objects(objects):
    bpy.context.view_layer.update()
    # Unlinked kit modules have no depsgraph. Meshes have translation only.
    lo = [min(ob.location[i]+min(v.co[i] for v in ob.data.vertices) for ob in objects) for i in range(3)]
    hi = [max(ob.location[i]+max(v.co[i] for v in ob.data.vertices) for ob in objects) for i in range(3)]
    offset = Vector(((lo[0]+hi[0])/2,(lo[1]+hi[1])/2,lo[2]))
    for ob in objects:
        ob.location -= offset
    return offset

