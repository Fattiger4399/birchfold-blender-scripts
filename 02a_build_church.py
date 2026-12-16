"""Birchfold • independent linkable church. Run in the designated background Blender."""
import math
import random
from collections import defaultdict
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / '02_assets/architecture' / 'arch_wooden_church.blend'
OUT = ROOT / 'renders/stage_2/church'
ASSET = 'Asset_Wooden_Church'
GRADE = -1.10  # Preview datum only; the linked collection carries its foundation to -3 m.
BOX_FACES = [(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]
BOX_SIGNS = np.array([(-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),(-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)])
# Batch disconnected *solid* components by carpentry task, not one Blender object/operator per shingle.
batches = defaultdict(lambda: ([],[],[],[],[]))
tint_rng = random.Random(988)


def srgb(h):
    c=np.frombuffer(bytes.fromhex(h.lstrip('#')),np.uint8)/255.
    return tuple(np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4))+(1.,)


def solid(group, vertices, faces, mat, bevel=.012):
    v=np.asarray(vertices,dtype=float); faces=[tuple(f) for f in faces]
    if not np.isfinite(v).all() or len(v)<4 or not faces: raise ValueError(f'Invalid geometry: {group}')
    vs,fs,mi,coords,tints=batches[group,bevel]; n=len(vs)
    # A physical fibre frame per board/shingle keeps procedural grain aligned even on diagonal braces.
    p=v-v.mean(axis=0); axes=np.linalg.eigh(p.T @ p)[1]
    offset=np.array([tint_rng.uniform(0,100) for _ in range(3)])
    coords.extend((p @ axes + offset).tolist()); tints.extend([tint_rng.random()]*len(v))
    vs.extend(v.tolist()); fs.extend(tuple(i+n for i in f) for f in faces);mi.extend([mat]*len(faces))


def box(group,center,size,mat,bevel=.012):
    solid(group,np.asarray(center)+BOX_SIGNS*(np.asarray(size)/2),BOX_FACES,mat,bevel)


def beam(group,a,b,width,depth,mat,bevel=.012):
    a,b=Vector(a),Vector(b); d=b-a
    if d.length<1e-6: raise ValueError(f'Zero length {group}')
    rot=np.asarray(d.to_track_quat('Z','Y').to_matrix()); mid=np.asarray((a+b)*.5)
    solid(group,mid+(BOX_SIGNS*[width/2,depth/2,d.length/2]) @ rot.T, BOX_FACES,mat,bevel)


def ring_mesh(group,rings,mat,bevel):
    n=len(rings[0]); vs=[p for ring in rings for p in ring]
    fs=[tuple(reversed(range(n))),tuple(range(len(vs)-n,len(vs)))]
    fs.extend((j*n+i,j*n+(i+1)%n,(j+1)*n+(i+1)%n,(j+1)*n+i) for j in range(len(rings)-1) for i in range(n))
    solid(group,vs,fs,mat,bevel)


def piece_material(name,family,low,high,metal=0,emit=0):
    mat=bpy.data.materials.new(name);mat.diffuse_color=srgb(high)
    t=mat.node_tree; p=t.nodes['Principled BSDF'];p.location=(620,90);t.nodes['Material Output'].location=(920,90)
    def node(kind,label,x,y):
        n=t.nodes.new(kind);n.label=label;n.location=(x,y);return n
    def ramp(link,colors,label,x,y):
        n=node('ShaderNodeValToRGB',label,x,y);r=n.color_ramp
        for i,(pos,col) in enumerate(colors):
            e=r.elements[i] if i<2 else r.elements.new(pos);e.position=pos;e.color=srgb(col)
        t.links.new(link,n.inputs[0]);return n.outputs[0]
    def noise(coord,scale,detail,warp,label,x,y):
        n=node('ShaderNodeTexNoise',label,x,y);n.inputs['Scale'].default_value=scale;n.inputs['Detail'].default_value=detail;n.inputs['Distortion'].default_value=warp
        t.links.new(coord,n.inputs['Vector']);return n.outputs['Fac']
    tc=node('ShaderNodeAttribute','Artisan grain frame',-1210,130);tc.attribute_name='fiber_space'
    coords=tc.outputs['Vector']; local=node('ShaderNodeTexCoord','Local weathering',-1210,-220).outputs['Object']
    grainy=family in ('wood','shingle');stone=family=='stone';glass=family=='glass'
    stretch=node('ShaderNodeVectorMath','Follow the length of each piece',-985,225);stretch.operation='MULTIPLY'
    stretch.inputs[1].default_value=(13,12,.95) if grainy else ((1.3,1.7,2.4) if stone else (2.,2.,2.))
    t.links.new(coords,stretch.inputs[0]);micro=stretch.outputs[0]
    grain=noise(micro,2.7 if grainy else 4.6,3.5,.28 if grainy else .14,'Split grain / mineral flecks',-755,225)
    variation=node('ShaderNodeAttribute','Individual board or stone',-730,525);variation.attribute_name='piece_tint'
    blend=node('ShaderNodeMixRGB','Stock variation',-445,360);blend.inputs[0].default_value=.30
    t.links.new(grain,blend.inputs[1]);t.links.new(variation.outputs['Fac'],blend.inputs[2]); shade=blend.outputs[0]
    if grainy:
        wave=node('ShaderNodeTexWave','Cut growth rings',-745,805);wave.bands_direction='Y'
        wave.inputs['Scale'].default_value=6.5;wave.inputs['Distortion'].default_value=4.2;wave.inputs['Detail Scale'].default_value=.55
        t.links.new(coords,wave.inputs[0]);annual=node('ShaderNodeMixRGB','Fine latewood lines',-390,625);annual.inputs[0].default_value=.15
        t.links.new(shade,annual.inputs[1]);t.links.new(wave.outputs['Fac'],annual.inputs[2]);shade=annual.outputs[0]
    p.inputs['Specular IOR Level'].default_value=.24 if grainy or stone else .50
    color=ramp(shade,[(.17,low),(.83,high)],'Weathered stock',-185,325)
    if family in ('shingle','stone'):
        weather=noise(local,1.35 if stone else 1.8,4,.35,'Patchy lichen',-755,-170)
        coverage=node('ShaderNodeMapRange','Sparse moss, not a painted green wash',-455,-115)
        for key,val in [('From Min',.56 if stone else .61),('From Max',.77),('To Max',.67 if stone else .37)]:coverage.inputs[key].default_value=val
        t.links.new(weather,coverage.inputs['Value']);m=node('ShaderNodeMixRGB','Lichen on weather face',85,255)
        t.links.new(coverage.outputs[0],m.inputs[0]);t.links.new(color,m.inputs[1]);m.inputs[2].default_value=srgb('62674a' if stone else '68715e');color=m.outputs[0]
    t.links.new(color,p.inputs['Base Color']);p.inputs['Metallic'].default_value=metal
    rr=node('ShaderNodeMapRange','Microsurface roughness',85,-45)
    rr.inputs['To Min'].default_value=.22 if metal or glass else .55;rr.inputs['To Max'].default_value=.50 if glass else .88
    t.links.new(grain,rr.inputs[0]);t.links.new(rr.outputs[0],p.inputs['Roughness'])
    fine=noise(micro,9.6 if grainy else 20.,2,.16,'Tool marks / broken grain',-455,-440)
    bump=node('ShaderNodeBump','Small relief in metres',340,-205);bump.inputs['Strength'].default_value=.21 if not glass else .12
    bump.inputs['Distance'].default_value=.024 if stone else (.003 if glass else .008);t.links.new(fine,bump.inputs['Height']);t.links.new(bump.outputs[0],p.inputs['Normal'])
    if glass:
        p.inputs['IOR'].default_value=1.46;p.inputs['Transmission Weight'].default_value=.12
        t.links.new(color,p.inputs['Emission Color']);p.inputs['Emission Strength'].default_value=emit
    return mat


def materials():
    recipes={
        'wood':('wood','443427','8c7055'),'frame':('wood','28251f','604d3c'),
        'trim':('wood','58412c','987b5d'),'door':('wood','453429','887051'),
        'endgrain':('wood','554636','998161'),'iron':('metal','292e30','535958',.7),
        'bronze':('metal','48372b','9d8054',.74),'ridge':('shingle','2c3738','526261'),
        'cut_edge':('shingle','394240','64726d'),'stone':('stone','42494b','93948b'),
        'capstone':('stone','535652','a2a193'),'joint':('stone','303531','50554d'),
        'glass':('glass','b17b44','edcb91',0,.60),'glass_honey':('glass','986237','deb078',0,.77),
        'glass_smoke':('glass','668383','bcb698',0,.32),'lamp':('glass','e08e44','ffda96',0,3.5)}
    for i,(a,b) in enumerate([('242e32','47585c'),('233135','475b5e'),('2f3533','545f59'),('293337','52636a'),('282e33','4c5961')]):
        recipes[f'shingle{i}']=('shingle',a,b)
    return {k:piece_material(k,*params) for k,params in recipes.items()}


def finish_meshes():
    for (name,bevel),(vs,fs,mi,coords,tints) in batches.items():
        vs=np.asarray(vs);lo,hi=vs.min(axis=0),vs.max(axis=0);origin=(lo+hi)/2;origin[2]=lo[2]
        data=bpy.data.meshes.new(name);data.from_pydata((vs-origin).tolist(),[],fs);data.update()
        if data.validate(verbose=False):raise ValueError(f'Invalid mesh repaired: {name}')
        obj=bpy.data.objects.new(name,data);asset.objects.link(obj);obj.parent=datum;obj.location=origin
        slots=list(dict.fromkeys(mi))
        for m in slots:data.materials.append(mats[m])
        ids={k:i for i,k in enumerate(slots)};data.polygons.foreach_set('material_index',np.array([ids[k] for k in mi],np.int32))
        for tag,typ,key,values in [('fiber_space','FLOAT_VECTOR','vector',coords),('piece_tint','FLOAT','value',tints)]:
            data.attributes.new(tag,typ,'POINT').data.foreach_set(key,np.asarray(values,'f').ravel())
        if bevel>0:
            b=obj.modifiers.new('Worn arrises','BEVEL');b.width=bevel;b.segments=1;b.limit_method='ANGLE';b.angle_limit=math.radians(26);b.harden_normals=True
            if any(k.startswith('shingle') for k in slots):
                data.materials.append(mats['cut_edge']);b.material=len(data.materials)-1
            normal=obj.modifiers.new('Face-weighted normals','WEIGHTED_NORMAL');normal.keep_sharp=True
    batches.clear()


stone_rng=random.Random(2051)

def fieldstone(group,cx,cy,w,d,z0,z1,mat,along_y=False):
    r=stone_rng; a,b=w/2,d/2;h=z1-z0
    # Eight unequal broken corners; top and bottom have different shoulders and a slight bedding tilt.
    dx=[r.uniform(.10,.32)*w for _ in range(4)];dy=[r.uniform(.10,.32)*d for _ in range(4)]
    path=[(-a+dx[0],-b),(a-dx[1],-b),(a,-b+dy[1]),(a,b-dy[2]),(a-dx[2],b),(-a+dx[3],b),(-a,b-dy[3]),(-a,-b+dy[0])]
    rings=[];grade=r.uniform(-.045,.045); drift=r.uniform(-.022,.022)
    for inset,t in [(.86,0),(1.,.22),(1.,.76),(.88,1.)]:
        ring=[]
        for x,y in path:
            u=x*inset+r.uniform(-.016,.016)+drift*t;v=y*inset+r.uniform(-.019,.019)
            z=z0+h*t+grade*x/max(w,.4)+r.uniform(-.018,.018)
            if z0<=-2.99:z=max(-3,z)
            if along_y:ring.append((cx-v,cy+u,z))
            else:ring.append((cx+u,cy+v,z))
        rings.append(ring)
    ring_mesh(group,rings,mat,.014)


def masonry_block(x0,x1,y0,y1,z0,z1,porch=False):
    r=stone_rng;part='Porch' if porch else 'Hall'; mat='stone'
    box(part+' · masonry heart',((x0+x1)/2,(y0+y1)/2,(z0+z1)/2-.055),(x1-x0-.39,y1-y0-.39,z1-z0-.11),'joint',.035)
    z=z0
    while z<z1-.005:
        h=min(z1-z,r.uniform(.255,.395))
        if z1-z-h<.23:h=z1-z
        cap=z+h>z1-.01
        for along_y,start,end,fixed,sign in [(False,x0,x1,y0,-1),(False,x0,x1,y1,1),(True,y0+.39,y1-.39,x0,-1),(True,y0+.39,y1-.39,x1,1)]:
            length=end-start;avg=1.05 if cap else .88;n=max(2,round(length/avg));weights=np.array([r.uniform(.56,1.4) for _ in range(n)]); widths=length*weights/weights.sum();u=start
            for w in widths:
                deep=(.49 if cap else .45)+r.uniform(-.035,.06);v=fixed-sign*(deep/2-.035-(.045 if cap else 0))+r.uniform(-.035,.035)
                cx,cy=(v,u+w/2) if along_y else (u+w/2,v)
                fieldstone(part+(' · coping stones' if cap else ' · dry-laid fieldstone'),cx,cy,w-.012,deep,z,z+h-.008,'capstone' if cap else mat,along_y)
                u+=w
        z+=h


def foundations():
    masonry_block(-8.12,8.12,-4.79,4.79,-3,0)
    masonry_block(-10.15,-7.97,-2.03,2.03,-3,-.025,True)
    for i in range(3):
        widths=(.72,1.02,.76,1.0) if i%2 else (1.14,.94,1.42);y=-1.75
        for w in widths:
            fieldstone('Porch · threshold flagstones',-9.82+i*.70,y+w/2,w,.73,-.14,.035,'capstone',True);y+=w
    # Buried cheek cores support exposed split stone treads on either a level preview or the rear slope.
    for i in range(7):
        x=-10.22-.355*i;top=-.08-.173*i
        box('Stair · buried core',(x,0,(top-3)/2),(.43,3.25,3+top-.05),'joint',.045)
        widths=(1.08,1.26,1.02) if i%2 else (1.49,1.87);at=-sum(widths)/2
        for w in widths:
            fieldstone('Stair · split granite treads',x-.04,at+w/2,w-.007,.47,top-.22,top,'capstone',True);at+=w
        for sign in (-1,1):
            fieldstone('Stair · cheek stones',x,sign*1.77,.43,.31,top-.36,top+.035,'stone')
    box('Hall · floor datum',(0,0,-.065),(15.88,9.11,.13),'wood')


def wall_panel(group,direction,station,outline,thickness,mat,bevel=.009):
    # Local horizontal axis and outward normal define both handedness and the actual reveal depth.
    nx,ny=direction;ux,uy=-ny,nx
    rings=[[(nx*(station+k)+ux*u,ny*(station+k)+uy*u,z) for u,z in outline] for k in (-thickness,0)]
    ring_mesh(group,rings,mat,bevel)


def cladding(direction,station,extent,upper,holes,breaks=(),bottom=.04,name='Hall · split stave boards'):
    rng=random.Random(100+int(station*11)+int(direction[0])*2+int(direction[1])*7)
    u=-extent
    while u<extent-1e-5:
        end=min(extent,u+rng.uniform(.20,.30));a=u+.004;b=end-.004
        cuts=sorted({a,b,*[t for t in breaks if a<t<b],*[t for cx,hw,_,_,_ in holes for t in (cx-hw,cx,cx+hw) if a<t<b]})
        station_out=station+rng.uniform(-.012,.012)
        for left,right in zip(cuts,cuts[1:]):
            if right-left<.00015:continue
            mid=(left+right)/2
            # At a tier change, both ends of this board strip belong to the same roof plane.
            ztop=lambda t:upper(t,mid)
            bands=[(bottom,bottom,ztop(left),ztop(right))]
            for cx,hw,sill,spring,apex in holes:
                if abs(mid-cx)<hw:
                    tip=lambda t:spring+(apex-spring)*(1-abs(t-cx)/hw)
                    newer=[]
                    for bl,br,tl,tr in bands:
                        if min(tl,tr)<=sill or max(bl,br)>=max(tip(left),tip(right)):newer.append((bl,br,tl,tr));continue
                        if sill>max(bl,br):newer.append((bl,br,sill,sill))
                        if min(tl,tr)>max(tip(left),tip(right)):newer.append((tip(left),tip(right),tl,tr))
                    bands=newer
            for bl,br,tl,tr in bands:
                if min(tl-bl,tr-br)>.001:
                    wall_panel(name,direction,station_out,[(left,bl),(right,br),(right,tr),(left,tl)],.19,'wood')
        u=end


def frame_and_cladding():
    windows=[(x,.60,1.22,2.60,3.47) for x in (-5.6,-1.9,1.9,5.6)]
    for sign in (-1,1):
        d=(0,sign);cladding(d,4.65,8,lambda u,m:4.15,windows)
        cladding(d,2.62,8,lambda u,m:7.35,[],bottom=6.19,name='Clerestory · stave panels')
        for z,w,h in [(.20,.33,.32),(.71,.19,.14),(3.83,.31,.24)]:
            box('Aisle · longitudinal rails',(0,sign*4.65,z),(16.18,w,h),'frame' if h>.2 else 'trim')
        for x in (-7.89,-3.76,0,3.76,7.89):
            box('Aisle · loadbearing staves',(x,sign*4.67,2.03),(.27,.32,3.85),'frame',.026)
            box('Aisle · post shoes',(x,sign*4.67,.43),(.36,.41,.50),'endgrain',.025)
            box('Aisle · post capitals',(x,sign*4.67,3.77),(.40,.40,.18),'trim',.022)
            for side in (-1,1):
                if abs(x+1.03*side)<7.93:
                    beam('Aisle · knee braces',(x,sign*4.7,2.77),(x+1.02*side,sign*4.7,3.86),.18,.20,'frame')
            box('Clerestory · upper staves',(x,sign*2.65,6.72),(.23,.20,1.0),'frame')
        box('Clerestory · eaves plates',(0,sign*2.64,7.12),(16.16,.25,.18),'trim')
    for sign in (-1,1):
        holes=[(0,1.1,.10,2.10,3.40),(0,.66,6.70,8.02,8.02)] if sign<0 else []
        def top(u,mid):return 10.32-abs(u)*3.40/3.10 if abs(mid)<2.62 else 6.38-(abs(u)-2.62)*2.76/2.60
        cladding((sign,0),8,4.65,top,holes,breaks=(-2.62,0,2.62))
        front=sign*8.02
        for y in (-4.5,-2.54,2.54,4.5):
            z=top(y,y)-.08;box('Gables · principal posts',(front,y,z/2),(.28,.26,z),'frame',.020)
        for z,w in [(3.95,9.16),(6.31,5.18)]:box('Gables · ties',(front,0,z),(.29,w,.26),'frame',.019)
        for s in (-1,1):
            beam('Gables · joined truss',(front,s*2.48,6.34),(front,s*.70,8.91),.18,.20,'frame')
            beam('Gables · lower braces',(front,s*3.98,4.20),(front,s*2.57,5.89),.18,.19,'trim')
    for s in (-1,1):
        x,y=-9.95,s*1.75
        box('Porch · post plinths',(x,y,.10),(.50,.50,.25),'capstone',.043)
        box('Porch · square staves',(x,y,1.70),(.29,.29,3.1),'frame',.027)
        for z,w,h in [(.30,.38,.15),(.47,.34,.09),(2.68,.33,.10),(2.89,.40,.19)]:box('Porch · carved collars',(x,y,z),(w,w,h),'trim',.018)
        beam('Porch · knee braces',(x,y,2.32),(x,-s*.86+s*1.75,3.21),.165,.17,'trim')
        beam('Porch · return braces',(x,y,2.36),(-9.09,y,3.12),.16,.16,'frame')
        box('Porch · side plates',(-9,y,3.15),(2.12,.26,.26),'frame',.018)
        beam('Porch · open pediment',(x,y,3.23),(x,0,4.79),.17,.19,'trim')
    box('Porch · lintel',(-9.96,0,3.19),(.27,3.80,.24),'frame',.02)
    beam('Porch · king post',(-9.96,0,3.27),(-9.96,0,4.81),.17,.18,'trim')


def roofs():
    """Build local-metre church roofwork using the caller's box, beam and solid."""
    import math
    import random

    rng = random.Random(718921)
    cx, well = -1.5, 0.98
    sh = tuple('shingle%d' % i for i in range(5))

    def prism(group, a, b, mat, bev):
        # Both rings follow the same outline; orient from the back ring to the front.
        n = len(a)
        norm = [sum((p[(k+1)%3] - q[(k+1)%3]) * (p[(k+2)%3] + q[(k+2)%3])
                    for p, q in zip(a, a[1:] + a[:1])) for k in range(3)]
        orient = sum(norm[k] * (b[0][k] - a[0][k]) for k in range(3))
        assert abs(orient) > 1e-12, group
        sides = [(i, (i+1)%n, (i+1)%n+n, i+n) for i in range(n)]
        faces = [tuple(reversed(range(n))), tuple(range(n, 2*n))] + sides
        solid(group, a+b, faces if orient > 0 else [f[::-1] for f in faces], mat, bev)

    def panel(group, at, x0, x1, v0, v1, low, high, mat, bev):
        uv = [(x0,v0), (x1,v0), (x1,v1), (x0,v1)]
        prism(group, [at(x,v,low) for x,v in uv], [at(x,v,high) for x,v in uv], mat, bev)

    def starter(group, at, x0, x1):
        # A cant strip supports the first course where there is no lower shingle.
        section = [(-.022,-.006),(.43,-.006),(.43,.004),(-.022,.032)]
        prism(group,[at(x0,v,h) for v,h in section],
              [at(x1,v,h) for v,h in section],'wood',.003)

    def intervals(a, b, lo, hi):
        while b-a > hi + lo*0.65:
            edge = a+rng.uniform(lo, hi)
            yield a, edge
            a = edge
        if b > a:
            yield a, b

    def shakes(group, at, x0, x1, start, stop, pitch, width, bias):
        # Taper the whole slip, not just its thickness: the next course steps over its head.
        batch = bias
        for left, right in intervals(x0, x1, width*.72, width*1.28):
            if rng.random() < .23:
                batch = rng.choice((1, 2, 2, 3))
            tone = max(0, min(4, batch+rng.choice((-1, 0, 0, 0, 0, 1))))
            l, r = left+.0035, right-.0035
            butt = start+rng.uniform(-.016, .015)
            head = min(stop, start+pitch*rng.uniform(1.46, 1.63))
            if head-butt < .035:
                continue
            w = r-l
            d = min(rng.uniform(.018,.052), .22*(head-butt))
            nick = min(.19*w, rng.uniform(.013,.044))
            shape = rng.random()
            if shape < .12:  # A split toe, narrower and less common than the clipped butts.
                toe = [(l,butt+d*.4),(l+nick,butt),(l+w*.53,butt+.004),
                       (l+w*.57,butt+d),(l+w*.59,butt+.004),(r,butt+.011)]
            elif shape < .32:
                toe = [(l,butt+d),(l+w*.28,butt+.008),(l+w*.68,butt),(r,butt+d*.72)]
            else:
                toe = [(l,butt+d),(l+nick,butt),(r-nick*.48,butt+rng.uniform(-.008,.008)),
                       (r,butt+d*.65)]
            uv = toe + [(r-rng.uniform(.001,.008),head),(l+rng.uniform(.001,.008),head)]
            lift = rng.uniform(.027,.033)
            def lower(v):
                return .002 + lift*(head-v)/(pitch*1.55)
            a = [at(x,v,lower(v)) for x,v in uv]
            b = [at(x,v,lower(v)+.011+.023*(head-v)/(pitch*1.55)) for x,v in uv]
            prism(group, a, b, sh[tone], .003)

    def slope(label, side, x0, x1, eave, peak, z0, z1, pierced=False):
        run, rise = eave-peak, z1-z0
        length = math.hypot(run,rise)
        co, si = run/length, rise/length
        cut = (eave-well)/co if pierced else length
        def at(x,v,h):
            return (x, side*(eave-co*v+si*h), z0+si*v+co*h)
        spans = [(x0,cx-well,length),(cx-well,cx+well,cut),(cx+well,x1,length)] if pierced else [(x0,x1,length)]
        for a,b,end in spans:
            panel(label+'_Sarking',at,a,b,0,end,-.084,0,'wood',.005)
        starter(label+'_Eave_Starter',at,x0,x1)
        rows = max(2, round(length/.325))
        starts = [-.025] + [length*i/rows+rng.uniform(-.016,.016) for i in range(1,rows)] + [length]
        for i in range(rows):
            v, pitch = starts[i], starts[i+1]-starts[i]
            ranges = spans if pierced and v+pitch*1.64 > cut else [(x0,x1,length)]
            for a,b,end in ranges:
                if end > v+.025:
                    shakes(label+'_HandSplit_Shakes', at, a,b,v,end,pitch,.345,rng.choice((1,2,2,3)))
        panel(label+'_Eave_Drip',at,x0,x1,-.018,.125,-.115,-.044,'trim',.008)
        count = max(2, round((x1-x0-.35)/.77))
        for i in range(count+1):
            x = x0+.18+(x1-x0-.36)*i/count
            end = cut if pierced and abs(x-cx) < well+.076 else length
            profile = [(-.073,-.08),(end,-.08),(end,-.251),(.18,-.251),
                       (.015,-.225),(-.073,-.181)]
            prism(label+'_Carved_Rafters',[at(x-.072,v,h) for v,h in profile],
                  [at(x+.072,v,h) for v,h in profile],'frame',.009)
            cap = [(x-.059,-.092),(x+.059,-.092),(x+.059,-.171),(x-.059,-.171)]
            prism(label+'_Rafter_Endgrain',[at(u,-.073,h) for u,h in cap],
                  [at(u,-.075,h) for u,h in cap],'endgrain',.001)
        for e in (-1,1):
            if label.startswith('Roof_Porch') and e == 1:
                continue  # East end dies into the nave gable.
            x = x0 if e < 0 else x1
            panel(label+'_Rake_Boards',at,x-.041,x+.041,-.046,length,-.207,.055,'trim',.009)
        if peak:
            panel(label+'_Head_Flashing',at,x0,x1,length-.14,length,.040,.079,'ridge',.005)

    def ridge(label, x0, x1, height, scale=1.):
        prof = [(-.205,-.105),(-.148,.028),(-.050,.145),(.050,.145),(.148,.028),
                (.205,-.105),(.166,-.135),(0,.061),(-.166,-.135)]
        def ring(x, raised=0.):
            return [(x,y*scale,height+(z+raised)*scale) for y,z in prof]
        for a,b in intervals(x0,x1,1.16,1.68):
            prism(label+'_Saddle_Caps',ring(a+.002),ring(b-.002),'ridge',.005)
            if a != x0:
                prism(label+'_Cap_Straps',ring(a-.020,.014),ring(a+.020,.014),'iron',.003)

    def finial(label,x,d,z,s):
        # Shallow hook cut from a single standing plank, rather than a needle on the ridge.
        silhouette = [(-.34,-.12),(.02,-.12),(.12,.035),(.15,.23),(.31,.39),
                      (.33,.49),(.18,.44),(.07,.36),(.105,.54),(.04,.57),
                      (-.04,.37),(-.11,.17),(-.23,.07)]
        def outline(y):
            return [(x+d*u*s,y*s,z+h*s) for u,h in silhouette]
        prism(label+'_Carved_Finial',outline(-.051),outline(.051),'trim',.009)

    for side, face in ((-1,'South'),(1,'North')):
        slope('Roof_Aisle_'+face,side,-8.55,8.55,5.22,2.62,3.62,6.38)
        slope('Roof_Nave_'+face,side,-8.55,8.55,3.10,0.,6.92,10.32,True)
        slope('Roof_Porch_'+face,side,-10.35,-7.95,2.20,0.,3.05,5.00)
    ridge('Roof_Nave_West',-8.55,cx-well,10.32)
    ridge('Roof_Nave_East',cx+well,8.55,10.32)
    ridge('Roof_Porch',-10.35,-7.95,5.,.82)
    finial('Roof_Nave_West',-8.47,-1,10.38,1.)
    finial('Roof_Nave_East',8.47,1,10.38,1.)
    finial('Roof_Porch',-10.28,-1,5.03,.64)

    def lathe(label, profile, mat, bevel, segments=40):
        verts = [(cx+r*math.cos(j*math.tau/segments),r*math.sin(j*math.tau/segments),z)
                 for r,z in profile for j in range(segments)]
        faces = [tuple(reversed(range(segments)))]
        for k in range(len(profile)-1):
            for j in range(segments):
                a = k*segments+j
                b = k*segments+(j+1)%segments
                faces.append((a,b,b+segments,a+segments))
        faces.append(tuple(range(len(verts)-segments,len(verts))))
        solid(label,verts,faces,mat,bevel)

    def tp(nx,ny,u,d,z):
        return (cx+ny*u+nx*d,-nx*u+ny*d,z)

    def tbox(label,nx,ny,u,d,z,width,depth,height,mat,bev):
        size = (depth,width,height) if nx else (width,depth,height)
        box(label,tp(nx,ny,u,d,z),size,mat,bev)

    cardinals = ((1,0), (0,1), (-1,0), (0,-1))
    box('Tower_Bell_Floor',(cx,0,10.60),(2.17,2.17,.16),'frame',.013)
    for nx,ny in cardinals:
        def P(u,d,z):
            return tp(nx,ny,u,d,z)
        for j in range(10):
            u = -1.+.20*(j+.5)
            low = 10.32-3.40/3.10*(abs(u)+.10 if nx else 1.02)-.075
            tbox('Tower_Curb_Planking',nx,ny,u,1.003,(10.55+low)*.5,.197,.105,10.55-low,'wood',.005)
        # The step flashing rises over both gables of the hole; no ridge runs through the chamber.
        for s in (-1,1):
            a,b = P(s*1.039,1.064,9.224),P(0,1.064,10.351 if nx else 9.224)
            beam('Tower_Roof_Step_Flashing',a,b,.096,.088,'ridge',.005)
        tbox('Tower_Open_Rails',nx,ny,0,1.00,10.79,2.06,.16,.16,'trim',.013)
        tbox('Tower_Open_Rails',nx,ny,0,1.00,12.69,2.12,.19,.22,'trim',.013)
        for s in (-1,1):
            u0,u1 = (.565,.911) if s==1 else (-.911,-.565)
            tbox('Tower_Louvre_Stiles',nx,ny,s*.555,.987,11.72,.052,.102,1.75,'frame',.005)
            for j in range(7):
                z = 10.99+j*.231
                section = [(.897,z+.067),(1.10,z-.021),(1.10,z-.055),(.897,z+.033)]
                prism('Tower_Half_Open_Louvre_Blades',[P(u0,d,h) for d,h in section],
                      [P(u1,d,h) for d,h in section],'wood',.005)
            beam('Tower_Knee_Braces',P(s*.92,1.,12.19),P(s*.54,1.,12.61),.092,.105,'frame',.009)
    for sx in (-1,1):
        for sy in (-1,1):
            x,y = cx+sx*.974,sy*.974
            box('Tower_Corner_Staves',(x,y,10.93),(.189,.189,3.54),'frame',.012)
            box('Tower_Capital_Necks',(x,y,12.45),(.222,.222,.075),'trim',.007)
            box('Tower_Capital_Blocks',(x,y,12.55),(.249,.249,.119),'wood',.009)
    box('Tower_Yoke_Timber',(cx,0,12.22),(1.57,.223,.201),'frame',.022)
    for s in (-1,1):
        box('Tower_Axle_Bearers',(cx+s*.963,0,12.19),(.153,1.96,.14),'frame',.012)
        box('Tower_Iron_Gudgeons',(cx+s*.877,0,12.24),(.304,.108,.115),'iron',.021)
        box('Tower_Yoke_Bands',(cx+s*.257,0,12.20),(.072,.237,.263),'iron',.009)
        beam('Tower_Bell_Crown_Lugs',(cx+s*.247,0,12.105),(cx+s*.106,0,11.986),.068,.082,'bronze',.013)
    # Inner ceiling -> mouth -> sound bow -> shoulder. Both the hollow lip and clapper read from below.
    lathe('Tower_Cast_Bell',[(.105,11.905),(.206,11.861),(.252,11.789),(.288,11.605),
          (.329,11.412),(.409,11.231),(.487,11.132),(.501,11.098),(.540,11.087),
          (.555,11.108),(.547,11.142),(.497,11.189),(.489,11.204),(.496,11.217),
          (.487,11.232),(.473,11.234),(.415,11.331),(.357,11.507),(.320,11.710),
          (.299,11.811),(.306,11.822),(.303,11.838),(.289,11.842),(.267,11.905),
          (.207,11.955),(.121,11.978),(.097,12.005)],'bronze',.003,48)
    lathe('Tower_Bell_Clapper',[(.039,10.984),(.067,11.007),(.091,11.060),(.097,11.102),
          (.082,11.148),(.043,11.179),(.028,11.216),(.029,11.921)],'iron',.004,24)

    # A flared curb roof throws rain clear of the louvres; the steeper upper broach sits on it.
    tiers = ((1.34,.86,12.77,13.12,2),(.86,.075,13.12,15.41,9))
    for nx,ny in cardinals:
        tbox('Tower_Canopy_Eave',nx,ny,0,1.28,12.754,2.64,.12,.11,'trim',.009)
        for r0,r1,z0,z1,rows in tiers:
            length = math.hypot(r0-r1,z1-z0)
            co,si = (r0-r1)/length,(z1-z0)/length
            def skin(t,v,h):
                radius = r0-co*v
                return tp(nx,ny,t*radius,radius+si*h,z0+si*v+co*h)
            panel('Tower_Spire_Sarking',skin,-1,1,0,length,-.078,0,'wood',.004)
            if z0 == tiers[0][2]:
                starter('Tower_Spire_Eave_Starter',skin,-1,1)
            for row in range(rows):
                start, pitch = row*length/rows,length/rows
                radius = r0-co*start
                def slip(x,v,h):
                    return skin(x/radius,v,h)
                shakes('Tower_Spire_Shakes',slip,-radius,radius,start,length,pitch,.27,2)
            a = tp(nx,ny,r0,r0,z0+.036)
            b = tp(nx,ny,r1,r1,z1+.036)
            beam('Tower_Spire_Hip_Rolls',a,b,.089,.092,'ridge',.018)
    lathe('Tower_Spire_Socket',[(.118,15.345),(.127,15.391),(.101,15.437),(.081,15.532)],'iron',.004,12)
    cross = [(-.057,15.435),(.057,15.435),(.052,15.925),(.304,15.925),(.337,15.904),
             (.337,16.049),(.303,16.029),(.052,16.029),(.052,16.236),(.071,16.299),
             (-.071,16.299),(-.052,16.236),(-.052,16.029),(-.303,16.029),(-.337,16.049),
             (-.337,15.904),(-.304,15.925),(-.052,15.925)]
    def cross_face(d):
        return [(cx+.259*u+.966*d,.966*u-.259*d,z) for u,z in cross]
    prism('Tower_Wooden_Cross',cross_face(-.041),cross_face(.041),'trim',.009)


def openings():
    """Church joinery. Mounting depth is signed: positive points outdoors."""
    from math import atan2, cos, pi, sin, sqrt, tau

    def west(u, z, d):
        return (-8 - d, -u, z)

    def mesh(p, group, uv, caps, back, front, mat, bevel):
        # In every mounting plane, right cross up points towards the viewer.
        n = len(uv)
        assert front > back and all(sum(uv[i][0]*uv[j][1] - uv[i][1]*uv[j][0]
            for i, j in zip(f, f[1:] + f[:1])) > 1e-10 for f in caps), group
        vertices = [p(u, z, d) for d in (back, front) for u, z in uv]
        faces = [tuple(reversed(f)) for f in caps]
        faces.extend(tuple(i + n for i in f) for f in caps)
        edges = set()
        for f in caps:
            for i, j in zip(f, f[1:] + f[:1]):
                if (j, i) in edges:
                    edges.remove((j, i))
                else:
                    edges.add((i, j))
        faces.extend((i, j, j + n, i + n) for i, j in sorted(edges))
        solid(group, vertices, faces, mat, bevel)

    def plate(p, group, uv, back, front, mat, bevel):
        area2 = sum(x * b - y * a for (x, y), (a, b) in zip(uv, uv[1:] + uv[:1]))
        f = list(range(len(uv)))
        mesh(p, group, uv, [f if area2 > 0 else f[::-1]], back, front, mat, bevel)

    def band(p, group, outer, inner, back, front, mat, bevel, closed=False):
        n = len(outer)
        faces = [(i, n + i, n + (i + 1) % n, (i + 1) % n)
                 for i in range(n if closed else n - 1)]
        mesh(p, group, outer + inner, faces, back, front, mat, bevel)

    def arc(r, spring, tip, sill, linear=False):
        h = tip - spring
        c = (h * h - r * r) / (2 * r)
        angle = atan2(h, c)
        half = [(-r, sill), (-r, spring)]
        for i in range(1, 16):
            t = i / 16
            half.append((-r * (1 - t), spring + h * t) if linear else
                        (c - (r + c) * cos(angle * t), spring + (r + c) * sin(angle * t)))
        return half + [(0, tip)] + [(-u, z) for u, z in reversed(half)]

    def archtop(u, r, spring, tip):
        c = ((tip - spring) ** 2 - r * r) / (2 * r)
        return spring + sqrt(max(0, (r + c) ** 2 - (abs(u) + c) ** 2))

    def board(p, group, a, b, base, r, spring, tip, back, front, mat, bevel):
        us = [b + (a - b) * i / 8 for i in range(9)]
        plate(p, group, [(a, base), (b, base)] + [(u, archtop(u, r, spring, tip)) for u in us],
              back, front, mat, bevel)

    def rect(p, group, a, b, lo, hi, back, front, mat, bevel):
        plate(p, group, [(a, lo), (b, lo), (b, hi), (a, hi)], back, front, mat, bevel)

    def circle(uc, zc, radius, n=48):
        return [(uc + radius * cos(tau*i/n), zc - radius * sin(tau*i/n)) for i in range(n)]

    def bar(p, group, u1, z1, d1, u2, z2, d2, w, h, mat, bevel):
        beam(group, p(u1, z1, d1), p(u2, z2, d2), w, h, mat, bevel)

    def ring_pull(uc):
        n, m = 28, 8
        verts = []
        for i in range(n):
            a = tau * i / n
            for j in range(m):
                b = tau * j / m
                verts.append(west(uc + (.063 + .013*cos(b))*cos(a),
                                  1.26 + (.080 + .013*cos(b))*sin(a),
                                  -.219 + .013*sin(b) + .012*sin(a)))
        faces = [(i*m+j, ((i+1)%n)*m+j, ((i+1)%n)*m+(j+1)%m, i*m+(j+1)%m)
                 for i in range(n) for j in range(m)]
        solid('Door_ring_pulls', verts, faces, 'iron', 0)

    door_base = .10
    cut = arc(1.10, 2.10, 3.40, door_base, True)
    reveal = arc(.895, 1.860, 3.030, door_base)
    band(west, 'Door_cut_liner', cut, reveal, -.425, .012, 'wood', .003)
    band(west, 'Door_architrave', arc(1.145, 2.035, 3.45, door_base),
         arc(.912, 1.877, 3.055, door_base), -.012, .071, 'frame', .012)
    band(west, 'Door_outer_bead', arc(1.16, 2.04, 3.47, door_base),
         arc(1.113, 2.023, 3.414, door_base), .041, .094, 'trim', .009)
    band(west, 'Door_rebate', arc(.924, 1.893, 3.075, .147),
         arc(.856, 1.830, 2.960, .147), -.378, -.271, 'trim', .009)
    rect(west, 'Door_oak_threshold', -1.115, 1.115, door_base, .161, -.442, .143, 'endgrain', .013)
    for s in (-1, 1):
        rect(west, 'Door_jamb_feet', *sorted((s*.91, s*1.166)), .14, .398, .025, .112, 'frame', .012)
        rect(west, 'Door_imposts', *sorted((s*.911, s*1.153)), 1.994, 2.061, .034, .099, 'trim', .008)
        a, b = sorted((s*.007, s*.888))
        board(west, 'Door_leaf_cores', a, b, .151, .890, 1.865, 3.017, -.439, -.370, 'frame', .003)
        for i in range(5):
            u0, u1 = sorted((s*(.009 + i*.176), s*(.009 + (i+1)*.176 - .004)))
            board(west, 'Door_cleft_boards', u0, u1, .156, .890, 1.865, 3.017,
                  -.377, -.347 + .0015*(i % 3), 'door', .003)
        for z in (.68, 1.76):
            outline = [(.861,-.050),(.753,-.043),(.717,-.026),(.405,-.022),(.299,-.034),
                       (.237,0),(.299,.034),(.405,.022),(.717,.026),(.753,.043),(.861,.050)]
            plate(west, 'Door_forged_straps', [(s*u, z+h) for u, h in outline], -.350, -.323, 'iron', .004)
            for u in (.32, .535, .763):
                plate(west, 'Door_hammered_rivets', circle(s*u, z, .014, 8), -.325, -.308, 'iron', .003)
            rect(west, 'Door_pintles', *sorted((s*.828, s*.862)), z-.073, z+.073, -.335, -.291, 'iron', .010)
        u = s*.171
        plate(west, 'Door_escutcheons', [(u,1.398),(u+.054,1.345),(u+.041,1.286),
              (u,1.248),(u-.041,1.286),(u-.054,1.345)], -.349, -.314, 'iron', .007)
        plate(west, 'Door_pull_staples', circle(u, 1.338, .025, 12), -.32, -.199, 'bronze', .006)
        ring_pull(u)

    def lantern(u):
        x, y, _ = west(u, 0, .34)
        def turned(group, rings, mat, bevel, sides=6):
            verts = [(x+r*cos(tau*i/sides), y+r*sin(tau*i/sides), z)
                     for z, r in rings for i in range(sides)]
            faces = [tuple(reversed(range(sides))), tuple(range(len(verts)-sides, len(verts)))]
            for j in range(len(rings)-1):
                for i in range(sides):
                    a, b = j*sides+i, j*sides+(i+1)%sides
                    faces.append((a,b,b+sides,a+sides))
            solid('Lamp_'+group, verts, faces, mat, bevel)
        plate(west, 'Lamp_wall_plates', [(u,2.842),(u+.067,2.788),(u+.06,2.513),
              (u,2.458),(u-.06,2.513),(u-.067,2.788)], -.023, .056, 'iron', .009)
        bar(west,'Lamp_wall_arms',u,2.766,.035,u,2.766,.343,.032,.032,'iron',.006)
        bar(west,'Lamp_knees',u,2.554,.052,u,2.761,.296,.026,.026,'iron',.005)
        bar(west,'Lamp_hangers',u,2.768,.34,u,2.653,.34,.021,.021,'iron',.004)
        turned('bottom', [(2.111,.026),(2.145,.056),(2.171,.134),(2.204,.132)], 'iron', .005)
        turned('lit_chimneys', [(2.197,.060),(2.265,.087),(2.414,.072),(2.463,.032)], 'lamp', .003, 12)
        turned('opal_lights', [(2.195,.117),(2.524,.151)], 'lamp', .003)
        for i in range(6):
            c, s = cos(tau*i/6), sin(tau*i/6)
            beam('Lamp_cage_ribs',(x+.12*c,y+.12*s,2.19),(x+.154*c,y+.154*s,2.53),.017,.017,'iron',.003)
        turned('caps', [(2.517,.161),(2.543,.177),(2.568,.169),(2.642,.067),(2.661,.032)], 'iron', .005)
        turned('cap_collars', [(2.544,.179),(2.555,.177)], 'bronze', .002)
    for u in (-1.52, 1.52):
        lantern(u)

    for side in (-1, 1):
        for bay, xc in enumerate((-5.6, -1.9, 1.9, 5.6)):
            def p(u, z, d):
                return (xc-side*u, side*(4.65+d), z)
            g = 'Lancet_' + ('N' if side == 1 else 'S') + str(bay+1) + '_'
            band(p,g+'liner',arc(.60,2.60,3.47,1.22,True),arc(.468,2.48,3.235,1.22),-.286,.01,'wood',.003)
            band(p,g+'hood',arc(.643,2.555,3.497,1.242),arc(.477,2.49,3.251,1.242),-.009,.069,'frame',.009)
            band(p,g+'drip_bead',arc(.656,2.569,3.518,1.25),arc(.623,2.549,3.478,1.25),.045,.084,'trim',.006)
            band(p,g+'glazing_stop',arc(.476,2.485,3.254,1.27),arc(.431,2.449,3.184,1.27),-.266,-.193,'trim',.005)
            rect(p,g+'sill',-.695,.695,1.198,1.293,-.295,.173,'frame',.012)
            rect(p,g+'sill_nose',-.705,.705,1.242,1.294,.139,.191,'trim',.007)
            r, spring, tip = .457, 2.473, 3.22
            bars = (1.815, 2.367)
            for col in range(3):
                a, b = r*(2*col/3-1), r*(2*(col+1)/3-1)
                for row, (lo, hi) in enumerate(zip((1.275,)+bars, bars+(tip,))):
                    shade = (bay + col*2 + row*3 + (side==1)) % 9
                    mat = 'glass_smoke' if shade==0 else ('glass_honey' if shade in (3,6) else 'glass')
                    if row == 2:
                        board(p,g+mat,a,b,lo,r,spring,tip,-.264,-.239,mat,.0015)
                    else:
                        rect(p,g+mat,a,b,lo,hi,-.264,-.239,mat,.0015)
            for u in (-r/3,r/3):
                rect(p,g+'cames',u-.011,u+.011,1.284,archtop(u,r,spring,tip),-.246,-.207,'iron',.003)
            for z in bars:
                rect(p,g+'saddle_bars',-r,r,z-.015,z+.015,-.228,-.201,'iron',.004)
            # A single fork crowns the centre light without masking its glow.
            for s in (-1, 1):
                bar(p,g+'crown_fork',0,2.71,-.214,s*r/3,2.875,-.214,.021,.021,'iron',.003)

    zc, n = 7.36, 64
    rim = circle(0, zc, 1, n)
    square = [(u*.66/max(abs(u),abs(z-zc)), zc+(z-zc)*.66/max(abs(u),abs(z-zc))) for u,z in rim]
    band(west,'Rose_square_liner',square,circle(0,zc,.526,n),-.198,.012,'wood',.003,True)
    band(west,'Rose_carved_rim',circle(0,zc,.686,n),circle(0,zc,.532,n),-.018,.084,'frame',.012,True)
    band(west,'Rose_outer_bead',circle(0,zc,.694,n),circle(0,zc,.658,n),.051,.105,'trim',.007,True)
    band(west,'Rose_inner_lip',circle(0,zc,.55,n),circle(0,zc,.501,n),-.165,-.074,'trim',.006,True)
    def foil(delta):
        return [((.321+delta+.105*cos(4*tau*i/n))*cos(tau*i/n),
                 zc-(.321+delta+.105*cos(4*tau*i/n))*sin(tau*i/n)) for i in range(n)]
    band(west,'Rose_clear_glass',circle(0,zc,.528,n),foil(0),-.174,-.15,'glass',.0015,True)
    plate(west,'Rose_honey_foil',foil(0),-.174,-.15,'glass_honey',.0015)
    band(west,'Rose_quatrefoil',foil(.023),foil(-.018),-.154,-.086,'frame',.006,True)
    for i in range(4):
        c, s = cos(i*pi/2), sin(i*pi/2)
        bar(west,'Rose_four_ties',.431*c,zc+.431*s,-.114,.518*c,zc+.518*s,-.114,.029,.029,'frame',.004)


def studio_object(name,data,collection):
    obj=bpy.data.objects.new(name,data);collection.objects.link(obj);return obj


def aim(obj,target):
    obj.rotation_euler=(Vector(target)-obj.location).to_track_quat('-Z','Y').to_euler()


def light(collection,name,kind,where,color,watts,size,target=None):
    data=bpy.data.lights.new(name,kind);data.energy=watts;data.color=color
    if kind=='AREA':data.shape='DISK';data.size=size
    else:data.shadow_soft_size=size
    o=studio_object(name,data,collection);o.location=where
    if target is not None:aim(o,target)
    return o


def fit_camera(cam,points,margin):
    # Camera shift rather than upward keystone keeps the hero view at real eye height.
    inv=np.asarray(cam.rotation_euler.to_matrix());p=(points-np.asarray(cam.location)) @ inv
    if cam.data.type=='PERSP':
        if np.max(p[:,2])>=0:raise ValueError('Subject behind camera')
        xy=p[:,:2]/-p[:,2:3]
    else:xy=p[:,:2]
    lo,hi=xy.min(axis=0),xy.max(axis=0);span=max(hi[0]-lo[0],(hi[1]-lo[1])*16/9)/margin
    if cam.data.type=='PERSP':cam.data.lens=cam.data.sensor_width/span
    else:cam.data.ortho_scale=span
    cam.data.shift_x,cam.data.shift_y=(hi+lo)/2/span


def make_studio(scene,vertices):
    studio=bpy.data.collections.new('Preview_Studio');scene.collection.children.link(studio)
    sweep=[(-80,GRADE),(11,GRADE)]+[(11+11*math.sin(a),GRADE+11*(1-math.cos(a))) for a in np.linspace(0,math.pi/2,33)[1:]]+[(22,65)]
    vs=[(.8*d-.6*u,.6*d+.8*u,z) for d,z in sweep for u in (-75,75)]
    floor=bpy.data.meshes.new('Seamless matte sweep');floor.from_pydata(vs,[],[(2*i,2*i+2,2*i+3,2*i+1) for i in range(len(sweep)-1)]);floor.update()
    floor.polygons.foreach_set('use_smooth',np.ones(len(floor.polygons),bool));studio_object('Preview · neutral grade',floor,studio)
    m=bpy.data.materials.new('Preview · stone grey');m.diffuse_color=srgb('797d7e');p=m.node_tree.nodes['Principled BSDF'];p.inputs['Base Color'].default_value=m.diffuse_color;p.inputs['Roughness'].default_value=.94
    p.inputs['Emission Color'].default_value=srgb('757d83');p.inputs['Emission Strength'].default_value=.42;floor.materials.append(m)
    world=bpy.data.worlds.new('Birchfold · evening studio');scene.world=world;bg=world.node_tree.nodes['Background'];bg.inputs['Color'].default_value=srgb('a8b3bd');bg.inputs['Strength'].default_value=.42
    light(studio,'Dusk · southwest key','AREA',(-15,-11,12),(1,.80,.64),6500,8,(-1,0,4))
    light(studio,'Sky · cool softbox','AREA',(3,-14,14),(.69,.82,1.),2500,11,(1,0,5))
    light(studio,'Horizon · rim','AREA',(4,10,17),(1,.87,.71),6800,10,(0,0,7))
    def camera(name,eye,target,is_ortho=False):
        data=bpy.data.cameras.new(name);data.type='ORTHO' if is_ortho else 'PERSP';data.sensor_fit='HORIZONTAL';data.clip_end=350
        cam=studio_object(name,data,studio);cam.location=eye;aim(cam,target);return cam
    hero=camera('01_church_hero_34',(-29,-25.5,GRADE+1.7),(-1,0,GRADE+3.8))
    fit_camera(hero,vertices,.89)
    at=Vector((-1.5,0,6));off=Vector((-21,-26,math.hypot(21,26)))
    tactic=camera('02_church_tactical_45',at+off,at,True);fit_camera(tactic,vertices,.89)
    close=camera('03_church_closeup_detail',(-16,-12,2.08),(-7.72,-2.56,2.19));close.data.lens=55
    return [hero,tactic,close]


def build():
    global asset,datum,mats
    bpy.ops.wm.read_factory_settings(use_empty=True);scene=bpy.context.scene
    scene.unit_settings.system='METRIC';asset=bpy.data.collections.new(ASSET);scene.collection.children.link(asset)
    asset.asset_mark();asset.asset_data.description='Birchfold stave church. Hall floor datum at (0,0,0); dry-laid foundation to -3 m. Entrance west (-X).'
    asset.asset_data.tags.new('Architecture');asset.asset_data.tags.new('Birchfold')
    datum=studio_object('Church · hall floor datum',None,asset);datum.empty_display_type='PLAIN_AXES';datum.empty_display_size=.55
    mats=materials();foundations();frame_and_cladding();roofs();openings()
    visible_verts=np.concatenate([np.asarray(val[0]) for val in batches.values()]);visible_verts=visible_verts[visible_verts[:,2]>=GRADE-.03]
    finish_meshes()
    for s in [-1,1]:
        lamp=light(asset,f'Porch · amber pool {s:+}','POINT',(-8.55,s*1.52,2.38),(1,.53,.23),53,.17);lamp.parent=datum
    cams=make_studio(scene,visible_verts)
    scene.render.engine='BLENDER_EEVEE';scene.eevee.taa_render_samples=64;scene.eevee.shadow_ray_count=4
    scene.eevee.use_raytracing=True;scene.eevee.use_fast_gi=True;scene.eevee.fast_gi_distance=2.0
    bpy.context.view_layer.eevee.ambient_occlusion_distance=1.4
    scene.view_settings.view_transform='AgX';scene.view_settings.look='AgX - Medium High Contrast'
    scene.render.resolution_x=1280;scene.render.resolution_y=720;scene.render.resolution_percentage=100
    scene.render.image_settings.file_format='PNG';scene.render.image_settings.color_mode='RGB'
    scene.frame_end=len(cams)
    for i,c in enumerate(cams,1):scene.timeline_markers.new(c.name,frame=i).camera=c
    scene.frame_set(1);scene.camera=cams[0];scene.render.filepath='//../renders/stage_2/church/'+cams[0].name+'.png'
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type=='VIEW_3D':
                view=area.spaces.active;view.region_3d.view_perspective='CAMERA';view.region_3d.view_location=(0,0,5);view.region_3d.view_distance=27
                view.shading.color_type='MATERIAL';view.overlay.show_overlays=False
    LIB.parent.mkdir(exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    bpy.context.preferences.filepaths.save_version=0  # Generated library; the build script is the editable source.
    bpy.ops.wm.save_as_mainfile(filepath=str(LIB),compress=True)
    for i,c in enumerate(cams,1):
        scene.frame_set(i);scene.camera=c;scene.render.filepath=str(OUT/(c.name+'.png'));bpy.ops.render.render(write_still=True)


if __name__=='__main__': build()
