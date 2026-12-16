"""WO-009 / ten-metre blast furnace, judgement irons and the sundered anvil."""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0,str(Path(__file__).resolve().parent))
from ch2_asset_craft import *
from ch2_asset_studio import Studio


def radius(h):
    profile=((0,2.85),(.66,2.86),(1,2.64),(3.5,2.57),(4.45,2.82),(5.33,2.77),
             (7.68,1.74),(8.12,1.65),(8.53,1.79),(9.45,1.65),(9.70,1.83),(10,1.84))
    for (a,r),(b,R) in zip(profile,profile[1:]):
        if h<=b:
            return r+(R-r)*(h-a)/(b-a)
    return profile[-1][1]


def band(m,z,r,width):
    for i in range(14):
        a,b=TAU*i/14,TAU*(i+1)/14
        m.sector((0,0,0),(a+.002,b-.002),(r-.06,r+.075),(z-width/2,z+width/2),'iron')
        for h in (z-width*.27,z+width*.27):
            x,y=cos(a+.13),sin(a+.13)
            m.rod((x*(r+.039),y*(r+.039),h),(x*(r+.124),y*(r+.124),h),.048,'edge',8)


def giant_anvil(m):
    # Two independent forgings with the same jagged interface and a visible open cleft.
    with m.transform(move(-.53,-4.24,.44)@rot('Z',-.13)):
        for side,dx in ((-1,-.23),(1,.23)):
            with m.transform(move(dx,0,0)@rot('Y',side*.035)):
                # Each ring is stacked from the base up. Half widths shape the waist and shoulders.
                levels=((.02,1.53,.82),(.19,1.58,.85),(.29,1.37,.74),(.42,1.24,.64),
                        (.59,.90,.48),(.88,.79,.47),(1.14,.86,.51),(1.37,1.24,.68),
                        (1.53,1.62,.77),(1.68,1.69,.79),(1.88,1.66,.78))
                rings=[]
                for i,(z,end,w) in enumerate(levels):
                    seam=.105*sin(i*.97)+.10
                    outline=[(seam-.11,-w),(side*(end-.14),-w),(side*end,-w*.79),(side*end,w*.80),
                             (side*(end-.14),w),(seam+.12,w),(seam-.14,.30*w),(seam+.14,-.14*w)]
                    if side<0:
                        outline.reverse()
                    rings.append([(x,y,z) for x,y in outline])
                m.loft(rings,'iron')
                for j in (0,1):
                    x=side*(.61+.55*j)
                    m.box((x,-.36,.31),(.25,.72,.095),'edge')
                if side<0:
                    # Square step into a gradually tapered smith's horn.
                    profiles=[(-1.37,1.57,.59,.31),(-1.70,1.61,.61,.32),(-1.93,1.61,.57,.295),
                              (-2.35,1.68,.40,.23),(-2.83,1.76,.23,.14),(-3.23,1.81,.034,.038)]
                    rr=[[(x,wy*cos(TAU*j/16),z+hz*sin(TAU*j/16)) for j in reversed(range(16))]
                        for x,z,wy,hz in profiles]
                    m.loft(rr,'edge')
                else:
                    m.box((1.89,0,1.72),(.79,1.35,.31),'edge',.048)
                    # Two dark hardy-hole sockets, each with a raised iron rim.
                    for y in (-.32,.32):
                        m.box((2.01,y,1.889),(.24,.23,.024),'soot',.012)
        # Chiselled setting inside the split; a crown-like angular, pulsing wrath seal.
        m.turned((.08,0,.98),[(0,.40),(.09,.48),(.17,.40),(.25,.33)],'bronze',9)
        for i in range(7):
            a=i*TAU/7
            m.rod((.08+.37*cos(a),.37*sin(a),1.12),(.08+.25*cos(a),.25*sin(a),1.69),.065,'bronze',7,.024)
        m.loft([[(.08+rx*cos(TAU*i/5+.42),ry*sin(TAU*i/5+.42),z) for i in range(5)]
                for z,rx,ry in ((1.17,.14,.24),(1.81,.19,.32),(2.04,.16,.24),(2.34,.022,.032))],'sigil')
        for side in (-1,1):
            claw=[(.08,-.26,1.29),(.08+side*.17,-.265,1.73),(.08+side*.22,-.17,2.09),(.08+side*.10,-.10,2.25)]
            for a,b in zip(claw,claw[1:]):
                m.rod(a,b,.045,'bronze',7,.026)
        glyph=[(-.02,-.27,1.88),(.10,-.30,2.03),(.06,-.23,2.05),(.15,-.15,2.18)]
        for a,b in zip(glyph,glyph[1:]):
            m.beam(a,b,.032,.027,'iron',.005)


def build():
    s=Studio('main_furnace')
    cy=2.01
    shell=Mesh('Ten_Metre_Basalt_Furnace',s.arch)
    hoop=Mesh('Riveted_Cast_Hoops_and_Ribs',s.arch)
    throat=Mesh('Firebox_Refractory_Arch',s.arch)
    with shell.transform(move(0,cy,0)),hoop.transform(move(0,cy,0)),throat.transform(move(0,cy,0)):
        for j in range(25):
            z=j*.40
            count=24 if j<19 else 20
            r=radius(z+.20)
            for i in range(count):
                a=(i+(j%2)*.5)*TAU/count
                mid=a+pi/count
                front=abs(math.atan2(sin(mid+pi/2),cos(mid+pi/2)))
                if .40<=z<2.81 and front<(.48 if z<2.0 else .35):
                    continue
                char='soot' if (z>8.4 and i%5!=0) or (z<3.1 and front<.63) else 'basalt'
                shell.sector((0,0,0),(a+.003,a+TAU/count-.003),(r-.46,r+rng.uniform(-.026,.026)),
                             (z+(.009 if j else 0),min(10,z+.400)),char)
        for z,width in ((.56,.22),(3.27,.32),(4.28,.27),(5.27,.37),(6.43,.28),(7.71,.28),(8.48,.24),(9.64,.34)):
            band(hoop,z,radius(z)+.035,width)
        for i in range(10):
            a=i*TAU/10+.04
            x,y=cos(a),sin(a)
            for lo,hi in ((.68,3.34),(3.34,4.38),(4.38,5.43),(5.43,7.78)):
                if y<-.82 and lo<1:
                    continue
                p=(x*(radius(lo)+.06),y*(radius(lo)+.06),lo)
                q=(x*(radius(hi)+.06),y*(radius(hi)+.06),hi)
                hoop.beam(p,q,.17,.15,'rust')
                hoop.rod(q,(q[0]+x*.09,q[1]+y*.09,hi),.103,'edge',8)
        # Refractory lining reveals a true recessed cauldron behind the port.
        for side in (-1,1):
            dressed_wall(throat,(side*1.04,-2.56),(side*1.04,-1.15),.45,1.34,.32,'brick')
            for j in range(3):
                throat.brick((side*1.13,-2.63,.65+j*.38),(.48,.66,.37),'basalt')
        for i in range(13):
            a,b=i*pi/13+.005,(i+1)*pi/13-.005
            throat.sector((0,-2.58,1.57),(a,b),(.91,1.38),(-.35,.34),
                          'brick' if i%4 else 'basalt',rot('X',pi/2))
        throat.box((0,-1.12,1.43),(1.99,.22,1.83),'soot')
        for i in range(29):
            x=rng.uniform(-.85,.85)
            throat.turned((x,rng.uniform(-2.39,-1.33),.58),[(0,.18),(.18,.21),(.33,.10)],'lava' if i%3 else 'soot',8)
        for i in range(9):
            x=(i-4)*.197
            throat.rod((x,-2.32,.65),(x*.91,-2.25,1.60+.54*(1-abs(x))),.032,'iron',9)
        # Top opening remains hollow, with a glow deep below the rim.
        throat.turned((0,0,8.72),[(0,1.24),(.05,1.25)],'lava',32)
        for j in range(73):
            a=rng.uniform(0,TAU)
            r=1.25*math.sqrt(rng.random())
            w=rng.uniform(.13,.34)
            throat.turned((r*cos(a),r*sin(a),8.73),[(0,w*.67),(.07,w),(.16,w*.66),(.22,w*.22)],
                          'soot' if j%5 else 'lava',7,rot('Z',a))
    shell.finish()
    hoop.finish()
    throat.finish()
    gallery=Mesh('Furnaceman_Gallery_and_Tuyeres',s.arch)
    with gallery.transform(move(0,cy,0)):
        start,end=math.radians(136),math.radians(247)
        for i in range(25):
            a=start+(end-start)*i/25
            b=start+(end-start)*(i+1)/25
            gallery.sector((0,0,0),(a+.002,b-.002),(2.78,3.66),(4.13,4.28),'tar')
        for i in range(8):
            a=start+(end-start)*i/7
            dx,dy=cos(a),sin(a)
            gallery.beam((2.64*dx,2.64*dy,3.24),(3.60*dx,3.60*dy,4.13),.15,.18,'iron')
            gallery.rod((3.56*dx,3.56*dy,4.16),(3.56*dx,3.56*dy,5.16),.048,'iron',10)
            if i:
                prev=start+(end-start)*(i-1)/7
                gallery.rod((3.56*cos(prev),3.56*sin(prev),5.09),(3.56*dx,3.56*dy,5.09),.053,'edge')
        for y in (-.38,.17):
            gallery.beam((-3.85,y,.015),(-3.62,y,4.30),.081,.087,'iron')
        for j in range(13):
            z=.27+j*.307
            x=-3.85+.23*z/4.30
            gallery.rod((x,-.412,z),(x,.196,z),.039,'edge',10)
        for side in (-1,1):
            x,y=side*1.58,-2.12
            gallery.rod((x,y,1.37),(x*1.19,y*1.2,1.65),.252,'rust',16,.37)
            gallery.rod((x*1.17,y*1.18,1.62),(x*1.22,y*1.23,1.70),.387,'iron',16)
            for j in range(6):
                gallery.rod((x*1.22-.20+j*.083,y*1.22,1.48),(x*1.22-.20+j*.083,y*1.22-.16,1.84),.024,'edge',8)
    gallery.finish()
    spill=Mesh('MoltenSlag_Tapping_Launder',s.props)
    path=[Vector(p) for p in ((0,-.57,.62),(.08,-1.24,.55),(.69,-1.94,.47),(1.65,-2.43,.37),
                             (2.53,-2.78,.26),(3.54,-3.18,.16),(4.14,-3.77,.08))]
    for j,(a,b) in enumerate(zip(path,path[1:])):
        lateral=Vector((-(b-a).y,(b-a).x,0)).normalized()
        for side in (-1,1):
            off=lateral*side*.51+Vector((0,0,.10))
            spill.beam(a+off,b+off,.25,.32,'basalt')
        spill.beam(a-Vector((0,0,.015)),b-Vector((0,0,.015)),.91,.128,'soot')
    # Continuous skin bends through the stone trough; islands of clinker break its surface.
    sections=[]
    for j,(a,b) in enumerate(zip(path,path[1:])):
        lateral=Vector((-(b-a).y,(b-a).x,0)).normalized()
        for k in range(7 if j==len(path)-2 else 6):
            p=a.lerp(b,k/6)
            section=[]
            for lane in range(9):
                u=(lane-4)/4
                q=p+lateral*(u*(.36+.035*cos(j+k*.8)))
                section.append((q.x,q.y,q.z+.105+.026*sin(j*2.6+k*.53+u*3)-.025*u*u))
            sections.append(section)
            if k%3==1:
                q=p+lateral*rng.uniform(-.30,.30)
                w=rng.uniform(.06,.16)
                spill.turned((q.x,q.y,q.z+.107),[(0,w*.75),(.034,w),(.073,w*.39)],'soot',7)
    verts=[v for sec in sections for v in sec]
    total=len(verts)
    faces=[(k*9+i,k*9+i+1,(k+1)*9+i+1,(k+1)*9+i) for k in range(len(sections)-1) for i in range(8)]
    faces=[tuple(reversed(f)) for f in faces]
    verts += [(x,y,z-.055) for x,y,z in verts]
    faces += [tuple(i+total for i in reversed(f)) for f in list(faces)]
    border=list(range(9))+[k*9+8 for k in range(1,len(sections))]+[total-1-i for i in range(1,9)]+[k*9 for k in range(len(sections)-2,0,-1)]
    faces += [(a,b,b+total,a+total) for a,b in zip(border,border[1:]+border[:1])]
    spill.piece(verts,faces,'lava')
    spill.finish()['surface_id']='MoltenSlag'
    apron=Mesh('Judgement_Dais_and_Chain_Stanchions',s.arch)
    with apron.transform(move(-.53,-4.24,0)):
        for j in range(3):
            segments=16
            r=3.23-.21*j
            for i in range(segments):
                a=(i+(j%2)*.5)*TAU/segments
                apron.sector((0,0,0),(a+.002,a+TAU/segments-.002),(.31,r),(j*.147,(j+1)*.147),'basalt')
        apron.turned((0,0,0),[(0,.34),(.44,.34)],'basalt',16)
    for side in (-1,1):
        x=side*3.47-.42
        for i,y in enumerate((-4.44,-1.02)):
            apron.turned((x,y,0),[(0,.51),(.16,.54),(.25,.39),(.56,.34),(.66,.27)],'basalt',10)
            apron.turned((x,y,.53),[(0,.26),(.16,.34),(.29,.24),(2.18,.21),(2.29,.30),
                                       (2.40,.29),(2.51,.18),(2.79,.033)],'iron',10)
            for z in (1.02,1.15,2.45,2.65):
                apron.hoop((x,y,z),.239,.050,'rust',n=16)
        for j in range(8):
            def sag(t):
                return (x,-4.44+3.42*t,2.58-1.02*4*t*(1-t))
            apron.chain(sag(j/8),sag((j+1)/8),.19,'iron')
        for j in range(14):
            a=j*TAU/8
            apron.hoop((x+.26*cos(a),-4.44+.26*sin(a),1.91+j*.037),.102,.030,'rust',
                       rot('Z',a)@rot('X',pi/2 if j%2 else .33),1.52,14,6)
    apron.finish()
    altar=Mesh('Wrath_Seal_and_Sundered_Great_Anvil',s.props)
    giant_anvil(altar)
    altar.finish()
    s.warm_pool((0,-.24,1.37),410,(1,.14,.015))
    s.warm_pool((0,cy,9.38),320,(1,.12,.012))
    s.warm_pool((-.39,-4.32,2.43),52,(1,.042,.008))
    s.save_and_render(dict(en='Furnace of the Wrath Seal',zh='黑砧主高炉与暴怒罪印',plate='04 / 05',
        eye='审判广场与出渣口',detail='断砧、嵌座与暴怒罪印',note='东北峰顶  ·  玄武岩高炉殿与炉前审判广场  /  POI 16–17'),
        math.radians(-66),((7.88,-12.83,1.70),(0,.27,3.39),30),
        ((1.20,-10.58,3.89),(-.63,-4.14,1.90),36))


if __name__ == '__main__':
    build()

