"""Carpentry, dressed masonry and ironwork used by Blackanvil workshops."""
from ch2_asset_geometry import *


def dressed_wall(m, a, b, bottom, height, depth, mat='stone', course=.38, block=.86):
    a, b = Vector(a),Vector(b)
    vec = b-a
    length = vec.length
    angle = math.atan2(vec.y,vec.x)
    rows = max(1,round(height/course))
    with m.transform(move(a.x,a.y,bottom)@rot('Z',angle)):
        for j in range(rows):
            x = 0
            while x < length-.015:
                width = min(length-x, block*(rng.uniform(.78,1.24) if x or j%2==0 else .55))
                if 0 < length-x-width < .26:
                    width = length-x
                m.brick((x+width/2,0,(j+.5)*height/rows),
                        (max(.02,width-.016),depth+rng.uniform(-.035,.035),height/rows-.014),mat)
                x += width


def masonry_ring(m, c, r, thickness, height, rows, count, mat='stone'):
    for j in range(rows):
        for i in range(count):
            a = (i+.5*(j%2))*TAU/count
            rr = r+rng.uniform(-.025,.025)
            m.sector(c,(a+.004,a+TAU/count-.004),(rr-thickness,rr),
                     (height*j/rows+.012,height*(j+1)/rows-.008),mat)


def wheel(m, c, radius, kind):
    """Vertical wheel on a Y axle. Paired rims, hubs, hand-fitted fasteners."""
    water = kind == 'water'
    wood = 'oak' if water else 'iron'
    depth = radius*(.35 if water else .31)
    sides = 32 if water else 24
    with m.transform(move(*c)):
        for side in (-1,1):
            y = side*depth/2
            for i in range(sides):
                a,b = i*TAU/sides,(i+1)*TAU/sides
                m.sector((0,y,0),(a+.002,b-.002),(radius*.83,radius*.97),
                         (-depth*.095,depth*.095),wood,rot('X',pi/2))
            for rr in (.84,.969):
                m.hoop((0,y,0),radius*rr,.025+radius*.009,'edge',rot('X',pi/2),n=sides*2)
            for i in range(12 if water else 8):
                a = i*TAU/(12 if water else 8)
                dx,dz = cos(a),sin(a)
                m.beam((dx*radius*.11,y,dz*radius*.11),(dx*radius*.91,y,dz*radius*.91),
                       radius*.082,radius*.079,wood)
                m.rod((dx*radius*.89,y,dz*radius*.89),(dx*radius*.89,y+side*(depth*.13+.023),dz*radius*.89),
                      radius*.025,'bronze' if not water else 'edge',8)
        if water:
            for i in range(36):
                a = i*TAU/36
                m.box((radius*.934*cos(a),0,radius*.934*sin(a)),(radius*.135,depth*1.21,.116),
                      'cut',.023,rot('Y',-a-.18),'Y')
        else:
            m.hoop((0,0,0),radius*.95,depth*.18,'tar',rot('X',pi/2),n=48)
        m.rod((0,-depth*.79,0),(0,depth*.79,0),radius*.19,'iron',24)
        for side in (-1,1):
            m.rod((0,side*depth*.77,0),(0,side*depth*.84,0),radius*.14,'bronze',12)


def cart(m, position, angle, spin=0):
    # Tip the whole bogie around its axle, then rest the tipped body on the deck.
    first=len(m.verts)
    with m.transform(move(*position)@rot('Z',spin)@rot('X',angle)):
        m.box((0,0,.09),(1.96,1.02,.18),'tar')
        for s in (-1,1):
            for j in range(4):
                z = .24+j*.205
                m.box((0,s*(.49+z*.17),z),(2.02+z*.23,.105,.196),'oak')
                m.box((s*(.96+z*.11),0,z),(.12,1.12+z*.19,.196),'cut')
            for x in (-.74,0,.74):
                m.beam((x,s*.53,.12),(x,s*.69,.98),.087,.066,'iron',.014)
                for z in (.25,.75):
                    m.rod((x,s*(.52+.17*z),z),(x,s*(.58+.17*z),z),.046,'edge',8)
            m.box((0,s*.66,.99),(2.28,.13,.095),'iron')
        for x in (-.67,.67):
            m.rod((x,-.85,-.18),(x,.85,-.18),.077)
            for s in (-1,1):
                m.rod((x,s*.60,-.18),(x,s*.78,-.18),.296,'iron',20)
                m.hoop((x,s*.78,-.18),.233,.035,'edge',rot('X',pi/2))
                m.rod((x,s*.77,-.18),(x,s*.845,-.18),.093,'rust',8)
    lift=position[2]-min(z for x,y,z in m.verts[first:])
    m.verts[first:]=[(x,y,z+lift) for x,y,z in m.verts[first:]]


def lamp(m,c,size=1):
    with m.transform(move(*c)@Matrix.Scale(size,4)):
        m.turned((0,0,0),[(0,.13),(.045,.18),(.10,.15),(.35,.123),(.40,.19),(.52,.06)],'iron',8)
        m.turned((0,0,0),[(.103,.158),(.335,.136)],'glass',8)
        for i in range(4):
            a = TAU*i/4+pi/4
            m.rod((.153*cos(a),.153*sin(a),.09),(.135*cos(a),.135*sin(a),.35),.014,'bronze',7)
        m.hoop((0,0,.55),.076,.015,'bronze',rot('X',pi/2))


def shield(m,c,s=1,field='red'):
    with m.transform(move(*c)@Matrix.Scale(s,4)):
        outline = [(0,-.46),(.32,-.20),(.37,.29),(0,.39),(-.37,.29),(-.32,-.20)]
        for scale,y,mat in ((1,0,'bronze'),(.84,-.042,field)):
            m.loft([[(x*scale,yy,z*scale) for x,z in reversed(outline)] for yy in (y-.027,y+.027)],mat)
        # Embossed three-pronged ecclesiastical crown and nail.
        for x in (-.18,0,.18):
            m.beam((0,-.088,-.13),(x,-.088,.19 if x else .245),.044,.037,'bone',.009)
        m.box((0,-.092,-.026),(.36,.038,.042),'bronze',.007)
        m.rod((0,-.09,-.19),(0,-.14,-.19),.037,'bronze',10)


def pitched_roof(m,w,d,eave,rise,snow=.45,slate='slate'):
    """Individual overlapping slate courses, broken snow line, exposed rafters."""
    run = w/2+.40
    depth = d+.90
    ridge = eave+rise
    ang = math.atan2(rise,run)
    length = math.hypot(rise,run)
    rows = max(4,round(length/.51))
    for side in (-1,1):
        tilt = rot('Y',side*ang)
        m.box((side*run/2,0,(ridge+eave)/2),(length,depth,.135),'tar',.026,tilt)
        for j in range(rows):
            t = (j+.48)/rows
            x,z = side*run*(1-t),eave+rise*t
            tiles = max(4,round(depth/.59))
            edges = [-depth/2]+[-depth/2+depth*(i+(.45 if j%2 else 0))/tiles for i in range(1,tiles)]+[depth/2]
            for k,(u,v) in enumerate(zip(edges,edges[1:])):
                cy = (u+v)/2
                lift = .094+rng.uniform(.0,.028)
                m.box((x+side*sin(ang)*lift,cy,z+cos(ang)*lift),(length/rows+.13,v-u-.012,.094),
                      slate,.019,tilt@rot('X',rng.uniform(-.018,.018)))
        if snow:
            # Wind strips the verge and exposes a broken tide line of lower slates.
            strips = max(18,round(depth/.19))
            capverts,capfaces = [],[]
            for k in range(strips+1):
                yy = -depth/2+.06+(depth-.12)*k/strips
                bare = .82-snow+side*.095+.135*sin(yy*1.37+side)+.072*cos(yy*3.1)
                for u,h in ((0,.140),(.035,.215),(.16,.254),(.52,.260),(.94,.202),(1,.183)):
                    t = max(.03,min(.91,bare))+(1-max(.03,min(.91,bare)))*u
                    px = side*(run*(1-t)+sin(ang)*h)
                    capverts.append((px,yy,eave+rise*t+cos(ang)*h+.012*sin(yy*4+u*2)))
            for k in range(strips):
                for j in range(5):
                    f = (k*6+j,(k+1)*6+j,(k+1)*6+j+1,k*6+j+1)
                    capfaces.append(f if side==1 else f[::-1])
            # Close the thin shell above the slate substrate.
            n = len(capverts)
            capverts += [(x,y,z-.055) for x,y,z in capverts]
            surface = list(capfaces)
            capfaces += [tuple(i+n for i in reversed(f)) for f in surface]
            border = [k*6 for k in range(strips+1)]+[strips*6+j for j in range(1,6)]+[k*6+5 for k in reversed(range(strips))]+list(range(4,0,-1))
            if side<0:
                border.reverse()
            capfaces += [(a,a+n,b+n,b) for a,b in zip(border,border[1:]+border[:1])]
            m.piece(capverts,capfaces,'snow',smooth=True)
        m.beam((side*run,-depth/2,eave),(side*run,depth/2,eave),.19,.21,'cut')
        for y in (-depth/2,depth/2):
            m.beam((side*(run+.05),y,eave-.07),(0,y,ridge+.09),.20,.23,'cut')
        for i in range(max(4,int(depth/.53))+1):
            y = -depth/2+i*depth/max(4,int(depth/.53))
            m.beam((side*(run+.08),y,eave-.19),(side*run*.53,y,ridge-rise*.53-.15),.14,.15,'oak')
    for i in range(math.ceil(depth/.69)):
        seg = depth/math.ceil(depth/.69)
        m.box((0,-depth/2+(i+.5)*seg,ridge+.14),(.30,seg-.012,.17),'snow' if snow>.42 else 'basalt',.05)


def front_window(m,x,y,z,w=.92,h=.98):
    m.box((x,y+.09,z),(w+.10,.10,h+.12),'tar')
    m.box((x,y+.012,z),(w-.12,.065,h-.12),'glass')
    for s in (-1,1):
        m.box((x+s*w/2,y-.07,z),(.105,.18,h+.22),'cut')
        m.box((x,y-.075,z+s*h/2),(w+.19,.19,.105),'oak')
    for dx in (-w*.18,w*.18):
        m.box((x+dx,y-.087,z),(.035,.057,h-.1),'iron',.008)
    m.box((x,y-.096,z+.02),(w-.1,.07,.043),'iron',.009)
    m.box((x,y-.14,z-h/2-.1),(w+.27,.36,.095),'stone')


def anvil(m,c,s=1):
    with m.transform(move(*c)@Matrix.Scale(s,4)):
        m.box((0,0,.22),(1.02,.73,.44),'tar',.07)
        m.turned((0,0,0),[(.42,.46),(.53,.43),(.64,.26),(.82,.30),(.91,.44)],'iron',8)
        m.box((0,0,.96),(1.19,.57,.24),'edge')
        m.rod((.54,0,.97),(1.15,0,1.00),.235,'iron',14,.027)

