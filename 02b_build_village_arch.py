"""Birchfold village carpentry. Local metres; the finished floor is z=0."""
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from village_kit import craft as c, make_library, roof_plane

S, N, W, E = (0, -1), (0, 1), (-1, 0), (1, 0)


def point(d, u, v, z):
    nx, ny = d
    return (nx*v-ny*u, ny*v+nx*u, z)


def board(name, d, u, v, z, w, thick, h, mat, bevel=.012):
    size = (thick, w, h) if d[0] else (w, thick, h)
    c.box(name, point(d,u,v,z), size, mat, bevel)


def hole(u, w, lo, hi):
    return (u, w/2, lo, hi, hi)


def spans(a, b, holes, z):
    for u, hw, lo, hi, _ in sorted(holes):
        if lo < z < hi and u+hw > a and u-hw < b:
            if u-hw > a: yield a, u-hw
            a = max(a, u+hw)
    if b > a: yield a, b


def base(hx, hy):
    # The split-stone tool roughens both beds. The buried footing sets an exact -1.50 datum.
    c.box('Foundation · buried stone raft', (0,0,-1.43), (2*hx-.16,2*hy-.16,.14), 'stone', .025)
    c.masonry_block(-hx,hx,-hy,hy,-1.445,-.044)
    c.box('Floor · hewn deck', (0,0,-.066), (2*hx-.13,2*hy-.13,.132), 'endgrain', .013)


def roof(name, half_length, half_span, eave, peak, palette, cross=False):
    # A quarter turn maps the kit's X-ridge to Y. Its local-metre fibre attributes rotate with the boards.
    counts = {k:len(v[0]) for k,v in c.batches.items()} if cross else {}
    for sign, side in ((-1,'left'), (1,'right')):
        roof_plane(name+' '+side, -half_length, half_length, sign*half_span, 0, eave, peak,
                   ridge=sign<0, palette=palette)
    if cross:
        for k,(vs,*_) in c.batches.items():
            start = counts.get(k,0)
            vs[start:] = [[-y,x,z] for x,y,z in vs[start:]]


def shell_end(d, station, extent, wall_z, ridge_z, holes, start=.02, name='Gable · cleft boards'):
    def top(u, _): return ridge_z - (ridge_z-wall_z)*abs(u)/extent
    c.cladding(d,station,extent,top,holes,breaks=(0,),bottom=start,name=name)
    board('Gable · tie beam',d,0,station+.015,wall_z-.09,extent*2+.12,.23,.22,'frame',.019)
    for s in (-1,1):
        c.beam('Gable · barge timber',point(d,s*extent,station,wall_z-.05),point(d,0,station,ridge_z-.05),.17,.19,'frame')


def linework(d, st, extent, z, posts):
    board('Frame · wall plate',d,0,st,z-.11,2*extent+.14,.27,.22,'frame',.02)
    for u in posts:
        board('Frame · pegged posts',d,u,st,z/2,.23,.28,z,'frame',.02)
        board('Frame · post shoes',d,u,st+.016,.20,.29,.31,.36,'endgrain',.025)


def clapboards(d, st, extent, zmax, holes):
    rows = {round(i*zmax/round(zmax/.235),5) for i in range(round(zmax/.235)+1)}
    rows.update(z for h in holes for z in h[2:4] if 0 < z < zmax)
    rows = sorted(rows)
    for i,(lo, hi) in enumerate(zip(rows,rows[1:])):
        for a,b in spans(-extent,extent,holes,(lo+hi)/2):
            split = a+(.38+.22*(i%2))*(b-a)
            pieces = [(a,split-.004),(split+.004,b)] if b-a > 3.7 else [(a,b)]
            for left,right in pieces:
                outline = [(st-.15,lo),(st+.027,lo),(st+.004,hi-.004),(st-.15,hi-.004)]
                c.ring_mesh('Walls · lapped weatherboards',[[point(d,u,v,z) for v,z in reversed(outline)] for u in (left,right)],'wood',.007)


def opening_frame(d, st, u, w, lo, hi, door=False):
    jamb = .15 if door else .108
    for s in (-1,1):
        board('Joinery · deep reveal jambs',d,u+s*(w/2-jamb/2),st-.065,(lo+hi)/2,jamb,.38,hi-lo,'frame')
    board('Joinery · projecting lintel',d,u,st-.01,hi-.055,w+.18,.37,.145,'trim',.018)
    board('Joinery · drip sill',d,u,st+.006,lo+.040,w+.20,.46,.125,'endgrain',.018)
    return w-2*jamb


def window(d, st, u, w, lo, hi, shutters=False):
    inner = opening_frame(d,st,u,w,lo,hi)
    mid = (lo+hi)/2
    for x in (-1,1):
        for k in (-1,1):
            board('Window · inset crown glass',d,u+x*inner/4,st-.227,mid+k*(hi-lo-.12)/4,
                  inner/2+.006,.045,(hi-lo-.12)/2+.006,'glass_honey' if x==k==-1 else 'glass',.003)
    board('Window · oak mullion',d,u,st-.166,mid,.058,.097,hi-lo-.04,'trim',.006)
    board('Window · oak transom',d,u,st-.15,mid,inner+.01,.09,.062,'trim',.006)
    if shutters:
        for s in (-1,1):
            x = u+s*(w*.72+.05); sw = w*.42
            for k in (-1,1):
                board('Shutters · painted stiles',d,x+k*(sw/2-.042),st+.092,mid,.083,.11,hi-lo-.028,'shutter')
            for j in range(9):
                h = (hi-lo)/9; z = lo+h*(j+.52)
                section = [(st+.03,z+.048),(st+.11,z-.049),(st+.155,z-.05),(st+.069,z+.054)]
                c.ring_mesh('Shutters · tilted louvers',[[point(d,a,v,t) for v,t in reversed(section)] for a in (x-sw*.46,x+sw*.46)],'shutter',.005)
            for z in (lo+.075,hi-.075):
                board('Shutters · rails',d,x,st+.106,z,sw+.012,.13,.105,'shutter')
                board('Shutters · iron hinge',d,x-s*sw*.30,st+.176,z,.19,.026,.042,'iron',.003)


def leaf(d, st, u, w, lo, hi, double=False):
    iw = opening_frame(d,st,u,w,lo,hi,True); n = 2 if double else 1
    for k in range(n):
        width=iw/n-.019; x=u+(k-(n-1)/2)*iw/n; z=(lo+hi)/2
        board('Door · thick leaf core',d,x,st-.287,z,width,.18,hi-lo-.09,'frame',.01)
        count=round(width/.18)
        for i in range(count):
            board('Door · cleft oak planks',d,x+width*((i+.5)/count-.5),st-.181,z,width/count-.008,.07,hi-lo-.115,'door',.006)
        sign=1 if k==1 else -1
        for v in (.22,.77):
            h=lo+v*(hi-lo)
            board('Door · strap rails',d,x,st-.113,h,width-.025,.101,.14,'trim')
            board('Door · forged hook hinges',d,x+sign*width*.27,st-.052,h,width*.44,.04,.056,'iron',.005)
            for f in (.09,.41): board('Door · rivets',d,x+sign*width*f,st-.027,h,.034,.019,.034,'bronze',.006)
        c.beam('Door · diagonal brace',point(d,x+sign*width*.43,st-.105,lo+.25*(hi-lo)),
               point(d,x-sign*width*.43,st-.105,lo+.74*(hi-lo)),.102,.08,'trim')
        p=x-sign*width*.35
        for dz in (-.085,.085): board('Door · pull staple',d,p,st-.078,z+dz,.050,.16,.042,'iron',.006)
        board('Door · pull handle',d,p,st+.004,z,.045,.042,.202,'bronze',.01)


def steps(x, edge, w, floor_z):
    for i in range(3):
        z=floor_z-.17*(i+1); y=edge-.30*(i+.5)
        c.box('Stair · oak tread',(x,y,z-.062),(w,.34,.124),'trim',.021)
    for s in (-1,1):
        c.beam('Stair · angled stringers',(x+s*w*.36,edge-.91,floor_z-.72),
               (x+s*w*.36,edge+.01,floor_z-.19),.16,.16,'frame',.014)


def sun_window(d, st, u, z, r):
    n=32; outer=[]; inner=[]
    for i in range(n):
        a=math.tau*i/n; x,y=math.cos(a),math.sin(a)
        outer.append((u+r*x/max(abs(x),abs(y)),z+r*y/max(abs(x),abs(y))))
        inner.append((u+r*.78*x,z+r*.78*y))
    for i in range(n):
        j=(i+1)%n
        c.wall_panel('Loft · hewn oculus surround',d,st+.04,[outer[i],outer[j],inner[j],inner[i]],.27,'wood',.003)
    c.wall_panel('Loft · round amber light',d,st-.195,inner,.034,'glass_honey',.003)
    for i in range(8):
        a=i*math.tau/8
        c.beam('Loft · radial cames',point(d,u,st-.12,z),point(d,u+.80*r*math.cos(a),st-.12,z+.80*r*math.sin(a)),.042,.045,'frame',.004)
    for rad, thick, mat, v in ((r*.795,.053,'trim',st+.075),(r*.21,.027,'frame',st-.078)):
        for i in range(n):
            a,b=math.tau*i/n,math.tau*(i+1)/n
            c.beam('Loft · bent rim',point(d,u+rad*math.cos(a),v,z+rad*math.sin(a)),
                   point(d,u+rad*math.cos(b),v,z+rad*math.sin(b)),thick,thick,mat,.005)


def chimney():
    x,y=2.76,-5.65
    def ring_width(z): return .48+.30*min(1.,max(0.,(3.35-z)/1.55))
    for row in range(21):
        lo=-.06+.30*row; hi=lo+.295; r=ring_width(lo)
        if row in (18,20): r+=.10
        if row==19: r+=.05
        for d in (W,E,S,N):
            shift = x*(-d[1])+y*d[0]; station=x*d[0]+y*d[1]
            long=(row%2==0)==bool(d[0]); thick=r-.258
            span=r if long else .258
            edges=(-span,.16*math.sin(row*5.7+d[0]),span) if long else (-span,span)
            for a,b in zip(edges,edges[1:]):
                # Continuous four-sided flue; only the bedding joints, never the throat, are filled.
                u=shift+(a+b)/2; v=station+r-thick/2
                if row in (18,19,20): board('Chimney · hollow crown',d,u,v,(lo+hi)/2,b-a-.008,thick,hi-lo,'capstone',.028)
                else:
                    px,py,_=point(d,u,v,lo)
                    c.fieldstone('Chimney · hollow fieldstone courses',px,py,b-a-.006,thick+.04,lo,hi,'stone',bool(d[0]))
            board('Chimney · soot-black flue liner',d,shift,station+.273,(lo+hi)/2,.56,.044,hi-lo+.006,'flue',.004)
        if lo<4.39:
            c.box('Chimney · bedded wall ties',(x,-5.03,(lo+hi)/2),(r*1.52,.31,hi-lo),'stone',.032)
    c.box('Chimney · hearth foundation',(x,y,-.755),(1.6,1.6,1.49),'stone',.06)


def farmhouse_a():
    c.mats['shutter']=c.piece_material('A · weathered verdigris shutters','wood','223e38','567266')
    c.mats['flue']=c.piece_material('A · sooted flue','stone','151618','393934')
    hx,hy,wall,peak=4,5,3.35,6.83
    base(hx,hy)
    entry=hole(-1.68,1.35,.12,2.52); light=hole(.76,1.48,.93,2.48); eye=hole(0,1.39,4.03,5.42)
    for d in (S,N):
        lower=[entry,light] if d==S else [hole(0,1.38,.98,2.45)]
        clapboards(d,hy,hx,wall,lower)
        shell_end(d,hy,hx,wall,peak,[eye] if d==S else [],wall)
        linework(d,hy,hx,wall,(-3.89,3.89))
        for u,hw,lo,hi,_ in lower:
            if d==S and u==entry[0]: leaf(d,hy,u,hw*2,lo,hi)
            else: window(d,hy,u,hw*2,lo,hi)
    sun_window(S,hy,0,(eye[2]+eye[3])/2,.695)
    for d in (W,E):
        us=(-2.10,1.92); holes=[hole(u,1.25,1.03,2.46) for u in us]
        clapboards(d,hx,hy,wall,holes);linework(d,hx,hy,wall,(-4.86,0,4.86))
        for u in us: window(d,hx,u,1.25,1.03,2.46,True)
    roof('A · blue cottage',5.43,4.48,2.94,peak,0,True)
    chimney()
    cx=-1.63; left,right=-3.16,-.10
    roof_plane('A · porch canopy',left-.19,right+.19,-6.95,-4.94,2.47,3.26,palette=0)
    for x in (left+.11,right-.11):
        y=-6.61
        c.box('Porch · stone shoe',(x,y,-.755),(.44,.45,1.49),'stone',.045)
        c.box('Porch · chamfered posts',(x,y,1.23),(.20,.20,2.5),'frame',.026)
        for z,w in ((.21,.26),(2.25,.25),(2.37,.30)):
            c.box('Porch · carved capitals',(x,y,z),(w,w,.129),'trim',.018)
        c.beam('Porch · knee brace',(x,y,1.91),(x+.55*(1 if x<cx else -1),y,2.47),.135,.14,'trim')
        c.beam('Porch · return brace',(x,y,1.91),(x,y+.64,2.54),.133,.14,'frame')
        for z in (.57,.93): c.box('Porch · side rails',(x,-5.78,z),(.09,1.61,.089),'trim')
    c.box('Porch · tie beam',(cx,-6.61,2.44),(3.24,.24,.21),'frame')
    for i in range(14): c.box('Porch · oak decking',(left+(i+.5)*(right-left)/14,-5.86,.061),((right-left)/14-.009,1.83,.122),'trim')
    c.box('Porch · deck bearer',(cx,-6.67,-.05),(3.18,.20,.175),'frame')
    steps(cx,-6.77,1.65,.12)


def vent(d,st,u,w,lo,hi):
    opening_frame(d,st,u,w,lo,hi)
    for i in range(5):
        z=lo+.15+(hi-lo-.27)*(i+.5)/5
        section=[(st-.14,z-.05),(st-.03,z+.06),(st+.014,z+.06),(st-.095,z-.06)]
        c.ring_mesh('Vent · open slanted baffles',[[point(d,a,v,h) for v,h in section] for a in (u-w/2+.092,u+w/2-.092)],'trim',.006)


def firewood():
    rng=random.Random(731)
    for x in (-5.05,-.55):
        for y in (-5.02,-4.09):
            c.box('Wood rack · feet',(x,y,-.12),(.22,.23,.60),'frame')
            c.box('Wood rack · buried stone shoes',(x,y,-.93),(.32,.33,1.14),'stone',.035)
    for y in (-4.92,-4.11): c.box('Wood rack · low bearers',(-2.80,y,.112),(4.77,.16,.20),'frame')
    for j in range(7):
        n=16-(j%2); widths=[rng.uniform(.69,1.35) for _ in range(n)]; left=-5.17+.13*(j%2)
        for i,weight in enumerate(widths):
            pitch=weight*(4.68-.26*(j%2))/sum(widths); x=left+.5*pitch;left+=pitch
            if j>=7-(i in (0,1,12,n-1))-2*(i in (0,n-1))-(i%5==1): continue
            z=.19+.204*(j+.55)+rng.uniform(-.023,.023); y=-5.03+rng.uniform(-.18,.15)
            w=pitch*.52; h=rng.uniform(.106,.137); L=rng.uniform(.79,1.04); twist=rng.uniform(-.26,.26)
            outline=rng.choice(([(-1,-.83),(.61,-.93),(1,-.16),(.73,.71),(-.76,.96)],
                                [(-1,-.75),(.32,-1),(.92,-.54),(1,.17),(.72,.81),(-.34,1.)],
                                [(-.94,-.91),(.89,-.75),(.96,.04),(.61,.69),(.02,1.05)]))
            if rng.random()<.46: outline=[(-a,-b) for a,b in outline]
            def ring(v,size,rot):
                return [(x+size*(w*a*math.cos(rot)-h*b*math.sin(rot)),v,z+size*(w*a*math.sin(rot)+h*b*math.cos(rot))) for a,b in outline]
            c.ring_mesh('Wood rack · split billets',[ring(y+L,.91,twist+.12),ring(y,1,twist)],'frame',.008)
            c.ring_mesh('Wood rack · axe-cut ends',[ring(y+.008,.89,twist),ring(y-.015,.88,twist)],rng.choice(('endgrain','endgrain','trim')),.003)
            if rng.random()<.63:
                a=rng.random()*math.tau; dx=.69*w*math.cos(a);dz=.69*h*math.sin(a)
                c.beam('Wood rack · drying checks',(x,y-.018,z),(x+dx,y-.018,z+dz),.009,.008,'frame',.001)


def farmhouse_b():
    hx,hy,wall,peak=6,3.5,3.91,6.42
    base(hx,hy)
    for d in (S,N):
        h=[hole(2.78,3.04,.035,3.22),hole(-2.64,1.07,2.71,3.52)] if d==S else [hole(0,1.18,2.41,3.27)]
        c.cladding(d,hy,hx,lambda u,m:wall,h,name='Barn · vertical siding')
        linework(d,hy,hx,wall,(-5.88,-3.61,-.33,5.88) if d==S else (-5.88,-3.68,3.68,5.88))
        for u,hw,lo,hi,_ in h:
            if hi-lo>2: leaf(d,hy,u,hw*2,lo,hi,True)
            else: vent(d,hy,u,hw*2,lo,hi)
    for d in (W,E):
        v=hole(0,1.3,4.08,5.38); shell_end(d,hx,hy,wall,peak,[v]); vent(d,hx,0,1.3,4.08,5.38)
        for s in (-1,1):
            c.beam('Barn · gable knee timbers',point(d,s*3.26,hx+.06,.35),point(d,s*1.67,hx+.06,2.83),.17,.15,'frame')
        board('Barn · gable sill',d,0,hx,.23,6.99,.28,.27,'frame')
    roof('B · long barn',6.44,3.97,3.57,peak,1)
    roof_plane('B · woodshed lean-to',-5.72,-.02,-5.64,-3.43,2.08,3.16,palette=2)
    for x in (-5.47,-.30):
        c.box('Lean-to · outer posts',(x,-5.34,.88),(.205,.205,2.49),'frame',.021)
        c.box('Lean-to · stone shoe',(x,-5.34,-.885),(.37,.38,1.23),'stone',.04)
        c.beam('Lean-to · brackets',(x,-5.34,1.45),(x+(.61 if x<-1 else -.61),-5.34,2.08),.16,.15,'trim')
    c.box('Lean-to · front plate',(-2.88,-5.34,2.08),(5.48,.20,.19),'frame')
    firewood()


def stone_wall(d,st,extent,holes):
    boundaries=sorted({0,.28,.65,1.00,1.33,1.62,*(v for h in holes for v in h[2:4] if 0<v<1.62)})
    rng=random.Random(904+int(st*19)+d[0]*12+d[1])
    for lo,hi in zip(boundaries,boundaries[1:]):
        for a,b in spans(-extent,extent,holes,(lo+hi)/2):
            board('C · masonry joint bed',d,(a+b)/2,st-.152,(lo+hi)/2,b-a,.255,hi-lo,'joint',.006)
            n=max(1,round((b-a)/.65)); pos=a
            for i in range(n):
                end=b if i==n-1 else a+(b-a)*(i+1+rng.uniform(-.26,.26))/n
                cx,cy,_=point(d,(pos+end)/2,st-.085,0)
                c.fieldstone('C · half-height rubble wall',cx,cy,end-pos-.008,.34,lo,hi-.009,'capstone' if hi==1.62 else 'stone',bool(d[0]));pos=end


def farmhouse_c():
    hx,hy,wall,peak=3.5,3,2.96,5.42
    base(hx,hy)
    for d,st,extent in ((S,hy,hx),(N,hy,hx),(W,hx,hy),(E,hx,hy)):
        holes = [hole(-1.25,1.20,.28,2.46),hole(1.53,1.31,1.0,2.24)] if d==S else [hole(0,1.29,1.,2.24)]
        stone_wall(d,st,extent,holes)
        if d[0]:
            shell_end(d,st,extent,wall,peak,holes,1.62)
            for s in (-1,1): c.beam('C · gable chevrons',point(d,s*1.95,st+.03,3.0),point(d,s*.72,st+.03,4.58),.14,.14,'trim')
        else:
            c.cladding(d,st,extent,lambda u,m:wall,holes,bottom=1.62,name='C · upper cleft boards')
            board('C · eave tie',d,0,st,wall-.08,2*extent+.12,.24,.20,'frame')
        for a,b in spans(-extent,extent,holes,1.64):
            board('C · raised timber sill',d,(a+b)/2,st+.013,1.66,b-a,.23,.135,'frame')
        for s in (-1,1): board('C · raised corner posts',d,s*(extent-.14),st,(1.62+wall)/2,.18,.23,wall-1.62,'frame')
        for u,hw,lo,hi,_ in holes:
            if lo==.28: leaf(d,st,u,hw*2,lo,hi)
            else: window(d,st,u,hw*2,lo,hi)
    roof('C · moss cottage',3.86,3.39,2.64,peak,2)
    for x in (-1.91,-.59):
        c.box('C · landing shoes',(x,-3.47,-.23),(.20,.25,.96),'frame')
        c.box('C · buried step footings',(x,-3.47,-1.065),(.35,.39,.87),'stone',.04)
    for j in range(3): c.box('C · raised landing',(-1.25,-3.10-j*.196,.212),(1.68,.19,.135),'trim',.018)
    steps(-1.25,-3.59,1.62,.28)


def stack(x,y,rx,ry,height,seed):
    rng=random.Random(seed); n=23; angles=[math.tau*(i+rng.uniform(-.17,.17))/n for i in range(n)]
    radius=[rng.uniform(.93,1.07) for _ in range(n)]
    rings=[]
    for level,r in ((0,.80),(.15,1.),(.55,.98),(.78,.81),(.94,.48),(1.,.16)):
        rings.append([(x+rx*r*radius[i]*math.cos(a)+level*.085,y+ry*r*radius[i]*math.sin(a),
                       .045+height*level+(rng.uniform(-.055,.05) if 0<level<1 else 0)) for i,a in enumerate(angles)])
    c.ring_mesh('Hay · forked haystack core',rings,'hay',.025)
    levels=(0,.15,.55,.78,.94,1.)
    def surface(q,z):
        i=math.floor(q)%n; j=(i+1)%n; f=q%1
        k=next(k for k in range(5) if z<=levels[k+1]); t=(z-levels[k])/(levels[k+1]-levels[k])
        return [(1-t)*((1-f)*rings[k][i][h]+f*rings[k][j][h])+t*((1-f)*rings[k+1][i][h]+f*rings[k+1][j][h]) for h in range(3)]
    faces=[(2,1,0),(9,10,11)]+[(j*3+h,j*3+(h+1)%3,(j+1)*3+(h+1)%3,(j+1)*3+h) for j in range(3) for h in range(3)]
    for _ in range(1500):
        q=rng.uniform(0,n); z=rng.uniform(.004,.96); end=min(.999,z+rng.uniform(.055,.26)); sweep=rng.uniform(-1.15,.91)
        w=rng.uniform(.007,.015); v=[]
        for t,f in ((0,.13),(.28,1.),(.66,.82),(1.,.18)):
            u=q+sweep*t; a=u*math.tau/n; dx,dy=math.cos(a),math.sin(a); p=surface(u,z+(end-z)*t)
            lift=.014+.024*(1-t); px=p[0]+lift*dx;py=p[1]+lift*dy
            v.extend([(px+w*f*dy,py-w*f*dx,p[2]),(px+.006*dx,py+.006*dy,p[2]),(px-w*f*dy,py+w*f*dx,p[2])])
        c.solid('Hay · loose overhanging strands',v,faces,rng.choice(('hay','straw','hay','haylight')),0)


def sheaf(x,y,h,seed):
    rng=random.Random(seed);n=43;R=.31; angles=[math.tau*i/n for i in range(n)]
    def pt(a,r,z): return x+r*math.cos(a)+.07*z, y+r*math.sin(a)-.10*z, z
    for i,a in enumerate(angles):
        offset=rng.uniform(-.44,.39); H=h*rng.uniform(.77,1.10); spread=rng.uniform(.55,1.25)
        outline=[(0,R*1.1*spread,.032),(.44,R*.40*spread,h*.44),(.93,R*.77*spread,H*.93),(1,R*.81*spread,H)]
        rings=[]
        for t,r,z in outline:
            A=a+t*offset; b=.033 if 0<t<1 else (.015 if t==0 else .008);X,Y,Z=pt(A,r,z)
            rings.append([(X+b*math.cos(k*math.tau/5),Y+b*math.sin(k*math.tau/5),Z) for k in range(5)])
        c.ring_mesh('Hay · hand-gathered sheaves',rings,rng.choice(('hay','straw','haylight')),.007)
    for k in range(3):
        z=h*.44+k*.023
        for i,a in enumerate(angles):
            c.beam('Hay · twisted binding rope',pt(a,.20,z),pt((i+1)*math.tau/n,.20,z),.026,.029,'twine',.006)


def hay_shed():
    for key,a,b in (('hay','73522e','b99751'),('straw','a17c40','dfbd71'),('haylight','af8948','e0c780'),('twine','503b22','8b724a')):
        c.mats[key]=c.piece_material('Hay · '+key,'fiber' if key=='hay' else 'wood',a,b)
    hx,hy=4,3; base(hx,hy)
    for d,st,extent in ((N,hy,hx),(W,hx,hy),(E,hx,hy)):
        rng=random.Random(254+d[0]); n=round(2*extent/.43)
        for i in range(n):
            u=-extent+2*extent*(i+.5)/n; w=rng.uniform(.17,.27); lo=rng.uniform(.12,.26)
            hi=rng.uniform(2.50,3.12)
            c.wall_panel('Shed · spaced wind boards',d,st,[(u-w/2,lo),(u+w/2,lo+.045),(u+w/2,hi-.07),(u-w/2,hi)],.075,'wood',.009)
        for z in (.49,2.37): board('Shed · wind board rails',d,0,st-.112,z,extent*2,.13,.13,'frame')
    for x in (-3.83,0,3.83):
        for s in (-1,1):
            y=s*2.85
            if x or s>0:  # The front tie bears on the full cart-span lintel; no centre post in the opening.
                c.box('Shed · staddle stones',(x,y,.18),(.51,.50,.36),'capstone',.06)
                c.box('Shed · rough squared posts',(x,y,1.86),(.29,.30,3.20),'frame',.03)
                c.beam('Truss · shoulder braces',(x,y,2.40),(x,y-s*.81,3.39),.20,.19,'trim',.022)
            c.beam('Truss · principal rafters',(x,y+s*.16,3.48),(x,0,5.57),.25,.24,'frame',.025)
            c.beam('Truss · queen struts',(x,s*.30,3.48),(x,s*1.59,4.40),.17,.18,'trim',.016)
            c.box('Truss · tusk tenon',(x,y+s*.17,3.43),(.16,.15,.16),'endgrain')
        c.box('Truss · heavy tie',(x,0,3.46),(.32,6.16,.29),'frame',.023)
        c.box('Truss · kingpost',(x,0,4.49),(.24,.23,2.14),'trim',.023)
        for y in (-2.81,-1.54,0,1.54,2.81): c.box('Truss · drawbore pegs',(x-.179,y,3.46),(.034,.054,.056),'endgrain',.009)
    for y in (-2.85,2.85):
        c.box('Shed · cart-span lintel',(0,y,3.27),(8.03,.30,.40),'frame',.031)
        for s in (-1,1): c.beam('Shed · long arcade braces',(s*3.83,y,2.13),(s*2.59,y,3.26),.22,.20,'trim',.026)
    roof('Hay · open truss shelter',4.43,3.50,3.10,5.66,1)
    stack(-1.66,-.83,1.57,1.57,2.61,141); stack(.69,1.24,1.59,1.22,2.23,311)
    for x,y,h,seed in ((.61,-1.73,1.05,41),(1.19,-1.49,1.23,42),(1.36,-.98,1.13,43)):
        sheaf(x,y,h,seed)
    for x in (2.47,3.08):
        c.beam('Ladder · split ash rails',(x,-2.12,.025),(x,-2.83,3.72),.105,.103,'trim',.019)
    for i in range(11):
        t=(i+.8)/11.8
        c.beam('Ladder · mortised rungs',(2.44,-2.12-.71*t,.025+3.695*t),(3.11,-2.12-.71*t,.025+3.695*t),.074,.072,'endgrain',.015)


if __name__=='__main__':
    make_library('arch_farmhouses', [
        ('Asset_Farmhouse_A','8 × 10 m hearth cottage; south porch, radial loft light, open stone flue and louvered shutters.',farmhouse_a),
        ('Asset_Farmhouse_B','12 × 7 m long barn; south wagon doors and a lean-to rack of split firewood.',farmhouse_b),
        ('Asset_Farmhouse_C','7 × 6 m crofter’s cottage; rubble dwarf walls, timber gables and a stepped south threshold.',farmhouse_c),
        ('Asset_Hay_Shed','8 × 6 m drying shed; full south cart opening, pegged king-post trusses, loose sheaves and ash ladder.',hay_shed),
    ])
