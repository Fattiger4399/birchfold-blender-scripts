"""Birchfold pasture and churchyard joinery. Coordinates in metres, face south."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from village_kit import craft as c, make_library

from math import cos, sin, pi, tau, radians
from random import Random
from mathutils import Vector


def stocks():
    recipes = {'gneiss': ('stone', '485159', '98a3a5'), 'slate': ('stone', '39444a', '7c8788'),
               'freestone': ('stone', '686c68', 'abafa2'), 'moss': ('stone', '505640', '81805b'),
               'raven': ('stone', '303738', '565e5c'),
               'bark': ('wood', '37322a', '746954'), 'ash': ('wood', '504a40', '9e917a'),
               'cleft': ('wood', '7b684d', 'ba9f75'), 'withe': ('wood', '665438', 'a89267')}
    for key, recipe in recipes.items():
        if key not in c.mats:
            c.mats[key] = c.piece_material(key, *recipe)


def loop(i, n):
    return tau * i / n


def pad(x, y, z, rx, ry, rng, group='Moss · small cushions'):
    contour = [(cos(loop(i, 11))*rx*r, sin(loop(i, 11))*ry*r)
               for i in range(11) for r in [rng.uniform(.73, 1.24)]]
    h = min(.032, ry*.48)
    c.ring_mesh(group, [[(x+u*s, y+v*s, z+t) for u,v in contour]
                        for s,t in ((.85,-.025),(1.,.002),(.67,h),(.29,h*1.2))], 'moss', .001)


def course(group, lo, hi, y, depth, z0, z1, n, rng, coping=False, stitch=False):
    """Both boundary halves come from one stone, sawn through the same middle ring."""
    borders = [lo+(hi-lo)*(i+rng.uniform(-.29,.29))/n for i in range(1,n)]
    def bed(x,z):
        angle=tau*(x-lo)/(hi-lo)
        return (.047*sin(angle+4*z)+.025*sin(2*angle+6*z)+.014*cos(3*angle-7*z)) if stitch else .017*sin(angle+4*z)
    def stone(a, b, seam=False, bottom=z0, top=z1):
        w, h = b-a, top-bottom
        d = depth*rng.uniform(.92,1.06)/2
        cy = y+rng.uniform(-.013,.013)
        slope = rng.uniform(-.041,.041)
        # Section in the YZ plane: split face, battered arrises, slanting bed.
        yz = [(-.68,.018),(.65,.02),(.95,.12),(1.02,.58),(.93,.85),(.63,.98),
              (.04,1.),(-.67,.97),(-.97,.77),(-1.04,.38),(-.96,.17)]
        rings=[];rake=rng.uniform(-.13,.13)*min(.48,w)
        for t, sy, sz in ((.009,.79,.76),(.13,1.,.96),(.50,1.035,1.),(.86,1.,.95),(.991,.81,.80)):
            sx = a+t*w
            rings.append([(sx if t==.5 else sx+rake*(u-.5)+rng.uniform(-.010,.010),
                           cy+d*(v*sy+rng.uniform(-.055,.055)),
                           (bottom+top)/2+h*((u-.5)*sz+rng.uniform(-.030,.030))+slope*(t-.5)+bed(sx,bottom+u*h)) for v,u in yz])
        mat = rng.choice(('freestone','capstone','gneiss')) if coping else rng.choice(('gneiss','gneiss','stone','slate'))
        label = group+(' · weathered copings' if coping else ' · split gneiss')
        if seam:
            dx = hi-lo
            c.ring_mesh(label, rings[2:], mat, 0)
            c.ring_mesh(label, [[(x+dx,yy,z) for x,yy,z in ring] for ring in rings[:3]], mat, 0)
        else:
            c.ring_mesh(label, rings, mat, 0)
            if coping and w>.24 and rng.random()<.54:
                x, yy, z = rings[2][6];side=rng.choice((-1,1));at=x-.19*w
                for _ in range(rng.randint(6,10)):
                    pad(at, yy+side*d*.40+rng.uniform(-.034,.034), z-.012+bed(at,top)-bed(x,top),
                        rng.uniform(.026,.069), rng.uniform(.017,.040), rng)
                    at+=rng.uniform(.014,.038)
    if stitch:
        half = (hi-lo)/n*.49
        stone(lo-half,lo+half,True)
        borders = [lo+half]+[v for v in borders if lo+half+.14<v<hi-half-.14]+[hi-half]
    else:
        borders = [lo]+borders+[hi]
    for a,b in zip(borders,borders[1:]):
        if stitch and not coping and z0>-.2 and b-a>.39 and rng.random()<.28:
            split=z0+.61*(z1-z0); joint=a+(b-a)*rng.uniform(.39,.61)
            stone(a,b,top=split);stone(a,joint,bottom=split-.007);stone(joint,b,bottom=split-.007)
        else:
            stone(a,b)


def check_bay():
    pts=[p for vs,*_ in c.batches.values() for p in vs]
    def cut(at): return sorted((round(y,6),round(z,6)) for x,y,z in pts if abs(x-at)<1e-7)
    left,right=cut(-1.5),cut(1.5)
    assert len(left)>=8 and left==right and max(abs(p[0]) for p in pts)<1.5000001, 'Mismatched 3 m repeat'


def wall():
    stocks(); rng=Random(3817)
    c.box('Wall · continuous masonry heart',(0,0,.252),(3.,.45,1.504),'joint',0)
    beds = [(-.43,-.08,5),(-.095,.19,6),(.17,.46,5),(.45,.70,6),(.686,.957,4)]
    for z0,z1,n in beds:
        for y in (-.17,.17):
            course('Wall',-1.5,1.5,y,.36,z0,z1,n,rng,stitch=True)
    course('Wall',-1.5,1.5,0,.775,.938,1.145,5,rng,True,True)
    check_bay()


def ribbon(group, path, radius, mat, closed=False, sides=7):
    # Parallel frame along the path keeps round iron and twisted withies off the drawing plane.
    p=[Vector(v) for v in path]; n=len(p); rings=[]
    ref=Vector((0,1,0)) if max(v.y for v in p)-min(v.y for v in p)<.25 else Vector((0,0,1))
    for i,v in enumerate(p):
        d=(p[(i+1)%n] if closed or i+1<n else v)-(p[(i-1)%n] if closed or i else v)
        d.normalize(); u=ref.cross(d)
        if u.length<.01: u=Vector((1,0,0)).cross(d)
        u.normalize(); w=d.cross(u)
        rings.append([tuple(v+radius*(u*cos(loop(j,sides))+w*sin(loop(j,sides)))) for j in range(sides)])
    if not closed:
        c.ring_mesh(group,rings,mat,0);return
    fs=[(i*sides+j,i*sides+(j+1)%sides,((i+1)%n)*sides+(j+1)%sides,((i+1)%n)*sides+j)
        for i in range(n) for j in range(sides)]
    c.solid(group,[v for ring in rings for v in ring],fs,mat,0)


def grave(bird):
    stocks(); rng=Random(81 if bird else 35)
    tilt = .132 if bird else -.10
    def at(x,z,d): return (x+tilt*(z-.30), -d+(.055 if bird else -.04)*z, z)
    def stone(group, outline, profile, mat, pivot, bevel):
        zc=pivot
        area=sum(x*v-z*u for (x,z),(u,v) in zip(outline,outline[1:]+outline[:1]))
        if area<0: outline=outline[::-1]
        c.ring_mesh(group,[[at(x*s,zc+(z-zc)*s,d) for x,z in outline] for d,s in profile],mat,bevel)
    def crest(group, outline, d, mat):
        # A separate relief is sunk into the panel; its incised shadow is not a painted line.
        stone(group,outline,[(d-.021,1),(d,1)],mat,0,.004)
    def stroke(name, points, d, radius, mat='freestone', closed=False):
        ribbon(name,[at(x,z,d) for x,z in points],radius,mat,closed,8)
    rx,ry = (.43,.30) if bird else (.54,.32)
    contour=[(rx*cos(loop(i,12))*r,ry*sin(loop(i,12))*r) for i in range(12) for r in [rng.uniform(.92,1.04)]]
    c.ring_mesh('Stele · sunk socket', [[(x*s,y*s,z+(rng.uniform(-.017,.017) if z>-.4 else 0)) for x,y in contour]
                for z,s in ((-.5,.79),(-.10,1.),(.065,1.04),(.16,.84))],'gneiss',.012)
    for x,y in [(-.26,-.11),(-.22,-.14),(.19,-.16)]:pad(x,y,.146,.073,.043,rng)
    if bird:
        # An uneven broken ridge, sloping shoulders and narrower waist distinguish this older stone.
        outline=[(-.34,-.16),(.31,-.16),(.355,.30),(.285,.70),(.30,1.18),(.24,1.55),(.14,1.62),
                 (.115,1.595),(.075,1.665),(-.015,1.70),(-.20,1.56),(-.355,1.44),(-.408,1.29),(-.33,1.07),(-.27,.42)]
    else:
        outline=[(-.38,-.13),(.39,-.13),(.402,.25),(.389,.78),(.48,.89),(.485,1.01),(.396,1.045)]
        outline.extend([(.396*cos(pi*i/18),1.045+.327*sin(pi*i/18)+rng.uniform(-.009,.009)) for i in range(1,19)])
        outline.extend([(-.472,1.00),(-.47,.908),(-.414,.865),(-.383,.755),(-.41,.19)])
    stone('Stele · chipped shoulders and recessed field',outline,[(-.135,.90),(-.105,1),(.085,1),(.141,.95),(.151,.89),(.121,.83)],'gneiss' if bird else 'freestone',.72,.006)
    if bird:
        # A crouching raven in profile, with a raised wing, divided primaries and a carved perch.
        crest('Stele · raven relief',[(-.244,.714),(-.128,.842),(-.082,.996),(.012,1.081),(.065,1.167),(.147,1.18),
              (.192,1.145),(.254,1.111),(.161,1.108),(.137,1.036),(.107,.931),(.041,.852),(-.046,.821),
              (-.134,.767),(-.11,.793)],.169,'raven')
        crest('Stele · folded wing',[(-.199,.768),(-.089,.952),(-.023,1.017),(.069,1.043),(.037,.961),(-.036,.871)],.182,'slate')
        for a,b in [((-.005,.856),(-.025,.763)),((.051,.885),(.063,.775)),((-.153,.74),(.19,.795))]:
            stroke('Stele · claw and thorn branch',[a,b],.14,.010,'slate')
        for s in (-1,1):
            stroke('Stele · hewn facet border',[(s*.055,.48),(s*.227,.63),(s*.243,1.25),(s*.006,1.48)],.132,.012)
        stroke('Stele · ancient frost crack',[(-.09,1.608),(-.063,1.499),(-.116,1.421),(-.11,1.35)],.136,.006,'joint')
    else:
        zc=.904
        circle=[(cos(loop(i,48)),sin(loop(i,48))) for i in range(48)]
        c.ring_mesh('Stele · chisel-cut sun basin',[[at(x*r,zc+z*r,d) for x,z in circle]
                    for r,d in ((.281,.116),(.286,.144),(.274,.165),(.251,.164),(.241,.136),(.216,.133))],'gneiss',.002)
        for i in range(6):
            a=loop(i,6);u,v=cos(a),sin(a)
            petal=[(.018,0),(.075,-.031),(.15,-.035),(.211,0),(.14,.043),(.068,.028)]
            border=[(u*l-v*w,zc+v*l+u*w) for l,w in petal]
            crest('Stele · six hand-cut sun petals',border,.159,'freestone')
        for sign in (-1,1):
            points=[(sign*(.17*cos(t*pi*1.56)),.235+t*.39) for t in [i/24 for i in range(25)]]
            stroke('Stele · entwined roots',points,.139+sign*.003,.016,'slate')
            crest('Stele · northern birch leaf',[(sign*.116,.395),(sign*.197,.413),(sign*.239,.485),
                  (sign*.236,.542),(sign*.158,.50),(sign*.124,.464)],.146,'gneiss')


def post(x,y,height,r,seed):
    rng=Random(seed);n=16
    angles=[loop(i,n)+rng.uniform(-.035,.035) for i in range(n)]
    radii=[r*rng.uniform(.91,1.05) for _ in angles]; dx=rng.uniform(-.033,.033);dy=rng.uniform(-.018,.018)
    rings=[]
    for z,s in ((-.5,.81),(-.04,1.06),(.21,1.),(height*.67,.92),(height-.105,.89),(height,.78)):
        pct=max(0,z/height);ring=[]
        for a,rr in zip(angles,radii):
            saw=(.48*cos(a)+.15*sin(a))*r+rng.uniform(-.016,.009) if z==height else 0
            ring.append((x+dx*pct+rr*s*cos(a),y+dy*pct+rr*s*sin(a),z+saw))
        rings.append(ring)
    c.ring_mesh('Posts · hand-peeled trunks',rings,'bark',.003)
    top=rings[-1]; center=Vector(tuple(sum(p[j] for p in top)/n for j in range(3)))
    c.ring_mesh('Posts · weathered end grain',[top,[tuple(center+(Vector(p)-center)*.88+Vector((0,0,.003))) for p in top]],'ash',0)
    for z,az in ((height*.83,rng.uniform(-2.4,-1.65)),(height*.41,rng.uniform(-2.1,-1.0))):
        axis=Vector((cos(az),sin(az),.30)).normalized();u=Vector((-sin(az),cos(az),0));v=axis.cross(u)
        heart=Vector((x+dx*z/height,y+dy*z/height,z))
        def knot(stand,size):
            return [tuple(heart+r*stand*axis+r*size*(u*cos(loop(i,11))+.98*v*sin(loop(i,11)))) for i in range(11)]
        outside=knot(1.11,.22)
        c.ring_mesh('Posts · pollarded knots',[knot(.68,.54),knot(1.01,.33),outside],'bark',.002)
        c.ring_mesh('Posts · dried branch scars',[outside,knot(1.12,.19)],'endgrain',.001)


def fence(broken):
    stocks(); rng=Random(92)
    for x,z,seed in ((-.97,1.32,73),(.97,1.24,38)):post(x,.056,z,.115,seed)
    # Three matching rail sections can pass across the join without a doubled post.
    for row,(zc,h) in enumerate(((.276,.114),(.642,.145),(1.035,.14))):
        section=[(-.38,-.50),(.36,-.49),(.55,-.22),(.49,.30),(.27,.46),(-.31,.53),(-.54,.24),(-.56,-.23)]
        def ring(x, fall=0., fracture=False):
            t=(x+1.5)*tau/3; bend=sin(t); w=.112
            return [(x+(rng.uniform(-.065,.065) if fracture else 0.),-.061+y*w*(1.+.13*bend)+.010*bend,
                     zc+fall+z*h*(1.+.20*bend)+(.033*bend+.014*sin(2*t))*(1 if row%2 else -1)) for y,z in section]
        edge_left, edge_right=ring(-1.5),ring(1.5)
        if not broken:
            c.ring_mesh('Fence · riven rails',[edge_left,ring(-1.08),ring(-.63),ring(-.17),ring(.48),ring(.95),edge_right],('ash','wood','ash')[row],0)
        else:
            for s,edge,tip,fall in ((-1,edge_left,(-.47,-.70,-.58)[row],(-.075,.017,-.087)[row]),
                                     (1,edge_right,(.65,.65,.48)[row],(-.19,-.032,-.41)[row])):
                end=ring(tip,fall,True); rings=[edge,ring(s*.97),end]
                c.ring_mesh('Fence · snapped rails', rings if s==-1 else rings[::-1],('ash','wood','ash')[row],0)
                # Embedded wedges expose a pale cleavage face and taper along the original fibres.
                for j,(dy,dz) in enumerate(((-.024,.27),(.011,-.12),(-.03,-.33))):
                    y,zz=-.061+dy,zc+fall+h*dz;start=tip+s*.089;endx=tip-s*(.09+.055*((j+row)%3))
                    v=[(start,y-.023,zz-.021),(start,y+.023,zz-.012),(start,y+.018,zz+.024),(start,y-.018,zz+.019),
                       (endx,y+.006,zz+(-.039 if row==2 else .012)),(endx+s*.020,y-.002,zz+.005)]
                    f=[(3,2,1,0),(0,1,4,5),(1,2,4),(2,3,5,4),(3,0,5)]
                    c.solid('Fence · torn heartwood fibres',v,f if s==-1 else [face[::-1] for face in f],'cleft',.001)
        for x in (-.97,.97):
            # Double turn of hazel withy passes around both the rail and post, then is tucked.
            for turn in range(2):
                path=[(x+.128*cos(loop(i,28)),.007+.141*sin(loop(i,28)),zc-.023+turn*.038+.042*cos(loop(i,28))) for i in range(28)]
                ribbon('Fence · twisted hazel bonds',path,.013,'withe',True)
    if broken:
        ribbon('Fence · loose peeled withy',[(.94,-.123,.688),(.892,-.151,.57),(.833,-.16,.48),(.818,-.153,.363),(.794,-.143,.31)],.014,'withe')
    else:
        splint=[(-.49,.64),(-.435,.615),(.28,.597),(.322,.635),(.238,.669),(-.416,.683)]
        c.ring_mesh('Fence · pegged repair splint',[[(x,y,z) for x,z in splint] for y in (-.108,-.144)],'endgrain',.004)
        for x in (-.38,.21):
            for xx in (x,x+.024):
                ribbon('Fence · splint stays',[(xx+.009*sin(loop(i,24)),-.065+.089*cos(loop(i,24)),.643+.086*sin(loop(i,24))) for i in range(24)],.009,'withe',True)
    check_bay()


def gate():
    stocks();rng=Random(964); y0=.664
    for s in (-1,1):
        px=s*1.32;post(px,y0,1.68 if s==-1 else 1.52,.18,147+s)
        for z0,z1,outer,n in ((-.46,-.08,2.25,3),(-.10,.20,2.23,3),(.184,.447,2.21,2),(.429,.63,2.04,2),(.615,.77,1.87,1)):
            lo,hi=sorted((s*1.45,s*outer));coping=z1==.77
            course('Gate ends',lo,hi,y0,.66 if coping else .61,z0,z1,n,rng,coping)
        c.box('Gate ends · buried footings',(s*1.81,y0,-.276),(.72,.44,.448),'joint',.009)
    a=radians(-39);co,si=cos(a),sin(a);hx,hy=-1.141,y0-.126
    def at(u,d,z):return (hx+u*co+d*si,hy+u*si-d*co,z)
    def board(label,shape,d,th,mat,bevel):
        area=sum(u*h-z*v for (u,z),(v,h) in zip(shape,shape[1:]+shape[:1]))
        if area<0:shape=shape[::-1]
        c.ring_mesh('Gate · '+label,[[at(u,di,z) for u,z in shape] for di in (d,d+th)],mat,bevel)
    def plank(label,u,v,lo,hi,d,th,mat):
        board(label,[(u,lo),(v,lo+.004),(v,hi-.020),(v-.027,hi),(u+.019,hi+.007),(u,hi-.006)],d,th,mat,.007)
    length=2.22
    for z,h in ((.295,.111),(.716,.107),(1.142,.126)):
        plank('mortised ledges',.048,length,z,z+h,-.044,.088,'wood')
    for i in range(7):
        u=.076+i*(length-.23)/6;w=.141 if i in (0,6) else .103
        top=1.39-.09*sin(pi*i/6)+rng.uniform(-.023,.027)
        board('split oak pales',[(u-w/2,.23),(u+w/2,.22),(u+w/2,top-.092),(u+.015,top),
              (u-.011,top+.012),(u-w/2,top-.053)],.038,.062,'ash' if i%3==1 else 'trim',.008)
    board('face diagonal',[(.097,.30),(.22,.30),(length-.10,1.135),(length-.10,1.244),(length-.22,1.241),(.097,.412)],.099,.065,'frame',.009)
    def cylinder(label,x,y,profile,mat):
        c.ring_mesh('Gate · '+label,[[(x+r*cos(loop(i,16)),y+r*sin(loop(i,16)),z) for i in range(16)] for r,z in profile],mat,.002)
    for z in (.365,1.206):
        # Fixed crook is driven into the trunk; the barrel turns concentrically on its vertical pin.
        c.beam('Gate · fixed crook',(hx-.145,hy+.094,z-.087),(hx,hy,z-.087),.055,.053,'iron',.007)
        cylinder('pintles',hx,hy,[(.035,z-.115),(.033,z+.094),(.044,z+.103),(.027,z+.128)],'iron')
        cylinder('forged eye barrels',hx,hy,[(.057,z-.065),(.061,z-.052),(.061,z+.047),(.053,z+.06)],'iron')
        board('hammered strap',[(-.021,z-.049),(.198,z-.049),(.242,z-.028),(.48,z-.024),(.545,z-.043),(.603,z),(.545,z+.041),(.46,z+.025),(.225,z+.032),(.171,z+.055),(-.021,z+.046)],.100,.025,'iron',.004)
        c.beam('Gate · strap return',at(0,.026,z),at(.012,.116,z),.052,.069,'iron',.005)
        for u in (.11,.23,.50):
            shape=[(u+.018*cos(loop(i,8)),z+.018*sin(loop(i,8))) for i in range(8)]
            board('peened rivets',shape,.123,.012,'bronze',.002)
    board('latch handle',[(length-.34,.92),(length-.29,.904),(length+.045,.94),(length+.065,.967),(length+.036,.986),(length-.28,.961)],.112,.04,'iron',.005)
    ribbon('Gate · latch ring',[at(length-.28+.052*cos(loop(i,24)),.168, .887+.067*sin(loop(i,24))) for i in range(24)],.012,'iron',True)
    c.box('Gate · catch plate',(1.32,y0-.171,.983),(.115,.025,.206),'iron',.009)
    c.beam('Gate · latch keeper',(1.24,y0-.169,.946),(1.20,y0-.223,.965),.034,.038,'iron',.005)


if __name__=='__main__':
    make_library('arch_walls_fences',[
        ('Asset_Stone_Wall_Seg','Cold gneiss field wall; repeating 3 m sawn section.',wall),
        ('Asset_Gravestone_A','A leaning churchyard sun stone, chisel-cut petals and entwined roots.',lambda:grave(False)),
        ('Asset_Gravestone_B','Broken ridge raven stone, sunk into a weathered socket.',lambda:grave(True)),
        ('Asset_Pasture_Gate','Half-open oak leaf on forged crooks between two drystone remnants.',gate),
        ('Asset_Wood_Fence_Intact','Hazel-bound split rail fence, 3 m repeating step.',lambda:fence(False)),
        ('Asset_Wood_Fence_Broken','Same 3 m end sections, torn fibres, dropped rail and a trailing withy.',lambda:fence(True))])
