"""WO-009 / No. III deep shaft. Run with Blender 5.2 --background."""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0,str(Path(__file__).resolve().parent))
from ch2_asset_craft import *
from ch2_asset_studio import Studio


def build():
    s = Studio('mine_headframe')
    well = Mesh('Deep_Shaft_Dressed_Collar',s.arch)
    masonry_ring(well,(0,0,0),2.14,.72,1.05,3,22)
    well.turned((0,0,0),[(.004,1.54),(.055,1.54)],'soot',40)
    well.finish()
    frame = Mesh('Pit_Head_Battered_Bents',s.arch)
    for sx in (-1,1):
        for sy in (-1,1):
            x,y = sx*2.65,sy*2.03
            for j,size in enumerate((1.26,1.12,.92)):
                frame.brick((x,y,.15+j*.28),(size,size,.30),'basalt' if not j else 'stone')
            a,b = Vector((x,y,.76)),Vector((sx*1.78,sy*1.27,9.55))
            frame.beam(a,b,.48,.48)
            for t in (.043,.32,.65,.94):
                p = a.lerp(b,t)
                frame.box(p,(.53,.54,.21),'iron')
                frame.rod((p.x,p.y-.29,p.z),(p.x,p.y-.34,p.z),.079,'edge',8)
    def xy(z):
        t = (z-.76)/8.79
        return 2.65-.87*t,2.03-.76*t
    for lo,hi in ((1.16,4.05),(4.05,6.91),(6.91,9.44)):
        x,y = xy(lo)
        X,Y = xy(hi)
        for side in (-1,1):
            frame.beam((-x,side*y,lo),(x,side*y,lo),.22,.26,'tar')
            frame.beam((side*x,-y,lo),(side*x,y,lo),.22,.26,'tar')
            for a in (-1,1):
                # Leave the ground-level cage entrance accessible.
                if not (side==-1 and lo<2):
                    frame.beam((a*x,side*y,lo),(-a*X,side*Y,hi),.20,.22,'cut')
                frame.beam((side*x,a*y,lo),(side*X,-a*Y,hi),.21,.22,'oak')
    frame.finish()
    crown = Mesh('Twin_Cast_Sheaves_and_Service_Gantry',s.arch)
    for i in range(18):
        x=-2.60+i*.305
        if abs(x)<.52 or abs(x)>2.05:
            for side in (-1,1):
                crown.box((x,side*1.08,9.37),(.29,1.52,.16),'cut')
        else:
            crown.box((x,0,9.37),(.29,3.69,.16),'cut')
    for y in (-1.85,1.85):
        for x in (-2.65,-1.4,0,1.4,2.65):
            crown.box((x,y,9.91),(.10,.11,1.13),'iron')
        for z in (9.90,10.45):
            crown.beam((-2.67,y,z),(2.67,y,z),.09,.085,'edge')
    for x in (-1.15,1.15):
        wheel(crown,(x,-.06,10.88),1.18,'sheave')
        for y in (-.50,.43):
            for dx in (-.64,.64):
                crown.beam((x+dx,y,9.46),(x,y,10.88),.22,.21,'oak')
            crown.rod((x,y-.10,10.88),(x,y+.10,10.88),.23,'rust',12)
        crown.rod((x+1.12,.05,10.96),(x+1.12,.05,9.48),.046,'tar')
    for y in (-1.66,-1.02):
        crown.beam((-2.85,y,.14),(-2.00,y,9.52),.12,.12,'tar')
    for i in range(28):
        z = .36+i*.332
        x = -2.85+(z-.14)*.85/9.38
        crown.rod((x,-1.70,z),(x,-.98,z),.045,'edge',10)
    crown.finish()
    cage = Mesh('Bent_Hoist_Cage_and_Suspension',s.props)
    for z in (1.09,3.07):
        for x in (-.92,.92):
            cage.box((x,.02,z),(.13,1.77,.16),'rust')
        for y in (-.86,.90):
            cage.box((0,y,z),(1.93,.14,.16),'iron')
    for i in range(9):
        cage.box((-.79+i*.198,.02,1.12),(.19,1.63,.10),'tar')
    for side in (-1,1):
        for i in range(7):
            x = -.86+i*.287
            d = .15*sin(i*.8+side)
            cage.rod((x,side*.86,1.16),(x+d,side*.86-.12,2.18),.033)
            cage.rod((x+d,side*.86-.12,2.18),(x,side*.86,3.04),.033)
            cage.rod((side*.92,x,1.16),(side*.92,x,3.04),.036)
        cage.beam((side*.92,-.86,3.08),(0,0,3.75),.095,.10,'edge')
        cage.beam((side*.92,.86,3.08),(0,0,3.75),.095,.10,'edge')
    cage.chain((0,0,3.74),(0,0,10.9),.18)
    cage.finish()
    rail = Mesh('Ore_Rails_and_Overturned_Tub',s.props)
    for i in range(13):
        y = -7.15+i*.51
        rail.box((.32,y,.115),(2.38,.245,.23),'tar',.036,rot('Z',rng.uniform(-.032,.032)))
        for x in (-.40,1.04):
            rail.rod((x+.1,y,.19),(x+.1,y,.265),.045,'rust',7)
    for x in (-.40,1.04):
        for z,w,h in ((.25,.15,.055),(.31,.07,.10),(.382,.12,.052)):
            rail.box((x,-4.03,z),(w,6.69,h),'edge')
    cart(rail,(2.21,-4.46,0),1.99,-.47)
    rail.finish()
    vent = Mesh('Shaft_Ventilation_Grille',s.arch)
    seal = Mesh('C2_07_Shaft_Sealed_Wedge',s.props)
    with seal.transform(move(-2.25,-2.78,0)),vent.transform(move(-2.25,-2.78,0)):
        vent.rod((0,.34,.40),(.63,1.56,.42),.35,'iron',16)
        vent.hoop((.05,.40,.40),.35,.048,'rust',rot('X',pi/2))
        for i in range(3):
            vent.brick((0,.06,.18+i*.34),(1.47-i*.07,.83,.35))
        vent.box((0,-.41,.74),(1.08,.135,.59),'soot')
        for i in range(8):
            vent.rod((-.48+i*.136,-.50,.45),(-.48+i*.136,-.50,1.03),.032,'edge')
        seal.beam((-.62,-.57,.64),(.61,-.57,.85),.17,.14,'lead')
        seal.loft([[(-.63,-.58,.56),(.70,-.58,.79),(.66,-.58,.94),(-.46,-.58,.81)],
                   [(-.63,-.68,.56),(.70,-.68,.79),(.66,-.68,.94),(-.46,-.68,.81)]],'iron')
        shield(seal,(.12,-.73,.83),.67,'lead')
        for x in (-.48,.48):
            seal.rod((x,-.61,.76+x*.18),(x,-.73,.76+x*.18),.081,'rust',7)
            for j in range(12):
                t=j/11
                seal.rod((x-.11+.22*t,-.67,.70+x*.18),(x-.095+.22*t,-.695,.72+x*.18),.022,'edge',7)
        lamp(vent,(-.47,-.06,1.035),.93)
    vent.finish()
    seal.finish()['clue_id']='C2_07'
    plaque = Mesh('Shaft_III_Enamel_Number',s.arch)
    plaque.box((0,-1.72,6.78),(1.46,.16,.91),'iron')
    plaque.box((0,-1.815,6.78),(1.31,.055,.78),'blue')
    for x in (-.27,0,.27):
        plaque.box((x,-1.86,6.78),(.072,.047,.50),'bone')
    plaque.finish()
    s.warm_pool((-2.72,-3.05,1.39),56)
    s.save_and_render(dict(en='The Third Shaft',zh='三号深井巨型井架',plate='01 / 05',
        eye='井笼与重木桁架',detail='外封铁楔 · 教廷铅印',note='铁骨深谷  ·  三号深井主矿口  /  C2_07'),
        math.radians(-66),((6.0,-12.4,1.7),(0,0,4.55),28),
        ((-3.56,-6.16,1.65),(-2.29,-3.39,.86),46))


if __name__ == '__main__':
    build()

