"""WO-009 / exploded east and west springings of the Ice-Anvil crossing."""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0,str(Path(__file__).resolve().parent))
from ch2_asset_craft import *
from ch2_asset_studio import Studio


def shattered_tip(mesh,tr,a,b,r,R,halfdepth):
    """Fracture the exposed end through the whole stone, leaving a torn inner lip."""
    rings=[]
    for depth in (-halfdepth,-halfdepth*.43,halfdepth*.37,halfdepth):
        notch=rng.uniform(-.025,.018)
        stations=((r,a),(R,a),(R,b-.028),(R-.12,b+notch),(r+.30,b-.020+notch),
                  (r+.23,b+.012+notch),(r+.046,b+.020+notch),(r,b-.014))
        rings.append([(radius*cos(t),radius*sin(t),depth) for radius,t in stations])
    mesh.loft(rings,'basalt',tr)


def scorch(ob):
    ob['clue_id']='C2_04'
    layer=ob.data.attributes.new('blast_soot','FLOAT','POINT')
    weight=[]
    for v in ob.data.vertices:
        x,y,z=v.co+ob.location
        edge=3.15+.40*cos(y*1.33)+.31*sin(z*2.41-y*.84)
        weight.append(max(0,min(1,(edge+2.13-abs(x))/2.14)))
    layer.data.foreach_set('value',weight)


def build():
    s = Studio('broken_bridge')
    # Local X points out towards each shore; Y is the face of the barrel vault.
    for east,name in ((False,'West'),(True,'East')):
        half = Mesh(name+'_Springing_and_Cutwater',s.arch)
        face = Mesh(name+'_Riven_Voussoirs',s.arch)
        walk = Mesh(name+'_Setts_and_Fractured_Parapet',s.arch)
        yaw = 0 if east else pi
        with half.transform(rot('Z',yaw)),face.transform(rot('Z',yaw)),walk.transform(rot('Z',yaw)):
            for row in range(13):
                z = (row+.5)*.43
                for lane in range(5):
                    start = 5.92 if row<5 else 6.12
                    end = 8.86
                    if lane in (0,4) and row<2:
                        start -= .15
                        end += .19
                    x = start
                    while x < end-.04:
                        w = min(end-x,rng.uniform(.70,1.20) if x!=start or (row+lane)%2 else .48)
                        if end-x-w<.24:
                            w=end-x
                        half.brick((x+w/2,(lane-2)*.84,z),(w-.016,.84+rng.uniform(-.027,.025),.424),'basalt' if row<2 else 'stone')
                        x += w
            for side in (-1,1):
                # Tapered starlings, coursed back into the abutment.
                for row in range(10):
                    depth = 1.38-.058*row
                    w = 1.68-.070*row
                    points = [(-w/2,0),(w/2,0),(w*.36,side*.40),(0,side*depth),(-w*.36,side*.40)]
                    if side<0:
                        points.reverse()
                    half.loft([[(7.38+x,side*2.03+y,z) for x,y in points]
                               for z in (row*.44+.014,(row+1)*.44-.01)],'basalt' if row in (0,1,8) else 'stone')
                half.brick((7.38,side*2.30,4.52),(1.21,.87,.29),'basalt')
            # Independent radial stones across the vault, progressively blackened at the breach.
            lanes = 6
            for lane in range(lanes):
                y0 = -2.13+lane*4.26/lanes
                last = (1.10,.99,1.12,1.16,.93,1.055)[lane]+(.075 if east else 0)
                count = 9
                for j in range(count):
                    a,b = j*last/count+.004,(j+1)*last/count-.004
                    radial = (5.99,6.67 if lane in (0,lanes-1) else 6.56)
                    # XY arc is rotated into XZ; its centreline rises from the pier.
                    mat = ('soot' if j==count-1 else 'basalt') if j>=count-2 else ('stone' if j%4 else 'basalt')
                    tr = move(0,y0+2.13/lanes,1.32)@Matrix.Diagonal((1,1,.67,1))@rot('X',pi/2)
                    if j==count-1:
                        shattered_tip(face,tr,a,b,*radial,2.13/lanes-.006)
                    else:
                        face.sector((0,0,0),(a,b),radial,(-2.13/lanes+.006,2.13/lanes-.006),mat,tr)
                stop = radial[1]*cos(last)
                # Backing over the extrados: split the masonry at the true curve.
                for j in range(10):
                    floor = 1.32+j*.445
                    top = min(5.77,floor+.445)
                    if floor>=top:
                        continue
                    def boundary(h):
                        ratio = min(1,max(0,(h-1.32)/(.67*6.61)))
                        return max(stop,6.61*math.sqrt(max(0,1-ratio*ratio)))
                    x0,x1 = boundary(floor),boundary(top)
                    end = 6.19 if j<9 else 8.86
                    if end<=x1+.06:
                        continue
                    steps = max(1,round((end-x1)/.93))
                    for k in range(steps):
                        yl,yr = y0+.007,y0+4.26/lanes-.007
                        rings=[]
                        for h,edge,shrink in ((floor+.012,x0,.030),(floor+.054,x0,0),
                                            (top-.05,x1,0),(top-.009,x1,.030)):
                            edge=min(edge,end-.065)
                            l = edge+(end-edge)*k/steps+.012+shrink
                            r = max(l+.012,edge+(end-edge)*(k+1)/steps-.008-shrink)
                            rings.append([(l,yl+shrink,h),(r,yl+shrink,h),(r,yr-shrink,h),(l,yr-shrink,h)])
                        face.loft(rings,'soot' if k==0 and x1<3.85 else 'stone')
                tip = stop+rng.uniform(-.24,.10)
                x = tip
                while x<8.88:
                    w=min(8.89-x,rng.uniform(.55,1.02))
                    if 8.89-x-w<.23:
                        w=8.89-x
                    walk.brick((x+w/2,y0+2.13/lanes,5.90),(w-.012,4.26/lanes-.015,.255),
                               'soot' if x<3.2 else 'slate')
                    x+=w
            for side in (-1,1):
                for j in range(3):
                    start = (3.27 if side>0 else 4.11)+j*.52+(.22 if east else 0)
                    dressed_wall(walk,(start,side*2.02),(8.84,side*2.02),6.025+j*.30,.30,.39,
                                 'basalt' if j==2 else 'stone',course=.30,block=.96)
                for x in (5.86,8.41):
                    for j in range(4):
                        walk.brick((x,side*2,6.16+j*.27),(.64,.65,.26),'stone')
                    walk.brick((x,side*2,7.18),(.78,.75,.21),'basalt')
                # A sliver of winter drift catches behind surviving parapets.
                for i in range(9):
                    x = 4.90+i*.43
                    walk.brick((x,side*1.74,6.045),(.52,rng.uniform(.16,.36),.065),'snow')
        half.finish()
        scorch(face.finish())
        scorch(walk.finish())
    debris = Mesh('C2_04_Blast_Scorch_and_Hanging_Rubble',s.props)
    for x,y,z in ((-3.3,-1.85,5.90),(-3.11,-1.95,5.20),(3.3,-1.95,5.89)):
        debris.chain((x,y,z),(x-.22,y-.16,z-.82),.10,'rust')
        debris.brick((x-.19,y-.16,z-.93),(.41,.28,.30),'soot',rot('Y',.44))
    for i in range(17):
        side = -1 if i%2 else 1
        x = side*rng.uniform(4.0,5.8)
        y = rng.uniform(-1.6,1.6)
        debris.brick((x,y,6.07),(rng.uniform(.16,.39),rng.uniform(.10,.32),rng.uniform(.09,.19)),
                     'soot',rot('Z',rng.random()*pi))
    for x in (-5.8,-4.9):
        debris.beam((x,-1.78,6.15),(x+.55,-1.02,6.23),.13,.17,'tar')
    debris.finish()
    barricade = Mesh('East_Barricade_Inverted_Ore_Cart',s.props)
    cart(barricade,(6.12,-.11,6.028),2.89,.32)
    for a in (-.27,.23):
        barricade.beam((7.1,-1.65,6.13),(7.5+a,.89,7.02),.15,.17,'tar')
    barricade.finish()
    s.save_and_render(dict(en='The Severed Crossing',zh='冰砧河东西断拱',plate='02 / 05',
        eye='仰视断拱与桥墩',detail='焦黑拱石与断裂铁拉结',note='西崖断桥拱头与东桥头路障  /  C2_04'),
        math.radians(-75),((2.8,-19.9,1.7),(.60,0,4.09),34),
        ((-1.12,-6.61,5.74),(-3.82,-1.5,5.46),42))


if __name__ == '__main__':
    build()

