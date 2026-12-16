"""WO-009 / six separately linkable West Slope buildings. Units are metres."""
import sys
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
from ch2_asset_craft import *
from ch2_asset_studio import Studio


def panelled_door(m,x,y,bottom,w,h,paint):
    z=bottom+h/2
    m.box((x,y+.115,z),(w+.025,.12,h+.035),'tar')
    for i in range(7):
        m.box((x-w/2+(i+.5)*w/7,y+.015,z),(w/7-.009,.11,h-.055),paint)
    for side in (-1,1):
        m.box((x+side*(w/2+.075),y-.035,z),(.16,.25,h+.16),'cut')
    m.box((x,y-.05,bottom+h+.08),(w+.37,.31,.19),'oak')
    for zz in (bottom+.34,bottom+h-.35):
        m.box((x-w*.16,y-.063,zz),(w*.61,.075,.068),'iron',.011)
        for t in (-.40,-.12,.10):
            m.rod((x+t*w,y-.087,zz),(x+t*w,y-.12,zz),.031,'edge',8)
    m.hoop((x+w*.30,y-.105,bottom+.91),.073,.018,'bronze',rot('X',pi/2))
    m.brick((x,y-.17,bottom-.012),(w+.36,.49,.12),'basalt')


def wall(m,width,ybase,base,top,holes,wood):
    """Lay planks only between the actual door and window jambs."""
    n=max(3,round((top-base)/.255))
    for j in range(n):
        z=base+(j+.5)*(top-base)/n
        spans=[(-width/2,width/2)]
        for x,w,lo,hi in holes:
            if lo-.055<=z<=hi+.055:
                keeps=[]
                for a,b in spans:
                    if a<x-w/2:
                        keeps.append((a,min(b,x-w/2)))
                    if x+w/2<b:
                        keeps.append((max(a,x+w/2),b))
                spans=keeps
        for a,b in spans:
            if b-a>.025:
                m.box(((a+b)/2,ybase,z),(b-a,.195,(top-base)/n-.007),wood,.022)


def shutters(m,x,y,z,w,h,paint):
    for side in (-1,1):
        cx=x+side*(w*.50+.21)
        for i in range(3):
            m.box((cx+(i-1)*.101,y-.085,z),(.097,.087,h+.038),paint)
        for sign in (-1,1):
            m.box((cx,y-.142,z+sign*h*.31),(.32,.068,.077),'iron',.012)
        m.beam((cx-.115,y-.134,z-h*.29),(cx+.115,y-.134,z+h*.29),.043,.047,'tar')


def stack(m,x,y,base,top):
    rows=round((top-base)/.262)
    for j in range(rows):
        z=base+(j+.5)*(top-base)/rows
        size=.86+(.12 if j in (0,rows-3,rows-1) else 0)
        if j>=rows-3:
            for side in (-1,1):
                m.brick((x+side*(size-.18)/2,y,z),(.18,size,.254),'basalt')
                m.brick((x,y+side*(size-.18)/2,z),(size-.37,.18,.254),'basalt')
            continue
        for side in (-1,1):
            pos=(x+side*size*.25,y,z) if j%2 else (x,y+side*size*.25,z)
            dims=(size*.5-.01,size,.258) if j%2 else (size,size*.5-.01,.258)
            m.brick(pos,dims,'basalt' if j>rows-4 else 'stone')
    m.box((x,y,top-.72),(.57,.57,.041),'soot')


def porch(m,x,y,base,w,depth,high):
    for i in range(9):
        m.box((x-w/2+(i+.5)*w/9,y-depth/2,base-.065),(w/9-.014,depth,.13),'cut')
    for side in (-1,1):
        u=x+side*(w/2-.105)
        m.brick((u,y-depth+.12,.13),(.37,.36,.26))
        m.box((u,y-depth+.12,high/2),(.16,.17,high),'tar')
        m.beam((u,y-depth+.11,high-.47),(u-side*.40,y-depth+.11,high-.04),.105,.12,'oak')
    ang=.25
    for i in range(8):
        m.box((x-w/2+(i+.5)*w/8,y-depth/2,high+.17),(w/8-.012,depth+.33,.105),
              'slate',.022,rot('X',ang))
    m.box((x,y-depth-.07,high-.04),(w+.23,.14,.18),'cut')
    for j in range(3):
        z=(j+1)*base/4
        m.brick((x,y-depth-(2-j)*.255,z/2),(min(w,1.54),.61,z),'basalt')


def cottage(col,w,d,eave,rise,variant):
    inn=variant=='Inn'
    paint={'Hewer':'blue','Washer':'tar','Foreman':'red','Inn':'blue'}[variant]
    mat='oak' if variant!='Foreman' else 'cut'
    m=Mesh(variant+'_Coursed_Foundation',col)
    base={'Hewer':.60,'Washer':.80,'Foreman':1.10,'Inn':.91}[variant]
    for side in (-1,1):
        dressed_wall(m,(-w/2,side*d/2),(w/2,side*d/2),0,base,.38)
        dressed_wall(m,(side*w/2,-d/2+.17),(side*w/2,d/2-.17),0,base,.38)
    m.box((0,0,base-.085),(w,d,.16),'tar')
    m.finish()
    m=Mesh(variant+'_Half_Timber_Shell_and_Recesses',col)
    front=-d/2
    doorx=0 if inn else -w*.205
    wx=[-w*.31,w*.31] if inn else [w*.235]
    wh=1.06 if inn else .92
    wz=base+1.42
    holes=[(doorx,1.12,base,base+1.99)]+[(x,1.0,wz-wh/2,wz+wh/2) for x in wx]
    if inn:
        holes += [(x,1.03,eave-1.48,eave-.48) for x in (-w*.30,0,w*.30)]
    wall(m,w,front,base,eave,holes,mat)
    panelled_door(m,doorx,front-.10,base,1.05,2.0,paint)
    for x in wx:
        front_window(m,x,front-.12,wz,1.0,wh)
        shutters(m,x,front-.11,wz,1.,wh,paint)
    if inn:
        for x in (-w*.30,0,w*.30):
            front_window(m,x,front-.135,eave-.98,1.04,1.0)
            shutters(m,x,front-.115,eave-.98,1.04,1.0,paint)
    wall(m,w,d/2,base,eave,[],mat)
    for side in (-1,1):
        with m.transform(move(side*w/2,0,0)@rot('Z',side*pi/2)):
            spots=[-.22*d,.22*d] if inn else [.06*d]
            wall(m,d,0,base,eave,[(x,1.06,wz-.55,wz+.55) for x in spots],mat)
            for x in spots:
                front_window(m,x,-.112,wz,1.06,1.04)
            for x in (-d*.46,0,d*.46):
                m.box((x,-.11,(base+eave)/2),(.18,.15,eave-base),'tar')
            m.beam((-d*.46,-.12,eave-.22),(-d*.25,-.12,eave-.90),.14,.14,'cut')
    for y in (front-.09,d/2+.09):
        m.box((0,y,eave-.04),(w+.3,.22,.22),'tar')
        for x in (-w/2,w/2):
            m.box((x,y,(eave+base)*.5),(.23,.24,eave-base+.13),'tar')
        if inn:
            m.box((0,y,base+2.61),(w+.32,.24,.25),'tar')
        count=math.ceil(w/.217)
        for j in range(count):
            x=-w/2+(j+.5)*w/count
            h=max(.05,rise*(1-abs(x)/(w/2+.4)))
            m.box((x,y,eave+h/2),(w/count-.009,.142,h),mat)
        m.beam((0,y-.06,eave-.03),(0,y-.06,eave+rise),.165,.20,'tar')
        for side in (-1,1):
            m.beam((side*w*.40,y-.07,eave+.10),(0,y-.07,eave+rise*.72),.145,.15,'cut')
    m.finish()
    roof=Mesh(variant+'_Stepped_Slate_and_Windblown_Snow',col)
    pitched_roof(roof,w,d,eave+.09,rise,{'Hewer':.67,'Washer':.53,'Foreman':.62,'Inn':.53}[variant])
    if variant=='Foreman':
        # Assay loft. A cross-gable dormer breaks the street-facing roof pitch.
        with roof.transform(move(w*.37,-.70,0)@rot('Z',pi/2)):
            dorm_eave=eave+.85
            for side in (-1,1):
                roof.box((side*.77,0,dorm_eave-.41),(.12,1.85,.85),'tar')
            for j in range(9):
                x=(j-4)*.17
                h=.19+.81*(1-abs(x)/.85)
                roof.box((x,-.85,dorm_eave+h/2-.17),(.16,.13,h),'oak')
            front_window(roof,0,-.91,dorm_eave-.36,.93,.66)
            pitched_roof(roof,1.64,1.65,dorm_eave,.85,.39)
    stack(roof,w*.29,d*.27,eave-.32,eave+rise+(.80 if inn else .46))
    roof.finish()
    trim=Mesh(variant+'_Porch_and_Street_Fittings',col)
    if variant!='Washer':
        porch(trim,doorx,front-.08,base, w*.85 if inn else w*.54,1.39 if inn else 1.02,base+2.31)
    else:
        # A coal washer's offset side shed, open to the street.
        with trim.transform(move(-w*.53,-.22,0)):
            for y in (-1.30,1.30):
                trim.beam((-1.05,y,0),(-1.05,y,1.76),.17,.20,'oak')
                trim.beam((-1.05,y,1.76),(.24,y,2.47),.16,.17,'cut')
            for i in range(9):
                trim.box((-.53,-1.36+i*.34,2.12),(1.66,.33,.13),'slate',.022,rot('Y',-.49))
            for i in range(12):
                x=-.77+(i%3)*.24
                z=.17+(i//3)*.21
                trim.rod((x,-1.29,z),(x,.76,z),.145,'tar',10)
        for j in range(4):
            trim.brick((doorx,front-(3-j)*.26-.19,(j+1)*base/8),(1.65,.62,(j+1)*base/4))
    if variant=='Foreman':
        # Projecting ore-weigher's oriel with a small hipped snow cap.
        x=w*.23
        trim.box((x,front-.35,wz), (1.44,.52,1.42),'tar')
        front_window(trim,x,front-.66,wz,1.16,1.1)
        trim.box((x,front-.38,wz+.80),(1.68,.87,.14),'snow',.035,rot('X',.18))
        for side in (-1,1):
            trim.beam((x+side*.46,front-.11,wz-1.01),(x+side*.46,front-.58,wz-.63),.16,.18,'oak')
    if variant=='Hewer':
        for layer in range(3):
            for j in range(5-layer):
                x=w*.29+(j-2+layer*.50)*.205
                z=.135+layer*.18
                y=front-.58-rng.uniform(0,.10)
                trim.rod((x,y,z),(x,front+.10,z),.121,'oak',10)
                trim.rod((x,y-.01,z),(x,y-.026,z),.092,'cut',10)
    if inn:
        signx=w/2-.32
        trim.beam((signx,front-.13,3.91),(signx,front-1.55,3.91),.155,.17,'tar')
        trim.beam((signx,front-.17,3.29),(signx,front-1.11,3.88),.090,.10,'iron')
        # Sign blade projects perpendicular to the facade. Both sides carry a forged tankard.
        with trim.transform(move(signx,front-1.02,0)@rot('Z',pi/2)):
            for x in (-.33,.33):
                trim.chain((x,0,3.95),(x,0,3.58),.092,'bronze')
            trim.box((0,0,3.13),(1.13,.19,.96),'bronze',.08)
            trim.box((0,0,3.13),(1.025,.218,.86),'blue',.067)
            for side in (-1,1):
                trim.box((-.045,side*.13,3.11),(.32,.065,.44),'bone',.045)
                trim.hoop((.16,side*.15,3.15),.126,.024,'bronze',rot('X',pi/2),1.13,16)
                trim.box((-.05,side*.161,3.34),(.39,.066,.070),'bronze')
                for k in range(4):
                    trim.rod((-.18+k*.085,side*.15,3.36),(-.18+k*.085,side*.19,3.36),.061,'bone',12)
                for x in (-.42,.42):
                    for z in (2.81,3.45):
                        trim.rod((x,side*.113,z),(x,side*.14,z),.031,'bronze',8)
        for side in (-1,1):
            lamp(trim,(doorx+side*.81,front-.37,base+1.76),.9)
    else:
        lamp(trim,(doorx-.72,front-.25,base+1.56),.78)
    trim.finish()


def chapel(col,graves):
    m=Mesh('Chapel_Ashlar_Nave_and_Stone_Portico',col)
    width,depth,eave,rise=4.45,5.48,4.03,2.62
    for side in (-1,1):
        with m.transform(move(side*width/2,0,0)@rot('Z',side*pi/2)):
            dressed_wall(m,(-depth/2,0),(depth/2,0),0,1.48,.43)
            for a,b in ((-depth/2,-2.06),(-1.12,-.43),(.43,1.10),(2.07,depth/2)):
                dressed_wall(m,(a,0),(b,0),1.48,1.89,.43)
            dressed_wall(m,(-depth/2,0),(depth/2,0),3.37,.66,.44)
            for x in (-1.58,0,1.58):
                front_window(m,x,-.13,2.42,.85,1.76)
                for sg in (-1,1):
                    m.beam((x+sg*.43,-.24,3.0),(x,-.24,3.45),.092,.092,'basalt')
            for x in (-2.50,-.76,.77,2.5):
                for j in range(6):
                    d=.77-j*.061
                    m.brick((x,-.06-d*.27,.24+j*.445),(.48,d,.45),'basalt' if j in (0,5) else 'stone')
    dressed_wall(m,(-width/2,depth/2),(width/2,depth/2),0,eave,.43)
    for side in (-1,1):
        dressed_wall(m,(side*.79,-depth/2),(side*width/2,-depth/2),0,eave,.42)
    dressed_wall(m,(-.86,-depth/2),(.86,-depth/2),2.43,eave-2.43,.42)
    for y in (-depth/2,depth/2):
        for j in range(19):
            x=(j-9)*.224
            h=rise*(1-abs(x)/(width/2+.38))
            m.box((x,y,eave+h/2),(.214,.21,h),'tar')
    pitched_roof(m,width,depth,eave+.06,rise,.67)
    m.finish()
    tower=Mesh('Chapel_Belfry_and_Snow_Spire',col)
    yf=-2.67
    with tower.transform(move(0,yf,0)):
        for x in (-1.07,1.07):
            dressed_wall(tower,(x,-.94),(x,.85),0,5.86,.37,'stone')
        for x in (-.89,.89):
            dressed_wall(tower,(x-.17,-.96),(x+.17,-.96),0,2.33,.39)
        dressed_wall(tower,(-.98,-.96),(.98,-.96),2.57,3.30,.41)
        panelled_door(tower,0,-1.075,.28,1.35,2.08,'blue')
        for j in range(13):
            tower.sector((0,-1.12,2.06),(j*pi/13+.008,(j+1)*pi/13-.008),(.69,.92),(-.155,.14),'basalt',rot('X',pi/2))
        for i in range(3):
            tower.brick((0,-1.38-(2-i)*.23,.05+i*.042),(1.75,.58,.1+i*.084))
        # Bronze oculus and tracery on the street face.
        tower.rod((0,-1.16,4.63),(0,-1.25,4.63),.57,'glass',32)
        for r in (.60,.39,.15):
            tower.hoop((0,-1.31,4.63),r,.050 if r!=.15 else .033,'bronze',rot('X',pi/2),n=32)
        for i in range(8):
            a=i*pi/4
            tower.rod((.12*cos(a),-1.32,4.63+.12*sin(a)),(.54*cos(a),-1.32,4.63+.54*sin(a)),.027,'iron',8)
        for z in (5.82,6.12,7.84):
            tower.box((0,-.08,z),(2.69,2.38,.17),'basalt' if z==5.82 else 'cut')
        for x in (-1.05,1.05):
            for y in (-.99,.85):
                tower.box((x,y,6.96),(.21,.24,1.71),'tar')
                tower.beam((x,y,7.23),(x*.57,y,7.75),.135,.145,'cut')
        tower.turned((0,-.12,6.38),[(0,.47),(.065,.49),(.14,.39),(.32,.28),(.48,.26),(.57,.12)],'bronze',24)
        tower.rod((0,-.12,6.88),(0,-.12,7.78),.060,'iron')
        # Eight broached facets, four windward snow caps and a metal finial.
        for i in range(8):
            a,b=pi/8+i*pi/4,pi/8+(i+1)*pi/4
            for j in range(9):
                z=7.88+j*.337
                R=1.53*(1-j/9)+.08
                r=1.53*(1-(j+1)/9)+.077
                tower.loft([[(.07*cos(a),.07*sin(a)-.07,h),(rr*cos(a),rr*sin(a)-.07,h),
                             (rr*cos(b),rr*sin(b)-.07,h),(.07*cos(b),.07*sin(b)-.07,h)]
                            for rr,h in ((R,z),(r,z+.347))],
                           'snow' if i in (1,2,3,4) and j>=(i%3) else 'slate')
        tower.turned((0,-.07,10.89),[(0,.12),(.16,.155),(.26,.073),(.63,.029)],'bronze',12)
        tower.box((0,-.07,11.37),(.50,.054,.060),'bronze')
    tower.finish()
    for i in range(13):
        m=Mesh('Nameless_Grave_%02d'%(i+1),graves)
        x=3.27+(i%3)*.85
        y=-2.72+(i//3)*1.30
        with m.transform(move(x,y,0)@rot('Z',rng.uniform(-.15,.15))):
            m.turned((0,0,0),[(0,.39),(.08,.37),(.16,.25)],'earth',11,Matrix.Diagonal((1,1.51,1,1)))
            m.turned((.041,-.075,.101),[(0,.29),(.037,.25),(.073,.15)],'snow',11,Matrix.Diagonal((1,1.48,1,1)))
            h=.89+rng.uniform(-.11,.17)
            m.box((0,.20,h/2),(.24,.087,h),'tar',.023,rot('Y',rng.uniform(-.07,.07)))
            m.box((0,.193,.72),(.40,.112,.12),'oak',.025)
            m.rod((0,.125,.72),(0,.105,.72),.032,'iron',8)
        m.finish()


def winch(col):
    frame=Mesh('Cliff_Winch_Footings_and_Timber_Bents',col)
    for x in (-1.87,1.87):
        for y in (-1.55,1.55):
            frame.brick((x,y,.29),(.87,.84,.58),'stone')
            frame.beam((x,y,.50),(x*.80,y*.85,6.14),.34,.34,'oak')
        for z in (1.49,3.52,5.69):
            frame.beam((x*.91,-1.55,z),(x*.91,1.55,z),.19,.23,'cut')
        for y in (-1.47,1.47):
            frame.beam((x*.97,y,.66),(x*.88,-y,3.48),.17,.19,'oak')
    for i in range(14):
        frame.box((i*.30-1.95,0,3.51),(.288,3.60,.17),'cut')
    for y in (-1.62,1.62):
        frame.beam((-1.85,y,3.60),(1.85,y,3.60),.20,.25,'tar')
        frame.beam((-1.51,y,6.08),(1.51,y,6.08),.25,.28,'oak')
    with frame.transform(move(0,.35,0)):
        pitched_roof(frame,3.24,2.88,6.24,1.24,.39)
    for x in (-.60,.02):
        frame.beam((x,-2.02,.04),(x,-1.68,3.64),.098,.12,'tar')
    for j in range(12):
        z=.23+j*.28
        y=-2.02+.34*z/3.64
        frame.rod((-.63,y,z),(.06,y,z),.046,'cut',9)
    frame.finish()
    gear=Mesh('Cliff_Winch_Toothed_Drive_and_Cable_Drum',col)
    center=(0,-1.24,4.92)
    wheel(gear,center,1.26,'sheave')
    for j in range(30):
        a=j*TAU/30
        gear.box((1.27*cos(a),-1.24,4.92+1.27*sin(a)),(.21,.49,.148),'iron',.035,rot('Y',-a))
    gear.rod((0,-1.84,4.92),(0,1.65,4.92),.19,'edge',16)
    gear.rod((0,-.81,4.92),(0,1.11,4.92),.64,'oak',24)
    for y in (-.82,1.10):
        gear.rod((0,y-.07,4.92),(0,y+.07,4.92),.81,'iron',32)
    for j in range(21):
        gear.hoop((0,-.73+.085*j,4.92),.669,.059,'tar',rot('X',pi/2+.027),n=32)
    for x in (-.72,.72):
        gear.beam((x,-1.59,3.61),(0,-1.59,4.91),.19,.22,'tar')
    gear.finish()


def build():
    s=Studio('town_kit')
    for name,settings,position in (
            ('Hewer',(4.35,4.63,3.36,2.24),(-9.05,-5.24,0)),
            ('Washer',(4.72,5.14,3.13,1.91),(.08,-5.25,0)),
            ('Foreman',(4.47,4.02,3.96,2.56),(8.78,-5.24,0)),
            ('Inn',(6.54,5.70,5.58,2.69),(2.11,5.75,0))):
        col=group('BA_'+name)
        cottage(col,*settings,name)
        s.mount(col,position)
    church=group('BA_Chapel')
    s.library.children.unlink(s.props)
    church.children.link(s.props)
    s.props['clue_id']='C2_03'
    chapel(church,s.props)
    s.mount(church,(-10.13,6.55,0))
    tower=group('BA_Cliff_Winch')
    winch(tower)
    s.mount(tower,(10.45,5.78,0))
    s.save_and_render(dict(en='The West Slope',zh='西坡生活区建筑套组',plate='05 / 05',
        eye='灰烬礼拜堂与无名墓园',detail='煤灰旅驿暖窗与挑檐招牌',
        note='前排  ·  伐木工屋 / 洗煤工屋 / 工头宅     后排  ·  灰烬礼拜堂 / 煤灰旅驿 / 悬崖绞盘塔'),
        math.radians(-77),((-1.77,-2.52,1.70),(-8.62,5.17,2.58),29),
        ((8.93,-1.35,3.57),(4.75,2.43,3.10),37))


if __name__ == '__main__':
    build()

