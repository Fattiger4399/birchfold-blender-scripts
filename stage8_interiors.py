"""Root-local artisan fittings for the Stage 8 hollow church / farmhouse A.

build_interiors('church'|'farmhouse', collection, floor_z=0, texture_dir=...) returns
(INT_Props, anchors). Parent every returned object to the building root WITHOUT changing
its local matrix. Geometry is already in original Blender metres (+Y = map north).
"""
import json
import math
from pathlib import Path
import random
import sys

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0,str(Path(__file__).resolve().parent))
from stage8_interior_pbr import SCALE, STOCK, materials

T=math.tau


class Workshop:
    def __init__(self):
        self.v=[];self.f=[];self.uv=[];self.stock=[];self.smooth=[];self.groups={};self.anchors={};self.rng=random.Random(1745)

    def group(self,name):
        self.group_name=name;self.groups[name]=[len(self.v),len(self.v)]

    def solid(self, vertices, faces, mat, axis=None, smooth=False):
        v=np.asarray(vertices,dtype=float); start=len(self.v);self.v.extend(v.tolist());self.groups[self.group_name][1]=len(self.v)
        # Per-piece grain frame, not a smart-projected rectangle spanning unrelated atlas islands.
        axis=int(np.argmax(np.ptp(v,axis=0))) if axis is None else axis
        order=[axis,*[i for i in range(3) if i!=axis]]; coords=(v-v[0])[:,order]/SCALE[STOCK[mat][0]]
        phase=np.array([self.rng.random(),self.rng.random()]);centre=v.mean(0); normals=[];volume=0.
        for face in faces:
            poly=v[list(face)];n=np.cross(poly[1:-1]-poly[0],poly[2:]-poly[0]).sum(0);normals.append(n);volume+=np.dot(n,poly[0]-centre)
        for f,n in zip(faces,normals):
            if volume<0:f=tuple(reversed(f))
            omit=order[int(np.argmax(np.abs(n[order])))];project=[i for i,a in enumerate(order) if a!=omit]
            self.f.append(tuple(start+i for i in f));self.stock.append(mat);self.smooth.append(smooth and len(f)==4)
            self.uv.extend((coords[list(f)][:,project]+phase).tolist())

    def rings(self,rings,mat,axis=None,smooth=False):
        n=len(rings[0]);k=len(rings);f=[tuple(reversed(range(n))),tuple(range(n*(k-1),n*k))]
        f.extend((j*n+i,j*n+(i+1)%n,(j+1)*n+(i+1)%n,(j+1)*n+i) for j in range(k-1) for i in range(n))
        self.solid([p for r in rings for p in r],f,mat,axis,smooth)

    def block(self,c,d,mat,bevel=.012,axis=None,basis=None):
        x,y,z=np.array(d)/2;b=min(bevel,.45*min(x,y,z)); rings=[]
        for zz,k in ((-z,b*.72),(-z+b,0),(z-b,0),(z,b*.72)):
            a=x-k;h=y-k;r=min(max(b*.6,.0002),a*.4,h*.4)
            rxy=[(-a+r,-h),(a-r,-h),(a,-h+r),(a,h-r),(a-r,h),(-a+r,h),(-a,h-r),(-a,-h+r)]
            ring=np.asarray([(u,v,zz) for u,v in rxy]);rings.append((ring if basis is None else ring@basis.T)+c)
        self.rings(rings,mat,axis)

    def beam(self,a,b,w,d,mat,bevel=.007):
        a,b=Vector(a),Vector(b);v=b-a;self.block(tuple((a+b)*.5),(w,d,v.length),mat,bevel,basis=np.asarray(v.to_track_quat('Z','Y').to_matrix()))

    def turn(self,c,profile,mat,n=16,smooth=True):
        x,y,z=c;self.rings([[(x+r*math.cos(T*i/n),y+r*math.sin(T*i/n),z+h) for i in range(n)] for h,r in profile],mat,2,smooth)

    def tube(self,points,r,mat,n=8):
        p=list(map(Vector,points));rings=[];last=None
        for i,centre in enumerate(p):
            d=(p[min(i+1,len(p)-1)]-p[max(i-1,0)]).normalized()
            if last is None:last=Vector((0,0,1)) if abs(d.z)<.8 else Vector((1,0,0))
            u=(last-d*d.dot(last)).normalized();v=d.cross(u);last=u
            rings.append([centre+r*(u*math.cos(T*j/n)+v*math.sin(T*j/n)) for j in range(n)])
        self.rings(rings,mat,smooth=True)

    def profile(self,outline,point,thick,mat,axis=None):
        self.rings([[point(u,v,side*thick*.5) for u,v in outline] for side in (-1,1)],mat,axis)

    def sheet(self,grid,mat,axis=0):
        # A closed double-sided cloth with a thin hem survives back-face culling in game.
        rows=len(grid);cols=len(grid[0]);p=np.reshape(grid,(-1,3));n=len(p);verts=np.vstack([p,p-(0,0,.004)])
        f=[];stocks=[]
        for j in range(rows-1):
            for i in range(cols-1):
                a=j*cols+i;q=(a,a+1,a+1+cols,a+cols);f.extend((q,tuple(n+x for x in reversed(q))));stocks.extend([mat[j]]*2)
        boundary=[*range(cols),*(j*cols+cols-1 for j in range(1,rows)),*range(n-2,n-cols-1,-1),*(j*cols for j in reversed(range(1,rows-1)))]
        for a,b in zip(boundary,boundary[1:]+boundary[:1]):f.append((b,a,n+a,n+b));stocks.append(mat[0])
        first=len(self.stock);self.solid(verts,f,mat[0],axis,True);self.stock[first:]=stocks

    def finish(self,collection,floor_z,texture_dir):
        xyz=np.asarray(self.v);lo=xyz.min(0);hi=xyz.max(0);pivot=(lo+hi)/2;pivot[2]=lo[2]
        if abs(pivot[2])>1e-5:raise ValueError(f'Furniture does not meet the supplied floor: {pivot[2]:.6f} m')
        mesh=bpy.data.meshes.new('INT_Props');mesh.from_pydata((xyz-pivot).tolist(),[],self.f);mesh.update()
        if mesh.validate(verbose=False):raise ValueError('Invalid furniture component')
        obj=bpy.data.objects.new('INT_Props',mesh);collection.objects.link(obj);obj.location=pivot+(0.,0.,floor_z)
        mats=materials(texture_dir,set(self.stock));keys=list(mats); indices={key:i for i,key in enumerate(keys)}
        for name in keys:mesh.materials.append(mats[name])
        mesh.polygons.foreach_set('material_index',np.array([indices[x] for x in self.stock],'i'));mesh.polygons.foreach_set('use_smooth',np.array(self.smooth,dtype=bool))
        uv=mesh.uv_layers.new(name='StockUV');uv.uv.foreach_set('vector',np.asarray(self.uv,'f').ravel());uv.active_render=True
        bounds={}
        for name,(a,b) in self.groups.items():
            obj.vertex_groups.new(name=name).add(list(range(a,b)),1.,'REPLACE');p=xyz[a:b]+(0.,0.,floor_z);bounds[name]=[p.min(0).round(4).tolist(),p.max(0).round(4).tolist()]
        anchors=[]
        for name,p in self.anchors.items():
            anchor=bpy.data.objects.new('LightAnchor_'+name,None);collection.objects.link(anchor);anchor.location=np.array(p)+(0.,0.,floor_z);anchor.empty_display_type='PLAIN_AXES';anchor.empty_display_size=.12;anchors.append(anchor)
        bpy.context.view_layer.update()
        return obj,anchors,bounds


def pew(w,x,y,row,side):
    w.group(f'Pew_{side}_{row}');L=4.15
    # Ogee cheek with a bird's-beak foot, swept arm rest and finial on its high (south) end.
    outline=[(-.32,.01),(-.18,.01),(-.13,.09),(.12,.09),(.19,.01),(.32,.01),(.30,.10),(.25,.14),(.22,.35),(.27,.45),(.28,.54),(.26,.59),(.21,.62),(.15,.61),(.11,.56),(.07,.60),(-.01,.64),(-.10,.72),(-.17,.85),(-.21,.98),(-.19,1.05),(-.22,1.11),(-.27,1.14),(-.32,1.10),(-.33,1.05),(-.30,1.00),(-.33,.87),(-.29,.61),(-.25,.34),(-.26,.14),(-.32,.09)]
    for s in (-1,1):
        xx=x+s*L/2
        w.profile(outline,lambda u,v,k:(xx+k,y+u,v),.098,'oak',2)
        for face in (-1,1):
            # Raised vesica rosettes in the two visible cheek faces, with a small central peg.
            xf=xx+face*.050
            for i in range(5):
                a=T*i/5+.18;orn=[]
                for along,across in ((.010,0),(.048,.016),(.085,0),(.048,-.016)):
                    orn.append((-.016+along*math.cos(a)-across*math.sin(a),.40+along*math.sin(a)+across*math.cos(a)))
                w.profile(orn,lambda u,v,k:(xf+k,y+u,v),.012,'limewood')
        w.block((xx,y,.049),(.126,.59,.083),'walnut')
    for j in range(3):w.block((x,y-.13+j*.155,.453),(L-.066,.151,.072),'oak',.013)
    w.block((x,y+.155,.389),(L-.085,.082,.087),'walnut');w.block((x,y-.115,.193),(L+.034,.071,.104),'oak')
    for h,depth,height,mat in ((.628,.066,.092,'oak'),(.826,.064,.117,'oak'),(.928,.091,.065,'limewood')):
        w.block((x,y-.18-(h-.6)*.24,h),(L-.078,depth,height),mat)
    for j in range(12):
        xx=x-L*.47+L*.94*j/11
        w.beam((xx,y-.171,.602),(xx,y-.243,.893),.064,.043,'walnut')
    for dx in (-1.55,1.55):w.block((x+dx,y,.413),(.085,.42,.085),'walnut')


def candle(w,x,y,z,h=.23,r=.042):
    w.turn((x,y,z),[(0,r*.95),(.01,r),(h*.82,r*.98),(h*.96,r),(h,r*.72),(h-.016,r*.40)],'wax',14)
    for a,k in ((.8,.070),(3.7,.054),(4.9,.043)):
        w.tube([(x+math.cos(a)*r*.93,y+math.sin(a)*r*.93,z+h-t) for t in (.009,k*.55,k)],r*.16,'wax',6)
    w.turn((x,y,z+h-.006),[(0,.005),(.026,.004)],'char',7);w.turn((x+.002,y,z+h+.014),[(0,.005),(.016,.012),(.031,.009),(.058,.0015)],'flame',10)


def sconce(w,x,sign):
    # Pins below the 1.25 m section stay bedded in the cutaway wall; flame sits above it.
    y=sign*4.329;z=1.08;name=('N' if sign==1 else 'S')+('W' if x<0 else 'E');w.group('WallBracket_'+name)
    p=lambda u,v,k:(x+u,y-sign*k,z+v)
    w.profile([(-.12,.075),(-.09,-.11),(0,-.20),(.09,-.11),(.12,.075),(.07,.138),(0,.20),(-.07,.138)],p,.046,'iron')
    for u,v in ((0,.14),(0,-.13),(-.080,.051),(.080,.051)):
        w.tube([p(u,v,.022),p(u,v,.037)],.015,'bronze')
    for u in (-.046,.046):
        w.tube([p(u,-.08,.028),p(u,-.044,.095),p(u,.024,.142),p(u,.116,.174),p(u,.183,.219),p(u,.213,.298),p(u,.20,.343)],.016,'iron')
    cy=y-sign*.326;w.turn((x,cy,z+.183),[(0,.020),(.043,.031),(.063,.079),(.080,.108),(.093,.11),(.088,.061),(.113,.037)],'bronze',20)
    candle(w,x,cy,z+.287,.191,.037);w.anchors['Sconce_'+name]=(x,cy,z+.525)


def altar(w):
    y=3.748;w.group('North_Altar');w.block((0,y,.062),(2.79,.91,.124),'slate',.041);w.block((0,y,.148),(2.50,.75,.09),'granite',.024)
    for x in (-.93,.93):
        w.block((x,y,.25),(.43,.61,.16),'granite',.029)
        w.turn((x,y,.32),[(0,.220),(.064,.21),(.098,.16),(.17,.151),(.49,.135),(.56,.17),(.584,.20),(.63,.21)],'granite',10,False)
        w.block((x,y,.981),(.49,.64,.106),'granite',.026)
    w.block((0,y,.991),(2.60,.72,.148),'slate',.031);w.block((0,y,1.104),(2.84,.91,.151),'granite',.043)
    w.group('Altar_Linen');grid=[];stripes=[]
    profile=[(-.473,.67),(-.48,.701),(-.482,.716),(-.482,.741),(-.481,.754),(-.48,.812),(-.479,.95),(-.473,1.088),(-.461,1.15),(-.442,1.178),(-.40,1.187),(-.22,1.189),(0,1.189),(.22,1.189),(.406,1.188),(.448,1.175),(.469,1.145),(.479,1.04),(.481,.925)]
    for j,(dy,z) in enumerate(profile):
        grid.append([(u,y+dy+.013*math.sin(u*23+.21*j)*max(0,1.176-z),z+.008*math.cos(u*18)*max(0,1.16-z)) for u in np.linspace(-.662,.662,27)])
        stripes.append('ochre' if j in (1,3) else 'linen')
    w.sheet(grid,stripes);w.group('Altar_Candlesticks')
    for x in (-1.12,1.12):
        w.turn((x,y,1.182),[(0,.115),(.029,.12),(.048,.096),(.064,.059),(.098,.045),(.129,.052),(.155,.037),(.274,.025),(.30,.060),(.332,.058),(.350,.035),(.392,.037),(.410,.091),(.425,.103),(.436,.098),(.445,.036)],'bronze',24)
        candle(w,x,y,1.620,.29)
    # A sun-wheel rood with a raised brass boss; cast silhouette remains apparent behind the linen.
    w.group('Altar_Sunwheel');w.turn((0,y+.12,1.191),[(0,.16),(.036,.155),(.07,.099),(.13,.061)],'bronze',16)
    cy=y+.12;w.block((0,cy,1.68),(.078,.075,.81),'walnut');w.block((0,cy,1.833),(.53,.071,.072),'walnut');w.tube([(.162*math.cos(t),cy-.046,1.833+.162*math.sin(t)) for t in np.linspace(0,T,29)],.014,'bronze')
    for dx,dz in ((0,.18),(0,-.18),(.16,0),(-.16,0)):w.tube([(0,cy-.046,1.833),(dx,cy-.046,1.833+dz)],.012,'bronze')
    w.group('Lectern');x=2.72;y=3.76
    w.block((x,y,.057),(.77,.58,.114),'walnut',.036);w.turn((x,y,.113),[(0,.186),(.083,.18),(.126,.13),(.203,.144),(.24,.10),(.54,.079),(.64,.11),(.68,.153),(.75,.117),(.79,.15),(.83,.16)],'oak',12)
    for s in (-1,1):w.beam((x,y,.81),(x+s*.35,y,1.031),.091,.081,'walnut')
    angle=math.radians(17);rot=np.array(((1,0,0),(0,math.cos(angle),-math.sin(angle)),(0,math.sin(angle),math.cos(angle))))
    def pos(dx,dy,dz):return np.array((x,y,1.047))+rot@np.array((dx,dy,dz))
    w.block(pos(0,0,0),(.92,.59,.08),'oak',.018,basis=rot);w.block(pos(0,-.259,.066),(.91,.06,.081),'limewood',.012,basis=rot)
    # Each page block slopes down towards the binding. Three narrow painted lines suggest script, not a blank brick.
    for s in (-1,1):
        a=-s*.09;page_tilt=np.array(((math.cos(a),0,math.sin(a)),(0,1,0),(-math.sin(a),0,math.cos(a))));frame=rot@page_tilt
        w.block(pos(s*.164,.014,.064),(.326,.402,.026),'madder',.005,basis=frame);w.block(pos(s*.160,.014,.091),(.310,.382,.041),'page',.008,basis=frame)
        for j in range(7):
            dy=-.119+j*.045;xx=s*(.159+.012*math.sin(j));zz=.116+abs(xx)*.09-.014
            w.block(pos(xx,dy,zz),(.192+.024*math.cos(j),.006,.003),'flax',.0004,basis=frame)


def church(w):
    for i,y in enumerate((-3.60,-2.30,1.79,2.90),1):
        for s in (-1,1):pew(w,s*3.50,y,i,'W' if s<0 else 'E')
    w.group('Madder_Runner');ys=np.linspace(-4.07,3.16,39);xs=(-.84,-.828,-.81,-.778,-.76,-.735,-.73,.73,.735,.76,.778,.81,.828,.84)
    # Separate woven selvage colours are mesh bands, so the pattern survives even at low texture mip levels.
    for j,(a,b) in enumerate(zip(xs,xs[1:])):
        grid=[[(u+.004*math.sin(i*.48),v,.011+.0015*math.sin(v*3+u*6)) for u in (a,b)] for i,v in enumerate(ys)]
        mat='ochre' if j in (2,4,8,10) else 'madder';w.sheet(grid,[mat]*len(ys),1)
    for y in (-3.90,2.98):
        for i in range(-5,6):
            x=i*.129;w.profile([(x-.048,y),(x,y+.054),(x+.048,y),(x,y-.054)],lambda u,v,k:(u,v,.0143+k),.002,'ochre')
    altar(w)
    for s in (-1,1):
        for x in (-3.76,3.76):sconce(w,x,s)
    return {'north_altar_axis':'+Y','clear_rectangles':{'nave':[-1.35,-3.99,1.35,3.24],'west_cross_aisle':[-7.66,-1.32,1.35,1.32]},'door_swing_clear':[-7.67,-1.3,-5.6,1.3],'seat_pairs':4}


def stone(w,c,size,mat):
    x,y,z=c;dx,dy,dz=np.array(size)/2;outline=[(-.72,-.98),(.64,-1),(1,-.71),(.98,.65),(.69,.98),(-.67,1),(-.98,.69),(-1,-.61)];rng=w.rng
    shape=[(a*rng.uniform(.91,1.02),b*rng.uniform(.92,1.02)) for a,b in outline]
    w.rings([[(x+dx*a*fact,y+dy*b*fact,z+dz*h) for a,b in shape] for fact,h in ((.85,-1),(1,-.69),(.99,.67),(.87,1))],mat)


def hearth(w):
    x=2.65;y=-4.24;w.group('Masoned_Hearth')
    for i in range(3):stone(w,(x+(.62*(i-1)),y+.22,.073),(.635,1.32,.146),'slate')
    w.block((x,-4.54,.66),(1.67,.215,1.09),'slate',.036)
    for s in (-1,1):
        for j in range(4):
            stone(w,(x+s*(.699-.014*(j%2)),y-.017,.256+j*.194),(.36+.039*(j%2),.738,.203),'granite')
    # Individual voussoirs bridge a genuinely open, recessed firebox. The hood tapers toward the exterior flue.
    for i in range(11):
        a=.025+i*math.pi/11;b=(i+1)*math.pi/11-.006;ro=.862+(.047 if i==5 else .013*math.sin(i*11));ri=.53
        outline=[(ri*math.cos(a),.784+ri*.76*math.sin(a)),(ro*math.cos(a),.784+ro*.83*math.sin(a)),(ro*math.cos(b),.784+ro*.83*math.sin(b)),(ri*math.cos(b),.784+ri*.76*math.sin(b))]
        w.profile(outline,lambda u,v,k:(x+u,y-.011+k,v),.69,'granite')
    # Spandrels infill the arch shoulders under the mantelshelf without closing the firebox.
    joints=np.linspace(-.85,.85,9)
    def top(u):return .778+.67*math.sqrt(max(0,1-(u/.846)**2))
    for a,b in zip(joints,joints[1:]):
        u=a+.003;v=b-.003;mid=(u+v)/2
        w.profile([(u,top(u)),(mid,top(mid)),(v,top(v)),(v,1.545),(u,1.545)],lambda u,z,k:(x+u,y-.057+k,z),.61,'granite')
    w.block((x,y-.01,1.57),(1.87,.83,.17),'granite',.033)
    for j,(z,z2,width,width2,dep,dep2) in enumerate(((1.64,1.79,1.65,1.53,.71,.66),(1.79,2.05,1.53,1.26,.65,.56),(2.05,2.32,1.26,1.02,.56,.43),(2.32,2.60,1.02,.74,.43,.34),(2.60,2.85,.74,.62,.34,.30),(2.85,3.14,.62,.56,.30,.28))):
        def hood(wid,d,z):return [(x-wid/2,-4.68,z),(x+wid/2,-4.68,z),(x+wid/2,-4.68+d,z),(x-wid/2,-4.68+d,z)]
        w.rings([hood(width,dep,z+.003),hood(width2,dep2,z2-.003)],'slate' if j>3 else 'granite')
    w.group('Hearth_Irons');w.block((x,y+.115,.174),(.99,.72,.078),'slate',.028)
    for s in (-1,1):
        xx=x+s*.36;w.tube([(xx,y+.44,.19),(xx,y+.43,.28),(xx,y+.38,.34),(xx,y+.22,.32),(xx,y-.17,.295)],.025,'iron');w.turn((xx,y+.42,.323),[(0,.025),(.037,.043),(.063,.034),(.079,.017)],'bronze',12)
    w.group('Banked_Fire');rng=w.rng
    for i in range(15):
        xx=x+rng.uniform(-.43,.44);yy=y+rng.uniform(-.175,.395);r=rng.uniform(.032,.074);phase=rng.random()*T
        rough=[(a+phase,rng.uniform(.7,1.17)) for a in np.arange(6)*T/6];w.rings([[(xx+r*size*k*math.cos(a),yy+r*.79*size*k*math.sin(a),.219+z+r*.06*math.sin(a)) for a,k in rough] for z,size in ((0,.75),(.012,1),(.022+r*.18,.47))],'ember' if i%3!=1 else 'char')
    for i in range(4):
        xx=x+(i-1.5)*.167;w.tube([(xx-.042,y-.14,.241),(xx+.020,y+.08,.26+.014*(i%2)),(xx+.055,y+.31,.25)],.065+.009*(i%2),'char',8)
    for dx,dy,h in ((-.249,.17,.116),(.258,.13,.086),(.198,.269,.059)):
        w.rings([[(x+dx+.018*k+.022*r*math.cos(a),y+dy-.009*k+.013*r*math.sin(a),.282+h*k) for a in np.arange(9)*T/9] for k,r in ((0,.82),(.24,1),(.63,.54),(1,.055))],'flame',2,True)
    w.group('Hanging_Cauldron');cy=y+.10
    w.turn((x,cy,.34),[(0,.086),(.037,.16),(.098,.21),(.17,.216),(.241,.181),(.258,.166),(.271,.186),(.289,.185),(.283,.154),(.254,.147)],'iron',22)
    w.tube([(x+.179*math.cos(a),cy,.616+.225*math.sin(a)) for a in np.linspace(0,math.pi,21)],.012,'iron');w.tube([(x,cy,.83),(x,cy,.91),(x,cy-.04,.948),(x,cy-.12,.948),(x,cy-.15,.90)],.013,'iron')
    w.tube([(x,cy-.135,.94),(x,cy-.135,1.049),(x,-4.52,1.049)],.021,'iron');w.anchors['Hearth']=(x-.24,cy+.16,.39)


def table(w):
    x=2.68;y=1.21;w.group('Trestle_Table')
    for i in range(4):w.block((x+(i-1.5)*.248,y,.772),(.242,1.81,.073),'oak',.014,1)
    for s in (-1,1):
        yy=y+s*.61;w.block((x,yy,.666),(.91,.142,.15),'walnut',.017)
        for side in (-1,1):
            w.beam((x+side*.421,yy,.042),(x+side*.21,yy,.685),.109,.14,'oak',.015)
            w.block((x+side*.418,yy,.045),(.192,.175,.09),'walnut',.014)
        w.block((x,yy,.222),(.69,.13,.12),'oak',.014)
    w.block((x,y,.222),(.124,1.53,.10),'walnut');w.group('Tableware')
    w.turn((x-.105,y+.29,.81),[(0,.073),(.014,.078),(.029,.075),(.067,.122),(.105,.151),(.118,.152),(.121,.137),(.087,.117),(.046,.064),(.044,.018)],'clay',24)
    for j,sgn in enumerate((-1,1)):
        xx=x+sgn*.28;yy=y+sgn*.52
        w.turn((xx,yy,.810),[(0,.041),(.014,.049),(.098,.065),(.122,.062),(.125,.053),(.065,.045),(.021,.026)],'clay',16)
        w.tube([(xx+.056,yy,.908),(xx+.085,yy,.908),(xx+.097,yy,.897),(xx+.093,yy,.869),(xx+.08,yy,.857),(xx+.052,yy,.859)],.009,'clay')
    # One loaf, diagonally scored by raised lips of crust, on a low worn cutting board.
    w.block((x-.10,y-.24,.827),(.40,.29,.029),'limewood')
    w.rings([[(x-.10+r*.144*math.cos(a),y-.24+r*.085*math.sin(a),.844+h) for a in np.arange(18)*T/18] for h,r in ((0,.85),(.017,1),(.052,.87),(.072,.53),(.078,.19))],'ochre',smooth=True)
    for s in (-1,1):
        yy=y+s*1.277;w.group('Stool_'+('N' if s==1 else 'S'))
        w.turn((x,yy,.393),[(0,.188),(.016,.223),(.039,.24),(.067,.237),(.074,.213)],'oak',22)
        pts=[]
        for i in range(3):
            a=T*(i+.25)/3;ux,uy=math.cos(a),math.sin(a);w.tube([(x+.208*ux,yy+.208*uy,.022),(x+.194*ux,yy+.194*uy,.071),(x+.144*ux,yy+.144*uy,.277),(x+.125*ux,yy+.125*uy,.393)],.028,'walnut',10)
            w.turn((x+.208*ux,yy+.208*uy,0),[(0,.030),(.02,.034),(.034,.027)],'oak',12);pts.append((x+.172*ux,yy+.172*uy,.16))
        for j in range(3):w.tube([pts[j],pts[(j+1)%3]],.014,'limewood')


def bed(w):
    x=-2.65;y=2.72;w.group('Pegged_Bed')
    for s in (-1,1):
        for t in (-1,1):
            xx=x+s*.69;yy=y+t*1.10;h=1.13 if t>0 else .81
            w.turn((xx,yy,0),[(0,.087),(.060,.096),(.10,.078),(.22,.060),(.27,.079),(.34,.078),(.40,.064),(h-.16,.060),(h-.13,.075),(h-.075,.066),(h-.056,.043),(h-.038,.049),(h+.010,.068),(h+.041,.051),(h+.079,.014)],'oak',12)
        w.block((x+s*.68,y,.372),(.104,2.24,.223),'walnut',.015,1)
    for s in (-1,1):
        yy=y+s*1.1;z=.84 if s==1 else .57
        outline=[(-.64,.31),(.64,.31),(.64,z+.038),(.55,z+.032),(.47,z+.080),(.32,z+.102),(.15,z+.083),(0,z+.138),(-.16,z+.085),(-.33,z+.102),(-.46,z+.080),(-.56,z+.032),(-.64,z+.038)]
        w.profile(outline,lambda u,v,k:(x+u,yy+k,v),.084,'oak',0)
        w.block((x,yy-.048,.399),(1.28,.037,.042),'limewood');w.block((x,yy-.048,z-.043),(1.28,.037,.042),'limewood')
    w.group('Linen_Ticking');w.block((x,y,.493),(1.285,2.155,.207),'linen',.084)
    # Pieced wool coverlet: raised centre and rounded falls over both bed rails. Head is exposed for the pillow.
    us=np.linspace(-1,1,39);ds=[(-1.084,'woad'),(-1.057,'ochre'),(-1.042,'woad'),(-1.013,'linen'),(-.98,'woad'),(-.75,'woad'),(-.49,'woad'),(-.20,'woad'),(.04,'woad'),(.27,'woad'),(.45,'woad'),(.514,'linen'),(.553,'woad'),(.578,'ochre'),(.606,'woad'),(.632,'woad')]
    rows=[]
    for j,(d,m) in enumerate(ds):
        row=[]
        for u in us:
            k=max(0.,(abs(u)-.88)/.12);XX=.74*u;rd=.010*math.sin(10*u+d*2)+.006*math.sin(24*u+3*d)
            row.append((x+XX+.010*math.sin(d*9)*k,y+d+.012*math.sin(u*10+d),.625+rd-.272*k**1.32))
        rows.append(row)
    w.sheet(rows,[m for _,m in ds]);w.group('Bolster_Pillow')
    def ring(z,scale):
        return [(x+scale*.53*math.copysign(abs(math.cos(a))**.59,math.cos(a)),y+.834+scale*.202*math.copysign(abs(math.sin(a))**.65,math.sin(a))+.025*math.sin(2*a),z+.012*math.sin(a+1.8)) for a in np.arange(36)*T/36]
    w.rings([ring(z,k) for z,k in ((.60,.74),(.627,.95),(.66,1),(.703,.91),(.745,.66),(.759,.28))],'linen',0,True)


def chest(w):
    x,y=-2.63,-1.20;w.group('Coopered_Chest')
    for s in (-1,1):
        for t in (-1,1):w.block((x+s*.61,y+t*.25,.075),(.176,.151,.15),'walnut',.022)
    for j in range(3):w.block((x,y,.17+j*.136),(1.44,.66,.132),'oak',.008)
    # Individual lid staves form a bent barrel vault. The ironwork follows the curvature, not a flat box.
    R=.338;z=.502
    for i in range(11):
        a=i*math.pi/11+.002;b=(i+1)*math.pi/11-.002
        outline=[(R*math.cos(a),z+.19*math.sin(a)),(R*math.cos(b),z+.19*math.sin(b)),((R-.036)*math.cos(b),z-.015+.159*math.sin(b)),((R-.036)*math.cos(a),z-.015+.159*math.sin(a))]
        w.profile(outline,lambda u,v,k:(x+k,y+u,v),1.478,'oak' if i%4!=1 else 'walnut',0)
    for s in (-1,1):
        xx=x+s*.493;pts=[(xx,y+R*math.cos(a),z+.195*math.sin(a)+.009) for a in np.linspace(0,math.pi,19)]
        for j in range(len(pts)-1):w.beam(pts[j],pts[j+1],.054,.010,'iron',.002)
        for t in (-1,1):
            w.block((xx,y+t*.332,.321),(.050,.018,.371),'iron',.003)
            for h in (.164,.459):w.tube([(xx,y+t*.337,h),(xx,y+t*.353,h)],.012,'bronze')
        # Solid end grain under the lid caps, with forged carrying loops at both ends.
        outline=[(-R,z-.012),(R,z-.012),*((R*math.cos(a),z+.183*math.sin(a)) for a in np.linspace(.04,math.pi-.04,22))]
        w.profile(outline,lambda u,v,k:(x+s*.711+k,y+u,v),.036,'walnut')
        for dy in (-.068,.068):w.tube([(x+s*.718,y+dy,.374),(x+s*.763,y+dy,.374)],.016,'iron')
        w.tube([(x+s*.762,y+.068*math.cos(a),.372-.084*math.sin(a)) for a in np.linspace(0,math.pi,14)],.012,'iron')
    w.block((x,y-.344,.475),(.11,.032,.137),'bronze',.014);w.turn((x,y-.373,.372),[(0,.037),(.021,.049),(.075,.05),(.086,.038)],'iron',10)
    w.tube([(x+.03*math.cos(a),y-.373,.455+.034*math.sin(a)) for a in np.linspace(0,math.pi,13)],.008,'iron')


def sacks(w):
    w.group('Tied_Grain_Sacks')
    for j,(x,y,h,rx,ry) in enumerate(((-3.05,-.23,.75,.272,.236),(-2.57,-.18,.64,.285,.228),(-2.84,.143,.77,.248,.207))):
        def p(a,t,r):
            fold=.035*math.sin(5*a+3*t+j)+(.012+.115*t*t)*math.sin(9*a+2*t-j);lean=.054*math.sin(j+1)*t*t
            return (x+rx*(1+fold)*r*math.cos(a)+lean,y+ry*r*(1+fold)*math.sin(a)-.023*t*t,h*t+.006*t*math.sin(3*a+j))
        profile=((0,.72),(.045,.89),(.14,1),(.30,1.03),(.48,.97),(.62,.86),(.72,.68),(.81,.42),(.86,.215),(.89,.20),(.95,.30),(1.0,.34),(.99,.24),(.95,.14))
        w.rings([[p(T*i/28,t,r) for i in range(28)] for t,r in profile],('flax','ochre','linen')[j],2,True)
        for z in (.861,.877,.892):w.tube([p(a,z,.239) for a in np.linspace(0,T,24)],.006,'flax',6)
        seam=[p(-1.9+.04*math.sin(T*t),t,r+.006) for t,r in profile[1:8]];w.tube(seam,.0035,'linen',6)
        xx,yy,zz=p(-1.9,.87,.24);w.tube([(xx,yy,zz),(xx+.017,yy-.024,zz-.014),(xx+.014,yy-.036,zz-.072),(xx-.006,yy-.044,zz-.092)],.007,'flax')


def farmhouse(w):
    hearth(w);table(w);bed(w);chest(w);sacks(w)
    return {'clear_rectangles':{'central_aisle':[-1.26,-4.62,1.26,4.60],'entrance_landing':[-2.90,-4.62,1.26,-3.0]},'door_swing_clear':[-2.90,-4.66,-.45,-3.0],'stools':2,'sacks':3}


def build_interiors(kind,collection,*,floor_z=0.,texture_dir):
    if not math.isfinite(floor_z):raise ValueError('Non-finite floor datum')
    w=Workshop();qa={'church':church,'farmhouse':farmhouse}[kind](w);obj,anchors,bounds=w.finish(collection,floor_z,texture_dir)
    # Verify physical component envelopes, not nominal bench centres. The flat textile is walkable.
    for name,(lo,hi) in bounds.items():
        if name=='Madder_Runner':continue
        for rect in [*qa['clear_rectangles'].values(),qa['door_swing_clear']]:
            x0,y0,x1,y1=rect
            if lo[0]<x1 and hi[0]>x0 and lo[1]<y1 and hi[1]>y0:
                raise ValueError(f'{kind} {name} enters clear floor rectangle {rect}')
    for key,rect in qa['clear_rectangles'].items():
        if key!='entrance_landing' and min(rect[2]-rect[0],rect[3]-rect[1])<2.5:raise ValueError(f'Undersized {key}')
    obj.data.calc_loop_triangles();qa.update(floor_z=floor_z,component_bounds=bounds,triangles=len(obj.data.loop_triangles),stock_uv='StockUV',root_origin=list(obj.location),anchors={o.name:list(o.location) for o in anchors})
    obj['stage8_interior_qa']=json.dumps(qa,ensure_ascii=False);return obj,anchors
