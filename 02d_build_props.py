"""Birchfold narrative library. Geometry is in metres; the ration loop is the one top datum."""
import math
import random
import sys
import tempfile
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0,str(Path(__file__).resolve().parent))
from village_kit import craft as c, studio, camera, instance, ink
from nature_kit import Sheet, reference, points, place, cove, capture

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'renders/stage_2/props'
LIB=ROOT/'02_assets/props/props_narrative.blend'
ASSETS=('Asset_Rain_Barrel','Asset_Blighted_Trough','Asset_Blight_Crystal','Asset_Supply_Basket','Asset_Travel_Rations','Asset_Village_Clutter')
PARTS=('Handcart','Split firewood','Grain sacks','Pine crate','Tin lantern')
VIEWS=('01_narrative_props_hero','02_village_clutter_kit')


def stock(key,family,low,high,metal=0,emit=0):
    if key not in c.mats:c.mats[key]=c.piece_material(key,family,low,high,metal,emit)
    return c.mats[key]


def tube(group,path,radius,mat,sides=8,closed=False):
    p=[Vector(q) for q in path]
    rr=[float(radius)]*len(p) if np.isscalar(radius) else list(radius)
    if closed and len(p)>1 and (p[-1]-p[0]).length<1e-7:p.pop();rr.pop()
    n=len(p)
    if len(rr)!=n or n<(3 if closed else 2) or sides<3 or min(rr)<=0:raise ValueError(group+' · invalid tube')
    rings=[];u=None
    for i,q in enumerate(p):
        tangent=p[(i+1)%n if closed else min(n-1,i+1)]-p[(i-1)%n if closed else max(0,i-1)]
        if tangent.length<1e-9:raise ValueError(group+' · zero tangent')
        tangent.normalize()
        if u is None or abs(u.dot(tangent))>.999:u=tangent.orthogonal().normalized()
        u=(u-tangent*u.dot(tangent)).normalized();v=tangent.cross(u)
        rings.append([q+rr[i]*(u*math.cos(j*math.tau/sides)+v*math.sin(j*math.tau/sides)) for j in range(sides)])
    if not closed:c.ring_mesh(group,rings,mat,0);return
    faces=[(i*sides+j,i*sides+(j+1)%sides,(i+1)%n*sides+(j+1)%sides,(i+1)%n*sides+j) for i in range(n) for j in range(sides)]
    c.solid(group,[v for ring in rings for v in ring],faces,mat,0)


def asset_collection(name,description):
    src=bpy.data.collections.new(name);src.asset_mark();src.asset_data.description=description;src.asset_data.tags.new('Birchfold');src.asset_data.tags.new('Narrative props');src.use_fake_user=True;return src


def bake(name,build,destination,hung=False):
    # Evaluate each woodworking bevel once; join its real result, preserving per-piece grain and material slots.
    scene=bpy.context.scene;temp=bpy.data.collections.new('Assembly bench');scene.collection.children.link(temp);c.asset=temp;c.datum=None
    if c.batches:raise RuntimeError('Pending geometry before '+name)
    build();c.finish_meshes();bpy.context.view_layer.update();raw=list(temp.objects)
    if not raw:raise ValueError('Empty prop: '+name)
    bpy.ops.object.select_all(action='DESELECT')
    for o in raw:o.select_set(True)
    bpy.context.view_layer.objects.active=raw[0];bpy.ops.object.convert(target='MESH')
    if len(raw)>1:bpy.ops.object.join()
    obj=bpy.context.view_layer.objects.active;m=obj.data;m.transform(obj.matrix_world);obj.matrix_world=Matrix.Identity(4);p=points(m);lo=p.min(0);hi=p.max(0)
    if not np.isfinite(p).all():raise ValueError('Invalid vertices: '+name)
    if hung:
        if abs(hi[2])>.009:raise ValueError('Suspension loop not modelled at the hanging datum: '+name)
        anchor=np.array([0,0,hi[2]])
    else:anchor=(lo+hi)/2;anchor[2]=lo[2]
    m.transform(Matrix.Translation(-Vector(anchor)))
    soft={i for i,mat in enumerate(m.materials) if mat.name in ('ration_sail_canvas','ration_canvas_patch','waterskin_oiled_leather','Sacks · flax','Sacks · weathered hessian','Sacks · oat linen')}
    water={i for i,mat in enumerate(m.materials) if mat.name.startswith('Rainwater_Clear_')}
    for poly in m.polygons:
        if poly.material_index in soft or (poly.material_index in water and poly.normal.z>.85):poly.use_smooth=True
    m.update();m.calc_loop_triangles();assert len(m.loop_triangles)>=300,(name,len(m.loop_triangles))
    obj.name=name;m.name=name+' · mesh';destination.objects.link(obj);temp.objects.unlink(obj);bpy.data.collections.remove(temp);print(name,len(m.loop_triangles),'tris',np.round(hi-lo,4),flush=True);return obj


def clutter_turn(g, origin, axis, profile, mat, sides=24, bevel=.001):
    # Each station is (distance along the spindle, radius), including rolled lips.
    w=Vector(axis).normalized(); u=w.orthogonal().normalized(); v=w.cross(u); o=Vector(origin)
    if abs(w.z)>.999: u=Vector((1,0,0)); v=w.cross(u)
    circle=[u*math.cos(i*math.tau/sides)+v*math.sin(i*math.tau/sides) for i in range(sides)]
    c.ring_mesh(g,[[o+w*d+p*r for p in circle] for d,r in profile],mat,bevel)


def clutter_nail(g, p, axis, r, mat='iron'):
    clutter_turn(g,p,axis,[(-r*.34,r*.80),(0,r),(r*.32,r*.78)],mat,9,.00035)


def clutter_arc(g, wheel, start, stop, ri, ro, width, segments, mat, closed=False):
    cx,cy,cz=wheel; step=(stop-start)/segments
    sections=[]
    for i in range(segments+int(not closed)):
        a=start+i*step; ca,sa=math.cos(a),math.sin(a)
        sections.append([(cx+r*ca,cy+y,cz+r*sa) for r,y in ((ri,-width/2),(ro,-width/2),(ro,width/2),(ri,width/2))])
    if not closed:
        c.ring_mesh(g,sections,mat,.0014);return
    faces=[(4*i+j,4*i+(j+1)%4,4*((i+1)%segments)+(j+1)%4,4*((i+1)%segments)+j) for i in range(segments) for j in range(4)]
    c.solid(g,[p for ring in sections for p in ring],faces,mat,.0014)


def clutter_weather(mat):
    tree=mat.node_tree
    if tree.nodes.get('Silvered patches'):return
    socket=tree.nodes['Principled BSDF'].inputs['Base Color'];grain=socket.links[0].from_socket
    noise=tree.nodes.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=5.5;noise.inputs['Detail'].default_value=4.5;noise.inputs['Roughness'].default_value=.71
    tree.links.new(tree.nodes.new('ShaderNodeTexCoord').outputs['Object'],noise.inputs['Vector'])
    r=tree.nodes.new('ShaderNodeValToRGB');r.color_ramp.elements[0].position=.36;r.color_ramp.elements[1].position=.67;r.color_ramp.elements[1].color=(.7,.7,.7,1);tree.links.new(noise.outputs['Fac'],r.inputs[0])
    mix=tree.nodes.new('ShaderNodeMixRGB');mix.name='Silvered patches';mix.inputs[2].default_value=c.srgb('81796a');tree.links.new(r.outputs[0],mix.inputs[0]);tree.links.new(grain,mix.inputs[1]);tree.links.new(mix.outputs[0],socket)


def handcart():
    g='Handcart'; oak='Cart · sun-worn oak'; elm='Cart · honey elm'; tyre='Cart · burnished tyre'
    clutter_weather(stock(oak,'wood','4e4132','9b8163'));clutter_weather(stock(elm,'wood','614b35','b29268'));stock(tyre,'metal','30383a','676c68',.76)
    axle=-.315; zc=.365; track=.441
    clutter_turn(g,(axle,0,zc),(0,1,0),[(-.542,.026),(.542,.026)],'iron')
    for sign in (-1,1):
        y=sign*track; center=(axle,y,zc)
        clutter_arc(g,center,0,math.tau,.354,.365,.060,72,tyre,True)
        for i in range(6):
            a=i*math.tau/6
            clutter_arc(g,center,a+.004,a+math.tau/6-.004,.310,.355,.054,12,oak if i%3 else elm)
        for i in range(12):
            a=(i+.5)*math.tau/12; ca,sa=math.cos(a),math.sin(a)
            rings=[]
            for r,w,d in ((.047,.019,.019),(.083,.024,.019),(.115,.021,.014),(.24,.016,.012),(.313,.018,.014),(.327,.015,.013)):
                points=[]
                for us,vs in ((1,.56),(.55,1),(-.55,1),(-1,.56),(-1,-.56),(-.55,-1),(.55,-1),(1,-.56)):
                    points.append((axle+r*ca-w*us*sa,y-sign*.015*r/.327-d*vs,zc+r*sa+w*us*ca))
                rings.append(points)
            c.ring_mesh(g,rings,elm,.0009)
            if i%2==0:clutter_nail(g,(axle+.330*ca,y+sign*.027,zc+.330*sa),(0,sign,0),.0063,tyre)
        clutter_turn(g,center,(0,sign,0),[(-.079,.044),(-.065,.052),(-.042,.053),(-.026,.063),(.030,.064),(.057,.052),(.071,.050)],oak,32)
        for d in (-.048,.041):clutter_turn(g,center,(0,sign,0),[(d,.058),(d+.012,.057)],tyre,32)
        clutter_turn(g,center,(0,sign,0),[(.068,.038),(.076,.038),(.081,.029),(.096,.023)],'iron',16)
        tube(g,[(axle-.012,y+sign*.09,zc-.034),(axle+.006,y+sign*.09,zc+.031),(axle+.018,y+sign*.083,zc+.036)],.003,'bronze',6)
    for x in (-.70,-.31,.084):c.box(g,(x,0,.451),(.090,.658,.059),'frame',.004)
    for i in range(5):c.box(g,(-.352,(i-2)*.111,.489),(.919,.108,.035),elm if i%3 else oak,.003)
    def bounds(z):
        t=(z-.493)/.33
        return -.813-.080*t,.107+.066*t,.278+.068*t
    for level in range(3):
        z0=.498+level*.108;z1=z0+.104
        for sign in (-1,1):
            side=[];end=[]
            for z in (z0,z1):
                l,r,w=bounds(z); y=sign*w
                side.append([(l-.011,y-.014,z),(r+.011,y-.014,z),(r+.011,y+.014,z),(l-.011,y+.014,z)])
                x=l if sign==-1 else r
                end.append([(x-.014,-w+.014,z),(x+.014,-w+.014,z),(x+.014,w-.014,z),(x-.014,w-.014,z)])
            c.ring_mesh(g,side,elm if level!=1 else oak,.003);c.ring_mesh(g,end,oak if level==0 else elm,.003)
    for s in (-1,1):
        c.box(g,(-.36,s*.349,.829),(1.095,.045,.025),'trim',.004)
        for f in (.075,.57,.93):
            def stake(z):
                l,r,w=bounds(z);return (l+f*(r-l),s*(w+.018),z)
            c.beam(g,stake(.489),stake(.826),.048,.025,oak,.003)
            for z in (.548,.655,.763):
                x,y,_=stake(z);clutter_nail(g,(x,y+s*.012,z),(0,s,0),.007,tyre)
        # Shafts rise past the rear board, rounding into separate tapered grips.
        c.beam(g,(-.769,s*.227,.406),(.21,s*.246,.476),.064,.065,'frame',.005)
        a=Vector((.165,s*.247,.471));b=Vector((.937,s*.322,.658));d=b-a
        clutter_turn(g,a,d,[(0,.039),(.24,.036),(d.length-.211,.027),(d.length-.18,.031),(d.length-.158,.029),(d.length-.022,.026),(d.length,.022)],oak,12,.002)
        clutter_turn(g,a,d,[(d.length-.193,.033),(d.length-.175,.032)],tyre,16)
        foot=.337; y=s*.235
        c.ring_mesh(g,[[(x+dx,y+dy,z) for dx,dy in ((-.026,-.022),(.026,-.022),(.026,.022),(-.026,.022))] for x,z in ((foot,.014),(.203,.474))],oak,.003)
        c.box(g,(foot,y,.010),(.065,.054,.020),tyre,.002)
        c.beam(g,(.005,y,.445),(.303,y,.114),.035,.025,'frame',.002)
        c.box(g,(axle,s*.225,.398),(.116,.075,.068),'frame',.003)
        for dx in (-.04,.04):c.box(g,(axle+dx,s*.225,.386),(.014,.080,.075),tyre,.0015)
    for x in (-.890,.170):c.box(g,(x,0,.829),(.036,.683,.025),'trim',.003)


def clutter_multimat(g, verts, faces, materials, bevel=0):
    assert len(faces)==len(materials) and faces, g
    c.solid(g,verts,faces,materials[0],bevel)
    c.batches[g,bevel][2][-len(faces):]=materials


def split_firewood():
    g='Split firewood'; bark='Firewood · russet bark'; dark='Firewood · bark fissure'; cleft='Firewood · fresh split'; end='Firewood · cut heartwood'; late='Firewood · latewood'
    for k,lo,hi in ((bark,'362f26','72614c'),(dark,'29291f','574a38'),(cleft,'9c7046','d1b283'),(end,'97784f','c5a57a'),(late,'796143','a58b63')):stock(k,'wood',lo,hi)
    rng=random.Random(39764);stack=[]
    def interval(poly,x):
        hits=[a[1]+(b[1]-a[1])*(x-a[0])/(b[0]-a[0]) for a,b in zip(poly,poly[1:]+poly[:1]) if min(a[0],b[0])<=x<=max(a[0],b[0]) and abs(b[0]-a[0])>1e-9]
        return (min(hits),max(hits)) if hits else None
    for row,n in enumerate((5,4,3,2)):
        below,stack=stack,[]
        for j in range(n):
            x=(j-(n-1)/2)*.180+rng.uniform(-.011,.011);cy=rng.uniform(-.033,.036);r=rng.uniform(.093,.107); length=rng.uniform(.409,.526)
            turn=rng.uniform(-.30,.30)+(math.pi if (row+j)%3==1 else 0); co,si=math.cos(turn),math.sin(turn)
            a0=rng.uniform(-.10,.12);a1=math.pi+rng.uniform(-.14,.11);tipx=rng.uniform(-.20,.28)
            section=[]
            for i in range(15):
                a=a0+(a1-a0)*i/14;ri=1+rng.uniform(-.038,.045)
                section.append((ri*math.cos(a),ri*math.sin(a)))
            section += [(-.63,-.132),(-.43,-.147),(tipx,-rng.uniform(.22,.42)),(.51,-.132),(.72,-.135)]
            poly=[(x+r*(u*co-v*si),r*(u*si+v*co)) for u,v in section];z=-min(p[1] for p in poly)
            for prev in below:
                left=max(min(p[0] for p in poly),min(p[0] for p in prev));right=min(max(p[0] for p in poly),max(p[0] for p in prev))
                if left>=right:continue
                for a in [p[0] for p in poly+prev if left<p[0]<right]+[left+.00001,right-.00001]:
                    lower=interval(poly,a);upper=interval(prev,a)
                    if lower and upper:z=max(z,upper[1]-lower[0]-.004)
            stack.append([(px,pz+z) for px,pz in poly]);twist=rng.uniform(-.065,.065);yaw=rng.uniform(-.085,.08)
            def at(t,u,v):
                angle=turn+t*twist; cu,su=math.cos(angle),math.sin(angle);scale=1-.045*t
                return (x+t*yaw*length+r*scale*(u*cu-v*su),cy+(t-.5)*length,z+r*scale*(u*su+v*cu))
            stations=(0,.18,.46,.77,1);verts=[at(t,u*(1+.012*math.sin(i+8*t)*math.sin(math.pi*t)),v) for t in stations for i,(u,v) in enumerate(section)]
            # Polygons run counterclockwise in XZ: the first end faces -Y.
            m=len(section);faces=[tuple(range(m)),tuple(reversed(range((len(stations)-1)*m,len(verts))))];mats=[end,end]
            for k in range(len(stations)-1):
                for i in range(m):
                    a=k*m+i;b=k*m+(i+1)%m;faces.append((a,a+m,b+m,b));mats.append((dark if i%5==2 else bark) if i<14 else cleft)
            clutter_multimat(g,verts,faces,mats,.0008)
            for i in (1,3,5,7,9,11,13,15,17,19):
                u,v=section[i];du,dv=section[(i+1)%m][0]-u,section[(i+1)%m][1]-v;edge=math.hypot(du,dv);nu,nv=dv/edge,-du/edge
                t0=rng.uniform(.03,.32);t1=rng.uniform(.62,.97);rings=[]
                for t,w,h in ((t0,.04,.001),(.72*t0+.28*t1,.31,.018),(.36*t0+.64*t1,.23,.027),(t1,.03,.002)):
                    mid=.50+.18*math.sin(3*t+i)
                    rings.append([at(t,u+du*(mid+f*w)+nu*d,v+dv*(mid+f*w)+nv*d) for f,d in ((-1,-.006),(1,-.006),(.45,h),(-.38,h*.8))])
                c.ring_mesh(g,rings,(dark if i%3==0 else bark) if i<14 else cleft,0)
            for t,s in ((0,-1),(1,1)):
                def on_end(u,v):
                    px,py,pz=at(t,u,v);return (px,py+s*.00042,pz)
                for f in (.24,.40,.59,.76,.87):
                    phase=rng.uniform(-1,1); angles=np.linspace(a0+.12+rng.uniform(0,.14),a1-.13-rng.uniform(0,.16),17)
                    path=[on_end((f+.017*math.sin(3*a+phase))*math.cos(a),.015+f*.96*math.sin(a)) for a in angles]
                    tube(g,path,.00085 if f<.5 else .00107,late,5)
                a=rng.uniform(.48,2.25);tube(g,[on_end(f*math.cos(a+d),f*math.sin(a+d)) for f,d in ((.24,.10),(.53,.025),(.64,.065),(.92,0))],[.00052,.00076,.00091,.00152],dark,5)


def grain_sacks():
    g='Grain sacks';tan='Sacks · flax';olive='Sacks · weathered hessian';gold='Sacks · oat linen';rope='Sacks · hemp cord';ply='Sacks · pale twist';seam='Sacks · seam'
    for key,lo,hi in ((tan,'817152','b8a47a'),(olive,'66664d','a19a72'),(gold,'927a51','c1a575')):
        mat=stock(key,'cloth',lo,hi);p=mat.node_tree.nodes['Principled BSDF'];p.inputs['Sheen Weight'].default_value=.27
        tree=mat.node_tree
        if not tree.nodes.get('Woven warp'):
            coord=tree.nodes.new('ShaderNodeTexCoord'); cross=tree.nodes.new('ShaderNodeMath');cross.operation='MULTIPLY'
            for i,direction in enumerate(('X','Z')):
                w=tree.nodes.new('ShaderNodeTexWave');w.name=('Woven warp','Woven weft')[i];w.bands_direction=direction;w.inputs['Scale'].default_value=390 if i==0 else 480;w.inputs['Distortion'].default_value=1.25;tree.links.new(coord.outputs['Object'],w.inputs['Vector']);tree.links.new(w.outputs['Fac'],cross.inputs[i])
            bump=tree.nodes.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.16;bump.inputs['Distance'].default_value=.00075;tree.links.new(cross.outputs[0],bump.inputs['Height']);tree.links.new(bump.outputs[0],p.inputs['Normal'])
    for key,lo,hi in ((rope,'604a31','9b8256'),(ply,'856843','b49d6a'),(seam,'60543e','928263')):stock(key,'cloth',lo,hi)
    # Ground bellies overlap at the shoulder, rather than balancing identical spheres in a pyramid.
    for cx,cy,h,rx,ry,lean,slant,rot,phase,mat in ((-.170,.035,.481,.189,.151,-.052,.014,-.17,.52,tan),(.165,.139,.531,.181,.143,.035,-.032,.24,2.18,olive),(.104,-.107,.388,.193,.145,.052,-.026,-.28,3.54,gold)):
        co,si=math.cos(rot),math.sin(rot)
        profile=[(0,.65),(.022,.81),(.085,.94),(.20,1.03),(.33,1.04),(.46,.97),(.59,.86),(.70,.72),(.79,.54),(.855,.32),(.874,.23),(.913,.224),(.951,.31),(.979,.372),(1,.365),(1,.293),(.962,.15)]
        ts,rs=np.array(profile[:-2]).T; slopes=np.diff(rs)/np.diff(ts)
        grad=[slopes[0]]+[2*l*r/(l+r) if l*r>0 else 0 for l,r in zip(slopes,slopes[1:])]+[slopes[-1]]
        def width(t):
            k=min(len(ts)-2,max(0,np.searchsorted(ts,t,side='right')-1));dt=ts[k+1]-ts[k];u=(t-ts[k])/dt
            return (1-u)**2*((1+2*u)*rs[k]+u*dt*grad[k])+u*u*((3-2*u)*rs[k+1]+(u-1)*dt*grad[k+1])
        def point(t,b,a,lip=0):
            ca,sa=math.cos(a),math.sin(a);fold=(.024+.115*max(0,(t-.33)/.67)+.071*math.exp(-((t-.72)/.20)**2))*(math.sin(9*a+phase+2.8*t)+.47*math.sin(6*a-.6*phase-2.1*t))
            crease=t-.21-.082*math.cos(a+phase)-.041*math.sin(2*a-phase);fold+=.038*math.exp(-((crease-.036)/.074)**2)-.060*math.exp(-(crease/.035)**2)
            ax=rx*b*(1+fold+.035*math.sin(3*a+phase))*math.copysign(abs(ca)**.85,ca); ay=ry*b*(1+fold)*math.copysign(abs(sa)**.87,sa)
            sag=.024*h*math.sin(2*a+phase)*math.sin(math.pi*t)**2
            return (cx+lean*t*t+co*ax-si*ay,cy+slant*t*t+si*ax+co*ay,h*t+sag+lip*h*(.028*math.sin(3*a+phase)+.016*math.sin(7*a-phase)))
        dense=[(t,width(t)) for l,r in zip(ts,ts[1:]) for t in np.linspace(l,r,max(2,math.ceil((r-l)/.023)),endpoint=False)]+profile[-3:]
        rings=[[point(t,b,i*math.tau/64,max(0,(t-.925)/.075)) for i in range(64)] for t,b in dense];c.ring_mesh(g,rings,mat,0)
        a=-1.85+.25*math.sin(phase)
        def surface(t,a,raise_by):return point(t,width(t)+raise_by,a+.13*math.sin(t*4+phase))
        tube(g,[surface(t,a,.006) for t in np.linspace(.04,.853,31)],.0020,seam,6)
        for t in np.linspace(.07,.827,20):tube(g,[surface(t,a-.022,.010),surface(t+.011,a+.025,.011)],.00095,ply,5)
        for strand in (0,math.pi):
            path=[]
            for i in range(201):
                u=i/200; angle=-2.12+math.tau*2.44*u;tw=math.tau*22*u+strand
                p=point(.882+.026*u,.240,angle);p=Vector(p)+Vector((math.cos(angle+rot)*.0022*math.cos(tw),math.sin(angle+rot)*.0022*math.cos(tw),.0022*math.sin(tw)))
                path.append(p)
            tube(g,path,.0028,ply if strand else rope,6)
        knot=Vector(point(.896,.248,-1.90));rad=Vector((math.cos(-1.90+rot),math.sin(-1.90+rot),0));side=Vector((-rad.y,rad.x,0));up=Vector((0,0,1))
        for s in (-1,1):
            loop=[knot+rad*(.006+.004*math.sin(a))+side*(s*.010+.011*math.cos(a))+up*(.009*math.sin(a)+.003*s) for a in np.linspace(0,math.tau,19)[:-1]];tube(g,loop,.0037,rope,7,True)
            tube(g,[knot+rad*d+side*s*v-up*drop for d,v,drop in ((.004,.002,0),(.010,.009,.012),(.017,.015,.024),(.032,.025,.041),(.044,.019,.059))],[.0035,.0035,.0031,.0029,.0021],ply if s<0 else rope,7)


def pine_crate():
    g='Pine crate';pine='Crate · pale pine';rail='Crate · heart-pine batten';hoop='Crate · folded straps'
    clutter_weather(stock(pine,'wood','765f48','aa8f6c'));clutter_weather(stock(rail,'wood','554536','8c7256'));stock(hoop,'metal','323b3c','6a7068',.68)
    for y in (-.159,.159):c.box(g,(0,y,.013),(.595,.058,.026),rail,.003)
    for i in range(5):
        x=(i-2)*.117;c.box(g,(x,0,.038),(.114,.438,.024),pine,.002)
        c.box(g,(x,0,.425+.0005*(i%3)),(.114,.440,.026),pine,.002)
    for s in (-1,1):
        y=s*.222
        for i in range(4):c.box(g,(0,y,.0925+i*.0915),(.596,.024,.0885),pine,.0022)
        for z in (.077,.384):c.box(g,(0,s*.245,z),(.609,.023,.055),rail,.002)
        for x in (-.269,.269):c.box(g,(x,s*.244,.23),(.056,.025,.258),rail,.002)
        c.beam(g,(-.243*s,s*.247,.104),(.243*s,s*.247,.355),.023,.056,rail,.002)
        for x,z in ((-.225*s,.114),(.225*s,.345)):
            clutter_nail(g,(x,s*.259,z),(0,s,0),.006)
        x=s*.298
        for i in range(3):c.box(g,(x,0,.0925+i*.0915),(.025,.426,.0885),pine,.002)
        # A real through-handhold, not a black decal.
        for z,h in ((.338,.036),(.4005,.027)):c.box(g,(x,0,z),(.025,.426,h),pine,.002)
        for sy in (-1,1):c.box(g,(x,sy*.1435,.3715),(.025,.139,.031),pine,.0035)
        for z in (.078,.412):c.box(g,(s*.313,0,z),(.021,.466,.034),rail,.002)
        c.box(g,(s*.207,0,.451),(.054,.446,.024),rail,.003)
        for sy in (-1,1):clutter_nail(g,(s*.206,sy*.18,.464),(0,0,1),.007)
        for sy in (-1,1):
            c.box(g,(s*.294,sy*.230,.232),(.060,.056,.365),rail,.002)
            for z,sz in ((.052,1),(.411,-1)):
                # Clipped corner straps fold onto the adjacent face; rivet heads follow each flange.
                for yface in (True,False):
                    u=Vector((-s,0,0)) if yface else Vector((0,-sy,0));n=Vector((0,sy,0)) if yface else Vector((s,0,0));o=Vector((s*.324,sy*.258,z));v=Vector((0,0,sz))
                    face=[o+u*a+v*b for a,b in ((0,0),(.069,0),(.069,.023),(.040,.040),(.027,.064),(0,.064))];secs=[face,[p+n*.003 for p in face]]
                    if u.cross(v).dot(n)<0:secs=[r[::-1] for r in secs]
                    c.ring_mesh(g,secs,hoop,.0008)
                    for a,b in ((.053,.012),(.013,.046)):clutter_nail(g,o+u*a+v*b+n*.003,n,.0051,'iron')


def tin_lantern():
    g='Tin lantern';tin='Lantern · blackened tin';lip='Lantern · rubbed seam';glass='Lantern · handblown panes';flame='Lantern · warm wick';char='Lantern · wick char'
    stock(tin,'metal','293638','59625f',.76);stock(lip,'metal','515547','9a9980',.72);stock(char,'cloth','29201a','614a30')
    pane=stock(glass,'glass','94aaa0','d6d2aa',0,.028);p=pane.node_tree.nodes['Principled BSDF'];p.inputs['Alpha'].default_value=.19;p.inputs['Transmission Weight'].default_value=.21;p.inputs['IOR'].default_value=1.47
    bp=p.inputs['Normal'].links[0].from_node;bp.inputs['Distance'].default_value=.0003;bp.inputs['Strength'].default_value=.05
    pane.diffuse_color=(*c.srgb('c6c7a9')[:3],.19);pane.surface_render_method='BLENDED'
    stock(flame,'glass','d9833c','f8c577',0,1.15)
    def turn(profile,mat,n=36):clutter_turn(g,(0,0,0),(0,0,1),profile,mat,n,.00065)
    turn([(0,.078),(.004,.084),(.009,.086),(.013,.085),(.019,.079),(.027,.078),(.033,.083),(.041,.081),(.047,.071)],tin,6)
    turn([(.005,.086),(.008,.087),(.011,.085)],lip,6)
    turn([(.043,.081),(.048,.086),(.053,.085),(.057,.077)],tin,6)
    turn([(.054,.043),(.058,.048),(.067,.046),(.075,.032),(.084,.025),(.089,.025)],'bronze')
    turn([(.086,.020),(.091,.019),(.097,.014),(.102,.013)],tin);turn([(.099,.009),(.110,.0071)],char,12)
    rings=[]
    for h,r,x in ((.106,.004,0),(.113,.010,.001),(.127,.014,.003),(.143,.010,.004),(.156,.007,0),(.171,.003,-.005),(.178,.00085,-.003)):
        rings.append([(x+r*math.cos(a),r*.64*math.sin(a),h) for a in np.arange(20)*math.tau/20])
    c.ring_mesh(g,rings,flame,0)
    lo=.052;hi=.226
    for i in range(6):
        a=i*math.tau/6; b=(i+1)*math.tau/6;u=Vector((math.cos(a),math.sin(a),0));v=Vector((math.cos(b),math.sin(b),0));normal=(u+v).normalized();tangent=(v-u).normalized()
        def position(frac,z,d=0):return (u*(1-frac)+v*frac)*(.076+.006*(z-lo)/(hi-lo))+Vector((0,0,z))+normal*d
        bottom=[position(.025,lo),position(.975,lo),position(.975,hi),position(.025,hi)]
        c.ring_mesh(g,[bottom,[pt+normal*.0011 for pt in bottom]],glass,0)
        tube(g,[position(0,lo-.001,.001),position(0,hi+.004,.001)],.0043,tin,8)
        # Wire guards crown the panes without putting a cross directly across the flame.
        tube(g,[position(.03,.137,.002),position(.26,.103,.003),position(.5,.077,.004),position(.74,.103,.003),position(.97,.137,.002)],.00145,lip,6)
        if i==4:
            for z in (.095,.179):clutter_turn(g,position(.045,z,.005),(0,0,1),[(-.010,.0044),(.010,.0044)],lip,12,.00025)
            tube(g,[position(.93,.149,.003),position(.87,.151,.008),position(.87,.158,.012),position(.97,.162,.006)],.002,lip,7)
    turn([(.218,.081),(.220,.087),(.225,.089),(.230,.087),(.234,.083)],tin,6)
    turn([(.229,.088),(.232,.090),(.235,.085)],lip,6)
    turn([(.233,.084),(.238,.092),(.242,.096),(.246,.096),(.250,.078),(.254,.052),(.255,.042)],tin,6)
    turn([(.254,.043),(.257,.042)],lip,24)
    # Interrupted vent collar leaves daylight through six slots under the second rain cap.
    for i in range(6):
        a=i*math.tau/6;sec=[]
        for z,r in ((.255,.040),(.285,.036)):
            sec.append([(rho*math.cos(a+d),rho*math.sin(a+d),z) for rho,d in ((r-.004,-.22),(r,-.22),(r,.22),(r-.004,.22))])
        c.ring_mesh(g,sec,tin,.0006)
    turn([(.284,.038),(.285,.052),(.288,.053),(.292,.045),(.298,.030),(.300,.021),(.302,.016)],tin,24)
    turn([(.296,.017),(.301,.019),(.306,.014),(.308,.009)],lip,24)
    for s in (-1,1):
        c.beam(g,(s*.061,0,.248),(s*.072,0,.269),.012,.007,tin,.001)
        clutter_nail(g,(s*.071,-.0035,.267),(0,-1,0),.0059,lip)
    arch=[(-.071,-.006,.267),(-.078,-.006,.276),(-.083,-.004,.302),(-.082,0,.329)]
    arch.extend([(.082*math.cos(a),.009*math.sin(a),.329+.073*math.sin(a)) for a in np.linspace(math.pi,0,31)[1:]])
    arch.extend([(.083,-.004,.302),(.078,-.006,.276),(.071,-.006,.267)]);tube(g,arch,.0034,tin,10)


def fiber_stock(key, low, high, finish=None):
    if key in c.mats: return
    mat=stock(key,'wood' if finish=='willow' else 'fiber',low,high)
    if finish not in ('linen','canvas','leather'): return
    nt=mat.node_tree; node=nt.nodes.new; link=nt.links.new; bs=nt.nodes['Principled BSDF']
    coord=node('ShaderNodeTexCoord').outputs['Object']
    if finish=='leather':
        pores=node('ShaderNodeTexVoronoi');pores.label='Fine pores in oiled hide';pores.inputs['Scale'].default_value=460;link(coord,pores.inputs['Vector']);relief=pores.outputs['Distance']
        bs.inputs['Coat Weight'].default_value=.21;bs.inputs['Coat Roughness'].default_value=.36
    else:
        frame=node('ShaderNodeVectorRotate');frame.rotation_type='EULER_XYZ';frame.inputs['Rotation'].default_value=(.38,.18,-.24);link(coord,frame.inputs['Vector'])
        warp=node('ShaderNodeMath');warp.operation='MULTIPLY';warp.label='Crossed warp and weft yarns'
        for i,axis in enumerate(('X','Z')):
            n=node('ShaderNodeTexWave');n.bands_direction=axis;n.inputs['Scale'].default_value=(310 if finish=='linen' else 145)*(1+.17*i);n.inputs['Distortion'].default_value=.68;n.inputs['Detail Scale'].default_value=.9;link(frame.outputs[0],n.inputs['Vector']);link(n.outputs['Fac'],warp.inputs[i])
        bs.inputs['Sheen Weight'].default_value=.32;relief=warp.outputs[0]
    wear=node('ShaderNodeTexNoise');wear.label='Irregular rubbed dye';wear.inputs['Scale'].default_value=38 if finish=='leather' else 55;wear.inputs['Detail'].default_value=4;link(coord,wear.inputs['Vector'])
    stains=node('ShaderNodeValToRGB');stains.label='Old dye in creases / worn yarn';stains.color_ramp.elements[0].position=.27;stains.color_ramp.elements[0].color=c.srgb(low);stains.color_ramp.elements[1].position=.72;stains.color_ramp.elements[1].color=c.srgb(high);link(wear.outputs['Fac'],stains.inputs[0]);mix=node('ShaderNodeMixRGB');mix.inputs[0].default_value=.29 if finish!='linen' else .11;link(bs.inputs['Base Color'].links[0].from_socket,mix.inputs[1]);link(stains.outputs[0],mix.inputs[2]);link(mix.outputs[0],bs.inputs['Base Color'])
    bump=node('ShaderNodeBump');bump.label='Submillimetre surface relief';bump.inputs['Distance'].default_value=.0006 if finish=='canvas' else .00032;bump.inputs['Strength'].default_value=.32
    link(bs.inputs['Normal'].links[0].from_socket,bump.inputs['Normal']);link(relief,bump.inputs['Height']);link(bump.outputs['Normal'],bs.inputs['Normal'])


def fiber_rings(group,rings,mat,closed=False):
    if not closed: c.ring_mesh(group,rings,mat,0);return
    n=len(rings);k=len(rings[0]);c.solid(group,[p for ring in rings for p in ring],[(i*k+j,i*k+(j+1)%k,(i+1)%n*k+(j+1)%k,(i+1)%n*k+j) for i in range(n) for j in range(k)],mat,0)


def fiber_strip(group,sections,mat,closed=False,flat=False):
    # Split cane has eased shoulders; thinner floor splints and rolled cloth need four corners only.
    cross=[(1,1),(-1,1),(-1,-1),(1,-1)] if flat else [(.84,1),(-.84,1),(-1,0),(-.84,-1),(.84,-1),(1,0)]
    a,u,v=sections[0];sgn=1 if Vector(u).cross(Vector(v)).dot(Vector(sections[1][0])-Vector(a))>=0 else -1
    fiber_rings(group,[[Vector(p)+Vector(u)*x+Vector(v)*(y*sgn) for x,y in cross] for p,u,v in sections],mat,closed)


def fiber_roll(center,ax,radius,width,turns,tail=False):
    g='Linen · rolled gauze';center=Vector(center);axis=Vector(ax).normalized();u=Vector((-1,0,0));u=(u-axis*u.dot(axis)).normalized();v=axis.cross(u);tau=math.tau
    core=radius*.24;pitch=(radius-core)/turns;sections=[]
    steps=30
    for i in range(turns*steps+1):
        t=i/(turns*steps);a=i*tau/steps;rad=u*math.cos(a)+v*math.sin(a);r=(core+(radius-core)*t)*(1+.031*math.cos(2*a+.3)+.018*math.sin(3*a+1.6*t))
        h=width*.5+.0027*math.sin(3*a+.7+t)+.0016*math.sin(5*a+.9*t)+.00085*math.sin(7.17*a);p=center+r*rad+axis*(.0023*math.sin(2*a+t)+.0021*t+.001*math.cos(.78*a))
        sections.append((p,axis*h,rad*(pitch*.48)))
    fiber_strip(g,sections,'bandage_white_linen',flat=True)
    # Slubs and pulled selvedge fibres break up the wound edge; the open bore goes through the roll.
    for j in range(steps,3,-1):
        p,h,n=sections[-j];edge=p+h+n;end=sections[-j+1][0]+sections[-j+1][1]+sections[-j+1][2];q=edge.lerp(end,.6)+axis*(.0011+.0011*math.sin(5*j))+n*.7
        tube('Linen · broken selvedge yarn',[edge,q,end-axis*.001 if j%3 else q+n+axis*.0016],.00072,'bandage_selvedge' if j%4==0 else 'bandage_white_linen',4)
    if not tail:return
    start,h,n=sections[-1];points=[(start,h,n),(start+v*.035,h*.97+Vector((.010,0,.004)),n*.55),
        (Vector((-.055,-.145,.237)),Vector((.047,-.009,.025)),Vector((.001,0,-.0012))),
        (Vector((-.045,-.185,.259)),Vector((.056,.002,.004)),Vector((0,0,-.0012))),
        (Vector((-.047,-.216,.256)),Vector((.056,.001,.001)),Vector((0,.0006,-.001))),
        (Vector((-.049,-.234,.232)),Vector((.054,-.003,.001)),Vector((0,.0011,-.0003))),
        (Vector((-.051,-.235,.175)),Vector((.048,-.005,.009)),Vector((0,.0012,0)))]
    # Insert a shallow lengthwise trough, so the overhanging tab has cloth rather than board drape.
    rings=[]
    for i,(p,h,n) in enumerate(points):
        tangent=points[min(len(points)-1,i+1)][0]-points[max(0,i-1)][0];n=tangent.cross(h).normalized()*n.length
        top=[p+h*s+n+Vector((0,-.0025*math.sin(6*s+i*.45),.004*math.cos(5*s+i*.45)))*min(1,i/3) for s in np.linspace(1,-1,11)]
        rings.append(top+[q-2*n for q in reversed(top)])
    if (rings[0][1]-rings[0][0]).cross(rings[0][-1]-rings[0][0]).dot(points[1][0]-start)<0:rings=[r[::-1] for r in rings]
    fiber_rings('Linen · loose end over rim',rings,'bandage_white_linen')
    for i,q in enumerate(rings[-1][:10]):tube('Linen · pulled threads',[q,q+Vector((.001*math.sin(i),-.001,-.003-.003*(i%3)))],.00065,'bandage_white_linen',4)


def fiber_herbs():
    rng=random.Random(1493);base=Vector((.06,-.015,.134));tie=Vector((.128,.008,.250));stems=[]
    for i in range(9):
        d=Vector((rng.uniform(-.009,.010),rng.uniform(-.012,.012),rng.uniform(-.009,.008)));p=base+d*.55;q=tie+d
        tip=Vector((rng.uniform(.172,.255),rng.uniform(-.032,.112),rng.uniform(.309,.399)));stems.append(q)
        tube('Physic herbs · cut stems',[p,q,(q+tip)*.5+Vector((0,0,.006)),tip],[.0022,.0019,.0014,.0009],'herb_stem',6)
        axis=(tip-q).normalized()
        for k in range(2,6):
            at=q.lerp(tip,k/7);ang=i*2.05+k*1.24
            for s in (-1,1):
                shoot=Vector((s*math.cos(ang)*.019,s*math.sin(ang)*.025,.010))+axis*.007;end=at+shoot;half=axis.cross(shoot).normalized()*(.006 if i%3 else .004);mid=at+shoot*.52;lift=Vector((0,0,.0026));A=at;B=mid-half;C=end;D=mid+half;E=mid+lift;F=mid-lift*.45
                c.solid('Physic herbs · folded sage leaves',[A,B,C,D,E,F],[(0,1,4),(1,2,4),(2,3,4),(3,0,4),(1,0,5),(2,1,5),(3,2,5),(0,3,5)],'herb_sage_silver' if (i+k)%3==0 else 'herb_sage',0)
        if i%2:continue
        for k in range(5):
            a=k*2.4+i;head=tip+Vector((math.cos(a)*.009,math.sin(a)*.01,.003*k));tube('Physic herbs · yarrow umbels',[tip-axis*.014,head],.0009,'herb_stem',5)
            rad=.0048+.0006*(k%3);rings=[[(head.x+r*rad*math.cos(j*math.tau/8),head.y+r*rad*math.sin(j*math.tau/8),head.z+h) for j in range(8)] for h,r in [(-.003,.42),(0,1),(.004,.74),(.0055,.30)]];c.ring_mesh('Physic herbs · yarrow seedheads',rings,'herb_yarrow',0)
    axis=(tie-base).normalized();u=axis.cross(Vector((0,1,0))).normalized();v=axis.cross(u);path=[]
    for a in np.linspace(0,math.tau*4,65):path.append(tie+axis*((a/math.tau-1.5)*.0039)+u*(.015*math.cos(a))+v*(.016*math.sin(a)))
    tube('Physic herbs · binding and ends',path+[path[-1]+v*.011-axis*.008,path[-1]+v*.015-axis*.028],.0024,'hemp_rope',6)


def supply_basket():
    for key,low,high,finish in [('wicker_split_willow','774a2d','b98951','willow'),('wicker_red_osier','5b392b','987451','willow'),('wicker_peeled_willow','95734d','c4a576','willow'),('bandage_white_linen','b4a78f','f4edde','linen'),('bandage_selvedge','958876','c9bfab','linen'),('herb_sage','485239','75805d',None),('herb_sage_silver','65705a','9aa183',None),('herb_yarrow','92783f','d8b875',None),('herb_stem','5b563a','899064',None),('hemp_rope','796044','b5a077','canvas')]:fiber_stock(key,low,high,finish)
    tau=math.tau;S=32;step=.0155;base=.021;lip=.237;Z=Vector((0,0,1));palette=['wicker_split_willow','wicker_red_osier','wicker_split_willow','wicker_peeled_willow','wicker_split_willow']
    def surface(a,z,d=0):
        t=max(0,min(1,(z-base)/(lip-base)));s=t*.28+.72*math.sin(t*math.pi*.54);ca,sa=math.cos(a),math.sin(a)
        return Vector(((.212+.077*s+d)*ca,(.150+.064*s+d)*sa,z+(.0012*math.sin(3*a)+.0008*math.sin(5*a+.4))*t))
    for i in range(S):
        a=i*tau/S;N=Vector((math.cos(a),math.sin(a),0));T=Z.cross(N);sections=[]
        for z in np.linspace(.010,lip+.001,16):
            d=-.0012*math.cos(math.pi*((z-base)/step+i));sections.append((surface(a,z,d),T*.0077,N*.0028))
        fiber_strip('Basket · bent upright stakes',sections,palette[(i*7+1)%5])
    for j in range(14):
        sections=[]
        for i in range(S*3):
            a=tau*i/(S*3);N=Vector((math.cos(a),math.sin(a),0));z=base+j*step+.0009*math.sin(3*a+.34*j);w=.0059+.00035*math.sin(5*a+j)
            sections.append((surface(a,z,.0043*math.cos(a*S/2+math.pi*j)),Z*w,N*.0020))
        fiber_strip('Basket · over-under waling',sections,palette[(j*3)%5],True)
    for z,r,mat in [(.009,.0065,'wicker_red_osier'),(lip-.003,.008,'wicker_red_osier'),(lip+.003,.0078,'wicker_split_willow')]:
        tube('Basket · foot and doubled rim',[surface(i*tau/80,z) for i in range(80)],r,mat,8,True)
    for i in range(40):
        a=i*tau/40;N=Vector((math.cos(a),math.sin(a),0));T=Z.cross(N);p=surface(a,lip);path=[p+T*(.006*(t/math.pi-1))+N*(.0089*math.cos(t))+Z*(.0118*math.sin(t)) for t in np.linspace(0,tau,10)];tube('Basket · rim lashing',path,.0021,'wicker_peeled_willow',5)
    # Both directions of the floor have material thickness; their crossing phases are complementary.
    for d in range(2):
        A,B=((.213,.151) if d==0 else (.151,.213));spacing=.021
        for j in range(-int(B/spacing),int(B/spacing)+1):
            off=j*spacing;half=A*math.sqrt(max(.001,1-(off/B)**2));sections=[]
            for t in [-half]+[k*spacing for k in range(-int(half/spacing),int(half/spacing)+1) if abs(k*spacing)<half-.0001]+[half]:
                z=.010+(.0025 if d else -.0025)*math.cos(math.pi*(t/spacing+j));p=(t,off,z) if not d else (off,t,z);w=(0,.0083,0) if not d else (.0083,0,0);sections.append((p,w,(0,0,.0016)))
            fiber_strip('Basket · latticed floor',sections,palette[(j+3*d)%5],flat=True)
    # Three springy willow rods share the handle; the binding spirals around the middle grip only.
    spine=[]
    for t in np.linspace(0,math.pi,65):spine.append(Vector((.286*math.cos(t),.016+.021*math.sin(t),.222+.245*math.sin(t))))
    for i in range(3):
        path=[]
        for j,p in enumerate(spine):
            t=j*math.pi/64;N=Vector((math.cos(t),0,math.sin(t)));v=Vector((0,1,0));a=t*15+i*tau/3;path.append(p+N*(.0045*math.cos(a))+v*(.0045*math.sin(a)))
        tube('Basket · three-rod arched handle',path,.0064,palette[(i+1)%5],8)
    path=[]
    for t in np.linspace(math.pi*.39,math.pi*.61,155):
        a=(t-math.pi*.39)/(.22*math.pi)*tau*15;N=Vector((math.cos(t),0,math.sin(t)));p=Vector((.286*math.cos(t),.016+.021*math.sin(t),.222+.245*math.sin(t)));path.append(p+N*(.0108*math.cos(a))+Vector((0,.0108*math.sin(a),0)))
    tube('Basket · wrapped handgrip',path,.0026,'wicker_peeled_willow',6)
    fiber_roll((.01,.004,.080),(1,.06,.04),.059,.228,4)
    fiber_roll((-.130,-.033,.208),(-.25,-.40,.88),.066,.157,11)
    fiber_roll((.017,-.068,.215),(.15,-.30,.946),.063,.123,10,True)
    fiber_roll((-.015,.079,.220),(-.18,-.14,.974),.065,.167,11)
    fiber_herbs()


def fiber_cord(group,path,r,mat,ref,turns,closed=False):
    path=[Vector(p) for p in path];n=len(path);ref=Vector(ref);rings=[]
    for i,p in enumerate(path):
        t=(path[(i+1)%n if closed else min(i+1,n-1)]-path[(i-1)%n if closed else max(0,i-1)]).normalized();u=t.cross(ref).normalized();v=t.cross(u);ring=[]
        for j in range(18):
            a=j*math.tau/18;radius=r*(.88+.12*math.cos(3*(a-math.tau*turns*i/(n if closed else n-1))));ring.append(p+radius*(u*math.cos(a)+v*math.sin(a)))
        rings.append(ring)
    fiber_rings(group,rings,mat,closed)


def fiber_profile(data):
    # Shape-preserving Hermite interpolation avoids lathe-like horizontal creases on stuffed soft goods.
    dz=np.diff(data[:,0]);x=data[:,1:];d=np.diff(x,axis=0)/dz[:,None];slopes=np.vstack([d[0],np.where(d[1:]*d[:-1]>0, np.sign(d[1:])*np.minimum(abs(d[1:]),abs(d[:-1])),0),d[-1]])
    def sample(z):
        i=min(len(d)-1,max(0,np.searchsorted(data[:,0],z)-1));t=min(1,max(0,(z-data[i,0])/dz[i]));s=1-t
        return (1+2*t)*s*s*x[i]+t*s*s*dz[i]*slopes[i]+t*t*(3-2*t)*x[i+1]-t*t*s*dz[i]*slopes[i+1]
    return sample


def travel_rations():
    for key,low,high,finish in [('ration_sail_canvas','75664d','b8a17a','canvas'),('ration_canvas_patch','615d4d','9c9481','canvas'),('hemp_rope','796044','b5a077','canvas'),('waterskin_oiled_leather','38221d','674535','leather'),('waterskin_rawhide_welt','51382b','896448','leather'),('waxed_saddle_thread','9b8059','cab187',None),('waterskin_cork','785839','b18d62',None)]:fiber_stock(key,low,high,finish)
    tau=math.tau
    # Sample the rope surface itself, not an auxiliary marker: its crown is the asset's exact attachment point.
    r=.0075;eye=[(.044*math.sin(a)*(.84+.16*math.cos(a)),0,-r-.063*(1-math.cos(a))) for a in np.arange(192)*tau/192];fiber_cord('Tackle · crown at datum',eye,r,'hemp_rope',(0,1,0),13,True)
    def sling(path,r,mat):tube('Tackle · slings and knots',path,r,mat,9)
    sling([(-.005,0,-.120),(-.023,-.006,-.143),(-.052,-.020,-.171),(-.103,-.037,-.208),(-.164,-.068,-.276)],.0048,'waterskin_rawhide_welt')
    for s in [-1,1]:
        path=[(s*.008,0,-.120),(s*.007,-.002,-.140),(.018+s*.015,.002,-.169),(.042+s*.032,-.009,-.200),(.074+s*.047,-.010,-.241)]
        sling(path,.0055,'hemp_rope')
    around=[(.002+.012*math.cos(a),.0085*math.sin(a),-.142+.013*a/(tau*3)) for a in np.linspace(0,tau*3,64)];sling(around,.0038,'hemp_rope')
    profile=[(-.700,.043,.022,.021),(-.686,.092,.055,.042),(-.654,.134,.085,.064),(-.596,.158,.107,.063),(-.515,.171,.116,.051),(-.451,.158,.110,.059),(-.392,.149,.103,.097),(-.337,.121,.086,.130),(-.292,.091,.066,.158),(-.258,.057,.043,.145),(-.240,.048,.034,.13),(-.222,.054,.040,.20),(-.200,.070,.052,.21),(-.181,.065,.053,.245)];P=np.array(profile);flax_shape=fiber_profile(P)
    def cloth(z,a):
        rx,ry,f=flax_shape(z);t=(z+.7)/.519;ang=a+.20*math.sin(5*t+2*a)+.18*math.sin(8*t-.5*a);fold=f*(math.sin(10*ang+.5)+.50*math.sin(7*ang+2.3)+.23*math.sin(17*ang-.7))
        for level,curve in [(-.559,.074),(-.470,-.065)]:
            crease=z-level-curve*math.cos(a+.34);fold+=(.085*math.exp(-(crease/.023)**2)-.045*math.exp(-((crease-.018)/.016)**2))*(.55-.45*math.sin(a+.8))
        cx=.065+.021*math.sin(t*math.pi)-.015*(1-t);cy=.018+.011*math.sin(t*5)
        dz=(.004*math.sin(3*a+.3)+.0015*math.sin(10*a))*min(1,(z+.7)/.04)+.006*math.sin(9*a)*max(0,(z+.22)/.039);return Vector((cx+rx*(1+fold)*math.cos(a),cy+ry*(1+fold*.87)*math.sin(a),z+dz))
    zs=sorted(set(list(P[:,0])+list(np.linspace(-.699,-.182,55))));angles=np.arange(112)*tau/112;rings=[[cloth(z,a) for a in angles] for z in zs]
    outer=rings[-1];center=Vector((.065,.008,-.181));rings += [[center+(p-center)*.94-Vector((0,0,.002)) for p in outer],[Vector((.065+.016*math.cos(a),.010+.011*math.sin(a),-.230)) for a in angles]];c.ring_mesh('Rations · gathered flax sailcloth',rings,'ration_sail_canvas',0)
    tube('Rations · rolled mouth hem',outer,.0025,'ration_canvas_patch',6,True)
    path=[]
    for a in np.linspace(-2.4,-2.4+tau*2.8,200):
        z=-.247+.012*(a+2.4)/(tau*2.8);p=cloth(z,a);path.append(p+Vector((.0028*math.cos(a),.0028*math.sin(a),0)))
    sling(path,.004,'hemp_rope');knot=path[-1];sling([knot,knot+Vector((-.017,-.016,-.012)),knot+Vector((-.032,-.020,-.047)),knot+Vector((-.027,-.025,-.072))],.0038,'hemp_rope')
    for a0 in [-2.52,.54]:
        def seam(z,aoff=0):
            a=a0+.105*math.sin((z+.68)*14)+aoff;return cloth(z,a)+Vector((.0024*math.cos(a),.0024*math.sin(a),0))
        tube('Rations · felled suspension seams',[seam(z) for z in np.linspace(-.681,-.253,42)],.0026,'ration_canvas_patch',6)
        for z in np.arange(-.670,-.266,.015):tube('Rations · running stitches',[seam(z,.035),seam(z+.007,.040)],.00115,'waxed_saddle_thread',5)
    # A worn, bias-cut repair conforms to the belly, including both the pulling folds and its rolled edges.
    def patch(s,t,lift=.0023):
        a=-1.72+s*.29+.09*t;z=-.547+.048*t-.010*s+.003*math.sin(3*s+2*t);return cloth(z,a)+Vector((math.cos(a),math.sin(a),0))*lift
    grid=[[patch(s,t) for s in np.linspace(-1,1,9)] for t in np.linspace(-1,1,9)];vs=[p for row in grid for p in row];faces=[(i*9+j,i*9+j+1,(i+1)*9+j+1,(i+1)*9+j) for i in range(8) for j in range(8)];edge=list(range(9))+list(range(17,81,9))+list(range(79,71,-1))+list(range(63,0,-9));off=len(vs);c.solid('Rations · linen repair',vs+[p+Vector((0,.0027,0)) for p in vs],faces+[tuple(i+off for i in reversed(f)) for f in faces]+[(i,i+off,j+off,j) for i,j in zip(edge,edge[1:]+edge[:1])],'ration_canvas_patch',0)
    for s in [-.89,.89]:
        for t in np.linspace(-.84,.72,7):tube('Rations · patch overcasting',[patch(s-.06,t,.0037),patch(s+.06,t+.11,.0037)],.0011,'waxed_saddle_thread',5)
    for t in [-.91,.91]:
        for s in np.linspace(-.79,.69,7):tube('Rations · patch overcasting',[patch(s,t-.055,.0037),patch(s+.13,t+.055,.0037)],.0011,'waxed_saddle_thread',5)
    # The two hide faces swell out from a thin stitched perimeter, tapering into an offset, separately plugged neck.
    leather=[(-.640,-.135,.014,.008),(-.632,-.133,.046,.020),(-.608,-.140,.077,.039),(-.574,-.148,.091,.056),(-.526,-.147,.095,.061),(-.479,-.141,.092,.060),(-.433,-.130,.081,.052),(-.391,-.121,.066,.044),(-.357,-.127,.049,.037),(-.329,-.141,.035,.027),(-.308,-.161,.024,.022),(-.285,-.171,.019,.017),(-.266,-.173,.020,.017)];L=np.array(leather);leather_shape=fiber_profile(L)
    def hide(z,a):
        x,rx,ry=leather_shape(z);weight=math.sin(math.pi*(z+.64)/.374);rough=.027*math.sin(3*a+15*z)+.018*math.sin(5*a-29*z);return Vector((x+rx*(1+rough*weight)*math.cos(a),-.065+ry*(1+weight*rough)*math.sin(a),z+.0028*math.sin(2*a+.5)*weight))
    zz=sorted(set(list(L[:,0])+list(np.linspace(-.639,-.267,40))));c.ring_mesh('Waterskin · oiled goatskin',[[hide(z,a) for a in np.arange(56)*tau/56] for z in zz],'waterskin_oiled_leather',0)
    for a0 in [-2.84,-.30]:
        path=[hide(z,a0) for z in zz];tube('Waterskin · welted edge',path,.0035,'waterskin_rawhide_welt',8)
        for z in np.arange(-.628,-.309,.012):
            d=.13 if a0< -1 else -.13;tube('Waterskin · saddle stitches',[hide(z,a0+d)+Vector((0,-.0018,0)),hide(z+.0065,a0+d*1.16)+Vector((0,-.0018,0))],.0012,'waxed_saddle_thread',5)
    neck=Vector((-.173,-.065,-.266));
    for dz,r in [(-.015,.020),(-.003,.022),(.000,.022)]:tube('Waterskin · turned neck',[(neck.x+r*math.cos(a),neck.y+r*.85*math.sin(a),neck.z+dz) for a in np.arange(32)*tau/32],.0027,'waterskin_rawhide_welt',7,True)
    c.ring_mesh('Waterskin · plugged cork',[[neck+Vector((r*math.cos(a),r*.86*math.sin(a),dz)) for a in np.arange(28)*tau/28] for dz,r in [(-.003,.014),(.001,.016),(.014,.018),(.020,.017)]],'waterskin_cork',.0006)
    p=neck+Vector((.006,-.013,.013));tube('Waterskin · stopper keeper',[p,p+Vector((.016,-.010,-.014)),p+Vector((.009,-.014,-.047)),p+Vector((-.006,-.011,-.052)),neck+Vector((-.016,-.002,-.014))],.0018,'waxed_saddle_thread',6)


def water_loft(group, rings, cap, side, bevel=0):
    # Keep a single watertight cut log/crystal while assigning bark, cut faces and cleavage separately.
    c.ring_mesh(group, rings, cap, bevel)
    n = len(rings[0]); count = (len(rings)-1)*n
    assert len(side) == n
    c.batches[group,bevel][2][-count:] = side*(len(rings)-1)


def water_material():
    key = 'Rainwater_Clear_HalfFull_IOR1.333'
    if key not in c.mats:
        m = bpy.data.materials.new(key); c.mats[key] = m
        m.diffuse_color = c.srgb('82aca0'); m.surface_render_method = 'DITHERED'
        m.use_raytrace_refraction = True; m.thickness_mode = 'SLAB'
        t = m.node_tree; p = t.nodes['Principled BSDF']
        p.inputs['Base Color'].default_value = c.srgb('acd3c5')
        p.inputs['Roughness'].default_value = .065; p.inputs['IOR'].default_value = 1.333
        p.inputs['Transmission Weight'].default_value = .98
        # Straight-through light survives EEVEE without a capture probe; grazing angles retain the wet glint.
        clear = t.nodes.new('ShaderNodeBsdfTransparent'); clear.inputs[0].default_value = (.93,.975,.95,1)
        layer = t.nodes.new('ShaderNodeFresnel'); layer.inputs['IOR'].default_value = 1.333
        remap = t.nodes.new('ShaderNodeMapRange'); remap.inputs['To Min'].default_value = .28; remap.inputs['To Max'].default_value = .95
        mix = t.nodes.new('ShaderNodeMixShader'); mix.label = 'Clear path through rippled rainwater'
        t.links.new(layer.outputs[0],remap.inputs[0]); t.links.new(remap.outputs[0],mix.inputs[0])
        t.links.new(clear.outputs[0],mix.inputs[1]); t.links.new(p.outputs[0],mix.inputs[2]); t.links.new(mix.outputs[0],t.nodes['Material Output'].inputs['Surface'])
    return key


def water_oxidized_iron():
    key='RainBarrel_Hammered_Iron'
    if key not in c.mats:
        m=stock(key,'metal','323635','69706a',.68); t=m.node_tree; p=t.nodes['Principled BSDF']
        tc=next(n for n in t.nodes if n.type=='TEX_COORD'); noise=t.nodes.new('ShaderNodeTexNoise'); noise.label='Pitted oxide islands on the cold iron'
        noise.inputs['Scale'].default_value=22; noise.inputs['Detail'].default_value=4.0; noise.inputs['Roughness'].default_value=.69
        t.links.new(tc.outputs['Object'],noise.inputs['Vector']); mask=t.nodes.new('ShaderNodeValToRGB'); mask.label='Bare iron → oxidized pits'
        for e,pos in zip(mask.color_ramp.elements,(.49,.62)): e.position=pos
        t.links.new(noise.outputs['Fac'],mask.inputs[0]); shade=t.nodes.new('ShaderNodeMixRGB'); shade.label='Deep ferric brown'
        t.links.new(p.inputs['Base Color'].links[0].from_socket,shade.inputs[1]); shade.inputs[2].default_value=c.srgb('88492f')
        t.links.new(mask.outputs[0],shade.inputs[0]); t.links.new(shade.outputs[0],p.inputs['Base Color'])
        for keyname,lo,hi in (('Metallic',.72,.09),('Roughness',.36,.86)):
            remap=t.nodes.new('ShaderNodeMapRange'); remap.label='Oxide '+keyname
            remap.inputs['To Min'].default_value=lo; remap.inputs['To Max'].default_value=hi
            t.links.new(mask.outputs[0],remap.inputs['Value']); t.links.new(remap.outputs[0],p.inputs[keyname])
    return key


def rain_barrel():
    oak='RainBarrel_Split_Oak'; wet='RainBarrel_Submerged_Oak'; end='RainBarrel_Cut_Endgrain'; iron=water_oxidized_iron()
    stock(oak,'wood','4b3523','a0774c'); stock(wet,'wood','382d21','856646'); stock(end,'wood','755536','b7976b')
    tide='RainBarrel_Inner_Wet_Tideline'; stock(tide,'wood','1f261e','474430')
    rng=random.Random(4731); n=22; tau=math.tau
    zs=(0,.085,.245,.455,.655,.805,.895); rs=(.309,.319,.343,.355,.344,.324,.312)
    def radius(z): return float(np.interp(z,zs,rs))
    def xyz(r,a,z): return (r*math.cos(a),r*math.sin(a),z)
    for i in range(n):
        a=tau*(i+.11)/n; b=tau*(i+1.11)/n-.0015; angles=(a,(a+b)*.5,b); rings=[]
        crown=.005 if i==4 else rng.uniform(-.006,.004)
        for j,(z,r) in enumerate(zip(zs,rs)):
            h=z+(crown if j==len(zs)-1 else 0)
            rings.append([xyz(r,t,h) for t in angles]+[xyz(r-.030,t,h) for t in reversed(angles)])
        water_loft('RainBarrel · 22 bowed oak staves with solid rims',rings,end,[oak,oak,oak,wet,wet,oak],.0014)
        mark=[]
        for z in (.4780,.489+rng.uniform(-.0015,.002)):
            mark.append([xyz(radius(z)-.0296,t,z) for t in angles]+[xyz(radius(z)-.032,t,z) for t in reversed(angles)])
        c.ring_mesh('RainBarrel · fine tide mark on inner stave grain',mark,tide,.00025)
    def circle(r,z,sides=88): return [xyz(r,tau*i/sides,z) for i in range(sides)]
    c.ring_mesh('RainBarrel · crozed backing under the head',[circle(.291,.024),circle(.293,.051)],wet,.0009)
    r=.292
    for i in range(7):
        a=-r+(2*r/7)*i+.0007; b=-r+(2*r/7)*(i+1)-.0007; xx=np.linspace(a,b,9)
        xy=[(x,s*math.sqrt(max(0,r*r-x*x))) for s,cols in ((-1,xx),(1,xx[::-1])) for x in cols]
        c.ring_mesh('RainBarrel · submerged oak bottom plank seams',[[(x,y,z) for x,y in xy] for z in (.049,.067)],wet,.0009)
    for z,h in ((.098,.045),(.355,.041),(.684,.045),(.837,.037)):
        circles=[circle(radius(zz)+off,zz) for zz,off in ((z-h/2,.006),(z+h/2,.006),(z+h/2,-.001),(z-h/2,-.001))]
        k=len(circles[0]); faces=[(j*k+i,j*k+(i+1)%k,((j+1)%4)*k+(i+1)%k,((j+1)%4)*k+i) for j in range(4) for i in range(k)]
        c.solid('RainBarrel · four tapered iron hoops',[p for ring in circles for p in ring],faces,iron,.0014)
        for a in (-1.99,-1.91,1.18):
            tube('RainBarrel · peened hoop fasteners',[xyz(radius(z)+d,a,z) for d in (.003,.011,.0125)],[.007,.007,.003],iron,9)
    # A closed, half-depth body. The drop impact is off-centre; only the contact line climbs the wood.
    level=(.067+.895)*.5; rim=radius(level)-.0290; seg=96
    rings=[circle(radius(z)-.0295,z,seg) for z in (.0675,.245,.455)]
    for k in range(47,-1,-1):
        u=(k+.4)/47.4; rr=rim*u; ring=[]
        for j in range(seg):
            a=tau*j/seg; x=(1-u)*.063+rr*math.cos(a); y=-(1-u)*.024+rr*math.sin(a)
            z=level+.0025*math.cos(rr*118+.17*math.sin(3*a)*u)*math.exp(-5.5*rr)+.0023*u**35
            ring.append((x,y,z))
        rings.append(ring)
    c.ring_mesh('RainBarrel · half-full rippled water volume',rings,water_material(),0)


def water_trough_pt(x,t,outside=False):
    w=1+.029*math.cos(1.9*x)-.018*x+.009*math.sin(5.4*x)
    rim=.551+.007*math.sin(2.6*x)+.004*math.cos(5*x)+.005*math.sin(t)
    if outside:
        rough=1+.024*math.cos(11*t+.63*math.sin(2.4*x))+.014*math.sin(27*t-.9*x)+.013*math.sin(6*t-1.3*x)
        return (x,.351*w*rough*math.sin(t),rim-.346*w*rough*math.cos(t))
    depth=float(np.interp(abs(x),(0,1.04,1.12,1.17,1.198,1.225,1.30),(1,.99,.91,.71,.40,.025,.025)))
    sweep=36*x+9*t+2.4*math.sin(4*x-6*t)+1.5*math.sin(10*t+3*x)
    cut=depth*(.0025+.006*max(0,math.cos(sweep))**3)*(.55+.45*math.sin(7*x+8*t)**2)*max(0,math.cos(t))**.45
    return (x,(.298*w+cut)*math.sin(t),rim-(.259*w*depth+cut)*math.cos(t))


def water_scale(crust,grit,flank):
    from mathutils.noise import noise
    rng=random.Random(522264); tau=math.tau
    dendrites=[]
    for i in range(39):
        a=tau*(i+rng.random())/39; x,b=1.04*math.cos(a),.232*math.sin(a)
        dx=rng.uniform(-.19,.15)-.05*math.cos(a); db=-b*rng.uniform(.23,.77); w=rng.uniform(.012,.026)
        for k in range(3):
            x1,b1=x+dx/3+rng.uniform(-.021,.021),b+db/3+rng.uniform(-.011,.011)
            dendrites.append((x,b,x1-x,b1-b,w*(1-.22*k))); x,b=x1,b1
    islands=[(-.84,-.024,.125,.038),(-.56,.045,.103,.031),(-.32,-.086,.15,.039),(-.11,.12,.084,.042),(.17,-.015,.098,.037),(.43,.07,.126,.051),(.72,-.055,.14,.039),(.98,.004,.066,.051)]
    xs=np.linspace(-1.154,1.154,174); bs=np.linspace(-.392,.392,72); nb=len(bs)
    X,B=np.meshgrid(xs,bs,indexing='ij'); a=np.arctan2(B/.232,X/1.04)
    D=(np.hypot(X/1.04,B/.232)-1)/np.hypot(np.cos(a)/1.04,np.sin(a)/.232)
    coarse=np.array([noise((x*5.2,b*10.4,23.18)) for x,b in zip(X.flat,B.flat)]).reshape(X.shape)
    fine=np.array([noise((x*23,b*32,17.97)) for x,b in zip(X.flat,B.flat)]).reshape(X.shape)
    f=.026+.013*np.sin(6*a+.65)+.012*np.cos(13*a)-np.abs(D+.034*coarse+.013*np.sin(4*a))
    for center,width in ((.24,.12),(1.59,.058),(2.74,.13),(4.13,.065),(5.42,.072),(5.95,.064)):
        gap=np.abs((a-center+math.pi)%tau-math.pi)-width; f=np.minimum(f,gap*.32+.009*coarse)
    for x,b,dx,db,w in dendrites:
        t=np.clip(((X-x)*dx+(B-b)*db)/(dx*dx+db*db),0,1)
        f=np.maximum(f,w-np.hypot(X-x-t*dx,B-b-t*db))
    for x,b,rx,rb in islands: f=np.maximum(f,(1-np.hypot((X-x)/rx,(B-b)/rb))*rb)
    f+=.019*coarse+.0095*fine
    uv=list(zip(X.flat,B.flat)); ff=f.ravel(); cc=coarse.ravel(); gg=fine.ravel(); pts=[]; under=[]; top=[]; slots=[]; verts={}; edge={}; seeds=[]
    def point(x,b,h):
        t=b/.28; return Vector(water_trough_pt(x,t))+Vector((0,-math.sin(t),math.cos(t)))*h
    def vertex(i,j=None):
        key=i if j is None else (min(i,j),max(i,j))
        if key in verts: return verts[key]
        if j is None: x,b=uv[i]; h=.003+.006*min(ff[i]/.012,1)+(.006 if ff[i]>.022 else 0)+.004*gg[i]
        else:
            u=ff[i]/(ff[i]-ff[j]); x=(1-u)*uv[i][0]+u*uv[j][0]; b=(1-u)*uv[i][1]+u*uv[j][1]; h=.0016
        k=len(pts); pts.append(point(x,b,h)); under.append(point(x,b,-.006)); verts[key]=k
        if j is None and ff[i]>.010: seeds.append((x,b,h))
        return k
    for ix in range(len(xs)-1):
        for ib in range(nb-1):
            k=ix*nb+ib
            for tri in ((k,k+nb,k+nb+1),(k,k+nb+1,k+1)):
                poly=[]
                for i,j in zip(tri,tri[1:]+tri[:1]):
                    if ff[i]>0: poly.append(vertex(i))
                    if (ff[i]>0)!=(ff[j]>0): poly.append(vertex(i,j))
                if not poly: continue
                tint=flank if max(ff[i] for i in tri)<.009 or sum(cc[i]+.3*gg[i] for i in tri)<-.40 else crust
                for k1 in range(1,len(poly)-1):top.append((poly[0],poly[k1],poly[k1+1])); slots.append(tint)
                for u,v in zip(poly,poly[1:]+poly[:1]):
                    if (v,u) in edge: del edge[v,u]
                    else: edge[u,v]=1
    L=len(pts); bottom=[tuple(i+L for i in reversed(face)) for face in top]; walls=[(i+L,j+L,j,i) for i,j in edge]
    group='BlightedTrough · broken mineral tide rind, branching flakes and bed islands'; c.solid(group,pts+under,top+bottom+walls,flank,0)
    mats=c.batches[group,0][2]; mats[-len(top)-len(bottom)-len(walls):-len(bottom)-len(walls)]=slots
    # Druse grows in pockets of coarse crystals, over a peppering of smaller granules.
    for j in range(158):
        x,b,h=rng.choice(seeds); large=j%6==0
        for _ in range(rng.randint(3,8) if large else rng.randint(1,4)):
            u=x+rng.uniform(-.015,.015); v=b+rng.uniform(-.012,.012); q=point(u,v,0); norm=(point(u,v,.01)-q).normalized(); e=norm.orthogonal().normalized(); w=norm.cross(e)
            r=rng.uniform(.004,.0125) if large else rng.uniform(.0018,.0058); hi=h+r*rng.uniform(.85,2.1); shift=e*rng.uniform(-r*.65,r*.65)
            dirs=[math.cos(i*tau/5)*e+math.sin(i*tau/5)*w for i in range(5)]
            rows=[[q+dv*r*scale+norm*z+shift*d for dv in dirs] for scale,z,d in ((.7,-.004,0),(1,h+.002,0),(.38,hi,1))]
            c.ring_mesh('BlightedTrough · sand grains and coarse crystal druse pockets',rows,rng.choice((flank,crust,grit,grit)),0)


def blighted_trough():
    bark='Trough_Weathered_Log_Bark'; adze='Trough_Adzed_Heartwood'; end='Trough_Exposed_Endgrain'; rack='Trough_Pegged_Oak_Frame'
    crust='Blight_Hard_Crust_52264f'; grit='Blight_Sandy_Crystal_Grains'; flank='Blight_Fractured_Rind'
    for key,family,low,high,metal in ((bark,'wood','342d25','73624a',0),(adze,'wood','513e2e','9b7d56',0),(end,'wood','624931','967a59',0),(rack,'wood','43382a','887052',0),(crust,'mineral','271621','52264f',.08),(grit,'mineral','422c46','966f91',.24),(flank,'mineral','150f15','33212c',.05)):
        m=stock(key,family,low,high,metal)
        if key in (crust,flank): m.node_tree.nodes['Principled BSDF'].inputs['Specular IOR Level'].default_value=.22
    a=np.linspace(-math.pi/2,math.pi/2,73); xcols=sorted(set([-1.30,1.30,*[s*u for u in (1.04,1.12,1.17,1.198,1.225) for s in (-1,1)],*np.linspace(-1.27,1.27,112)]))
    rings=[[water_trough_pt(x,t,True) for t in a]+[water_trough_pt(x,t) for t in a[::-1]] for x in xcols]
    water_loft('BlightedTrough · continuous hollow adzed log and solid ends',rings,end,[bark]*(len(a)-1)+[adze]*(len(a)+1),.0013)
    roughbark='Trough_Broken_Bark_Plates'; stock(roughbark,'wood','342c24','695540'); rng=random.Random(1876)
    for sign in (-1,1):
        for j in range(43):
            xc=rng.uniform(-1.12,1.12); tc=sign*rng.uniform(.64,1.48); ex=rng.uniform(.054,.176); et=rng.uniform(.032,.10)
            outline=[(rng.uniform(.74,1.1)*math.cos(-i*math.tau/8),rng.uniform(.6,1.06)*math.sin(-i*math.tau/8)) for i in range(8)]; rows=[]
            for scale,lift in ((1,-.008),(.93,.003),(.70,rng.uniform(.006,.014))):
                row=[]
                for dx,dt in outline:
                    x=xc+scale*dx*ex; t=tc+scale*(et*dt+.041*dx); row.append(Vector(water_trough_pt(x,t,True))+Vector((0,math.sin(t),-math.cos(t)))*lift)
                rows.append(row)
            c.ring_mesh('BlightedTrough · lifted radial bark scales',rows,roughbark if j%3 else bark,0)
    for x in (-.81,.81):
        def saddle(u):
            pts=[(u,-.34,0),(u,.34,0),(u,.322,.248)]
            for t in np.linspace(.54,-.54,11):
                _,y,z=water_trough_pt(u,t,True); pts.append((u,y,z+.005))
            return pts+[(u,-.322,.248)]
        c.ring_mesh('BlightedTrough · notched ground sleepers',[saddle(x-.080),saddle(x+.080)],rack,.005)
    # Independent rack lives entirely behind the trough. Open half-log outlet projects past its back lip.
    def spout(y):
        f=(y+.028)/1.148; return .49+.29*f,.755+.195*f,.106+.019*f
    cross=Vector((1.148,-.29,0)).normalized()
    srings=[]; subt=np.linspace(-math.pi/2,math.pi/2,15)
    for y in (1.12,1.06,.85,.54,.25,.02,-.028):
        x,z,r=spout(y); origin=Vector((x,y,z)); ring=[]
        for rad,ts in ((r,subt),(.72*r,subt[::-1])):
            for t in ts: ring.append(origin+cross*(rad*math.sin(t))+Vector((0,0,-rad*math.cos(t))))
        srings.append(ring)
    water_loft('BlightedTrough · rear half-log spout with open bore',srings,end,[bark]*(len(subt)-1)+[adze]*(len(subt)+1),.0018)
    for y in (.515,.985):
        x,z,r=spout(y); h=z-r+.004
        c.box('BlightedTrough · independent rear crossheads',(x,y,h-.040),(.56,.108,.080),rack,.004)
        for s in (-1,1):
            px=x+s*.206
            c.box('BlightedTrough · rear rack upright feet',(px,y,(h-.058)/2),(.087,.094,h-.058),rack,.005)
            c.beam('BlightedTrough · rack knees',(px,y,h-.245),(x+s*.090,y,h-.047),.044,.046,rack,.003)
            tube('BlightedTrough · rack drawbore pins',[(px,y-.056,h-.045),(px,y-.062,h-.045)],.011,end,9)
    for s in (-1,1):
        c.beam('BlightedTrough · long rear rack braces',(spout(.515)[0]+s*.206,.515,.14),(spout(.985)[0]+s*.206,.985,.62),.048,.047,rack,.003)
    water_scale(crust,grit,flank)


def blight_crystal():
    rock='Shard_Fractured_Slate'; bed='Shard_Fissure_Depths'; amethyst='Shard_Smoky_Amethyst'; plum='Shard_Plum_Cleavage'; dark='Shard_Black_Violet'; vein='Shard_Weak_Inner_Veins'
    stock(rock,'stone','302833','70686c'); stock(bed,'mineral','1d1420','392431')
    for key,lo,hi,tr in ((amethyst,'30203a','684b73',.27),(plum,'412943','795774',.28),(dark,'1d1826','4e3a5d',.18)):
        m=stock(key,'glass',lo,hi); p=m.node_tree.nodes['Principled BSDF']; p.inputs['Transmission Weight'].default_value=tr
        p.inputs['IOR'].default_value=1.54; p.inputs['Coat Weight'].default_value=.21; p.inputs['Coat Roughness'].default_value=.22
    stock(vein,'glass','654277','b582bd',0,.84)
    rng=random.Random(719); n=22; cx,cy=-.065,.012
    angles=[i*math.tau/n for i in range(n)]; edge=[]; socket=[]
    for i,a in enumerate(angles):
        r=rng.uniform(.89,1.10)
        edge.append((.585*r*math.cos(a),.405*r*math.sin(a),.122+.036*math.cos(2*a)+rng.uniform(-.023,.021)))
        socket.append((cx+.118*math.cos(a),cy+.079*math.sin(a),.246+.032*math.cos(a-.7)+rng.uniform(-.011,.011)))
    c.ring_mesh('BlightCrystal · dark bed deep under open stone fissures',[[(.93*x,.93*y,z) for x,y,_ in edge] for z in (0,.046)],bed,.002)
    for lo,hi in ((0,4),(4,8),(8,13),(13,17),(17,22)):
        vv=[]; nf=hi-lo+1
        for j in range(lo,hi+1):
            i=j%n; a=angles[i]; shift=1 if j==lo else -1 if j==hi else 0
            for row,t in enumerate((0,.42,.77,1)):
                x,y,z=np.array(socket[i])*(1-t)+np.array(edge[i])*t
                d=shift*(.010+.007*math.cos(4*a+t*7)) + (.032*math.sin(a*5+1.4) if row==1 else -.019*math.sin(3*a) if row==2 else 0)
                x-=math.sin(a)*d; y+=math.cos(a)*d
                z+=.038*math.sin(math.pi*t)+.008*math.sin(i*4+t*6)*math.sin(math.pi*t)
                vv.append((x,y,z))
        # Positive top normal: outward radial direction crossed with increasing polar angle.
        cells=[(4*j+k,4*j+k+1,4*j+k+5,4*j+k+4) for j in range(nf-1) for k in range(3)]
        top=[f for a,b,d,e in cells for f in ((a,b,d),(a,d,e))]; L=len(vv)
        outline=[0,1,2,3]+[4*j+3 for j in range(1,nf)]+[4*(nf-1)+k for k in (2,1,0)]+[4*j for j in range(nf-2,0,-1)]
        below=[(x*.98,y*.98,.031) for x,y,z in vv]
        faces=top+[tuple(L+i for i in f[::-1]) for f in top]+[(L+i,L+j,j,i) for i,j in zip(outline,outline[1:]+outline[:1])]
        c.solid('BlightCrystal · five split rock shelves with open branching fissures',vv+below,faces,rock,.0025)
    # The main crystal is a split growth. Its internal seam opens toward the camera through the two lips.
    xy=((- .87,-.57),(.06,-.96),(.86,-.54),(.98,.28),(.29,.85),(-.13,.79),(-.77,.53),(-1,.05))
    stations=((-.095,.01,0,.076,.053),(-.080,.011,.229,.147,.097),(-.043,.026,.414,.166,.113),(.019,.041,.617,.147,.104),(.068,.058,.814,.126,.089),(.119,.077,.963,.086,.068),(.182,.082,1.094,.013,.015))
    seam=[]
    for ids,sign,side in (([1,5,6,7,0],-1,[dark,plum,dark,amethyst,plum]),([1,2,3,4,5],1,[amethyst,plum,dark,amethyst,dark])):
        rings=[]
        for j,(x,y,z,rx,ry) in enumerate(stations):
            row=[]
            for i in ids:
                dx,dy=xy[i]; wiggle=.018*math.sin(3.9*j) if i in (1,5) and 0<j<6 else 0
                dz=(.006 if i in (2,4) else -.004) if j==6 else (.025*math.sin(j*.8+i*1.6) if 0<j<6 and i not in (1,5) else 0)
                row.append((x+rx*dx+wiggle+(sign*.0085 if i in (1,5) else 0),y+ry*dy,z+dz))
            rings.append(row)
        water_loft('BlightCrystal · deeply embedded split primary facets',rings,plum,side,.0008)
        if sign==-1: seam=[(row[0][0]+.0085,row[0][1]+.005,row[0][2]) for row in rings]
    tube('BlightCrystal · thin vein recessed inside primary cleft',seam[1:],[.003,.0068,.0045,.0062,.0031,.0009],vein,6)
    for j in (2,4):
        a=Vector(seam[j]); b=Vector(seam[j+1]); d=(b-a)*.48
        tube('BlightCrystal · short internal mineral vein branches',[a,a+d*.48+Vector((.004,.007,.003)),a+d+Vector((.017,.012,0))],[.0024,.002,.0008],vein,5)
    for x,y,span,lean,height in ((.081,-.013,.076,.17,.536),(-.176,.029,.068,-.119,.444),(-.123,-.068,.042,-.059,.281)):
        rings=[]
        for z,scale,offset in ((.061,.42,0),(.205,1,.12),(height*.84,.73,.71),(height,.08,1)):
            rings.append([(x+lean*offset+span*scale*math.cos(i*math.tau/6+.26),y+.72*span*scale*math.sin(i*math.tau/6+.26),z+.009*scale*math.cos(2*i)) for i in range(6)])
        water_loft('BlightCrystal · smaller intergrown fractured splinters',rings,dark,[plum,amethyst,dark,amethyst,plum,amethyst],.0006)

def load_assets():
    descriptions=('Coopered oak; clear rainwater at half depth. Station 02.', 'Hewn stock trough, an open log feeder and a plum mineral tide mark. Station 02.', 'Veined amethyst splinters embedded in a fissured rock plinth. Station 05.', 'Willow supply creel with rolled linen and a herbal posy. Resource R1.', 'Canvas ration sack and leather flask. Link at the TOP suspension point. Resource R3.', 'Five separately movable meshes; all component origins at their own soles.')
    sources=[asset_collection(n,d) for n,d in zip(ASSETS,descriptions)]
    for src,build in zip(sources,(rain_barrel,blighted_trough,blight_crystal,supply_basket,travel_rations)):
        bake(src.name,build,src,src.name==ASSETS[4])
    kit=[]
    for name,build,xy in zip(PARTS,(handcart,split_firewood,grain_sacks,pine_crate,tin_lantern),[(-1.02,-.42),(.90,.65),(.03,.47),(1.45,-.38),(.50,-.72)]):
        obj=bake(name,build,sources[5]);obj.location=(*xy,0);kit.append(obj)
    p=np.concatenate([points(o.data)+o.location[:] for o in kit]);center=(p.min(0)+p.max(0))/2;center[2]=0
    for o in kit:o.location-=Vector(center)
    return sources


def preview_support(col,where):
    # A removable display peg bears on the inside crown of the loop, not through the canvas bag.
    p=Vector(where);c.box('Rack · oak rail',(0,.095,.105),(.17,.11,.27),'frame',.007)
    tube('Rack · oak peg',[(0,.110,-.018),(0,-.047,-.018)],.011,'wood',14)
    tube('Rack · iron keeper',[(0,-.047,-.018),(0,-.053,-.009)],.012,'iron',12)
    c.asset=col;c.datum=None;before=set(col.objects);c.finish_meshes();added=[o for o in col.objects if o not in before]
    for o in added:o.location+=p
    return added


def photograph(s,col,visible,cloud,others,offset,shape,filename,margin=.90,target=None,width=None):
    rot=(-Vector(offset)).to_track_quat('-Z','Y').to_matrix();q=cloud@np.asarray(rot);lo=q.min(0);hi=q.max(0)
    middle=rot@Vector((lo+hi)/2) if target is None else Vector(target)
    span=width if width is not None else max((hi-lo)[0],(hi-lo)[1]*shape[0]/shape[1])/margin
    mat=capture(s,col,visible[0],middle-visible[0].location,offset,span,(int(shape[0]*1.5),int(shape[1]*1.5)),filename,[o for o in others if o not in visible]);return mat,span


class Register(Sheet):
    def __init__(self,col,cam,num,title):
        self.col=col;self.cam=cam;self.g=cam.data.ortho_scale/1280
        self.dark=ink('Register · ink','23342f');self.cream=ink('Register · unbleached','efe8d6');self.dust=ink('Register · grey sage','bac3b2');self.accent=ink('Register · ochre','e9b47b')
        self.patch(0,0,1280,720,self.dark);self.patch(25,20,3,42,self.accent,1)
        self.text('B I R C H F O L D     /     F I E L D   A T L A S',41,28,12,self.dust);self.text(title,40,64,36,self.cream)
        self.text('MATERIAL CULTURE     /     OBJECT REGISTER',798,35,15,self.dust);self.text('EARLY AUTUMN     /     02 D',798,56,13,self.accent);self.text(num,1201,58,34,self.cream)
    def tile(self,x,y,w,h,photo,code,title):
        img,span=photo;self.patch(x,y,w,h,img,2,True);self.text(code,x,y+h+23,14,self.accent);self.text(title,x+32,y+h+23,19,self.cream)
        step=max(v for v in (.01,.02,.05,.1,.2,.5,1.) if v/span*w<67);bar=w*step/span
        self.patch(x+w-bar,y+h+29,bar,2,self.accent,2);self.text(f'{int(100*step)} cm',x+w,y+h+23,11,self.dust,'RIGHT')


def exhibits(scene,sources):
    col,ground=studio(scene,0);cove(ground);bs=ground.data.materials[0].node_tree.nodes['Principled BSDF']
    scene.eevee.taa_render_samples=64;scene.eevee.shadow_ray_count=4
    scene.world.node_tree.nodes['Background'].inputs['Strength'].default_value=.42;scene.view_settings.exposure=-.30
    bs.inputs['Base Color'].default_value=c.srgb('5c6259');bs.inputs['Emission Strength'].default_value=.035
    c.light(col,'Broad window · silver reflection','AREA',(1.3,3.5,5.7),(.81,.90,1.),470,4,(0,0,0))
    c.light(col,'Warm bounce · basket side','AREA',(-5,-5,4),(1.,.83,.64),220,5,(0,0,0))
    visible=[instance(col,src) for src in sources];ref=reference(col)
    xy=[(-1.41,-.06),(.54,.22),(4.5,.17),(-3.8,0),(-5.3,1.0),(0,-6.6),(2.65,-6.25)]
    # A narrow skylight reflection reveals the surface ripples without turning the clear water opaque.
    bx,by=xy[0];strip=c.light(col,'Eaves · strip of sky','AREA',(bx+.41,by+.67,2.78),(.84,.92,1.),14,.6,(bx,by,.48));strip.data.shape='RECTANGLE';strip.data.size=.70;strip.data.size_y=.095;strip.data.diffuse_factor=.06
    place(scene,[*visible,ref],xy);visible[4].location.z+=1.36;support=preview_support(col,visible[4].location);bpy.context.view_layer.update()
    def cloud(obj):
        if obj.instance_collection:return np.concatenate([points(o.data)+o.location[:]+obj.location[:] for o in obj.instance_collection.objects])
        return points(obj.data)+obj.location[:]
    # Detail cameras photograph untransformed mesh copies, not uniformly scaled product-shot substitutes.
    kit={o.name:o for o in sources[5].objects};details=[]
    for name in PARTS:
        o=kit[name];copy=c.studio_object('Detail · '+name,o.data,col);copy.location=(0,0,0);copy.hide_render=True;copy.hide_viewport=True;details.append(copy)
    all_items=[*visible,ref,*support,*details];thumbs=[]
    with tempfile.TemporaryDirectory(prefix='birchfold-prop-proof-') as td:
        def snap(tag,objects,shape,angle,*,exclude=(),margin=.92,target=None,width=None):
            include=[*objects,*exclude];arr=np.concatenate([cloud(o) for o in objects]);art=photograph(scene,col,include,arr,all_items,Vector(angle)*6,shape,Path(td)/(tag+'.exr'),margin,target,width);thumbs.append(art)
            return art
        snap('02-water-pair',visible[:2],(798,298),(-.26,-1,1.46),margin=.94)
        snap('05-splinter',[visible[2]],(409,298),(-.43,-1,.52),margin=.94)
        snap('R1-basket',[visible[3]],(358,222),(-.32,-1,.69))
        snap('R3-retained-rations',[visible[4]],(270,222),(-.28,-1,.16),exclude=support)
        # Isolate the left-hand break in the mineral ring, away from the projecting spout.
        mid=visible[1].location+Vector((-.66,-.44,.40))
        snap('02-mineral-line',[visible[1]],(334,222),(-.16,-1,1.83),target=mid,width=1.06)
        snap('reference',[ref],(192,222),(0,-1,.06))
        snap('clutter-suite',[visible[5],ref],(798,295),(-.26,-1,.46),margin=.94)
        detail_shapes=[(409,295)]+[(293,224)]*4
        for i,(o,shape) in enumerate(zip(details,detail_shapes)):
            for t in details:t.hide_render=True
            o.hide_render=False
            snap('detail-'+str(i),[o],shape,(-.33,-1,.47 if i!=4 else .27),margin=.93)
        water_close=snap('02-water-detail',[visible[0]],(166,112),(-.12,-.30,1.56),target=visible[0].location+Vector((0,-.023,.82)),width=.70)
    for t in details:bpy.data.objects.remove(t,do_unlink=True)
    for o in [*visible,ref,*support]:o.hide_render=False
    cams=[camera(col,v,0,8) for v in VIEWS]
    for i,cam in enumerate(cams):
        before=set(col.objects);cam.data.ortho_scale=12;sheet=Register(col,cam,f'0{i+1}',('Water, blight & provisions','The farmyard wall')[i])
        if i==0:
            tiles=[(26,89,798,298,'02','Clear rainwater  /  crusted log trough'),(845,89,409,298,'05','Rift splinter'),(26,440,358,222,'R1','Clean linen & herbs'),(401,440,270,222,'R3','Shepherd’s rations'),(688,440,334,222,'02','Mineral tide mark'),(1040,440,192,222,'M','1.75 m staff')]
        else:
            tiles=[(26,89,798,295,'01','Wall-foot grouping   /   common scale'),(845,89,409,295,'A','Handcart'),(26,437,293,224,'B','Split firewood'),(337,437,293,224,'C','Grain sacks'),(648,437,293,224,'D','Boarded crate'),(959,437,293,224,'E','Tin lantern')]
        for (x,y,w,h,k,name),m in zip(tiles,thumbs[i*6:i*6+6]):sheet.tile(x,y,w,h,m,k,name)
        if i==0:
            sheet.patch(38,101,168,135,sheet.dark,3);sheet.patch(39,102,166,112,water_close[0],4,True);sheet.text('02 A    /    SURFACE RIPPLE',44,229,12,sheet.cream)
        sheet.patch(26,422,1228,1,sheet.dust,1)
        for ob in set(col.objects)-before:
            for f in (1,2):
                ob.hide_render=ob.hide_viewport=(f!=i+1)
                for key in ('hide_render','hide_viewport'):ob.keyframe_insert(key,frame=f)
        scene.timeline_markers.new(cam.name,frame=i+1).camera=cam
    return cams


def build():
    bpy.ops.wm.read_factory_settings(use_empty=True);scene=bpy.context.scene;scene.unit_settings.system='METRIC';c.mats=c.materials();sources=load_assets();cams=exhibits(scene,sources)
    # Keep the editable sources accessible at their true pivots, without stacking them in one viewport.
    scene.name='Props · Field register';bpy.data.collections['Preview_Studio'].name='05_Lighting_Cam'
    work=bpy.data.scenes.new('Props · Originals');work.unit_settings.system='METRIC';folder=bpy.data.collections.new('04_Props');work.collection.children.link(folder)
    for src in sources:folder.children.link(src)
    window=bpy.context.window;window.scene=work
    for i,src in enumerate(sources):
        layer=work.view_layers.new(src.name) if i else work.view_layers[0];layer.name=src.name;window.view_layer=layer;layer.update()
        for child in layer.layer_collection.children[folder.name].children:child.exclude=child.collection!=src
    window.view_layer=work.view_layers[0];window.scene=scene
    r=scene.render;r.engine='BLENDER_EEVEE';r.resolution_x=1280;r.resolution_y=720;r.resolution_percentage=100;r.image_settings.file_format='PNG';r.image_settings.color_depth='8';scene.frame_end=2;scene.frame_set(1);scene.camera=cams[0]
    r.filepath='//../renders/stage_2/props/'+VIEWS[0]+'.png'
    for screen in bpy.data.screens:
        for a in screen.areas:
            if a.type=='VIEW_3D':
                v=a.spaces.active;v.region_3d.view_perspective='CAMERA';v.shading.color_type='MATERIAL';v.overlay.show_overlays=False;v.clip_end=350
    OUT.mkdir(parents=True,exist_ok=True);LIB.parent.mkdir(exist_ok=True);bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(LIB),compress=True)
    for i,cam in enumerate(cams,1):scene.frame_set(i);scene.camera=cam;r.filepath=str(OUT/(cam.name+'.png'));bpy.ops.render.render(write_still=True)


if __name__=='__main__':build()
