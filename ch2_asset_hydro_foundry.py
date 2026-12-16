"""WO-009 / East escarpment overshot wheel and working smithy."""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0,str(Path(__file__).resolve().parent))
from ch2_asset_craft import *
from ch2_asset_studio import Studio


def steam(s):
    cloud=Mesh('Heat_Plume_from_Quench_Bath',s.props)
    for x,y,rad,h in ((3.91,-3.27,.38,1.21),(4.05,-2.96,.29,.90),(3.55,-3.04,.35,1.04)):
        cloud.turned((x,y,.89),[(0,rad*.62),(h*.27,rad*.72),(h*.63,rad),(h,.09)],'water',16)
    ob=cloud.finish()
    mat=bpy.data.materials.new('MAT_BA_quench_vapour')
    mat.use_nodes=True
    tree=mat.node_tree
    n,link=tree.nodes.new,tree.links.new
    tree.nodes.remove(tree.nodes.get('Principled BSDF'))
    tex=n('ShaderNodeTexCoord')
    noise=n('ShaderNodeTexNoise')
    noise.inputs['Scale'].default_value=5.2
    noise.inputs['Detail'].default_value=3.4
    link(tex.outputs['Generated'],noise.inputs[0])
    wisps=n('ShaderNodeValToRGB')
    wisps.color_ramp.elements[0].position=.47
    wisps.color_ramp.elements[1].position=.69
    link(noise.outputs[0],wisps.inputs[0])
    xyz=n('ShaderNodeSeparateXYZ')
    link(tex.outputs['Generated'],xyz.inputs[0])
    falloff=n('ShaderNodeMapRange')
    falloff.inputs['To Min'].default_value=.48
    falloff.inputs['To Max'].default_value=0
    link(xyz.outputs['Z'],falloff.inputs['Value'])
    density=n('ShaderNodeMath')
    density.operation='MULTIPLY'
    link(falloff.outputs[0],density.inputs[0])
    link(wisps.outputs[0],density.inputs[1])
    volume=n('ShaderNodeVolumePrincipled')
    volume.inputs['Color'].default_value=(.79,.87,.89,1)
    link(density.outputs[0],volume.inputs['Density'])
    link(volume.outputs[0],tree.nodes.get('Material Output').inputs['Volume'])
    ob.data.materials[0]=mat


def build():
    s = Studio('hydro_foundry')
    masonry = Mesh('Forge_Platform_and_Hearth',s.arch)
    for i in range(9):
        dressed_wall(masonry,(-3.84,-1.36+i*.716),(3.84,-1.36+i*.716),0,1.04,.73,course=.35,block=1.02)
    for side in (-1,1):
        dressed_wall(masonry,(side*3.64,-1.46),(side*3.64,4.47),1.04,2.02,.36)
    dressed_wall(masonry,(-3.65,4.52),(3.65,4.52),1.04,3.2,.41)
    for x in (-2.56,-.86,1.07):
        dressed_wall(masonry,(x-.47,-1.46),(x+.47,-1.46),1.04,1.32,.40)
    for i in range(4):
        masonry.brick((2.70,-2.72+i*.27,.128+i*.125),(1.65,1.01-i*.17,.25+i*.25))
    masonry.finish()
    hall = Mesh('Hammer_Hall_Trusses_and_Slate',s.arch)
    for x in (-3.66,-1.90,0,1.88,3.66):
        for y in (-1.50,4.54):
            hall.box((x,y,3.34),(.28,.34,4.60),'oak')
            for sx in (-1,1):
                if abs(x+sx*.7)<3.8:
                    hall.beam((x,y,4.52),(x+sx*.68,y,5.45),.16,.19,'cut')
            hall.box((x,y,1.54),(.31,.37,.21),'iron')
    for x in (-3.65,3.65):
        for i in range(18):
            y=-1.43+i*.34
            hall.box((x,y,4.20),(.16,.325,2.27),'tar' if i%6==0 else 'oak')
        for y in (-1.5,.50,2.48,4.54):
            hall.box((x,y,3.66),(.34,.26,3.98),'cut')
        hall.beam((x,-1.63,5.5),(x,4.67,5.5),.35,.32,'oak')
    for y in (-1.50,.52,2.54,4.54):
        hall.beam((-3.75,y,5.54),(3.75,y,5.54),.33,.32,'tar')
        for side in (-1,1):
            hall.beam((side*3.66,y,5.61),(0,y,8.12),.26,.28,'oak')
            hall.beam((side*2.81,y,5.68),(0,y,7.19),.18,.19,'cut')
        hall.beam((0,y,5.58),(0,y,8.15),.24,.25,'oak')
    # Front gable boards stop at a real ventilation oculus.
    for side in (-1,1):
        for i in range(11):
            x=side*(.99+i*.243)
            h=max(.12,2.48*(1-abs(x)/3.80))
            hall.box((x,-1.46,5.61+h/2),(.231,.12,h),'tar')
    with hall.transform(move(0,1.52,0)):
        pitched_roof(hall,7.60,6.12,5.70,2.52,.27)
    for x in (-.90,.83):
        front_window(hall,x,-1.57,3.34,1.17,1.18)
    for j in range(8):
        z=2.38+j*.389
        spans=((-1.74,1.65),) if abs(z-3.34)>.84 else ((-1.74,-1.51),(-.30,.22),(1.44,1.65))
        for a,b in spans:
            hall.box(((a+b)/2,-1.48,z),(b-a,.17,.372),'oak')
    for x in (-1.54,-.22,1.50):
        hall.box((x,-1.63,3.20),(.17,.21,2.71),'tar')
    hall.finish()
    stack = Mesh('Corbelled_Furnace_Stack',s.arch)
    with stack.transform(move(2.78,3.18,0)):
        masonry_ring(stack,(0,0,0),1.07,.26,3.5,8,12,'basalt')
        for row in range(26):
            z = 3.47+row*.272
            r = .89-.011*row+(.108 if row in (0,1,10,11,22,24,25) else 0)
            with stack.transform(rot('Z',(row%2)*pi/12)):
                masonry_ring(stack,(0,0,z),r,.19,.27,1,12,'soot' if row>22 else 'brick')
        for z in (6.16,8.61,9.48):
            stack.hoop((0,0,z),.89-(z-3.47)*.042,.056,'iron',n=24)
        stack.turned((0,0,10.07),[(0,.51),(.018,.51)],'soot',24)
    stack.finish()
    vanes = Mesh('Overshot_Waterwheel_8m',s.arch)
    wc=(-2.57,-2.79,4.10)
    wheel(vanes,wc,4.0,'water')
    # Gauge the finished wheel at the paddle tips, including their bevels.
    radial_span=max(p[0] for p in vanes.verts)-min(p[0] for p in vanes.verts)
    factor=8.0/radial_span
    vanes.verts=[(wc[0]+(x-wc[0])*factor,y,wc[2]+(z-wc[2])*factor) for x,y,z in vanes.verts]
    vanes.finish()
    vanes=Mesh('Wheel_Axle_and_Bearing_Bents',s.arch)
    vanes.rod((-2.57,-4.10,4.1),(-2.57,.38,4.1),.256,'edge',24)
    for side in (-1,1):
        vanes.brick((-2.57+side*.91,-3.96,.27),(.89,.85,.54),'basalt')
        vanes.beam((-2.57+side*.91,-3.96,.5),(-2.57,-3.96,4.10),.28,.32,'oak')
    vanes.box((-2.57,-3.96,3.96),(1.02,.45,.30),'iron')
    vanes.finish()
    feed = Mesh('Head_Race_Trestles_and_Icicles',s.arch)
    a,b = Vector((-8.22,2.78,8.36)),Vector((-3.94,-2.80,7.99))
    track=(b-a).normalized()
    cross=Vector((-track.y,track.x,0)).normalized()
    for j in range(6):
        p,q=a.lerp(b,j/6),a.lerp(b,(j+1)/6)
        for k in range(5):
            off=cross*(k-2)*.21
            feed.beam(p+off,q+off,.22,.18,'tar')
        for side in (-1,1):
            off=cross*side*.56+Vector((0,0,.25))
            feed.beam(p+off,q+off,.13,.63,'oak')
            feed.beam(p+off+Vector((0,0,.31)),q+off+Vector((0,0,.31)),.15,.095,'cut')
        feed.beam(p-cross*.63,p+cross*.63,.13,.17,'iron')
    for t in (.05,.54,.90):
        p = a.lerp(b,t)
        for side in (-1,1):
            top=p+cross*side*.54
            foot=top+cross*side*.28
            feed.brick((foot.x,foot.y,.37),(.86,.83,.74),'stone')
            feed.beam((foot.x,foot.y,.62),top,.27,.32,'tar')
        for z in (2.15,5.18,7.48):
            v=Vector((p.x,p.y,z))
            feed.beam(v-cross*.68,v+cross*.68,.16,.19,'cut')
    for i in range(42):
        t=rng.uniform(.36,1)
        p=a.lerp(b,t)+cross*(.60 if i%2 else -.60)
        l=rng.uniform(.12,.77)
        feed.rod(p-Vector((0,0,l)),p,.009,'ice',7,rng.uniform(.035,.091))
    for i in range(19):
        angle=TAU*i/29+1.75
        x,z=wc[0]+3.73*cos(angle),wc[2]+3.73*sin(angle)
        feed.rod((x,-3.52,z-rng.uniform(.15,.43)),(x,-3.52,z),.008,'ice',7,.057)
    for i in range(22):
        a=2.21+i*.026
        cx,cz=wc[0]+3.75*cos(a),wc[2]+3.75*sin(a)
        length=.12+.52*(.5+.5*sin(i*1.7))
        feed.rod((cx,-3.624,cz-length),(cx,-3.62,cz+.02),.010,'ice',8,.065)
        if i%2==0:
            feed.rod((cx-.10,-3.625,cz-.14),(cx+.11,-3.625,cz+.14),.046,'ice',9,.053)
    feed.finish()
    util=Mesh('Quenching_Tank_Anvil_and_Lead_Mold',s.props)
    with util.transform(move(3.73,-3.15,0)):
        util.box((0,0,.27),(2.23,1.28,.54),'basalt')
        for side in (-1,1):
            util.box((0,side*.64,.73),(2.32,.14,.64),'rust')
            util.box((side*1.11,0,.73),(.15,1.29,.64),'iron')
            util.box((0,side*.65,1.04),(2.43,.18,.105),'edge')
            for x in (-.93,-.47,0,.47,.93):
                util.rod((x,side*.68,.79),(x,side*.74,.79),.045,'edge',8)
        util.box((0,0,.874),(2.07,1.11,.063),'water')
        for i in range(3):
            util.hoop((.34,-.05,.91),.11+i*.105,.012,'edge',stretch=.73)
        util.rod((.32,0,.88),(.71,.47,1.35),.055,'lava',10)
    anvil(util,(1.20,-3.75,0),1.37)
    for x in (1.89,2.43):
        util.brick((x,-1.44,1.40),(.49,.88,.36),'iron')
        util.box((x,-1.44,1.61),(.32,.69,.084),'soot')
    lamp(util,(1.80,-1.70,3.98),1.23)
    util.finish()
    steam(s)
    s.warm_pool((3.70,-3.14,1.25),110)
    s.warm_pool((1.90,-1.22,3.85),150)
    s.save_and_render(dict(en='The Water-Hammer Works',zh='东崖水力大锻坊',plate='03 / 05',
        eye='轮轴、锻台与淬火槽',detail='水斗铁箍与凝冰',note='东崖加工区  ·  水力锻压与铅匣铸造  /  POI 14'),
        math.radians(-67),((7.64,-15.55,1.70),(-.62,-1.23,3.92),31),
        ((-7.60,-8.19,6.63),(-5.51,-3.39,6.38),44))


if __name__ == '__main__':
    build()

