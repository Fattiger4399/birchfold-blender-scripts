"""WO-011. Location-indexed collection links, bridge civil works and story dressing."""
import sys
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
from asset_library_paths import library_paths
from ch2_03_terrain_shading import *
import ch2_asset_craft as craft
from mathutils import Matrix
from math import sin, cos, pi, tau
import random
rng=random.Random(1104)
SHOT_NAMES=['01_ch2_ortho_overview','02_ch2_canyon_185m_hero','03_ch2_west_town_dusk',
            '04_ch2_shaft03_pit_floor','05_ch2_foundry_and_furnace','06_ch2_poi18_final_vista']

def get_libraries():
    groups={}
    for path in sorted(library_paths('ch02')):
        with bpy.data.libraries.load(str(path),link=True,relative=True) as (src,dst):
            names=[path.stem] if path.stem!='ch2_town_kit' else [s for s in src.collections if s.startswith('BA_')]
            dst.collections=names
        groups.update({c.name:c for c in dst.collections})
    return groups

def subset(name,source,test):
    col=bpy.data.collections.new(name)
    col['source_collection']=source
    for item in source.all_objects:
        if test(item.name):col.objects.link(item)
    assert col.objects and all(o.library for o in col.objects)
    return col
def at(name,col,asset,position,rotation=0,scale=1):
    o=bpy.data.objects.new(name,None);col.objects.link(o)
    o.instance_type='COLLECTION';o.instance_collection=asset
    o.location=position;o.rotation_euler.z=math.radians(rotation)
    o.scale=(scale,)*3
    o.empty_display_size=.5
    return o
def light(rig,name,pos,color,energy,radius,kind='POINT',target=None):
    d=bpy.data.lights.new(name,kind);d.energy=energy;d.color=color
    if kind=='POINT':d.shadow_soft_size=radius
    if kind=='AREA':d.shape='DISK';d.size=radius
    o=bpy.data.objects.new(name,d);rig.objects.link(o);o.location=pos
    if target is not None:o.rotation_euler=(Vector(target)-Vector(pos)).to_track_quat('-Z','Y').to_euler()
    return o
def cord(name,pts,r,coll,mat):
    curve=bpy.data.curves.new(name,'CURVE');curve.dimensions='3D';curve.resolution_u=1
    curve.bevel_depth=r;curve.bevel_resolution=2;curve.resolution_v=1
    center=Vector(((min(p[0] for p in pts)+max(p[0] for p in pts))*.5,(min(p[1] for p in pts)+max(p[1] for p in pts))*.5,min(p[2] for p in pts)))
    s=curve.splines.new('POLY');s.points.add(len(pts)-1)
    for k,p in zip(s.points,pts):k.co=(*(Vector(p)-center),1)
    o=bpy.data.objects.new(name,curve);coll.objects.link(o);o.location=center;curve.materials.append(mat)
    return o
def buildings(cols,gr,libs):
    _,arch,_,props,rig=cols
    foundry=libs['ch2_hydro_foundry']
    hall=subset('Industrial kit | forge hall',foundry,lambda n:any(v in n for v in ('Platform','Hall','Stack','Tank')))
    belfry=subset('Watch station | bell tower',libs['BA_Chapel'],lambda n:'Belfry' in n or 'Nave' in n)
    for kit in (hall,belfry):
        bounds=[]
        for part in kit.objects:
            co=np.empty(len(part.data.vertices)*3,np.float32)
            part.data.vertices.foreach_get('co',co)
            co=co.reshape(-1,3)+np.array(part.location)
            bounds.extend((co.min(axis=0),co.max(axis=0)))
        bounds=np.array(bounds)
        center=(bounds.min(axis=0)+bounds.max(axis=0))/2
        center[2]=bounds[:,2].min()
        kit.instance_offset=center
    result={}
    for b in places['buildings']:
        k=b['id'];kind=b['type'];x,y=b['blender_xy'];scale=b['scale'];z=gr(x,y)
        if kind=='house':
            ix=int(k.split('_')[1]);group=libs['BA_'+('Hewer','Washer','Foreman')[(ix-1)%3]]
            if k=='house_03':group=libs['BA_Inn']
            if k=='house_12':group=libs['BA_Foreman']
        elif kind=='chapel':group=libs['BA_Chapel'] if k=='chapel_25' else belfry
        elif kind=='minehead':
            group=libs['BA_Cliff_Winch'] if k=='minehead_26' else libs['ch2_mine_headframe']
        elif kind=='furnace':group=libs['ch2_main_furnace'];scale=1
        else:group=foundry if k in ('foundry_35','forge_watermill_04') else hall
        if k=='foundry_35':scale=1 # The surveyed landmark has an eight-metre wheel.
        ob=at(k,arch,group,(x,y,z-.12),b['rotation_deg'],scale)
        ob['building_id']=k;ob['survey_ground_z']=z;ob['embed_m']=.12
        result[k]=ob
        bpy.context.view_layer.update()
        if kind=='house' or k=='chapel_25':
            # Position the pool on the exterior, in front of the porch glazing.
            local=Vector((1.35,-3.2 if k!='house_03' else -4.0,2.0))
            light(rig,k+' | window pool',ob.matrix_world@local,(1,.40,.105),98*scale,1.2)
        if kind in ('foundry','watermill'):
            pos=ob.matrix_world@Vector((2.5,-4.5,2))
            light(rig,k+' | hearth pool',pos,(1,.165,.026),830,1.15)
    # Bronze hung sign and assay balance distinguish the two civic addresses.
    for k,sgn in [('house_03','Coal-ash posting inn'),('house_12','Assay of lead')]:
        o=result[k];m=craft.Mesh(sgn,props)
        with m.transform(o.matrix_world):
            m.beam((2.7,-2.8,3.5),(2.7,-5.5,3.5),.19,.19,'oak')
            if k=='house_03':
                for y in (-3.9,-5.0):m.chain((2.7,y,3.5),(2.7,y,2.9),.10,'bronze')
                m.box((2.7,-4.45,2.5),(.14,1.75,.89),'red')
                m.hoop((2.62,-4.45,2.52),.3,.045,'bronze',craft.rot('Y',pi/2))
            else:
                m.turned((0,-4.6,0),[(0,1),(.32,1),(.5,.74)],'stone')
                m.rod((0,-4.6,.49),(0,-4.6,2.2),.105,'bronze')
                m.beam((-1,-4.6,1.96),(1,-4.6,1.96),.085,.085,'bronze')
                for x in (-.82,.82):
                    m.chain((x,-4.6,1.93),(x,-4.6,1.32),.075,'bronze')
                    m.turned((x,-4.6,1.20),[(0,.12),(.11,.39),(.15,.40)],'bronze')
        m.finish()
    light(rig,'Posting inn | sign lantern',result['house_03'].matrix_world@Vector((2.7,-5.0,3.15)),(1,.40,.08),190,.5)
    return result

def bridge(cols,gr,libs):
    arch=cols[1];src=libs['ch2_broken_bridge']
    # Preserve original linked stones/cart at the two breach edges, supported
    # by full-height piers. The surveyed bank-to-bank gap is much wider than the kit.
    w,e=np.asarray(sites['06']),np.asarray(sites['12'])
    axis=(e-w)/np.linalg.norm(e-w);side=np.array([-axis[1],axis[0]])
    tips=[np.asarray(routes['bridge_stubs'][0][1]),np.asarray(routes['bridge_stubs'][1][0])]
    floor=gr(*np.mean(tips,axis=0));deck=floor+45
    for i,(bank,tip) in enumerate(zip((w,e),tips)):
        bankname=('West','East')[i]
        module=subset(bankname+' | linked fractured bridge end',src,
                      lambda n:n.startswith('SM_'+bankname) or (i==0 and 'C2_04' in n))
        inward=axis*(1 if i==0 else -1)
        center=tip+inward*2.7
        ob=at(bankname+' | fractured arch and cart',arch,module,(*center,deck-6.02),math.degrees(math.atan2(axis[1],axis[0])))
        ob['bridge_floor_xy']=list(np.mean(tips,axis=0));ob['walk_surface_offset']=6.02
        start=bank;end=center-inward*8.45
        L=np.linalg.norm(end-start);along=(end-start)/L;bays=5;span=L/bays
        z0=gr(*bank)+.30
        def ztop(s):return z0+(deck-z0)*s/L
        def pt(s,n,z):
            a=start+s*along+n*side
            return (*a,z)
        m=craft.Mesh(bankname+' coal-road viaduct',arch)
        for j in range(bays+1):
            s=j*span;base=gr(*pt(s,0,0)[:2])-.12;h=ztop(s)
            if h>base+.8:
                m.turned(pt(s,0,base),[(0,2.85),(.55,2.85),(h-base-.65,2.16),(h-base-.18,2.37)],'basalt',8)
                for z in np.arange(base+1.3,h-.6,2.3):
                    m.turned(pt(s,0,z),[(0,2.43),(.24,2.41)],'stone',8)
        for j in range(bays):
            for a in range(19):
                t0,t1=a/19,(a+1)/19
                def sec(t,k,depth):
                    s=(j+t)*span
                    dz=1.85+5.4*(1-math.sqrt(max(0,1-(2*t-1)**2)))
                    return pt(s,k,ztop(s)-(dz if depth else .30))
                ring0=[sec(t0,-2.22,True),sec(t0,2.22,True),sec(t0,2.22,False),sec(t0,-2.22,False)]
                ring1=[sec(t1,-2.22,True),sec(t1,2.22,True),sec(t1,2.22,False),sec(t1,-2.22,False)]
                m.loft([ring0,ring1],'basalt' if a%4 else 'stone')
            for j2 in range(7):
                s=(j+(j2+.5)/7)*span
                mat='slate' if j2%4 else 'stone'
                m.box(pt(s,0,ztop(s)-.16),(span/7+.03,4.8,.34),mat,.06,craft.rot('Z',math.atan2(along[1],along[0])))
                for n in (-2.18,2.18):
                    m.brick(pt(s,n,ztop(s)+.28),(span/7-.045,.46,.56),'stone',craft.rot('Z',math.atan2(along[1],along[0])))
        m.finish()

def cables(cols,gr,build):
    arch,props=cols[1],cols[3]
    tower=build['minehead_26']
    start=Vector((tower.location.x,tower.location.y,tower.location.z+5.7))
    for i,(_,xy) in enumerate(routes['cables']):
        x,y=xy;base=gr(x,y)-.12;top=Vector((x,y,base+8.4))
        frame=craft.Mesh('Haulage terminal '+('north','slag')[i],arch)
        for d in (-1,1):
            frame.brick((x+d*1.55,y,base+.32),(.94,1.45,.64),'stone')
            frame.beam((x+d*1.55,y,base+.5),(x+d*.96,y,top.z),.34,.45,'oak')
            frame.beam((x+d*1.42,y,base+1),(x-d*.97,y,top.z-.45),.19,.20,'rust')
        frame.rod((x-1.44,y,top.z),(x+1.44,y,top.z),.44,'iron');frame.finish()
        length=(top-start).xy.length;a=length*(1.80 if i==0 else 1.55)
        def catenary(t):
            p=start.lerp(top,t)
            p.z+=a*(math.cosh((t-.5)*length/a)-math.cosh(.5*length/a))
            return p
        for lane in (-.48,.48):
            pts=[catenary(t)+Vector((0,lane,0)) for t in np.linspace(0,1,97)]
            obj=cord('Haulage %d | cable %+.2f'%(i+1,lane),pts,.105,arch,craft.material('iron'));obj['catenary_m']=a
        for j,t in enumerate((.23,.58,.84)):
            p=catenary(t)
            m=craft.Mesh('Suspended coal tub %d-%d'%(i+1,j+1),props)
            with m.transform(craft.move(*p)):
                for dx in (-.85,.85):
                    m.rod((dx,0,-2),(0,0,-.14),.065,'iron')
                m.turned((0,0,-3.25),[(0,.71),(.14,.77),(1.23,1.22),(1.36,1.24)],'rust',10,Matrix.Diagonal((1.25,.80,1,1)))
                m.turned((0,0,-2),[(0,1.14),(.20,.72),(.39,.16)],'soot',9)
                m.rod((0,-.60,0),(0,.60,0),.26,'iron')
            m.finish()

def story(cols,gr):
    props,rig=cols[3],cols[4]
    for i in range(13):
        cx,cy=sites['10'];x=cx+(i-6)*1.42;y=cy+1.2*cos((i-6)*.35);z=gr(x,y)
        m=craft.Mesh('Memorial | copper lamp %02d'%(i+1),props)
        with m.transform(craft.move(x,y,z-.10)):
            m.brick((0,0,.22),(.77,.74,.44),'basalt')
            m.turned((0,0,.37),[(0,.22),(.26,.18),(.72,.12),(.78,.24)],'bronze',12)
            craft.lamp(m,(0,0,1.14),1.35)
        ob=m.finish();ob['memorial_index']=i+1
        light(rig,'Memorial wick %02d'%(i+1),(x,y,z+1.54),(1,.063,.018),32,.17)
    cx,cy=sites['16']
    for side in (-1,1):
        last=None
        for i in range(6):
            x=cx+side*4.2;y=cy+(i-2.5)*3.25;z=gr(x,y)
            m=craft.Mesh('Court | heated anvil %d %d'%(side,i),props)
            with m.transform(craft.move(x,y,z-.12)):
                craft.anvil(m,(0,0,0),1.56)
                m.box((0,0,1.72),(1.85,.85,.13),'lava',.065)
                m.turned((side*1.28,0,0),[(0,.50),(.28,.50),(.52,.31),(1.99,.26),(2.18,.37),(2.32,.22)],'basalt',8)
                m.hoop((side*1.28,0,1.86),.293,.060,'rust')
            p=Vector((x+side*1.28,y,z+1.74))
            if last:
                mid=last.lerp(p,.5)-Vector((0,0,.50))
                m.chain(last,mid,.19);m.chain(mid,p,.19)
            last=p
            m.finish()
            light(rig,'Court glow %d %d'%(side,i),(x,y,z+2.0),(1,.061,.01),110,.55)
    # Raised washery sluices and the inclined ore tram.
    x,y=sites['13'];m=craft.Mesh('Washery | elevated flumes',props)
    for dx in (-2.1,2.1):
        for j in range(5):
            yy=y-13+j*4;z=gr(x+dx,yy)
            m.beam((x+dx,yy,z-.12),(x+dx,yy,z+2+.65*j),.35,.33,'oak')
            if j:
                p=(x+dx,yy,z+2+.65*j);m.beam(q,p,1.16,.20,'cut')
                for off in (-.56,.56):
                    m.beam((q[0]+off,q[1],q[2]+.17),(p[0]+off,p[1],p[2]+.17),.12,.38,'oak')
            q=(x+dx,yy,z+2+.65*j)
    m.finish()
    track=samples([sites['11'],sites['13']],1.45);m=craft.Mesh('Incline | tram sleepers and rails',props)
    axis=np.asarray(track[-1])-track[0];angle=math.atan2(axis[1],axis[0]);side=np.array([-sin(angle),cos(angle)])
    for k,p in enumerate(track):
        x,y=p;z=gr(x,y)
        m.box((x,y,z+.10),(.30,2.2,.24),'tar',.025,craft.rot('Z',angle))
        if k:
            for s in (-.72,.72):
                a=track[k-1]+s*side;b=p+s*side
                m.beam((*a,gr(*a)+.31),(*b,gr(*b)+.31),.092,.13,'edge')
    m.finish()
    # Dressed steps follow the steep reaches of the authored low road.
    m=craft.Mesh('West ascent | frost-darkened setts',props)
    for i,p in enumerate(samples(roads[0],1.8)[1:-1]):
        if i%2:continue
        x,y=p
        if 1<x<355 and 1<y<648:
            prev=roads[0][min(range(len(roads[0])),key=lambda j:np.linalg.norm(np.array(roads[0][j])-p))]
            dv=p-prev
            if np.linalg.norm(dv)<.03:continue
            dv=dv/np.linalg.norm(dv);z=gr(x,y)
            if abs(gr(*(p+dv)) - gr(*(p-dv)))>.42:
                m.brick((x,y,z+.065),(.64,2.9,.20),'slate',craft.rot('Z',math.atan2(dv[1],dv[0])))
    if m.verts:m.finish()

def camera(rig,name,eye,target,lens,ortho=0):
    d=bpy.data.cameras.new(name);o=bpy.data.objects.new(name,d);rig.objects.link(o)
    o.location=eye;o.rotation_euler=(Vector(target)-Vector(eye)).to_track_quat('-Z','Y').to_euler()
    d.lens=lens;d.clip_start=.08;d.clip_end=5500
    if ortho:d.type='ORTHO';d.ortho_scale=ortho;o.rotation_euler=(0,0,0)
    return o

def cameras(cols,gr):
    rig=cols[4]
    return [
        camera(rig,SHOT_NAMES[0],(500,325,1250),(500,325,0),40,1190),
        camera(rig,SHOT_NAMES[1],(400,12,gr(400,12)+18),(553,339,57),23),
        camera(rig,SHOT_NAMES[2],(244,228,gr(244,228)+1.70),(278,241.5,78.9),25),
        camera(rig,SHOT_NAMES[3],(480.5,314.5,gr(480.5,314.5)+4.2),(530,316,29.6),21),
        camera(rig,SHOT_NAMES[4],(867,198,gr(867,198)+3.8),(864.8,238,129.9),22.5),
        camera(rig,SHOT_NAMES[5],(534,559,gr(534,559)+8.4),(515,228,60),15)]

def sky_light(scene,cols):
    world=bpy.data.worlds.new('Coal snow | twilight after sundown')
    scene.world=world;world.use_nodes=True
    nt=world.node_tree;n=nt.nodes.new;link=nt.links.new
    tc=n('ShaderNodeTexCoord');sep=n('ShaderNodeSeparateXYZ');link(tc.outputs['Normal'],sep.inputs[0])
    elev=n('ShaderNodeMath');elev.operation='ABSOLUTE';link(sep.outputs[2],elev.inputs[0])
    r=n('ShaderNodeValToRGB')
    for i,(v,color) in enumerate([(0,(.64,.403,.338)),(.16,(.194,.261,.35)),(.52,(.055,.102,.172)),(1,(.029,.056,.104))]):
        e=r.color_ramp.elements[i] if i<2 else r.color_ramp.elements.new(v);e.position=v;e.color=(*color,1)
    link(elev.outputs[0],r.inputs[0])
    noise=n('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=5;noise.inputs['Detail'].default_value=5
    vec=n('ShaderNodeVectorMath');vec.operation='MULTIPLY';vec.inputs[1].default_value=(.85,1.6,7)
    link(tc.outputs['Normal'],vec.inputs[0]);link(vec.outputs[0],noise.inputs['Vector'])
    mix=n('ShaderNodeMixRGB');mix.blend_type='MULTIPLY';mix.inputs[0].default_value=.55
    link(noise.outputs[0],mix.inputs[2]);link(r.outputs[0],mix.inputs[1]);bg=nt.nodes['Background'];link(mix.outputs[0],bg.inputs[0]);bg.inputs[1].default_value=.74
    d=bpy.data.lights.new('Glacial dusk | grazing cyan','SUN');d.energy=1.48;d.color=(.60,.81,1);d.angle=.10
    o=bpy.data.objects.new(d.name,d);cols[4].objects.link(o)
    o.rotation_euler=Vector((.82,.44,-.58)).to_track_quat('-Z','Y').to_euler()
    scene.view_settings.view_transform='AgX'
    scene.render.image_settings.file_format='PNG'
    scene.render.image_settings.color_mode='RGB'
    scene.render.resolution_x=1280;scene.render.resolution_y=720;scene.render.resolution_percentage=100

def preview(scene,camera,name):
    scene.camera=camera;scene.render.engine='BLENDER_EEVEE';scene.eevee.taa_render_samples=8
    path=VERIFY/(name+'.png');scene.render.filepath=str(path);bpy.ops.render.render(write_still=True)
def assemble(previews=True):
    scene,cols,land=terrain_scene()
    report=inspect_terrain(land)
    gr=Ground(land);channel(cols[0],gr)
    cams=cameras(cols,gr);sky_light(scene,cols)
    if previews:preview(scene,cams[1],'stage3_terrain')
    libs=get_libraries();build=buildings(cols,gr,libs)
    bridge(cols,gr,libs);cables(cols,gr,build);story(cols,gr)
    if previews:
        preview(scene,cams[2],'stage4_linked_town')
        forge=Vector(build['furnace_42'].location)
        detail=camera(cols[4],'Stage 4 | black anvil court',forge+Vector((9,-14,4)),forge+Vector((0,0,4.8)),30)
        preview(scene,detail,'stage4_furnace_detail')
        scene.camera=cams[0]
        data=detail.data;bpy.data.objects.remove(detail,do_unlink=True);bpy.data.cameras.remove(data)
    report['building_links']=len(build)
    (VERIFY/'assembly.json').write_text(json.dumps(report,indent=2),'utf8')
    return scene,cols,land,gr,cams,build

if __name__=='__main__':
    scene,_,_,gr,_,_=assemble()
    gr.close();bpy.ops.wm.save_as_mainfile(filepath=str(MASTER),compress=True)
