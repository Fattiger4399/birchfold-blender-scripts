"""Build the final master, optionally proof cameras, render six Cycles plates."""
import sys
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
from ch2_04_assemble_master import *
from ch2_05_winter_scatter import scatter
from mathutils import noise as relief_noise
from datetime import datetime, timezone
import hashlib
import time

def backdrop(coll,gr):
    """A continuous peripheral apron with three irregular ridges beyond the playable map."""
    g=Graph('BA | distant alpine ridges')
    xyz=g.node('ShaderNodeSeparateXYZ');g.plug(xyz.inputs[0],g.node('ShaderNodeNewGeometry').outputs['Normal'])
    patches=g.noise(.022,4)
    cover=g.mask(g.math('ADD',xyz.outputs['Z'],g.math('MULTIPLY',g.math('SUBTRACT',patches,.5),.83)),.63,.96)
    stone=g.ramp(patches,[(.18,(.075,.100,.135)),(.78,(.197,.23,.263))])
    ice=g.ramp(patches,[(.20,(.24,.30,.35)),(.78,(.57,.66,.70))])
    g.bsdf(Base_Color=g.mix(cover,stone,ice),Roughness=.84)
    g.bump(g.noise(.084,4),1.4,.29)
    edge=[]
    for a,b,n in [((.01,.01),(999.99,.01),310),((999.99,.01),(999.99,649.99),201),
                  ((999.99,649.99),(.01,649.99),310),((.01,649.99),(.01,.01),201)]:
        edge.extend(np.linspace(a,b,n,endpoint=False))
    pts=[];faces=[];nn=len(edge)
    h=[gr(*p) for p in edge]
    for j,d in enumerate(np.r_[0,np.geomspace(4,2400,159)]):
        for i,((x,y),base) in enumerate(zip(edge,h)):
            # Rectangular concentric rings share their entire inner edge with the survey.
            xx=x+(x-500)*d/500;yy=y+(y-325)*d/500
            theta=math.atan2(yy-325,xx-500)
            p=Vector((xx*.0042,yy*.0042,1.37))
            fb=relief_noise.fractal(p,1.05,2.1,4)
            teeth=relief_noise.ridged_multi_fractal(p*1.46,1.0,2.23,4,1,1.51)
            peak=0.
            for radius,width,amp,freq,phase in [(309,153,120,7,.45),(688,211,196,6,1.55),(1370,304,310,9,.71)]:
                axis=radius+55*sin(3*theta+phase)+27*cos(9*theta+phase)
                peak+=amp*math.exp(-((d-axis)/width)**2)*(.76+.24*sin(freq*theta+phase)+.24*teeth+.33*fb)
            blend=1-math.exp(-d/110)
            zz=base+blend*(peak+fb*38+22*sin(theta*5)-16)
            pts.append((xx,yy,zz))
            if j:faces.append(((j-1)*nn+i,j*nn+i,j*nn+(i+1)%nn,(j-1)*nn+(i+1)%nn))
    ob=mesh_obj('Beyond the survey | glaciated rim',pts,faces,coll,g.mat)
    ob.data.polygons.foreach_set('use_smooth',np.ones(len(ob.data.polygons),dtype=bool))
    return ob

def atmosphere(scene,coll):
    # A bounded world-space volume keeps the exterior sky visible at infinity.
    g=Graph('BA | suspended coal snow, atmospheric extinction')
    g.tree.nodes.remove(g.bs);vol=g.node('ShaderNodeVolumeScatter')
    vol.inputs['Density'].default_value=.00055;vol.inputs['Color'].default_value=(.66,.77,.88,1)
    vol.inputs['Anisotropy'].default_value=.28
    g.tree.links.new(vol.outputs[0],g.tree.nodes.get('Material Output').inputs['Volume'])
    # Simple outward-facing boundary independent of the surface crafting kit.
    pts=[(x,y,z) for z in (-30,360) for y in (-880,1780) for x in (-950,1950)]
    f=[(0,2,3,1),(4,5,7,6),(0,1,5,4),(2,6,7,3),(0,4,6,2),(1,3,7,5)]
    ob=mesh_obj('Atmosphere | valley snow haze',pts,f,coll,g.mat);ob.display_type='WIRE'
    return ob

def plume(coll,base,h,width,ember=False):
    """Noise-modulated volume inside wind-sheared stack exhaust."""
    x,y,z=base;matname='BA | '+('incandescent stack exhaust' if ember else 'woodsmoke')
    mat=bpy.data.materials.get(matname)
    if mat is None:
        g=Graph(matname);g.tree.nodes.remove(g.bs)
        vol=g.node('ShaderNodeVolumePrincipled');gen=g.node('ShaderNodeTexCoord').outputs['Generated']
        xyz=g.node('ShaderNodeSeparateXYZ');g.plug(xyz.inputs[0],gen)
        n=g.noise(4.6,4,vec=gen,dist=.72)
        density=g.math('MULTIPLY',g.mask(n,.37,.73),g.mask(xyz.outputs['Z'],.45,1,True))
        g.plug(vol.inputs['Density'],g.math('MULTIPLY',density,.24 if ember else .15))
        vol.inputs['Color'].default_value=(.235,.208,.196,1) if ember else (.48,.54,.59,1)
        if ember:
            strength=g.math('MULTIPLY',density,g.mask(xyz.outputs['Z'],.03,.52,True))
            g.plug(vol.inputs['Emission Strength'],g.math('MULTIPLY',strength,1.66))
            vol.inputs['Emission Color'].default_value=(1,.092,.013,1)
        g.tree.links.new(vol.outputs['Volume'],g.tree.nodes.get('Material Output').inputs['Volume']);mat=g.mat
    rings=24;sides=18;pts=[];faces=[]
    for j in range(rings):
        t=j/(rings-1);r=width*(.18+1.1*t**.70)*(.88+.13*cos(t*17))
        for k in range(sides):
            a=tau*k/sides;rr=r*(1+.19*sin(3*a+14*t)+.12*cos(5*a-11*t))
            pts.append((x+h*(.36*t*t+.06*sin(t*9)*t)+rr*cos(a),y+h*.06*t+rr*sin(a),z+h*t))
            if j:
                b=(j-1)*sides;u=j*sides;l=(k+1)%sides
                faces.append((b+k,b+l,u+l,u+k))
    faces.extend([tuple(reversed(range(sides))),tuple(range((rings-1)*sides,rings*sides))])
    ob=mesh_obj('Black stack | luminous exhaust' if ember else 'Drifting stack steam',pts,faces,coll,mat)
    ob.display_type='WIRE'
    return ob

def heat_and_dressing(cols,gr,build):
    _,_,_,props,rig=cols
    f=build['furnace_42'];p=Vector(f.location)
    plume(props,p+Vector((0,1.45,9.7)),39,8.4,True)
    for i,(offset,power,r) in enumerate([((0,1,10.45),18800,2.1),((.4,-5,1.85),6600,1.4),((1,-3,14.5),14500,3.0)]):
        light(rig,'Furnace | incandescent bounce %d'%i,p+Vector(offset),(1,.082,.012),power,r)
    light(rig,'Furnace | red reflected escarpment',p+Vector((0,-10,14)),(1,.107,.018),96000,11,'AREA',p+Vector((2,-29,-3)))
    for i,key in enumerate(['foundry_35','forge_watermill_04','foundry_41','house_03','house_12','house_04','house_19']):
        ob=build[key];works='foundry' in key or 'watermill' in key
        group=ob.instance_collection
        stack=next((o for o in group.all_objects if 'Stack' in o.name or 'Chimney' in o.name),None)
        bb=[ob.matrix_world@(Vector(v)+stack.location) for v in stack.bound_box] if stack else []
        if bb:
            point=Vector(((min(v.x for v in bb)+max(v.x for v in bb))/2,(min(v.y for v in bb)+max(v.y for v in bb))/2,max(v.z for v in bb)))
        else:point=ob.matrix_world@Vector((.9,.6,6.4))
        plume(props,point,13 if works else 7,2.5 if works else 1.38,False)
    # Sparks follow the updraught. Low-poly emissive flecks remain individually editable as one mesh.
    m=craft.Mesh('Crown of sparks',props)
    for i in range(240):
        t=rng.random()**1.5;ang=rng.random()*tau;r=(.5+rng.random()*3.4)*(.5+t)
        x=p.x+8*t*t+r*cos(ang);y=p.y+1.4+r*sin(ang);z=p.z+9.7+t*29
        m.rod((x,y,z),(x+.045,y,z+rng.uniform(.07,.35)),rng.uniform(.022,.067),'lava',4,.012)
    m.finish()
    for i,(x,y) in enumerate(samples(slag[0],10)[::2]):
        z=gr(x,y)
        light(rig,'Tapping run | reflected fire %02d'%i,(x,y,z+1.04),(1,.065,.012),680,.95)
    # Short track and hand tools bring human scale into the foreground of the shaft view.
    shaft=build['minehead_27'];x,y,_=shaft.location
    m=craft.Mesh('Shaft III | siding and loaded ore tubs',props)
    for i in range(18):
        xx=x-5-.42*i;yy=y-3.8-.78*i;z=gr(xx,yy)
        m.box((xx,yy,z+.065),(2.16,.21,.20),'tar',.026,craft.rot('Z',-.49))
        if i:
            for s in (-.66,.66):
                m.beam((last[0]+s,last[1]-.53*s,last[2]+.20),(xx+s,yy-.53*s,z+.20),.071,.105,'edge')
        last=(xx,yy,z)
    for i in (3,8,15):
        xx=x-5-.42*i;yy=y-3.8-.78*i;craft.cart(m,(xx,yy,gr(xx,yy)+.21),.10,-.49)
    m.finish()
    # Low snow-lined enclosure and split firewood outside the inn.
    for k in ('house_03','house_06','house_12','house_16','house_20'):
        ob=build[k];x,y,_=ob.location;m=craft.Mesh('Yard | '+k,props)
        for j in range(8):
            xx,yy=x+5+.46*j,y+3-.04*j;z=gr(xx,yy)
            m.rod((xx,yy,z+.16),(xx+.02,yy+1.56,z+.19),.20,'cut',9)
        prev=None
        for j in range(5):
            xx,yy=x-5.1,y+4.5+j*1.9;z=gr(xx,yy)
            m.box((xx,yy,z+.65),(.22,.22,1.5),'oak')
            if prev:
                for ht in (.49,1.03):m.beam((prev[0],prev[1],prev[2]+ht),(xx,yy,z+ht),.14,.13,'tar')
                m.beam((prev[0],prev[1],prev[2]+1.12),(xx,yy,z+1.12),.16,.045,'snow')
            prev=xx,yy,z
        m.finish()
    for k in ('minehead_27','foundry_35'):
        ob=build[k]
        pos=ob.matrix_world@Vector((1.6,-3,2.7))
        light(rig,k+' | work lamp',pos,(1,.44,.12),250,.37)
        if k=='foundry_35':
            point=ob.matrix_world@Vector((3.9,-3.2,1.4));plume(props,point,5.1,1.34)
    for k in ('foundry_35','furnace_42'):
        ob=build[k];pos=ob.matrix_world@Vector((-4,-7,5))
        light(rig,k+' | furnace mouth',pos,(1,.25,.06),640 if k=='foundry_35' else 3600,4.0,'AREA',ob.location+Vector((0,0,3)))
    works=build['foundry_35']
    light(rig,'Blue ice | wheel rim',works.matrix_world@Vector((-8,-4.5,8)),(.56,.79,1),1000,5,
          'AREA',works.matrix_world@Vector((-2,-2,4)))

def cycles(scene):
    scene.render.engine='CYCLES'
    pref=bpy.context.preferences.addons['cycles'].preferences
    device='CPU';devices=[]
    for backend in ('OPTIX','CUDA'):
        try:
            pref.compute_device_type=backend;pref.refresh_devices()
            found=[d for d in pref.devices if d.type==backend]
            if found:
                for d in pref.devices:d.use=d.type==backend
                devices=[d.name for d in found];device=backend;break
        except (RuntimeError,TypeError):pass
    scene.cycles.device='CPU' if device=='CPU' else 'GPU'
    scene.cycles.samples=96;scene.cycles.use_denoising=True;scene.cycles.adaptive_threshold=.032
    scene.cycles.max_bounces=6;scene.cycles.volume_bounces=1;scene.cycles.transparent_max_bounces=4
    scene.cycles.sample_clamp_indirect=4
    return device,devices

def grade(scene):
    nt=bpy.data.node_groups.new('Blackanvil | optical halation','CompositorNodeTree')
    scene.compositing_node_group=nt
    nt.interface.new_socket(name='Image',in_out='OUTPUT',socket_type='NodeSocketColor')
    render=nt.nodes.new('CompositorNodeRLayers');glow=nt.nodes.new('CompositorNodeGlare')
    glow.inputs['Type'].default_value='Fog Glow';glow.inputs['Quality'].default_value='Medium'
    for n,v in [('Threshold',1.55),('Strength',.22),('Size',.41)]:
        if glow.inputs.get(n):glow.inputs[n].default_value=v
    out=nt.nodes.new('NodeGroupOutput');nt.links.new(render.outputs['Image'],glow.inputs['Image']);nt.links.new(glow.outputs['Image'],out.inputs['Image'])
    render.location=(-260,0);glow.location=(0,0);out.location=(250,0)

def configure_visibility(obj,scene):
    # Keep the orthographic survey border clear when switching the saved camera.
    drv=obj.driver_add('hide_render').driver;v=drv.variables.new();v.name='ortho_width'
    v.targets[0].id_type='SCENE';v.targets[0].id=scene;v.targets[0].data_path='camera.data.ortho_scale'
    drv.expression='ortho_width > 1100'

def arrange_shader(tree):
    depth={}
    def visit(node,level):
        if level<=depth.get(node,-1):return
        depth[node]=level
        for slot in node.inputs:
            for link in slot.links:visit(link.from_node,level+1)
    for node in tree.nodes:
        if node.type in ('OUTPUT_MATERIAL','OUTPUT_WORLD'):visit(node,0)
    next_y={}
    for node,level in depth.items():
        top=next_y.get(level,0)
        node.location=(-245*level,top)
        next_y[level]=top-240-min(350,len(node.inputs)*18)

def make_master():
    scene,cols,land,gr,cams,build=assemble()
    host=scatter(land,cols[2]);rim=backdrop(cols[0],gr)
    configure_visibility(rim,scene)
    atmosphere(scene,cols[4]);heat_and_dressing(cols,gr,build)
    gr.close();grade(scene)
    for mat in bpy.data.materials:
        if not mat.library and mat.node_tree:arrange_shader(mat.node_tree)
    arrange_shader(scene.world.node_tree)
    device,devices=cycles(scene)
    scene.render.resolution_x=1920;scene.render.resolution_y=1080
    scene.camera=cams[0];scene.render.filepath='//../renders/ch2_stage_5/'+cams[0].name+'.png'
    scene['work_order']='WO-011';scene['relief_m']=185
    for i,cam in enumerate(cams):
        marker=scene.timeline_markers.new(cam.name,frame=1+i*10);marker.camera=cam
    scene.frame_end=51
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type=='VIEW_3D':
                area.spaces.active.region_3d.view_perspective='CAMERA'
                area.spaces.active.clip_end=5500;area.spaces.active.overlay.show_overlays=False
    bpy.context.view_layer.update()
    bpy.context.preferences.filepaths.save_version=0
    bpy.ops.wm.save_as_mainfile(filepath=str(MASTER),compress=True)
    return scene

def render(scene,proof=False,only=None):
    backend,devices=cycles(scene)
    if proof:
        scene.render.resolution_percentage=30;scene.cycles.samples=5;scene.cycles.adaptive_threshold=.18
    else:scene.render.resolution_percentage=100
    for i,name in enumerate(SHOT_NAMES):
        if only and i+1 not in only:continue
        scene.frame_set(1+i*10);scene.camera=bpy.data.objects[name]
        bpy.context.view_layer.update()
        path=(VERIFY/('proof_'+name+'.png')) if proof else OUT/(name+'.png')
        scene.render.filepath=str(path);start=time.perf_counter()
        try:
            if bpy.ops.render.render(write_still=True)!={'FINISHED'}:raise RuntimeError('Cycles render cancelled')
        except RuntimeError:
            if scene.cycles.device=='CPU':raise
            scene.cycles.device='CPU';backend='CPU';devices=[]
            if bpy.ops.render.render(write_still=True)!={'FINISHED'}:raise RuntimeError('CPU render cancelled')
        if not proof:
            record={'camera':name,'engine':scene.render.engine,'samples':scene.cycles.samples,
                    'denoised':scene.cycles.use_denoising,'backend':backend,'devices':devices,
                    'width':scene.render.resolution_x,'height':scene.render.resolution_y,
                    'seconds':round(time.perf_counter()-start,2),'utc':datetime.now(timezone.utc).isoformat(),
                    'master_sha256':hashlib.sha256(MASTER.read_bytes()).hexdigest(),
                    'png_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
            (VERIFY/(name+'.json')).write_text(json.dumps(record,indent=2),'utf8')

if __name__=='__main__':
    args=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
    if 'existing' in args:
        bpy.ops.wm.open_mainfile(filepath=str(MASTER));scene=bpy.context.scene
    else:scene=make_master()
    if 'build-only' not in args:render(scene,'proof' in args,{int(a) for a in args if a.isdecimal()})
