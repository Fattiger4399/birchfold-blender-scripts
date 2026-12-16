"""Build the Stage 1 maquette and render the six authored survey cameras."""
import sys
from pathlib import Path
import json
import math
import numpy as np
import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0,str(ROOT/"scripts"))
from ch2_blockout_mesh import (Mesh, material, palette, model, STONE,TIMBER,ROOF,SNOW,IRON,
                               LAMP,COPPER,ASH,LAVA,ICE,PATH,GREEN,RED,INK,IVORY)

DATA = ROOT/"01_data/ch2_blackanvil"
RENDERS = ROOT/"renders/ch2_stage_1"
MASTER = ROOT/"04_master/ch2_blackanvil_blockout.blend"
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.preferences.filepaths.save_version = 0
scene = bpy.context.scene
assert bpy.app.version[:2] == (5,2)
scene.render.engine = "BLENDER_EEVEE"
scene.eevee.taa_render_samples = 16
scene.render.resolution_x, scene.render.resolution_y,scene.render.resolution_percentage = 1280,720,100
scene.render.image_settings.color_mode = "RGB"
scene.render.image_settings.file_format = "PNG"
scene.unit_settings.system = "METRIC"
scene.view_settings.view_transform = "AgX"
scene.render.film_transparent = False
terrain, arch, foliage, props, rig = [bpy.data.collections.new(n) for n in
    ("01_Terrain","02_Architecture","03_Foliage","04_Props","05_Lighting_Cam")]
scene.collection.children.link(terrain)
badges = bpy.data.collections.new("Survey | tactical overlays")
props.children.link(badges)
materials = palette()
places = json.loads((DATA/"placements.json").read_text("utf8"))
routes = json.loads((DATA/"roads_water.json").read_text("utf8"))
meta = json.loads((DATA/"terrain_meta.json").read_text("utf8"))
sites = {s["site_id"]:s["blender_xy"] for s in places["sites"]}


def raster(name):
    img = bpy.data.images.load(str(DATA/name))
    img.colorspace_settings.name = "Non-Color"
    w,h = img.size
    pixels = np.empty(w*h*4,np.float32)
    img.pixels.foreach_get(pixels)
    value = pixels.reshape(h,w,4)[:,:,0].copy()  # Blender rows start at south.
    bpy.data.images.remove(img)
    return value


def surface():
    nx,ny = 601,391
    x,y = np.meshgrid(np.linspace(0,1000,nx),np.linspace(0,650,ny))
    rows = np.rint(y/650*(1332-1)).astype(int)
    cols = np.rint(x/1000*(2048-1)).astype(int)
    z = meta["min_z"] + raster("heightmap_16bit.png")[rows,cols]*(meta["max_z"]-meta["min_z"])
    mask = raster("cinder_mask.png")[rows,cols]
    grid = np.arange(nx*ny).reshape(ny,nx)
    faces = np.stack([grid[:-1,:-1],grid[:-1,1:],grid[1:,1:],grid[1:,:-1]],axis=-1).reshape(-1,4)
    me = bpy.data.meshes.new("Survey grid | 1.67 m")
    me.from_pydata(np.stack([x,y,z],axis=-1).reshape(-1,3).tolist(),[],faces.tolist())
    obj = bpy.data.objects.new("Blackanvil | surveyed terrain",me)
    terrain.objects.link(obj)
    slope = np.hypot(*np.gradient(z,650/(ny-1),1000/(nx-1)))
    def blend(a,b,t):
        t = np.clip(t,0,1)[...,None]
        return a*(1-t)+np.array(b)*t
    rgb = blend(np.array([.19,.29,.31]), [.057,.105,.145], (x-310)/125)
    rgb = blend(rgb,[.34,.205,.13],(x-590)/160)
    wind = .10*np.sin(.034*x+.022*y)+.065*np.sin(.019*x-.057*y)
    snow = np.clip(.57+wind-slope*.35,0,.72)*(1-mask*.98)
    snow *= 1-.70*np.exp(-((x-505)/120)**2)*np.clip((75-z)/50,0,1)
    rgb = blend(rgb,[.74,.80,.78],snow)
    ledge = np.clip(slope*.42,0,.67) * (.78+.22*np.cos(z*.58+wind*8))
    rgb = blend(rgb,[.092,.117,.138],ledge)
    rgb = blend(rgb,[.43,.076,.026],mask*.94)
    rgba = np.concatenate([rgb,np.ones((*z.shape,1))],axis=-1).astype(np.float32)
    attr = me.color_attributes.new(name="Lithology",type="FLOAT_COLOR",domain="POINT")
    attr.data.foreach_set("color",rgba.ravel())
    mat = material("Geology | snow, shale, basalt and slag",(.4,.4,.4))
    me.materials.append(mat)
    nt = mat.node_tree
    bs = nt.nodes.get("Principled BSDF")
    col = nt.nodes.new("ShaderNodeVertexColor")
    col.layer_name = "Lithology"
    coord = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = .31
    noise.inputs["Detail"].default_value = 4
    nt.links.new(coord.outputs["Object"],noise.inputs["Vector"])
    mix = nt.nodes.new("ShaderNodeMixRGB")
    mix.blend_type = "MULTIPLY"
    mix.inputs[0].default_value = .37
    nt.links.new(col.outputs[0],mix.inputs[1])
    nt.links.new(noise.outputs["Fac"],mix.inputs[2])
    nt.links.new(mix.outputs[0],bs.inputs["Base Color"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Distance"].default_value = .36
    bump.inputs["Strength"].default_value = .34
    nt.links.new(noise.outputs["Fac"],bump.inputs["Height"])
    nt.links.new(bump.outputs[0],bs.inputs["Normal"])
    # Vertical exposed rock faces around the cut terrain model.
    edge = np.r_[grid[0],grid[1:,-1],grid[-1,-2::-1],grid[-2:0:-1,0]]
    wall=Mesh()
    coords=np.stack([x,y,z],axis=-1).reshape(-1,3)[edge]
    for a,b in zip(coords,np.roll(coords,-1,axis=0)):
        for lower,upper,mat_id in [(-5,-2,IRON),(-2,2,STONE),(2,None,ROOF)]:
            wall.solid([(a[0],a[1],lower),(b[0],b[1],lower),
                        (b[0],b[1],b[2] if upper is None else upper),
                        (a[0],a[1],a[2] if upper is None else upper)],[(0,1,2,3)],mat_id)
    return obj,wall


land,cut = surface()
bpy.context.view_layer.update()
deps = bpy.context.evaluated_depsgraph_get()


def ground(x,y):
    hit,p,_,_,ob,_ = scene.ray_cast(deps,(float(x),float(y),500),(0,0,-1),distance=700)
    if not hit or ob.original != land:
        raise ValueError(f"Terrain ray missed at {x}, {y}")
    return p.z


def building_blocks():
    for b in places["buildings"]:
        m = model(b)
        scale = b["scale"]
        m.verts = [(x*scale,y*scale,z*(1 if b["type"]=="furnace" else scale)) for x,y,z in m.verts]
        # Align the horizontal geometric centre to the mapped insertion point.
        vs=np.asarray(m.verts)
        off=(vs.min(axis=0)+vs.max(axis=0))*.5
        off[2]=vs[:,2].min()
        m.verts = vs-off
        obj = m.finish(b["id"],arch,materials,.075)
        x,y = b["blender_xy"]
        obj.location = (x,y,ground(x,y)-.15)
        obj.rotation_euler.z = math.radians(b["rotation_deg"])
        obj["building_id"],obj["type"],obj["placement_source"] = b["id"],b["type"],b["source"]


def resample(line, spacing=2):
    result = []
    for a,b in zip(line,line[1:]):
        a,b = np.asarray(a,float),np.asarray(b,float)
        count=max(1,math.ceil(np.linalg.norm(b-a)/spacing))
        result.extend(np.linspace(a,b,count,endpoint=False))
    return np.asarray([*result,line[-1]])


def ribbon(name,line,width,mat,collection,offset=.16):
    m=Mesh()
    xy=resample(line,1.6)
    tangent=np.gradient(xy,axis=0)
    normal=tangent[:,::-1]*[-1,1]
    normal/=np.maximum(1e-6,np.linalg.norm(normal,axis=1)[:,None])
    last=None
    across=np.linspace(width/2,-width/2,max(2,math.ceil(width/1.45)+1))
    for v,n in zip(xy,normal):
        sides=np.clip(v+n*across[:,None],[.01,.01],[999.99,649.99])
        pair=[(x,y,ground(x,y)+offset) for x,y in sides]
        if last:
            for j in range(len(pair)-1):
                m.solid([last[j],last[j+1],pair[j+1],pair[j]],[(0,1,2,3)],mat)
        last=pair
    return m.finish(name,collection,materials)


def roads():
    channel=resample(routes["waterway"][0],3)
    ribbon("Iceanvil River | glacial banks",channel,15.5,SNOW,props,.19)
    ribbon("Iceanvil River | channel",channel,13,ICE,props,.32)
    for i in range(0,len(channel)-6,6):
        # Thin overlapping floes pick out the direction of flow in the ice.
        strip=channel[i:i+5].copy()
        strip[:,0]+=3.5*math.sin(i*1.3)
        ribbon(f"Ice seam | {i:03}",strip,.6 if i%12 else 1.25,SNOW,props,.42)
    for key,width in [("walklow",3.6),("walkhigh",2.8),("walkspur",2.2)]:
        for i,part in enumerate(routes[key]):
            # These upstream strokes denote airborne crossings, not ground roads.
            if key=="walkspur" and i==0:
                continue
            if key=="walkhigh":
                pts=[list(p) for p in part]
                start,end=pts.index(sites["05"]),pts.index(sites["18"])
                segments=[pts[:start+1],pts[end:]]
            else:
                segments=[part]
            for j,segment in enumerate(segments):
                ribbon(f"Route | {key}.{i+1}.{j+1}",segment,width,PATH,props)
    for kind,mat in [("monster",RED),("resource",GREEN)]:
        for zone in places[kind+"_zones"]:
            if "center_xy" in zone:
                center=np.asarray(zone["center_xy"])
                line=[center+zone["radius_m"]*np.array([math.cos(a),math.sin(a)]) for a in np.linspace(0,math.tau,65)]
            else:
                line=zone["polygon_xy"]+[zone["polygon_xy"][0]]
            ident=zone["zone_id"]
            ob=ribbon("Survey boundary | "+ident,line,.82,mat,props,.31)
            ob["zone_id"]=ident
            # Small labels follow their own perimeter without covering the POI.
            x,y=line[0]
            label(ident,x,y,ground(x,y)+1.7,7.5,badges,flat=True)


def label(body,x,y,z,size,coll,flat=False):
    font=bpy.data.curves.new("Type | "+body,"FONT")
    font.body,font.align_x,font.align_y,font.size=body,"CENTER","CENTER",size
    font.extrude=.018
    font.materials.append(materials[IVORY])
    o=bpy.data.objects.new("Number | "+body,font)
    coll.objects.link(o)
    o.location=(x,y,z)
    if not flat:
        o.rotation_euler.x=math.pi/2
    return o


def stations():
    for key,(x,y) in sites.items():
        z=ground(x,y)
        m=Mesh()
        m.rod((0,0,0),(0,0,3.75),.16,COPPER)
        m.box(0,0,3,2.9,.4,1.7,INK)
        obj=m.finish("POI "+key+" | survey post",props,materials)
        obj.location=(x,y,z)
        obj["site_id"]=key
        label(key,x,y-.22,z+3.83,1.35,props)
        # Tactical map pin. Raise the disk above adjacent slopes and buildings.
        h=z+52
        mark=Mesh()
        mark.rod((0,0,0),(0,0,.22),9.5,COPPER,32)
        mark.rod((0,0,.22),(0,0,.43),8.6,INK,32)
        disk=mark.finish("Map badge | "+key,badges,materials)
        disk.location=(x,y,h)
        label(key,x,y,h+.5,12,badges,flat=True)


def bridge():
    west,east = np.array(sites["06"]),np.array(sites["12"])
    axis=(east-west)/np.linalg.norm(east-west)
    normal=np.array([-axis[1],axis[0]])
    stubs=routes["bridge_stubs"]
    center=np.mean([stubs[0][1],stubs[1][0]],axis=0)
    tip_z=ground(*center)+45
    for index,(anchor,end) in enumerate([(west,stubs[0][1]),(east,stubs[1][0])]):
        edge=np.asarray(end)-anchor
        length=np.linalg.norm(edge)
        unit=edge/length
        base=ground(*anchor)
        m=Mesh()
        def point(s,n,z):
            xy=s*unit+n*normal
            return (xy[0],xy[1],z-base)
        def deck(s):
            t=np.clip(s/length,0,1)
            return (base+.35)*(1-t)+tip_z*t+1.2*math.sin(t*math.pi)
        # Each span has a masonry barrel vault and inset spandrels.
        bays=3
        span=length/bays
        for bay in range(bays):
            for i in range(14):
                s0,s1=(bay+i/14)*span,(bay+(i+1)/14)*span
                def section(s,t):
                    depth=3+9*(1-math.sqrt(max(0,1-(2*t-1)**2)))
                    return deck(s)-depth
                for side,outer in [(-1,-3.0),(1,3.0)]:
                    face=[point(s0,outer,section(s0,i/14)),point(s1,outer,section(s1,(i+1)/14)),
                          point(s1,outer,deck(s1)-.7),point(s0,outer,deck(s0)-.7)]
                    m.prism(face,[(x-side*normal[0]*.75,y-side*normal[1]*.75,z) for x,y,z in face],
                            STONE if (i+bay)%4 else ASH)
            s=bay*span
            xy=anchor+s*unit
            foot=ground(*xy)-.25
            p=point(s,0,foot)
            m.box(*p,5.8,6.9,max(.65,deck(s)-foot),STONE)
        for seg in range(math.ceil(length/3)):
            s=seg*3
            t=min(s+2.98,length)
            if t<=s:
                continue
            top=[point(s,-3.6,deck(s)),point(t,-3.6,deck(t)),point(t,3.6,deck(t)),point(s,3.6,deck(s))]
            m.prism([(x,y,z-1.25) for x,y,z in top],top,STONE if t<length-7 else ROOF)
            if t<length-8:
                for side in (-3.24,3.24):
                    m.rod(point(s,side,deck(s)+.65),point(t,side,deck(t)+.65),.52,STONE,4)
        for j in range(5):
            s=length-1
            m.rod(point(s,j*1.24-2.5,deck(s)-.6),point(s+1+j%3,j*1.24-2.5,deck(s)-1.1-j*.26),.42,IRON,5)
        ob=m.finish(("West" if index==0 else "East")+" | shattered viaduct",arch,materials,.06)
        ob.location=(*anchor,base)
        ob["bridge_bank"]=("06","12")[index]
        ob["tip_z_m"]=tip_z


def cables():
    tops={}
    for key in ("05","18","15"):
        x,y=sites[key]
        base=ground(x,y)
        h=16 if key!="18" else 18
        m=Mesh()
        for side in (-1,1):
            m.rod((side*2,0,0),(side*1.6,0,h),.34,IRON,6)
            m.rod((side*1.6,0,h-2),(-side*1.6,0,4),.19,COPPER,5)
        m.rod((-2.5,0,h),(2.5,0,h),.58,IRON)
        ob=m.finish("Cable station | "+key,arch,materials)
        ob.location=(x,y,base)
        ob["cable_station"]=key
        tops[tuple(sites[key])]=base+h
    for i,(a,b) in enumerate(routes["cables"]):
        za,zb=tops[tuple(a)],tops[tuple(b)]
        m=Mesh()
        for side in (-1,1):
            line=[]
            for t in np.linspace(0,1,65):
                x,y=(1-t)*np.asarray(a)+t*np.asarray(b)
                line.append((x+side*1.35,y,za*(1-t)+zb*t-4*t*(1-t)*(6+i*4)))
            for v,w in zip(line,line[1:]):
                m.rod(v,w,.22,IRON,6)
            if side==1:
                x,y,z=line[31]
                m.rod((x,y,z),(x,y,z-3),.18,IRON)
                m.box(x,y,z-4.8,3.5,2.2,1.8,COPPER)
        ob=m.finish("Aerial haulage | 05 to "+("18","15")[i],arch,materials)
        ob["terminal_sites"]="05,"+("18","15")[i]


def pines():
    m=Mesh()
    m.rod((0,0,0),(0,0,5.9),.42,TIMBER,6,.15)
    needles=material("Spruce | blue fir",(.064,.135,.13))
    mats=[*materials,needles]
    for i,(z,r,h) in enumerate([(1.4,2.6,4.5),(3.5,2.15,4.1),(5.5,1.5,3.6),(7.5,.88,2.5)]):
        m.rod((0,0,z),(0,0,z+h),r,len(materials),9,.05)
        m.rod((0,0,z+.9),(0,0,z+h+.1),r*.82,SNOW,9,.025)
    tree=m.finish("Instance source | rime spruce",foliage,mats)
    tree.hide_render=True
    tree.hide_set(True) if tree.name in bpy.context.view_layer.objects else None
    mapped=[p for p in places["pine_symbols"] if 0<p["blender_xy"][0]<1000 and 0<p["blender_xy"][1]<650]
    xy=np.array([p["blender_xy"] for p in mapped])
    me=bpy.data.meshes.new("Mapped spruce origins")
    me.from_pydata([(x,y,ground(x,y)) for x,y in xy],[],[])
    scatter=bpy.data.objects.new("Mapped spruce | exclusion distances",me)
    foliage.objects.link(scatter)
    group=bpy.data.node_groups.new("Blackanvil | mapped tree exclusion corridors","GeometryNodeTree")
    for mode in ("INPUT","OUTPUT"):
        group.interface.new_socket(name="Geometry",in_out=mode,socket_type="NodeSocketGeometry")
    nodes,link=group.nodes,group.links.new
    inp,out=nodes.new("NodeGroupInput"),nodes.new("NodeGroupOutput")
    source=nodes.new("GeometryNodeObjectInfo")
    source.inputs["Object"].default_value=tree
    inst=nodes.new("GeometryNodeInstanceOnPoints")
    link(inp.outputs["Geometry"],inst.inputs["Points"])
    link(source.outputs["Geometry"],inst.inputs["Instance"])
    def attribute(name,values):
        me.attributes.new(name,"FLOAT","POINT").data.foreach_set("value",np.asarray(values,np.float32))
        n=nodes.new("GeometryNodeInputNamedAttribute")
        n.data_type="FLOAT"
        n.inputs["Name"].default_value=name
        return n.outputs["Attribute"]
    link(attribute("SVG scale",[p["scale"] for p in mapped]),inst.inputs["Scale"])
    include=None
    paths=[p for k in ("walklow","walkhigh","walkspur") for p in routes[k]]
    sight=[[sites[a],sites[b]] for a,b in [("03","17"),("05","15"),("06","12"),("18","09")]]
    for name,cloud,clearance in [
        ("Distance to route",np.vstack([resample(p) for p in paths]),4),
        ("Distance to river",resample(routes["waterway"][0]),10),
        ("Distance to building",np.array([b["blender_xy"] for b in places["buildings"]]),18),
        ("Distance to vista corridor",np.vstack([resample(p) for p in sight]),8)]:
        dist=[np.linalg.norm(cloud-p,axis=1).min() for p in xy]
        compare=nodes.new("FunctionNodeCompare")
        compare.data_type="FLOAT"
        compare.operation="GREATER_THAN"
        compare.label=name
        link(attribute(name,dist),compare.inputs["A"])
        compare.inputs["B"].default_value=clearance
        ok=compare.outputs["Result"]
        if include is not None:
            both=nodes.new("FunctionNodeBooleanMath")
            both.operation="AND"
            link(include,both.inputs[0])
            link(ok,both.inputs[1])
            ok=both.outputs[0]
        include=ok
    link(include,inst.inputs["Selection"])
    link(inst.outputs["Instances"],out.inputs["Geometry"])
    scatter.modifiers.new("Mapped trees","NODES").node_group=group


def camera(name,eye,target,lens,ortho=0):
    data=bpy.data.cameras.new(name)
    ob=bpy.data.objects.new(name,data)
    rig.objects.link(ob)
    ob.location=eye
    ob.rotation_euler=(Vector(target)-Vector(eye)).to_track_quat("-Z","Y").to_euler()
    data.lens,data.clip_end,data.clip_start=lens,3500,.18
    if ortho:
        data.type="ORTHO"
        data.ortho_scale=ortho
        ob.rotation_euler=(0,0,0)
    return ob


def lighting():
    world=bpy.data.worlds.new("Winter dusk | slate horizon")
    scene.world=world
    world.use_nodes=True
    nt=world.node_tree
    tex=nt.nodes.new("ShaderNodeTexCoord")
    sep=nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tex.outputs["Normal"],sep.inputs[0])
    ramp=nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color=(.39,.365,.35,1)
    ramp.color_ramp.elements[1].position=.62
    ramp.color_ramp.elements[1].color=(.072,.132,.215,1)
    ramp.color_ramp.elements.new(.14).color=(.22,.276,.34,1)
    absolute=nt.nodes.new("ShaderNodeMath")
    absolute.operation="ABSOLUTE"
    nt.links.new(sep.outputs["Z"],absolute.inputs[0])
    nt.links.new(absolute.outputs[0],ramp.inputs[0])
    nt.links.new(ramp.outputs[0],nt.nodes["Background"].inputs["Color"])
    for name,direction,power,color in [
        ("Last sunlight",(.69,.72,-.57),3.4,(1,.76,.54)),
        ("Sky bounce",(-.45,-.3,-.78),.75,(.54,.70,1))]:
        light=bpy.data.lights.new(name,"SUN")
        light.energy,light.color,light.angle=power,color,math.radians(14)
        ob=bpy.data.objects.new(name,light)
        rig.objects.link(ob)
        ob.rotation_euler=Vector(direction).to_track_quat("-Z","Y").to_euler()


def run():
    building_blocks()
    roads()
    stations()
    bridge()
    cables()
    pines()
    pics=[
        camera("01_ortho_north_up",(500,325,1350),(500,325,0),38,1210),
        camera("02_canyon_profile_south_to_north",(501,-445,109),(510,308,62),31),
        camera("03_west_town_overlooking_pit",(197,260,ground(197,260)+29),(525,315,41),25),
        camera("04_central_pit_shaft03_closeup",(492,236,ground(492,236)+2.4),(533,315,48),16),
        camera("05_east_processing_terraces",(674,88,ground(674,88)+40),(830,310,133),32),
        camera("06_north_overlook_poi18_vista",(530,558,ground(530,558)+7),(517,280,38),16)]
    lighting()
    for coll in (arch,foliage,props,rig):
        scene.collection.children.link(coll)
    cut.finish("Exposed section | bedrock",terrain,materials)
    scene.camera=pics[0]
    # Make camera switching in the delivered file reproduce the preview plates.
    guide=bpy.data.objects.new("Overlay | tactical camera only",None)
    for o in badges.objects:
        o.parent=guide
    badges.objects.link(guide)
    for axis in range(3):
        driver=guide.driver_add("scale",axis).driver
        cam_var=driver.variables.new()
        cam_var.name="ortho_width"
        cam_var.targets[0].id_type="SCENE"
        cam_var.targets[0].id=scene
        cam_var.targets[0].data_path="camera.data.ortho_scale"
        driver.expression="ortho_width >= 1100"
    bpy.context.view_layer.update()
    RENDERS.mkdir(exist_ok=True,parents=True)
    scene.render.filepath="//../renders/ch2_stage_1/"+pics[0].name+".png"
    for area in bpy.context.screen.areas:
        if area.type=="VIEW_3D":
            area.spaces.active.region_3d.view_perspective="CAMERA"
            area.spaces.active.clip_end=3500
            area.spaces.active.overlay.show_overlays=False
            area.spaces.active.shading.color_type="MATERIAL"
    bpy.ops.wm.save_as_mainfile(filepath=str(MASTER),compress=True)
    for cam in pics:
        scene.camera=cam
        bpy.context.view_layer.update()
        scene.render.filepath=str(RENDERS/(cam.name+".png"))
        bpy.ops.render.render(write_still=True)


if __name__=="__main__":
    run()
