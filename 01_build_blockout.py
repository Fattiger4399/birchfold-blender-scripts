"""Stage 1 only. Run in the designated Blender with --background --python-exit-code 1 --python."""
import json
import math
from pathlib import Path

import bpy
import numpy as np
import OpenImageIO as oiio
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
DATA, MASTER, OUT = ROOT / '01_data', ROOT / '04_master', ROOT / 'renders/stage_1'
NX, NY = 256, 166


def read_json(name):
    return json.loads((DATA / name).read_text(encoding='utf-8'))


def linear(hexcolor):
    c = np.frombuffer(bytes.fromhex(hexcolor), np.uint8) / 255.
    return tuple(np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)) + (1.,)


def material(name, color, emissive=False):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = linear(color)
    if not mat.node_tree: mat.use_nodes = True
    tree = mat.node_tree
    if emissive:
        node = tree.nodes.new('ShaderNodeEmission')
        node.inputs['Color'].default_value = mat.diffuse_color
        tree.links.new(node.outputs[0], tree.nodes['Material Output'].inputs[0])
    else:
        node = tree.nodes['Principled BSDF']
        node.inputs['Base Color'].default_value = mat.diffuse_color
        node.inputs['Roughness'].default_value = .83
    return mat


def mesh(name, collection, vertices, faces, mats=()):
    data = bpy.data.meshes.new(name)
    data.from_pydata(vertices, [], faces)
    data.update()
    obj = bpy.data.objects.new(name, data)
    collection.objects.link(obj)
    for mat in mats:
        data.materials.append(mat)
    return obj


def ground(x, y):
    # Only Terrain is in the view layer until every projection has finished.
    hit, loc, _, _, obj, _ = scene.ray_cast(graph, (x, y, 150), (0, 0, -1))
    if not hit or obj.original != land:
        raise ValueError(f'No terrain hit at ({x:.4f}, {y:.4f})')
    return loc.z


def pixels(name):
    buf = oiio.ImageBuf(str(DATA / name))
    a = buf.get_pixels(oiio.FLOAT)
    if a is None or a.shape != (666, 1024, 1):
        raise ValueError(f'{name}: {buf.geterror()} or unexpected size/channels')
    return a[::-1, :, 0].copy()  # South first, like Blender UVs.


def sample(a, x, y):
    v = np.clip(np.asarray(y) / 325, 0, 1) * (a.shape[0] - 1)
    u = np.clip(np.asarray(x) / 500, 0, 1) * (a.shape[1] - 1)
    i, j = u.astype(int), v.astype(int)
    k, l = np.minimum(i + 1, a.shape[1] - 1), np.minimum(j + 1, a.shape[0] - 1)
    fx, fy = u-i, v-j
    return (a[j,i]*(1-fx) + a[j,k]*fx)*(1-fy) + (a[l,i]*(1-fx) + a[l,k]*fx)*fy


def quads(nx, ny):
    p = np.arange(nx * (ny - 1)).reshape(ny - 1, nx)[:, :-1].ravel()
    return np.column_stack((p, p + 1, p + nx + 1, p + nx))


def uv_map(obj, xy):
    data = obj.data
    indices = np.empty(len(data.loops), np.int32)
    data.loops.foreach_get('vertex_index', indices)
    # First and last terrain samples correspond to pixel centers, not image edges.
    uv = (xy / [500, 325] * [1023, 665] + .5) / [1024, 666]
    data.uv_layers.new(name='Map · north up').data.foreach_set('uv', uv[indices].astype('f').ravel())


def segment_distance(x, y, a, b):
    dx, dy = np.subtract(b, a)
    t = np.clip(((x-a[0])*dx + (y-a[1])*dy) / max(1e-10, dx*dx+dy*dy), 0, 1)
    return np.hypot(x-a[0]-t*dx, y-a[1]-t*dy)


def atlas(z, farms, paths):
    h, w = z.shape
    x, y = np.meshgrid(np.linspace(0, 500, w), np.linspace(0, 325, h))
    fade = np.clip((z-10)/52, 0, 1)[..., None]
    rgb = (1-fade)*linear('c6b185')[:3] + fade*linear('708b75')[:3]
    for i, poly in enumerate(farms):
        inside = np.zeros(z.shape, bool)
        for a, b in zip(poly, poly[1:]+poly[:1]):
            if a[1] != b[1]:
                inside ^= ((a[1] > y) != (b[1] > y)) & (x < (b[0]-a[0])*(y-a[1])/(b[1]-a[1])+a[0])
        row = ((x*.95 + y*.31 + i) % 3 < .52)
        rgb[inside] = linear(('d3b679','d6be89')[i%2])[:3]
        rgb[inside & row] *= .86
    gy, gx = np.gradient(z, 325/(h-1), 500/(w-1))
    line = np.clip(.65 - abs((z+2.5)%5-2.5) / np.maximum(.01, np.hypot(gx,gy)), 0, .65)
    rgb *= ((1-.40*line)*(1+.48*np.clip(gx+gy,-.8,.8)))[...,None]
    # These bands show actual route width on slopes; thin raised splines remain editable centerlines.
    for key, pts in paths.items():
        width, color = route_style[key]
        coverage = np.zeros(z.shape)
        for a,b in zip(pts,pts[1:]):
            lo = np.maximum(0, np.floor((np.minimum(a,b)-width) * [(w-1)/500,(h-1)/325]).astype(int))
            hi = np.minimum([w,h], np.ceil((np.maximum(a,b)+width) * [(w-1)/500,(h-1)/325]).astype(int)+1)
            if np.any(hi <= lo):
                continue
            cut = np.s_[lo[1]:hi[1],lo[0]:hi[0]]
            band = np.clip((width-segment_distance(x[cut],y[cut],a,b))/.55 + .5, 0, 1)
            np.maximum(coverage[cut],band,out=coverage[cut])
        rgb = rgb*(1-coverage[...,None]) + coverage[...,None]*linear(color)[:3]
    image = bpy.data.images.new('Survey wash · eight fields and path widths', w, h, alpha=False)
    # BYTE image stores sRGB samples; keep Blender's normal sRGB texture interpretation.
    rgba = np.ones((h,w,4), np.float32)
    rgba[:,:,:3] = np.where(rgb<=.0031308,12.92*rgb,1.055*rgb**(1/2.4)-.055)
    image.pixels.foreach_set(rgba.ravel())
    image.pack()
    return image


def terrain_material(image, mask):
    mat = material('Survey · terrain × blight weight','aeb58f')
    tree = mat.node_tree
    clean = tree.nodes['Principled BSDF']
    stain = tree.nodes.new('ShaderNodeBsdfPrincipled')
    stain.inputs['Base Color'].default_value = linear('693b73')
    stain.inputs['Roughness'].default_value = .9
    mix = tree.nodes.new('ShaderNodeMixShader')
    for tex, target in ((image, clean.inputs['Base Color']), (mask, mix.inputs[0])):
        n = tree.nodes.new('ShaderNodeTexImage'); n.image = tex; n.extension = 'EXTEND'
        tree.links.new(n.outputs['Color'], target)
    tree.links.new(clean.outputs[0], mix.inputs[1]); tree.links.new(stain.outputs[0], mix.inputs[2])
    tree.links.new(mix.outputs[0], tree.nodes['Material Output'].inputs[0])
    return mat


def route(name, xy, mat, radius, closed=False):
    xy = np.asarray(xy, float)
    if closed and np.allclose(xy[0],xy[-1]):
        xy = xy[:-1]
    points = []
    for a,b in zip(xy, np.roll(xy,-1,axis=0) if closed else xy[1:]):
        # The SVG stream extends beyond the southern page edge. Intersect the segment, never pin its tail to Y=0.
        if b[1] < 0:
            if a[1] < 0: break
            b = a + (b-a) * a[1]/(a[1]-b[1]); b[1] = 0
        steps = max(1, math.ceil(np.linalg.norm(b-a)/1.3))
        points.extend(np.linspace(a,b,steps,endpoint=False))
        if not closed and (b[1] == 0 or np.array_equal(b,xy[-1])):
            points.append(b); break
    coords = [(x,y,ground(x,y)+.2,1) for x,y in points]
    data = bpy.data.curves.new(name,'CURVE'); data.dimensions='3D'; data.resolution_u=1
    data.bevel_depth=radius; data.bevel_resolution=1; data.use_fill_caps=True
    spline = data.splines.new('POLY'); spline.points.add(len(coords)-1)
    spline.points.foreach_set('co', np.asarray(coords,'f').ravel()); spline.use_cyclic_u=closed
    obj=bpy.data.objects.new(name,data); props.objects.link(obj); data.materials.append(mat)


def ring_solid(name, collection, rings, mat, xy, base):
    n=len(rings[0]); vs=[p for ring in rings for p in ring]
    fs=[tuple(reversed(range(n))),tuple(range(len(vs)-n,len(vs)))]
    fs.extend((j*n+i,j*n+(i+1)%n,(j+1)*n+(i+1)%n,(j+1)*n+i)
              for j in range(len(rings)-1) for i in range(n))
    o=mesh(name,collection,vs,fs,[mat]); o.location=(*xy,base)
    return o


def building(item, church=False):
    name, (x,y), scale = item['id'], item['xy'], item['scale']
    angle=math.radians(item['rotation_deg']); cs,sn=math.cos(angle),math.sin(angle)
    length,width=(18.,8.2) if church else (11.6,6.7)
    base=ground(x,y)-.11
    corners=[(-length/2,-width/2),(length/2,-width/2),(length/2,width/2),(-length/2,width/2)]
    rim=[]
    for a,b in zip(corners,corners[1:]+corners[:1]):
        for u,v in np.linspace(a,b,math.ceil(math.dist(a,b)/1.6),endpoint=False)*scale:
            rim.append((u,v,ground(x+cs*u-sn*v,y+sn*u+cs*v)-base))
    sill=max(.45, max(p[2] for p in rim)/scale + .22)
    skirt=ring_solid('Footing.'+name,props,[[(u,v,min(.04,h-.12)) for u,v,h in rim],
                                          [(u,v,.18) for u,v,h in rim]],stone,(x,y),base)
    skirt.rotation_euler.z=angle
    vs=[]; fs=[]; indices=[]
    def prism(cx,l,profile,mi):
        start=len(vs); n=len(profile)
        vs.extend(((cx+end)*scale, yy*scale, zz*scale) for end in (-l/2,l/2) for yy,zz in profile)
        sides=[tuple(reversed(range(n))),tuple(range(n,2*n))]+[(i,(i+1)%n,n+(i+1)%n,n+i) for i in range(n)]
        fs.extend(tuple(start+i for i in face) for face in sides); indices.extend([mi]*len(sides))
    def gable(cx,l,w,low,eave,rise,over,portal=False):
        r=w/2
        opening=[(-1.,low),(-1.,low+1.9),(0,low+2.5),(1.,low+1.9),(1.,low)] if portal else []
        prism(cx,l,[(-r,low),*opening,(r,low),(r,eave),(0,eave+rise),(-r,eave)],1)
        tip=eave+rise; edge=eave-over*rise/r; r+=over
        prism(cx,l+2*over,[(-r,edge),(0,tip),(r,edge),(r,edge+.20),(0,tip+.20),(-r,edge+.20)],2)
    prism(0,length,[(-width/2,0),(width/2,0),(width/2,sill),(-width/2,sill)],0)
    if church:
        gable(1.65,length-3.3,width,sill,sill+4.4,4.9,.55)
        gable(-7.35,3.3,5.2,sill,sill+2.9,2.8,.36,portal=True)
        gable(-2.,5.7,4.9,sill+6,sill+10.1,3.7,.38)
        peak=sill+13.95
        prism(-4.,.20,[(-.11,peak),(.11,peak),(.11,peak+1.65),(-.11,peak+1.65)],2)
        prism(-4.,.20,[(-.6,peak+.95),(.6,peak+.95),(.6,peak+1.13),(-.6,peak+1.13)],2)
    else:
        gable(0,length,width,sill,sill+2.8,2.2,.48)
    obj=mesh(('Church.' if church else 'House.')+name,architecture,vs,fs,
             [stone, plaster, church_roof if church else roofs[len(architecture.objects)%len(roofs)]])
    obj.data.polygons.foreach_set('material_index',np.array(indices,np.int32))
    obj.location=(x,y,base); obj.rotation_euler.z=angle; obj['source_id']=name


def deepwood(place, paths):
    # Only the 168 surveyed copse symbols; a two-cone silhouette stands in for each future canopy.
    xy = np.asarray(place['deepwood_xy']); x,y = xy.T
    scale = np.array(place['deepwood_scale']); crown = 3.4*scale
    safe = np.full(len(x),np.inf)
    def clear_path(points, margin):
        for a,b in zip(points,points[1:]):
            np.minimum(safe,segment_distance(x,y,a,b)-margin,out=safe)
    for k,line in paths.items(): clear_path(line,route_style[k][0]+.5)
    for b in place['houses']+place['churches']:
        np.minimum(safe,np.hypot(x-b['xy'][0],y-b['xy'][1]) - (12 if b in place['churches'] else 7)*b['scale'],out=safe)
    for zone in place['monster_zones']+place['resource_zones']:
        clear_path(zone['polygon'] + zone['polygon'][:1],.6)
    sites = {s['id']:s['xy'] for s in place['sites']}
    for p in sites.values(): np.minimum(safe,np.hypot(x-p[0],y-p[1])-4.,out=safe)
    clear_path([sites['01'],place['churches'][0]['xy']],3.)
    clear_path([vista_eye,sites['02']],4.)
    obj=mesh('Deepwood · surveyed crown proxies',foliage,[(a,b,ground(a,b)) for a,b in xy],[])
    def attribute(name,kind,data,prop='value'):
        attr=obj.data.attributes.new(name,kind,'POINT');attr.data.foreach_set(prop,np.asarray(data,'f').ravel())
    attribute('clearance_m','FLOAT',safe-crown);attribute('svg_scale','FLOAT',scale)
    attribute('svg_tint','FLOAT_COLOR',[linear(c.lstrip('#')) for c in place['deepwood_color']],'color')
    mat=material('Deepwood · SVG crowns','54684f');tree=mat.node_tree
    color=tree.nodes.new('ShaderNodeAttribute');color.attribute_name='svg_tint';color.attribute_type='INSTANCER'
    tree.links.new(color.outputs['Color'],tree.nodes['Principled BSDF'].inputs['Base Color'])
    ng=bpy.data.node_groups.new('Survey crowns · distance exclusions','GeometryNodeTree')
    for io in ('INPUT','OUTPUT'): ng.interface.new_socket(name='Geometry',in_out=io,socket_type='NodeSocketGeometry')
    def node(kind,x,y):
        n=ng.nodes.new(kind);n.location=(x,y);return n
    link=ng.links.new
    joined=node('GeometryNodeJoinGeometry',-360,0)
    for i,(r,depth,lift) in enumerate([(3.4,9.,0.),(2.45,6.9,4.8)]):
        cone=node('GeometryNodeMeshCone',-850,-240*i);cone.inputs['Vertices'].default_value=7
        cone.inputs['Depth'].default_value=depth;cone.inputs['Radius Bottom'].default_value=r
        moved=node('GeometryNodeTransform',-610,-240*i);moved.inputs['Translation'].default_value=(0,0,lift)
        link(cone.outputs['Mesh'],moved.inputs['Geometry']);link(moved.outputs[0],joined.inputs[0])
    paint=node('GeometryNodeSetMaterial',-150,0);paint.inputs['Material'].default_value=mat;link(joined.outputs[0],paint.inputs[0])
    inst=node('GeometryNodeInstanceOnPoints',130,210)
    link(node('NodeGroupInput',-160,460).outputs['Geometry'],inst.inputs['Points']);link(paint.outputs[0],inst.inputs['Instance'])
    dist=node('GeometryNodeInputNamedAttribute',-620,270);dist.data_type='FLOAT';dist.inputs['Name'].default_value='clearance_m'
    sel=node('ShaderNodeMath',-380,290);sel.operation='GREATER_THAN';sel.inputs[1].default_value=0.;sel.label='Clear of roads, water, footprints & sightlines'
    link(dist.outputs[0],sel.inputs[0]);link(sel.outputs[0],inst.inputs['Selection'])
    sz=node('GeometryNodeInputNamedAttribute',-160,-180);sz.data_type='FLOAT';sz.inputs['Name'].default_value='svg_scale'
    link(sz.outputs[0],inst.inputs['Scale']);link(inst.outputs[0],node('NodeGroupOutput',390,210).inputs[0]);obj.modifiers.new('Canopy massing','NODES').node_group=ng


def camera(name,eye,target,ortho=0,lens=35):
    data=bpy.data.cameras.new(name); data.clip_end=2000; data.lens=lens
    obj=bpy.data.objects.new(name,data); rig.objects.link(obj);obj.location=eye
    if target is not None: obj.rotation_euler=(Vector(target)-Vector(eye)).to_track_quat('-Z','Y').to_euler()
    if ortho: data.type='ORTHO';data.ortho_scale=ortho
    return obj


def top_key(sites):
    paper=material('Key · charcoal','253536',True); ink=material('Key · ivory','f2ecdb',True)
    quiet=material('Key · sage','a3b8a9',True); gold=material('Key · brass','e9be76',True)
    def patch(name,x,y,w,h,z,mat):
        return mesh(name,key,[(x,y,z),(x+w,y,z),(x+w,y+h,z),(x,y+h,z)],[(0,1,2,3)],[mat])
    def text(body,x,y,size,mat=ink,z=3):
        d=bpy.data.curves.new(body,'FONT');d.body=body;d.size=size;d.extrude=0
        o=bpy.data.objects.new('Legend · '+body,d);key.objects.link(o);o.location=(x,y,z);d.materials.append(mat)
        return o
    patch('Topdown · page',-124,-20,645,366,2,paper)
    x=-110
    text('FIELD ATLAS     /     01',x,311,5.8,gold);text('BIRCHFOLD',x,288,13)
    text('Village & winter wood',x,277,5.6,quiet)
    patch('Divider',x,263,86,.45,3,gold);text('TERRAIN SURVEY',x,249,6.9)
    text('500 x 325 m',x,232,8.2);text('Elevation   7 - 69 m',x,220,5.8,quiet)
    text('LAYERS',x,193,5.5,gold)
    entries=[('Stream','waterway'),('Low approach','walklow'),('Ridge return','walkhigh'),('Hay-shed spur','walkspur'),('Encounter area','M'),('Resource area','R')]
    for i,(label,k) in enumerate(entries):
        y=177-i*13; patch('Swatch · '+label,x,y+1,8,1.7,3,material('Key · '+label,colors[k],True));text(label,x+12,y,5.8)
    patch('Swatch · source',x,100,8,4.2,3,material('Key · source','a276a1',True));text('Blight weight',x+12,100,5.8)
    text('N   /   +Y',x,65,6.5,gold);text('Contour step   5 m',x,53,5.7,quiet)
    patch('Scale · 25 m',x,30,25,1.8,3,gold);patch('Scale · 50 m',x+25,30,25,1.8,3,quiet)
    text('0',x,22,5,quiet);text('50 m',x+43,22,5,quiet);text('BLOCKOUT    /    1 : 1 SVG',x,1,4.9,quiet)
    for p in sites:
        sx,sy=p['xy']; tx=sx+3; ty=sy+3
        patch('Tag.'+p['id'],tx,ty,10,6.8,110,paper);text(p['id'],tx+1.4,ty+1.2,5.9,ink,110.02)
    for zone in place['monster_zones']+place['resource_zones']:
        right=zone['id']=='R4'; sx,sy=(max if right else min)(zone['polygon'])
        sx+=6 if right else -6
        patch('Zone tag.'+zone['id'],sx-5.2,sy-2.7,10.4,6.3,110,paper)
        text(zone['id'],sx-4.35,sy-1.45,5.4,ink,110.02)
    # Camera cuts carry their own registration marks; no floating type in the perspective vista.
    def on_frame(obj, frame):
        for f in (1,2,3):
            obj.hide_render=obj.hide_viewport=(f!=frame)
            for prop in ('hide_render','hide_viewport'): obj.keyframe_insert(data_path=prop,frame=f)
        obj.visible_shadow=False
    for obj in key.objects: on_frame(obj,1)
    q=tactical.rotation_euler.to_quaternion()
    for site,caption,width in [('01','01   /   COMMON COURT',25.),('02','02   /   STOCKYARD',21.)]:
        x,y=next(s['xy'] for s in sites if s['id']==site)
        pos=Vector((x,y,ground(x,y)+4.6))
        for obj in (patch('Locator.'+site,0,0,width,3.4,0,paper),text(caption,.9,.8,2.1,ink,.06)):
            obj.location=pos+q @ obj.location;obj.rotation_euler=tactical.rotation_euler;on_frame(obj,3)


if __name__ == '__main__':
    place=read_json('placements.json'); rw=read_json('roads_water.json'); meta=read_json('terrain_meta.json')
    H=pixels('heightmap_16bit.png')*(meta['max_z']-meta['min_z'])+meta['min_z']
    assert np.isfinite(H).all() and H.min()>=7 and H.max()<=69
    MASTER.mkdir(exist_ok=True); OUT.mkdir(parents=True,exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene=bpy.context.scene;scene.unit_settings.system='METRIC'
    terrain,architecture,foliage,props,rig=[bpy.data.collections.new(n) for n in
        ('01_Terrain','02_Architecture','03_Foliage','04_Props','05_Lighting_Cam')]
    scene.collection.children.link(terrain)
    gx,gy=np.meshgrid(np.linspace(0,500,NX),np.linspace(0,325,NY)); gz=sample(H,gx,gy)
    verts=np.column_stack((gx.ravel(),gy.ravel(),gz.ravel()))
    land=mesh('Terrain',terrain,verts,quads(NX,NY));land.data.polygons.foreach_set('use_smooth',np.ones(len(land.data.polygons),bool))
    uv_map(land,verts[:,:2]);bpy.context.view_layer.update();graph=bpy.context.evaluated_depsgraph_get()
    route_style={'waterway':(2.1,'48858b'),'walklow':(1.70,'ce965d'),'walkhigh':(1.6,'9b9067'),'walkspur':(1.25,'b2abbc')}
    colors={'waterway':'39868e','walklow':'d08b4d','walkhigh':'827750','walkspur':'9e8eb2','M':'bb5244','R':'33988d'}
    mask=bpy.data.images.load(str(DATA/'blight_mask.png'));mask.colorspace_settings.name='Non-Color';mask.pack()
    land.data.materials.append(terrain_material(atlas(H,rw['farmlands'],rw['paths']),mask))
    stone=material('Footing · limestone','a39b87');plaster=material('Wall · chalk','e8e0c7')
    roofs=[material('Roof · '+n,c) for n,c in [('clay','ada08a'),('ash','89948d'),('chalk','c4b79d')]]
    church_roof=material('Church · slate mass','596966')
    for p in place['houses']: building(p)
    for p in place['churches']: building(p,True)
    for k,pts in rw['paths'].items(): route(k,pts,material(k,colors[k]),.26)
    for cat,code in [('monster_zones','M'),('resource_zones','R')]:
        mat=material(code+' · boundary',colors[code]);
        for zone in place[cat]: route(zone['id'],zone['polygon'],mat,.37,True)
    brass=material('Survey · brass','e5af57')
    for site in place['sites']:
        x,y=site['xy']; angles=np.arange(8)*math.tau/8
        rings=[[(r*math.cos(a),r*math.sin(a),z) for a in angles] for r,z in [(1.,0),(.66,.55),(.46,2.6),(.69,2.85),(.25,3.15)]]
        ring_solid('Site.'+site['id'],props,rings,brass,(x,y),ground(x,y)-.06)
    sites={p['id']:np.array(p['xy']) for p in place['sites']}
    # Pin 06 is SE of the church. Use the western shoulder so the nave, farms and copse can share one view.
    vista_eye=sites['06']+[-45,4]; z=ground(*vista_eye)+3
    deepwood(place,rw['paths'])
    top=camera('01_topdown_ortho',(198,162.5,410),None,ortho=640)
    vista=camera('02_vista_06_church_ridge',(*vista_eye,z),(vista_eye[0]+100,vista_eye[1]-22,z-1.5),lens=20)
    vista['station']='06';vista['offset_from_pin_m']=(vista_eye-sites['06']).tolist();vista['eye_above_ground_m']=3.
    aim=(sites['01']+sites['02'])/2+[0,18]; at=Vector((*aim,ground(*aim)+1))
    offset=Vector((-35,-140,math.hypot(35,140)))
    tactical=camera('03_tactical_bg3_village',at+offset,at,ortho=192)
    key=bpy.data.collections.new('99_Presentation');scene.collection.children.link(key);top_key(place['sites'])
    key.hide_viewport=True  # Keep printable overlays in camera renders, out of the working ray-cast graph.
    for c in (architecture,foliage,props,rig):scene.collection.children.link(c)
    sun=bpy.data.lights.new('Southwest · low sun','SUN');sun.energy=3.6;sun.color=(1,.86,.67);sun.angle=math.radians(4)
    light=bpy.data.objects.new(sun.name,sun);rig.objects.link(light);light.rotation_euler=Vector((.72,.62,-.61)).to_track_quat('-Z','Y').to_euler()
    world=bpy.data.worlds.new('Overcast · warm horizon');scene.world=world
    if not world.node_tree: world.use_nodes=True
    tree=world.node_tree; sky=tree.nodes.new('ShaderNodeValToRGB'); cr=sky.color_ramp
    cr.elements[0].color=linear('ecd5b4');cr.elements[1].position=.55;cr.elements[1].color=linear('7d9ca9')
    axis=tree.nodes.new('ShaderNodeSeparateXYZ');tree.links.new(tree.nodes.new('ShaderNodeTexCoord').outputs['Generated'],axis.inputs[0])
    tree.links.new(axis.outputs['Z'],sky.inputs[0]);bg=tree.nodes['Background'];tree.links.new(sky.outputs[0],bg.inputs[0]);bg.inputs[1].default_value=.85
    scene.render.engine='BLENDER_EEVEE' if bpy.app.version>=(5,0,0) else 'BLENDER_EEVEE_NEXT'
    scene.eevee.taa_render_samples=32;scene.view_settings.view_transform='AgX';scene.view_settings.look='AgX - Medium High Contrast'
    scene.render.resolution_x=1280;scene.render.resolution_y=720;scene.render.resolution_percentage=100
    scene.render.image_settings.file_format='PNG';scene.render.image_settings.color_mode='RGB'
    scene.frame_end=3
    for i,cam in enumerate((top,vista,tactical),1):scene.timeline_markers.new(cam.name,frame=i).camera=cam
    scene.frame_set(1);scene.camera=top;scene.render.filepath='//../renders/stage_1/'+top.name+'.png'
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type=='VIEW_3D':
                view=area.spaces.active;view.region_3d.view_perspective='CAMERA';view.clip_end=2000
                view.shading.type='MATERIAL';view.shading.use_scene_world=True;view.shading.use_scene_lights=True
                view.overlay.show_overlays=False
    bpy.context.preferences.filepaths.save_version=0
    bpy.ops.wm.save_as_mainfile(filepath=str(MASTER/'birchfold_blockout.blend'),compress=True)
    for i,cam in enumerate((top,vista,tactical),1):
        scene.frame_set(i);scene.camera=cam;scene.render.filepath=str(OUT/(cam.name+'.png'));bpy.ops.render.render(write_still=True)
