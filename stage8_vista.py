"""Stage 8: a surveyed, UV-mapped annulus, with a separate real aerial seam inspection."""
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

import bpy
import numpy as np
import OpenImageIO as oiio
from mathutils import Vector
from mathutils.bvhtree import BVHTree

import blf
import imbuf
from terrain_channel import _grain, _sample, _smooth
from unity7_terrain import MASTER, _world

NAME = 'Vista_Surround_Mountains'
SIZE = 2800.


def _landform(x, y, grid, center):
    """Continue measured slopes first, then transition to individually oriented watersheds."""
    h = grid[:, :, 2]; w, n = center * 2
    ex, ey = np.clip(x, 0, w), np.clip(y, 0, n)
    dx, dy = x-ex, y-ey; d = np.hypot(dx, dy)
    e = _sample(h, ex, ey); k = np.minimum(1., 5./np.maximum(d, .0001))
    near = e + (e-_sample(h, ex-dx*k, ey-dy*k))*np.exp(-d/24)
    x, y = x-center[0], y-center[1]
    f = _grain(x/284, y/263, 83); g = _grain(x/150, y/153, 21)
    u = x+86*f+25*g; v = y+117*_grain(x/331, y/277, 79)+21*_grain(x/171, y/96, 39)
    mass = np.zeros(np.broadcast_shapes(x.shape, y.shape))
    # Eastings, northings, spine bearing, half-length, flank run and prominence in metres.
    for px, py, angle, length, width, peak in (
            (-834, -295, 63, 369, 175, 167), (-916, 248, 112, 348, 177, 224),
            (-659, 719, 143, 365, 206, 218), (-286, 1027, 32, 435, 169, 294),
            (156, 827, -43, 323, 135, 199), (501, 1144, 8, 358, 172, 267),
            (884, 482, 59, 362, 157, 255), (959, -124, 108, 396, 184, 182),
            (645, -738, -24, 311, 198, 87), (-589, -927, 14, 433, 205, 56),
            (-1233, 887, 76, 460, 235, 148), (1309, -685, 34, 393, 256, 138)):
        c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle)); a, b = u-px, v-py
        along, across = (a*c+b*s)/length, (-a*s+b*c)/width
        mass += peak*np.exp(-1.05*along**2-1.2*abs(across)**1.42)
    spur = _grain((u+.23*v)/89, (v-.18*u)/137, 92)
    crag = _grain((u-.35*v)/51, (v+.35*u)/91, 5)
    base = 21 + 27*_smooth(-490, 580, y) + 13*f + 8*g
    far = base + mass*(1.02+.19*f+.12*g-.21*abs(spur)+.065*crag) + 7*spur + 3*crag
    return near + (far-near)*_smooth(0, 197, d)


def _mesh(scene, ground, grid, col, center):
    # Keep every original boundary vertex. Zipper strips decimate away from the join, not ON it.
    xmin, ymin, _ = grid.min(axis=(0, 1)); xmax, ymax, top = grid.max(axis=(0, 1))
    dx, dy = (SIZE/2-center); nx, ny = grid.shape[1]-1, grid.shape[0]-1
    deps = bpy.context.evaluated_depsgraph_get()
    def height(x, y):
        hit, p, _, _, ob, _ = scene.ray_cast(deps, (float(x), float(y), top+5), (0, 0, -1))
        if not hit or ob.original != ground: raise ValueError(f'No master surface at {x}, {y}')
        return p.z
    rings = [(-10, (43, 27)), (-8, (36, 23)), (-6, (40, 26)), (-3, (40, 26)), (-1, (40, 26)), (0, (nx, ny)),
             (2.4, (50, 33)), (7, (43, 27)), (16, (42, 33)), (33, (37, 31))]
    rings += [(d, (36, 34)) for d in np.linspace(53, dx, 21)]
    coords, faces, old, rows = [], [], None, []
    for d, (ew, ns) in rings:
        sy = d+(dy-dx)*max(0, (d-33)/(dx-33)); corners = np.array([
            (xmin-d, ymin-sy), (xmax+d, ymin-sy), (xmax+d, ymax+sy), (xmin-d, ymax+sy)])
        sides = []; start = len(coords)
        for side, count in enumerate((ew, ns, ew, ns)):
            t = np.arange(count)/count; side_start = len(coords)
            if d == 0:
                pts = (grid[0, :-1], grid[:-1, -1], grid[-1, :0:-1], grid[:0:-1, 0])[side]
            else:
                a, b = corners[side], corners[(side+1)%4]
                if d <= 7:
                    # Adaptive lateral samples protect the sub-metre incised creek without wasting triangles on flats.
                    k = int(np.ceil(np.linalg.norm(b-a)/count/.47)); fine_t=np.linspace(0,1,k*count+1)
                    xx,yy=(a+fine_t[:,None]*(b-a)).T
                    zz=_sample(grid[:,:,2],xx,yy) if d<0 else _landform(xx,yy,grid,center)
                    knots=[]
                    def refine(i,j):
                        if j-i>1:
                            error=abs(zz[i:j+1]-np.linspace(zz[i],zz[j],j-i+1)); m=int(np.argmax(error))
                            if error[m]>(.035 if np.max(abs(np.diff(zz[i:j+1])))>.125 else .17):
                                refine(i,i+m);refine(i+m,j);return
                        knots.append(i)
                    for i in range(0,k*count,k): refine(i,i+k)
                    t=fine_t[knots]
                xy = a+t[:, None]*(b-a); x, y = xy.T
                if d > 33:
                    jitter = 13*_smooth(33, 310, d)*(1-_smooth(dx-100, dx, d))
                    x, y = x+jitter*_grain(x/75, y/63, 49), y+jitter*_grain(x/83, y/64, 8)
                z = (np.array([height(a,b) for a,b in zip(x,y)]) - np.interp(d, [-10,-8,-6,-3,-1], [.45,.58,.63,.56,.65])
                     if d < 0 else _landform(x,y,grid,center))
                pts = np.column_stack((x, y, z))
            coords.extend(pts); sides.append((np.arange(side_start,len(coords)+1),np.r_[t,1.]))
        sides[-1][0][-1] = start; rows.append(slice(start, len(coords)))
        if old is not None:
            for (inner,ti), (outer,to) in zip(old, sides):
                i = j = 0; ni, nj = len(inner)-1, len(outer)-1
                while i < ni or j < nj:
                    if j == nj or (i < ni and ti[i]+ti[i+1] < to[j]+to[j+1]):
                        faces.append((inner[i], outer[j], inner[i+1])); i += 1
                    else:
                        faces.append((inner[i], outer[j], outer[j+1])); j += 1
        old = sides
    xyz = np.asarray(coords, 'f'); tri = np.asarray(faces, 'i')
    # The skyline is coarser than the survey. Remove isolated one-triangle summits, not whole spurs.
    far = _smooth(35,260,np.linalg.norm(np.maximum(abs(xyz[:,:2]-center)-center,0),axis=1))
    i,j=tri.ravel(),tri[:,[1,2,0]].ravel(); weight=1/np.linalg.norm(xyz[i,:2]-xyz[j,:2],axis=1)
    den=np.bincount(i,weight,minlength=len(xyz))+np.bincount(j,weight,minlength=len(xyz))
    for _ in range(2):
        z=xyz[:,2]; mean=(np.bincount(i,weight*z[j],minlength=len(z))+np.bincount(j,weight*z[i],minlength=len(z)))/den
        z+=.35*far*(mean-z)
    q = xyz[tri]; norm = np.cross(q[:,1]-q[:,0], q[:,2]-q[:,0]); nz = norm[:,2]
    assert 10000 <= len(tri) <= 16000 and np.isfinite(xyz).all() and nz.min() > 0, (len(tri),nz.min())
    mesh = bpy.data.meshes.new(NAME); mesh.from_pydata(xyz.tolist(), [], faces); mesh.update()
    mesh.polygons.foreach_set('use_smooth', np.ones(len(tri), bool)); uv = mesh.uv_layers.new(name='World_East_North')
    uv.uv.foreach_set('vector', ((xyz[tri, :2]-(center-SIZE/2))/SIZE).astype('f').ravel())
    # Match the source shading normal too; the buried underside must not tilt the visible seam lighting.
    original_n=np.empty(grid.shape,'f');ground.data.vertices.foreach_get('normal',original_n.ravel())
    seam_row=next(k for k,(d,_) in enumerate(rings) if d==0); edge=xyz[rows[seam_row]]
    edge_n=np.concatenate((original_n[0,:-1],original_n[:-1,-1],original_n[-1,:0:-1],original_n[:0:-1,0]))
    normal=np.empty_like(xyz);mesh.vertices.foreach_get('normal',normal.ravel());normal[rows[seam_row]]=edge_n
    mesh.normals_split_custom_set_from_vertices(normal.tolist())
    rlo, rhi = xyz.min(0), xyz.max(0); assert np.allclose(rhi[:2]-rlo[:2], [SIZE,SIZE])
    inner = xyz[rows[0]]; bury = np.array([height(x,y)-z for x,y,z in inner]); assert np.allclose(bury,.45,atol=.00002)
    skirt=BVHTree.FromPolygons(xyz.tolist(),faces,all_triangles=True);clear=[]
    for inset in np.r_[.025,.10,.25,.5,.75,np.arange(1.,10.,.5),9.975]:
        corners=np.array([(inset,inset),(xmax-inset,inset),(xmax-inset,ymax-inset),(inset,ymax-inset)])
        for a,b in zip(corners,np.roll(corners,-1,axis=0)):
            count=int(np.ceil(np.linalg.norm(b-a)/.5))
            for x,y in a+((np.arange(count)+.25)/count)[:,None]*(b-a):
                p=skirt.ray_cast((x,y,top+5),(0,0,-1))[0]
                if p is None: raise ValueError(f'Open skirt at {(x,y)}')
                clear.append(height(x,y)-p.z)
    assert min(clear)>-.001, min(clear)
    ring = bpy.data.objects.new(NAME, mesh); col.objects.link(ring)
    outer = xyz[np.hypot(*(xyz[:,:2]-center).T)>370]; ax, ay = (outer[:,:2]-center).T
    peaks = {k:float(np.max(outer[mask,2])) for k, mask in (('W',-ax>abs(ay)),('E',ax>abs(ay)),('N',ay>abs(ax)),('S',-ay>abs(ax)))}
    assert min(peaks[k] for k in 'WEN') > peaks['S']+50
    return ring, dict(vertices=len(xyz), triangles=len(tri), bounds_blender=[rlo.tolist(),rhi.tolist()],
        terrain_bounds_blender=[grid.min((0,1)).tolist(),grid.max((0,1)).tolist()], terrain_shape_yx=[ny+1,nx+1],
        outer_span_m=[SIZE,SIZE], center_blender_xy=center.tolist(), terrain_edge_samples=len(edge),
        edge_height_range_m=[float(edge[:,2].min()),float(edge[:,2].max())], inset_m=10.,
        inner_bury_range_m=[float(bury.min()),float(bury.max())], overlap_rays=len(clear),
        overlap_clearance_range_m=[min(clear),max(clear)], ridge_peaks_m=peaks,
        max_face_slope_deg=float(np.degrees(np.arctan2(np.linalg.norm(norm[:,:2],axis=1),nz)).max()),
        edge_corner_heights_SW_SE_NE_NW_m=grid[[0,0,ny,ny],[0,nx,nx,0],2].tolist())


def _render(scene, path, wh, samples, fmt='PNG'):
    r = scene.render; r.resolution_x, r.resolution_y = wh; r.resolution_percentage = 100
    r.image_settings.file_format = fmt; r.image_settings.color_mode = 'RGB'; r.filepath = str(path)
    scene.cycles.samples = samples; scene.cycles.use_denoising = samples > 2
    if 'FINISHED' not in bpy.ops.render.render(write_still=True): raise OSError(f'Render failed: {path}')


def _survey_color(scene, ground, ring, camera, center, tmp):
    """One orthographic emission bake: actual survey layers inside, Stage 5's continuous meadow outside."""
    original = ground.active_material; probe = original.copy(); ground.active_material = probe
    t = probe.node_tree; emission = t.nodes.new('ShaderNodeEmission')
    t.links.new(t.nodes['Principled BSDF'].inputs['Base Color'].links[0].from_socket, emission.inputs['Color'])
    t.links.new(emission.outputs[0], t.nodes['Material Output'].inputs['Surface'])
    turf=bpy.data.materials.new('Stage 5 meadow survey'); ring.data.materials.append(turf)
    tree=turf.node_tree; node=tree.nodes.new;link=tree.links.new; meadow=node('ShaderNodeGroup')
    meadow.node_tree=t.nodes['01 Meadow'].node_tree;position=node('ShaderNodeNewGeometry').outputs['Position'];link(position,meadow.inputs['Position'])
    for port in ('Macro','Patch','Grain'):
        source=t.nodes['01 Meadow'].inputs[port].links[0].from_node;noise=node('ShaderNodeTexNoise')
        for key in ('Scale','Detail','Roughness','Lacunarity','Distortion'): noise.inputs[key].default_value=source.inputs[key].default_value
        link(position,noise.inputs['Vector']);link(noise.outputs['Factor'],meadow.inputs[port])
    emit=node('ShaderNodeEmission');link(meadow.outputs['Albedo'],emit.inputs['Color']);link(emit.outputs[0],tree.nodes['Material Output'].inputs['Surface'])
    camera.location = (*center, 510); camera.rotation_euler = (0,0,0); camera.data.type = 'ORTHO'; camera.data.ortho_scale = 800.
    path = tmp/'survey.exr'
    try:
        _render(scene, path, (1024,666), 2, 'OPEN_EXR')
        a = oiio.ImageBuf(str(path)).get_pixels(oiio.FLOAT)[:, :, :3][::-1].copy()
        assert np.isfinite(a).all() and np.std(a)>.01
        return a
    finally:
        ground.active_material = original; ring.data.materials.clear()


def _albedo(path, ring, center, survey):
    n = 2048; axis = ((np.arange(n)+.5)/n-.5)*SIZE; x = axis[None,:]+center[0]; y = axis[:,None]+center[1]
    # Bake altitude and smooth surface aspect from the delivered triangles, not the denser design function.
    mesh=ring.data; xyz=_world(ring); normals=np.empty((len(xyz),3),'f');mesh.vertices.foreach_get('normal',normals.ravel())
    tri=np.empty(len(mesh.loops),'i');mesh.loops.foreach_get('vertex_index',tri)
    xy=((xyz[:,:2]-center)/SIZE+.5)*n-.5; values=np.column_stack((xyz[:,2],-normals[:,:2]/np.maximum(.06,normals[:,2:3])))
    field=np.zeros((n,n,3),'f');rgb=np.empty((n,n,3),'uint8')
    for ids in tri.reshape(-1,3):
        p=xy[ids];x0,y0=np.maximum(np.ceil(p.min(0)).astype(int),0);x1,y1=np.minimum(np.floor(p.max(0)).astype(int)+1,n)
        if x0>=x1 or y0>=y1: continue
        a,b=p[1]-p[0],p[2]-p[0]; u=np.arange(x0,x1)-p[0,0];v=np.arange(y0,y1)[:,None]-p[0,1]; det=a[0]*b[1]-a[1]*b[0]
        w1=(u*b[1]-v*b[0])/det;w2=(v*a[0]-u*a[1])/det; inc=(w1>=-1e-6)&(w2>=-1e-6)&(w1+w2<=1.000001)
        c,f,g=values[ids];np.copyto(field[y0:y1,x0:x1], c+w1[...,None]*(f-c)+w2[...,None]*(g-c),where=inc[...,None],casting='unsafe')
    z,gx,gy=field.transpose(2,0,1)
    def mix(a,b,weight): return a+(b-a)*np.clip(weight,0,1)[...,None]
    def color(*values): return np.array(values)/255.
    for i in range(0,n,64):
        sl=slice(i,i+64); yy=y[sl]; h=z[sl]
        slope = np.hypot(gx[sl], gy[sl]); aspect = (gx[sl]*.48+gy[sl]*.88)/(slope+.13)
        c = _grain(x/103, yy/89, 191); p = _grain((x+15*c)/28,(yy-8*c)/32,87); fine = _grain(x/5.2, yy/4.7, 144)
        crown = _grain((x+2*p)/3.4,(yy-2*c)/3.7,71)
        forest = mix(color(41,62,56),color(110,121,86),.46+.17*c+.18*p+.21*fine+.20*crown)
        dry = mix(color(102,94,68),color(169,149,103),.52+.23*c+.22*p+.10*fine+.065*crown)
        warm = .39+.31*aspect+.14*c+.14*p+.04*fine + .23*_smooth(35,174,h)
        rgb01 = mix(forest, dry, _smooth(.14,.79,warm))
        vein = _grain((x+.42*yy)/6.9, (yy-.31*x)/20.4,125)
        bed = np.sin(.36*h+.040*x-.096*yy+5*p+1.4*fine)
        rock = mix(color(80,88,92),color(169,164,150),.51+.22*p+.16*c+.18*vein+.11*fine+.07*bed)
        stone = _smooth(.44,.95,slope + .43*_smooth(126,284,h) + .14*p + .12*vein + .06*c)
        rgb01 = mix(rgb01,rock,stone)
        ex, ey = np.clip(x,0,2*center[0]), np.clip(yy,0,2*center[1]); dist = np.hypot(x-ex,yy-ey)
        def calibrated(xx,yy):
            # Match the orthographic camera's texel centres and the EXR's geographic aspect exactly.
            sh,sw=survey.shape[:2]; metres=800/sw
            u=((xx-center[0])/metres+(sw-1)/2)*500/(sw-1); v=((yy-center[1])/metres+(sh-1)/2)*325/(sh-1)
            return np.stack([_sample(ch,u,v) for ch in survey.transpose(2,0,1)],axis=-1)
        source=mix(calibrated(ex,ey),calibrated(x,yy),_smooth(.5,10,dist))
        srgb = np.where(source<=.0031308,source*12.92,1.055*np.maximum(source,0)**(1/2.4)-.055)
        rgb01 = mix(srgb,rgb01,_smooth(1,95,dist*(1+.30*c+.20*p)))
        rgb[sl] = np.rint(255*np.clip(rgb01,0,1)).astype('uint8')
    # Raster row zero is north. UV (0,0) is southwest in both Blender and Unity.
    buf=oiio.ImageBuf(np.ascontiguousarray(rgb[::-1]));buf.specmod().attribute('oiio:ColorSpace','sRGB')
    if not buf.write(str(path)): raise OSError(buf.geterror())


def _overview(scene, cam, col, center, tmp, path, look):
    sun=bpy.data.lights.new('Late afternoon', 'SUN'); light=bpy.data.objects.new(sun.name,sun); col.objects.link(light)
    light.rotation_euler=Vector((.81,.57,-.75)).to_track_quat('-Z','Y').to_euler(); sun.energy=3.7; sun.angle=.10; sun.color=(1.,.875,.73)
    world=scene.world.node_tree; bg=world.nodes['Background']; bg.inputs['Color'].default_value=(.46,.60,.77,1); bg.inputs['Strength'].default_value=.57
    # Sky gradient belongs to the camera rays only; daylight fill stays neutral across the terrain.
    tc=world.nodes.new('ShaderNodeTexCoord'); sep=world.nodes.new('ShaderNodeSeparateXYZ');world.links.new(tc.outputs['Generated'],sep.inputs[0]); ramp=world.nodes.new('ShaderNodeValToRGB');world.links.new(sep.outputs['Z'],ramp.inputs[0]); r=ramp.color_ramp.elements;r[0].color=(.80,.80,.73,1);r[1].position=.7;r[1].color=(.26,.45,.62,1)
    sky=world.nodes.new('ShaderNodeBackground');world.links.new(ramp.outputs[0],sky.inputs['Color']);sky.inputs[1].default_value=.9;switch=world.nodes.new('ShaderNodeMixShader');world.links.new(world.nodes.new('ShaderNodeLightPath').outputs['Is Camera Ray'],switch.inputs[0]);world.links.new(bg.outputs[0],switch.inputs[1]);world.links.new(sky.outputs[0],switch.inputs[2]);world.links.new(switch.outputs[0],world.nodes['World Output'].inputs['Surface'])
    def view(pos, target, wh, dest, ortho=None):
        cam.location=(* (center+pos[:2]),pos[2]); aim=Vector((* (center+target[:2]),target[2]));cam.rotation_euler=(aim-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.type='ORTHO' if ortho else 'PERSP';cam.data.lens=31
        if ortho: cam.data.ortho_scale=ortho
        _render(scene,dest,wh,8);look.pixels(dest,*wh)
        return oiio.ImageBuf(str(dest)).get_pixels(oiio.UINT8)[:,:,:3]
    wide=view((94,-1345,739),(0,220,111),(1536,650),tmp/'wide.png')
    detail=view((-25,-160,1120),(0,0,30),(840,408),tmp/'seam.png',864)
    oblique=view((525,-185,245),(145,142,54),(660,408),tmp/'saddle.png',355)
    # Only gutters and captions are composited. All three images show the exact same two mesh objects.
    canvas=np.empty((1210,1600,3),'uint8');canvas[:]=(24,31,32);canvas[73:723,32:1568]=wide;canvas[763:1171,32:872]=detail;canvas[763:1171,908:1568]=oblique
    if not oiio.ImageBuf(canvas).write(str(path)): raise OSError(path)
    image=imbuf.load(str(path)); font=blf.load('C:/Windows/Fonts/segoeui.ttf')
    with blf.bind_imbuf(font,image):
        for xx,yy,text,sz,tint in [(32,49,'BIRCHFOLD  /  SURROUNDING MOUNTAINS',28,(.91,.90,.82)),(1300,47,'FIELD SURVEY     /     02',18,(.83,.71,.50)),(33,751,'01   /   Master terrain + 10 m overlapping skirt',17,(.78,.82,.76)),(909,751,'02   /   North-east shoulder, oblique inspection',17,(.78,.82,.76)),(32,1197,'MASTER SURFACE   +   VISTA ANNULUS      /      HEADLESS CYCLES      /      WORLD-SPACE REGISTRATION',14,(.60,.69,.65))]:
            blf.size(font,sz);blf.position(font,xx,1210-yy,0);blf.color(font,*tint,1);blf.draw_buffer(font,text)
    imbuf.write(image,filepath=str(path))
    return look.pixels(path,1600,1210)


def build(out, previews):
    out, previews = Path(out).resolve(), Path(previews).resolve();out.mkdir(parents=True,exist_ok=True);previews.mkdir(parents=True,exist_ok=True)
    orig=bpy.context.scene;before=set(bpy.data.user_map());look=import_module('05b_lookdev_and_render')
    try:
        scene=bpy.data.scenes.new('Vista inspection');bpy.context.window.scene=scene;scene.unit_settings.system='METRIC';scene.unit_settings.scale_length=1.
        with bpy.data.libraries.load(str(MASTER),link=False) as (src,dst):
            if 'Terrain_Surface' not in src.objects: raise ValueError(f'Missing Terrain_Surface in {MASTER}')
            dst.objects=['Terrain_Surface']
        ground,=dst.objects
        # The only incoming modifier is vegetation scattering. Remove it BEFORE linking / depsgraph evaluation.
        if any(m.type!='NODES' or 'Birchfold living ground' not in m.name for m in ground.modifiers): raise ValueError('Unknown modifier on source terrain')
        ground.modifiers.clear();col=bpy.data.collections.new('01_Terrain');scene.collection.children.link(col);col.objects.link(ground);bpy.context.view_layer.update()
        grid=_world(ground).reshape(666,1024,3);lo,hi=grid.min((0,1)),grid.max((0,1));center=(hi[:2]+lo[:2])/2
        if not (np.isfinite(grid).all() and np.allclose(grid[:,:,0], np.linspace(0,500,1024)[None,:],atol=.0001) and np.allclose(grid[:,:,1],np.linspace(0,325,666)[:,None],atol=.0001)): raise ValueError('Master no longer has the surveyed regular world-coordinate grid')
        camcol=bpy.data.collections.new('05_Lighting_Cam');scene.collection.children.link(camcol);cam=bpy.data.objects.new('Survey aerial',bpy.data.cameras.new('Survey aerial'));camcol.objects.link(cam);scene.camera=cam;cam.data.clip_end=7300
        scene.world=bpy.data.worlds.new('Sky - field inspection');scene.world.use_nodes=True
        try: device=look.device(scene,'OPTIX')
        except (RuntimeError,TypeError): device=look.device(scene,'CPU')
        scene.cycles.max_bounces=2
        with TemporaryDirectory(prefix='vista-survey-') as tmp:
            tmp=Path(tmp); ring,metrics=_mesh(scene,ground,grid,col,center);survey=_survey_color(scene,ground,ring,cam,center,tmp)
            texture=out/'vista_surround_albedo.png'; _albedo(texture,ring,center,survey)
            mat=bpy.data.materials.new('MAT_Vista_Surround_Mountains');tex=mat.node_tree.nodes.new('ShaderNodeTexImage');tex.image=bpy.data.images.load(str(texture));tex.extension='EXTEND';bs=mat.node_tree.nodes['Principled BSDF'];bs.inputs['Roughness'].default_value=.95;mat.node_tree.links.new(tex.outputs['Color'],bs.inputs['Base Color']);ring.data.materials.append(mat)
            bpy.context.view_layer.objects.active=ring;ring.select_set(True);ground.select_set(False)
            fbx=out/(NAME+'.fbx')
            if 'FINISHED' not in bpy.ops.export_scene.fbx(filepath=str(fbx),use_selection=True,object_types={'MESH'},axis_forward='-Z',axis_up='Y',apply_unit_scale=True,global_scale=1.,apply_scale_options='FBX_SCALE_NONE',bake_space_transform=True,use_tspace=True,path_mode='RELATIVE',embed_textures=False,bake_anim=False,add_leaf_bones=False): raise OSError(f'FBX export failed: {fbx}')
            path=previews/'02_vista_skirt_seam_check.png';std=_overview(scene,cam,camcol,center,tmp,path,look)
        return dict(**metrics,name=NAME,fbx=fbx.name,albedo=texture.name,albedo_resolution=[2048,2048],material=mat.name,preview=path.name,preview_stdev=std,render_device=device,source='04_master/birchfold_master.blend:Terrain_Surface',uv='Planar U=east, V=north; [0,1] covers 2800 m on each axis.',surface_contact='Every original outer-edge vertex including four corners is shared in position; 10 m inset follows true scene ray height minus 0.45 m.')
    finally:
        bpy.context.window.scene=orig;bpy.data.batch_remove(ids=set(bpy.data.user_map())-before)
