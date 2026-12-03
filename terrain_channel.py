"""Stage 3 terrain and incised stream. Build in the active scene; no file output."""
import json
from pathlib import Path

import bpy
import numpy as np
import OpenImageIO as oiio


SIZE = np.array([500., 325.])


def _raster(path, size):
    image = oiio.ImageBuf(str(path))
    pixels = image.get_pixels(oiio.FLOAT)
    if pixels is None or pixels.shape != (size[1], size[0], 1):
        raise ValueError(f'{path}: expected {size} grayscale; {image.geterror()}')
    return np.ascontiguousarray(pixels[::-1, :, 0])  # North-first file → +Y rows.


def _sample(img, x, y):
    u = np.clip(x / SIZE[0], 0, 1) * (img.shape[1]-1)
    v = np.clip(y / SIZE[1], 0, 1) * (img.shape[0]-1)
    i, j = np.minimum(u.astype(int), img.shape[1]-2), np.minimum(v.astype(int), img.shape[0]-2)
    a, b = u-i, v-j
    return (1-b)*((1-a)*img[j,i] + a*img[j,i+1]) + b*((1-a)*img[j+1,i] + a*img[j+1,i+1])


def _smooth(lo, hi, t):
    t = np.clip((t-lo)/(hi-lo), 0, 1)
    return t*t*(3-2*t)


def _grain(x, y, seed):
    # Interpolated lattice noise: a reproducible relief field rather than rendered bump.
    lattice = np.random.default_rng(seed).uniform(-1., 1., (193, 193))
    lattice[-1,:] = lattice[0,:]; lattice[:,-1] = lattice[:,0]
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    a, b = _smooth(0, 1, x-i), _smooth(0, 1, y-j)
    i %= 192; j %= 192
    return (1-b)*((1-a)*lattice[j,i]+a*lattice[j,i+1]) + b*((1-a)*lattice[j+1,i]+a*lattice[j+1,i+1])


def _chain(line):
    return np.r_[0., np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]


def _nearest_chain(x, y, line, chain):
    # Only cells near each individual short surveyed segment can be in its bed.
    inv_cell = (np.array(x.shape[::-1])-1)/SIZE
    dist2 = np.full(x.shape, np.inf); along = np.zeros(x.shape)
    for a, b, s0, ds in zip(line, line[1:], chain, np.diff(chain)):
        xmin,ymin = np.maximum(0, np.floor((np.minimum(a,b)-12)*inv_cell).astype(int))
        xmax,ymax = np.ceil((np.maximum(a,b)+12)*inv_cell).astype(int)+1
        if ymin >= ymax or xmin >= xmax:
            continue
        region = np.s_[ymin:ymax,xmin:xmax]; dx, dy = x[region]-a[0], y[region]-a[1]
        tx, ty = (b-a)/ds
        ds_near = np.clip(dx*tx+dy*ty, 0, ds)
        d2 = (dx-ds_near*tx)**2 + (dy-ds_near*ty)**2
        closer = d2 < dist2[region]
        np.copyto(along[region], s0+ds_near, where=closer); np.minimum(dist2[region], d2, out=dist2[region])
    return along


def _station(xy, line, chain):
    seg = np.diff(line, axis=0); ds = np.diff(chain)
    t = np.clip(np.sum((xy-line[:-1])*seg, axis=1)/ds**2, 0, 1)
    ix = np.argmin(np.linalg.norm(line[:-1]+t[:,None]*seg-xy, axis=1))
    return chain[ix]+t[ix]*ds[ix]


def _strata(x, y, site):
    # Oblique, joint-broken shelves. Each terminates along strike, unlike radial terraces.
    dx, dy = x-site[0], y-site[1]
    strike, cross = .40*dx+.92*dy, -.92*dx+.40*dy
    fault = .75*_grain(strike/3.6, cross/5.8, 52) + .31*np.sin(.72*strike)
    q = cross+fault
    end = _smooth(-13,-7,strike+.23*cross)*(1-_smooth(6,15,strike-.28*cross))
    west = (1.65*_smooth(.4,1.23,q) + 1.18*_smooth(3.8,4.5,q+.42*np.sin(.4*strike))
            + .83*_smooth(7.6,8.2,q-.19*strike)) * (1-_smooth(9,19,q))*end
    east = 1.25*_smooth(2.1,3.0,-q+.24*strike)*(1-_smooth(5,12,-q))*_smooth(-10,-6,strike)*(1-_smooth(0,6,strike))
    joints = .26*np.exp(-((strike-.48*cross+1.8+.35*np.sin(.82*cross))/.63)**2)
    return (west+east)*(1-joints+.085*_grain(strike/3.4, cross/.82, 170))


def _grid(name, collection, xyz, uv, uv_name):
    ny, nx, _ = xyz.shape; count = (nx-1)*(ny-1)
    p = np.arange(nx*(ny-1),dtype=np.int32).reshape(ny-1,nx)[:,:-1].ravel()
    corners = np.column_stack((p,p+1,p+nx+1,p+nx)).ravel()
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(nx*ny); mesh.vertices.foreach_set('co',xyz.astype('f').ravel())
    mesh.loops.add(4*count); mesh.loops.foreach_set('vertex_index',corners)
    mesh.polygons.add(count); mesh.polygons.foreach_set('loop_start',np.arange(count,dtype=np.int32)*4)
    mesh.polygons.foreach_set('use_smooth',np.ones(count,bool)); mesh.update(calc_edges=True)
    layer = mesh.uv_layers.new(name=uv_name)
    layer.uv.foreach_set('vector',uv.reshape(-1,2)[corners].astype('f').ravel())
    obj = bpy.data.objects.new(name,mesh); collection.objects.link(obj)
    return obj


def _banks(scene, terrain, bed, line, source, village):
    # Clip the polyline at the page, not its individual off-page vertices.
    end = np.flatnonzero(line[:,1] < 0)[0]
    a,b = line[end-1:end+1]; outlet = a+(b-a)*a[1]/(a[1]-b[1]); outlet[1] = 0
    line = np.vstack((line[:end],outlet)); chain = _chain(line)
    # Retain exact original junctions; skip near-identical supplemental samples there.
    extra = np.arange(0,chain[-1],.30); jj = np.searchsorted(chain,extra).clip(1,len(chain)-1)
    v = np.sort(np.r_[chain,extra[(extra-chain[jj-1]>.08)&(chain[jj]-extra>.08)]])
    xy = np.column_stack([np.interp(v,chain,line[:,i]) for i in (0,1)])
    # Spread the SVG's one C→Q corner across the transect frames, without moving its thalweg.
    t = np.column_stack([np.interp(v+1.15,chain,line[:,i])-np.interp(v-1.15,chain,line[:,i]) for i in (0,1)])
    t /= np.linalg.norm(t,axis=1)[:,None]
    n = np.column_stack((-t[:,1],t[:,0]))
    # The last oblique transect lies on the page boundary, so even its outer lip is grounded.
    n -= _smooth(chain[-1]-4,chain[-1],v)[:,None]*t*(n[:,1]/np.where(abs(t[:,1])>.001,t[:,1],1))[:,None]
    n[-1,1] = 0
    bpy.context.view_layer.update(); graph = bpy.context.evaluated_depsgraph_get()
    evaluated = terrain.evaluated_get(graph)
    def hit(p):
        start = (p[0],p[1],160.); down = (0.,0.,-1.)
        yes, loc, _, _, obj, _ = scene.ray_cast(graph,start,down)
        if not yes or obj.original != terrain:
            yes, loc, _, _ = evaluated.ray_cast(start,down)
        if not yes:
            raise ValueError(f'No terrain below {p}')
        return loc.z
    # The shoulder is the actual surface at ~quarter bed-mask coverage (nearly uncut).
    samples = np.arange(.4,5.61,.1); shoulders=[]
    for side in (1,-1):
        probe = xy[:,None,:]+side*n[:,None,:]*samples[None,:,None]
        weight = _sample(bed,probe[:,:,0],probe[:,:,1]); j = np.argmax(weight<.245,axis=1)
        if np.any(j==0): raise ValueError('Missing surveyed bed-mask shoulder')
        rows=np.arange(len(v)); a,b = weight[rows,j-1],weight[rows,j]
        w = samples[j-1]+.1*(a-.245)/(a-b)
        shoulders.append(np.array([hit(p) for p in xy+side*n*w[:,None]]))
    level = (shoulders[0]+shoulders[1])*.5-.445
    # Average survey-scale roughness, then remove tiny DEM countergrades (not the overall fall).
    sv=np.arange(0.,v[-1]+.2,.2); h=np.interp(sv,v,level); kernel=np.array([1,2,3,4,3,2,1])/16
    level=np.interp(v,sv,np.convolve(np.pad(h,3,mode='edge'),kernel,'valid'))
    level=np.minimum.accumulate(level+.005*v)-.005*v
    # A round wetted spring head ends at the *measured* uphill closure of the existing bed mask.
    def head_gap(d):
        return level[0]+.035*d-hit(xy[0]-d*t[0])
    lo,hi=0.,.25
    while head_gap(hi)>0 and hi<7:
        lo,hi=hi,hi+.25
    if head_gap(hi)>0: raise ValueError('Spring did not close inside its surveyed mask cap')
    for _ in range(13):
        mid=(lo+hi)*.5
        if head_gap(mid)>0: lo=mid
        else: hi=mid
    cap=np.r_[max(0.,lo-.006),np.arange(.24,lo-.03,.24)[::-1]]
    xy=np.vstack((xy[0]-cap[:,None]*t[0],xy)); n=np.vstack((np.tile(n[0],(len(cap),1)),n))
    level=np.r_[level[0]+.035*cap,level]; v=np.r_[-cap,v]; v-=v[0]
    u=np.array([0.,.25,.5,.75,1.]); water=np.empty((len(v),5,3)); water[:,:,2]=level[:,None]
    for i,(p,axis,h) in enumerate(zip(xy,n,level)):
        for side,cols in ((1,[0,1]),(-1,[4,3])):
            # Solve terrain/water intersection on each bank separately; hide the last few mm under soil.
            lo,hi=0.,.45
            while hit(p+side*hi*axis)<h and hi<6: lo,hi=hi,hi+.45
            if hit(p+side*hi*axis)<h: raise ValueError(f'Bank not found near {p} at {v[i]:.2f} m')
            for _ in range(10):
                mid=(lo+hi)*.5
                if hit(p+side*mid*axis)<h: lo=mid
                else: hi=mid
            water[i,cols,:2]=p+side*(hi+.034)*np.array([[1],[.5]])*axis
            water[i,cols[0],2]-=.012
        water[i,2,:2]=p
    uv=np.stack(np.broadcast_arrays(u[None,:],v[:,None]),axis=-1)
    source+=cap[0]; village+=cap[0]
    stain=np.interp(v,[0,source,source+3.5,source+19,village,v[-1]],[0,0,1,1,.30,.24])
    return water,uv,np.broadcast_to(stain[:,None],water.shape[:2]),source,village


def build_geometry(scene, collection, DATA):
    """Return Terrain_Surface and Stream_Water in collection; DATA is the 01_data directory."""
    data=Path(DATA)
    def load(name): return json.loads((data/name).read_text(encoding='utf-8'))
    meta=load('terrain_meta.json'); bed=_raster(data/'stream_bed_mask.png',(2048,1332))
    dem=_raster(data/'heightmap_16bit.png',meta['size_px'])*(meta['max_z']-meta['min_z'])+meta['min_z']
    line=np.array(load('roads_water.json')['paths']['waterway']); chain=_chain(line)
    if not (np.isfinite(line).all() and np.all(np.diff(chain)>0) and np.allclose(meta['size_m'],SIZE)
            and line[0,1]>0>line[-1,1] and np.isfinite(dem).all()): raise ValueError('Invalid survey geometry')
    sites={s['id']:s['xy'] for s in load('placements.json')['sites']}
    source,village=(_station(sites[k],line,chain) for k in ('05','02'))
    if not 0<source<village: raise ValueError('Expected surveyed upstream 05 → downstream 02')
    ny,nx=dem.shape; x,y=np.meshgrid(np.linspace(0,SIZE[0],nx),np.linspace(0,SIZE[1],ny))
    m=_sample(bed,x,y); v=_nearest_chain(x,y,line,chain)
    # Damp but do not erase natural crossfall beyond the incised channel's two shoulders.
    crest=np.interp(v,chain,_sample(dem,*line.T)); crest-=.16*_smooth(source+.8,source+1.7,v)*(1-_smooth(source+4,source+10,v))
    micro=(.105*_grain(x/9.5,y/7.3,10)+.059*_grain((x+.32*y)/3.4,y/2.8,13)
           +.025*_grain(x/1.15,(y-.25*x)/1.26,19))
    balanced=_smooth(.045,.25,m)
    z=(dem+micro)*(1-balanced)+(crest+.027*_grain(x/2.9,y/3.6,70))*balanced
    z+=_strata(x,y,sites['05'])*(1-_smooth(.065,.205,m))
    cut=(1.32+.14*np.sin(v/19+.5*np.sin(v/13))+.11*np.sin(v/5.8)) * _smooth(.19,.95,m)
    z-=cut
    xy=np.stack((x,y),axis=-1); land=_grid('Terrain_Surface',collection,np.dstack((x,y,z)),xy/SIZE,'MapUV')
    water,uv,stain,source,village=_banks(scene,land,bed,line,source,village)
    stream=_grid('Stream_Water',collection,water,uv,'Flow')
    attr=stream.data.attributes.new('BlightFlow','FLOAT','POINT'); attr.data.foreach_set('value',stain.astype('f').ravel())
    stream['source_05_flow_m']=source; stream['site_02_flow_m']=village
    return land,stream
