"""Seat the sixteen survey buildings. Blender --background --python <script> [-- <master-copy.blend>]."""
import json
import math
import sys
from pathlib import Path
from random import Random

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qa_stage1 import xyz
from stage4_site import MASTER, ROOT, clear_owned, close_ground, ground, owned_folder, put
from terrain_channel import _raster, _sample, _smooth

DATA = ROOT / '01_data'
SINK = .11
OWNER = '04a · surveyed buildings'
# Real foundation half extents and entry geometry, in the libraries' finished-floor datum.
# Entry = sill xy/z, first accessible tread xy/z, clear width. The church opens west.
FORM = {
    'A': ('Asset_Farmhouse_A', 4, 5, 1.5, (-1.68,-5,.12), (-1.63,-7.55,-.39), 1.65),
    'B': ('Asset_Farmhouse_B', 6, 3.5, 1.5, (2.78,-3.5,.035), (2.78,-3.82,.035), 3.04),
    'C': ('Asset_Farmhouse_C', 3.5, 3, 1.5, (-1.25,-3,.28), (-1.25,-4.38,-.23), 1.62),
    'D': ('Asset_Hay_Shed', 4, 3, 1.5, (0,-3,0), (0,-3.32,0), 6.9),
    'X': ('Asset_Wooden_Church', 8.12, 4.79, 3, (-8,0,.10), (-12.43,0,-1.118), 3.25),
}
# Secondary supports outside the main rectangle: porch, hearth, wood rack, landing and stair cheeks.
EXTRA = {'A': [(-3.05,-6.61),(-.21,-6.61),(3.56,-6.45)],
         'B': [(-5.47,-5.34),(-.30,-5.34)], 'C': [(-1.91,-3.47),(-.59,-3.47)],
         'D': [], 'X': [(-10.15,-2.03),(-10.15,2.03),(-12.5,-1.77),(-12.5,1.77)]}


def variant(p):
    if p['id'] == 'church_01': return 'X'
    if p['id'] == 'house_15': return 'D'
    return 'B' if p['scale'] >= 1 else 'A' if p['scale'] >= .80 else 'C'


def frame(p):
    x,y = p['xy']; a = math.radians(p['rotation_deg']); s = p['scale']
    c,n = math.cos(a)*s, math.sin(a)*s
    return lambda u,v: (x+c*u-n*v, y+n*u+c*v)


def access_samples(p):
    code = variant(p); _,hx,hy,_,door,tip,width = FORM[code]
    rim = [(a,t) for a in (-hx,hx) for t in np.linspace(-hy,hy,1+math.ceil(2*hy/.4))]
    rim += [(t,b) for b in (-hy,hy) for t in np.linspace(-hx,hx,1+math.ceil(2*hx/.4))]
    rim += EXTRA[code]
    # Sample across (not just at the centre of) the actual sill and first accessible tread.
    def cross(pt, span):
        return [(pt[0]+(code!='X')*t, pt[1]+(code=='X')*t) for t in np.linspace(-span/2,span/2,9)]
    return rim, cross(door,min(width,2.20) if code=='X' else width*.9), cross(tip,width*.9)


def groundwork(land, entries):
    if not np.array_equal(np.asarray(land.matrix_world), np.eye(4)):
        raise ValueError('Expected Stage 3 terrain in world metres')
    mesh = land.data; pts = xyz(land)
    def apply():
        close_ground(); mesh.vertices.foreach_set('co',pts.ravel()); mesh.update(); bpy.context.view_layer.update()
    # Undo only our exact previous edits. Never overwrite a later author's change in the same cells.
    if '04a_vertex' in mesh:
        idx = np.array(mesh['04a_vertex'],int)
        if not np.array_equal(pts[idx,2],mesh['04a_seated_z']):
            raise ValueError('04a terrace changed since the previous run; resolve overlapping edits before saving')
        pts[idx,2] = mesh['04a_original_z']; apply()
    old = pts[:,2].copy()
    masks = [_raster(DATA / (n+'_mask.png'), (2048,1332)) for n in ('road','stream_bank')]
    reports = {}
    for p in entries:
        code = variant(p); _,hx,hy,depth,door,tip,width = FORM[code]
        s = p['scale']; x,y = p['xy']; z0 = ground(x,y)-SINK
        # If the first tread meets an immutable road, cut the building's seat, never lift the road.
        world = frame(p); pinned = []
        for uv in access_samples(p)[2]:
            xx,yy = world(*uv)
            if any(np.any(_sample(im,xx+np.array([0,1,-1,0,0]),yy+np.array([0,0,0,1,-1]))>0) for im in masks):
                pinned.append(z0+tip[2]*s-ground(xx,yy))
        shift = float(np.clip(0,.035-min(pinned),.25-max(pinned))) if pinned else 0.
        if code=='X' and not pinned:
            # Seven west-facing steps would run into the hill. Use the church's deep downhill plinth first.
            rim,_,steps = access_samples(p)
            spare = min(ground(*world(*uv)) for uv in rim)-(z0-depth*s)-.22
            approach = np.median([ground(*world(*uv)) for uv in steps])+.13-(z0+tip[2]*s)
            shift = float(np.clip(approach,0,max(0,spare)))
        # A survey anchor inside the road's feather cannot move by the whole cut/fill amount.
        if shift and any(np.any(_sample(im,x+np.array([-1.5,0,1.5]),y+np.array([[-1.5],[0],[1.5]]))>0) for im in masks):
            shift = 0.
        z0 += shift
        ix = np.flatnonzero((abs(pts[:,0]-x)<18)&(abs(pts[:,1]-y)<18))
        dx,dy = pts[ix,0]-x, pts[ix,1]-y; a = math.radians(p['rotation_deg']); c,n = math.cos(a), math.sin(a)
        u,v = (dx*c+dy*n)/s, (-dx*n+dy*c)/s
        rect = np.hypot(np.maximum(abs(u)-hx,0),np.maximum(abs(v)-hy,0))
        for px,py in EXTRA[code]: rect = np.minimum(rect,np.hypot(u-px,v-py))
        grade = pts[ix,2].astype(float)
        def trim(target, distance, blend=2.6):
            weight = 1-_smooth(.65,blend+abs(target-grade),distance*s)
            grade[:] += weight*(target-grade)
        trim(np.clip(grade,z0-depth*s+.20,z0+(.05 if code=='D' else .30)*s),rect)
        # Grade only the entry strip to the built stair profile; retain crossfall outside it.
        step = np.subtract(tip[:2],door[:2]); length = np.linalg.norm(step); tx,ty = step/length
        along = (u-door[0])*tx+(v-door[1])*ty
        across = abs(-(u-door[0])*ty+(v-door[1])*tx)
        dist = np.hypot(np.maximum(abs(along-length/2)-length/2,0),np.maximum(across-width/2,0))
        tread = z0+s*(door[2]+(tip[2]-door[2])*np.clip(along/length,0,1))
        trim(np.clip(grade,tread-.20,tread-.12),dist)
        # No edits under roads/banks **including** all nonzero quantised mask fringe. Protect the anchor ray.
        near = np.maximum(*[_sample(im,pts[ix,0],pts[ix,1]) for im in masks]); free = near == 0
        # Feather the last two grid cells before the mask, keeping every protected cell unchanged.
        ny = len(np.unique(pts[ix,1])); allowed = free.reshape(ny,-1); margin = allowed.astype(float)
        for _ in range(2):
            a = np.pad(allowed,1,mode='edge'); allowed = np.logical_and.reduce([a[j:j+ny,i:i+margin.shape[1]] for i,j in ((1,1),(1,0),(1,2),(0,1),(2,1))]); margin += allowed
        weight = _smooth(.85,max(1.65,min(hx,hy)*s if shift>0 else 0),np.hypot(dx,dy))
        before = pts[ix,2].copy(); pts[ix,2] += margin.ravel()/3*((grade-before)*weight+shift*(1-weight))
        change = pts[ix,2]-before
        assert not np.any(change[~free]); cell_area = 500*325/((1024-1)*(666-1))
        reports[p['id']] = {'vertices':int(np.count_nonzero(change)), 'cut_m3':round(float(np.maximum(-change,0).sum()*cell_area),3),
                             'fill_m3':round(float(np.maximum(change,0).sum()*cell_area),3), 'max_cut_m':round(float(-change.min()),3),
                             'max_fill_m':round(float(change.max()),3), 'anchor_adjust_m':round(shift,3)}
    changed = np.flatnonzero(pts[:,2] != old)
    mesh['04a_vertex'] = changed.tolist(); mesh['04a_original_z'] = old[changed].tolist(); mesh['04a_seated_z'] = pts[changed,2].tolist()
    apply(); return reports, masks


def dress(p, foliage, props, masks, rng):
    code=variant(p); _,hx,hy,*_ = FORM[code]; world=frame(p)
    # Hand-placed wall-side points: leave the front door, west church stairs and the narrative eaves clear.
    along = [-.76,-.30,.18,.69]; rng.shuffle(along); corners = []
    for t in along:
        corners.extend([(hx+1.25,t*hy), (t*hx,hy+1.25), (-hx-1.25,t*hy)])
    if code=='X': corners=[pt for pt in corners if pt[0]>-hx]
    if p['id']=='house_13': corners=[pt for pt in corners if pt[0]>=0]  # POI 02 occupies the northwest eaves.
    if p['id']=='house_01': corners=[pt for pt in corners if pt[0]<=0]  # R1 is due east.
    specs=[('yard','Asset_Village_Clutter' if code in ('B','D') else 'Asset_Rain_Barrel',props, .76 if code in ('B','D') else .88,.035),
           ('scree','Asset_Stream_Pebbles',props,.76,.045),('grass','Asset_Forest_Grass',foliage,1.42,.035),
           ('wall_weeds','Asset_Fern_Cluster' if code in ('A','X') else 'Asset_Forest_Grass',foliage,1.15,.027)]
    used=[]
    for suffix,asset,col,size,sink in specs:
        choices=[]
        for u,v in corners:
            # A kit includes a two-wheeled cart. Give it its own handstand rather than intersecting the wall.
            pad = 1.1 if suffix=='yard' and code in ('B','D') else 0
            xx,yy = world(u+math.copysign(pad,u) if abs(u)>hx else u, v+pad if v>hy else v)
            if all(math.hypot(xx-a,yy-b)>1.05 for a,b in used):
                road=max(float(_sample(im,np.asarray(xx),np.asarray(yy))) for im in masks)
                # Prefer flatter ground for rigid props; their small bearing footprint still follows the surveyed tangent.
                zx=(ground(xx+.45,yy)-ground(xx-.45,yy))/.90; zy=(ground(xx,yy+.45)-ground(xx,yy-.45))/.90
                choices.append((road*40+math.hypot(zx,zy)+rng.uniform(0,.12),xx,yy,zx,zy))
        _,xx,yy,zx,zy = min(choices); used.append((xx,yy))
        yaw=rng.uniform(-180,180); a=math.radians(yaw); bx=zx*math.cos(a)+zy*math.sin(a); by=-zx*math.sin(a)+zy*math.cos(a)
        tilt=(math.degrees(math.atan2(by, math.sqrt(1+bx*bx))),-math.degrees(math.atan(bx)))
        size *= rng.uniform(.9,1.05)
        if asset=='Asset_Rain_Barrel':
            # The water must be level. Bed the 0.309 m stave ring just below its lowest terrain contact.
            tilt=(0,0); radius=.309*size
            rim=min(ground(xx+radius*math.cos(t),yy+radius*math.sin(t)) for t in np.linspace(0,math.tau,32,endpoint=False))
            sink=max(.006,ground(xx,yy)-rim+.006)
            assert sink<.15, (p['id'],'barrel requires a flatter bearing')
        o=put(col,asset,p['id']+'__'+suffix,xx,yy,yaw=yaw,scale=size,tilt=tilt,sink=sink)
        o['building_id']=p['id']


def build(path):
    bpy.ops.wm.open_mainfile(filepath=str(path))
    scene=bpy.context.scene; land=scene.objects['Terrain_Surface']; root=scene.collection.children
    arch=root['02_Architecture']; clear_owned(arch,OWNER)
    foliage=owned_folder(root['03_Foliage'],'04a · wall foot vegetation'); props=owned_folder(root['04_Props'],'04a · occupied yards')
    places=json.loads((DATA/'placements.json').read_text(encoding='utf8')); entries=places['houses']+places['churches']
    assert [p['id'] for p in entries]==[f'house_{i:02}' for i in range(1,16)]+['church_01']
    reports,masks=groundwork(land,entries); rng=Random(4817)
    for p in entries:
        code=variant(p); asset,_,_,depth,door,tip,_ = FORM[code]; s=p['scale']; world=frame(p)
        obj=put(arch,asset,p['id'],*p['xy'],yaw=p['rotation_deg'],scale=s,sink=SINK)
        obj['stage4_collection_owner']=OWNER; obj['source_id']=p['id']; obj['foundation_depth_m']=depth*s
        rim,sill,step=access_samples(p)
        sample=lambda points: np.array([ground(*world(u,v)) for u,v in points])
        cover=sample(rim).min()-(obj.location.z-depth*s); sill_gap=obj.location.z+door[2]*s-sample(sill)
        tread_gap=obj.location.z+tip[2]*s-sample(step)
        obj['foundation_min_cover_m']=float(cover); obj['sill_clearance_m']=float(sill_gap.min())
        report=reports[p['id']]; report.update(variant=code, min_foot_cover_m=round(float(cover),3),
            sill_clearance_min_m=round(float(sill_gap.min()),3),first_tread_clearance_m=[round(float(v),3) for v in (tread_gap.min(),tread_gap.max())])
        print(p['id'],report,flush=True)
        assert cover>.025 and sill_gap.min()>=0 and tread_gap.min()>=-.02 and tread_gap.max()<.30, (p['id'],report)
        dress(p,foliage,props,masks,rng)
    arch['04a_earthworks_json']=json.dumps(reports,separators=(',',':'))
    close_ground(); bpy.context.view_layer.update()
    bpy.context.preferences.filepaths.save_version=0
    if 'FINISHED' not in bpy.ops.wm.save_as_mainfile(filepath=str(path),compress=True): raise RuntimeError(f'Save failed: {path}')


if __name__=='__main__':
    args=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
    if len(args)>1: raise SystemExit('Usage: [-- <master-copy.blend>]')
    build(Path(args[0]).resolve(strict=True) if args else MASTER)
