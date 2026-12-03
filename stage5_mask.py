"""Stage 5 atlas contract: R excludes trees, G excludes groundcover/bank stones, B permits dry field accents."""
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'01_data';OUT=DATA/'scatter_exclusion_mask.png'
SIZE=(2048,1332);SPAN=np.array([500.,325.]); STEP=SPAN/(np.array(SIZE)-1)


def raster(survey,path):
    from PIL import Image,ImageDraw
    import cv2
    from tempfile import NamedTemporaryFile
    w,h=SIZE;x=np.arange(w)[None,:]*STEP[0];y=(h-1-np.arange(h)[:,None])*STEP[1]
    def channel(name):
        with Image.open(DATA/(name+'_mask.png')) as im:
            assert im.size==SIZE and im.mode=='L', name
            return np.asarray(im).copy()
    def polygons(shapes):
        im=Image.new('L',SIZE);draw=ImageDraw.Draw(im)
        for poly in shapes:
            ij=np.round(np.asarray(poly)/STEP).astype(int);ij[:,1]=h-1-ij[:,1];draw.polygon(list(map(tuple,ij)),fill=1)
        return np.asarray(im,dtype=bool)
    def expand(mask,metres):
        # Atlas texels are square to 0.02%; round outwards by using the smaller pitch.
        return cv2.distanceTransform(np.uint8(~mask),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)<=metres/min(STEP)
    def disk(p,r):return (x-p[0])**2+(y-p[1])**2<r*r
    def lane(a,b,r):
        a,b=np.array(a),np.array(b);d=b-a;t=np.clip(((x-a[0])*d[0]+(y-a[1])*d[1])/(d@d),0,1)
        return (x-a[0]-t*d[0])**2+(y-a[1]-t*d[1])**2<r*r
    sites=survey['sites'];eyes=survey['eyes'];church=survey['church'];body=[np.asarray(p) for p in survey['buildings']]
    house=polygons([cv2.convexHull(p.astype('float32')).reshape(-1,2) for p in body]);assert len(body)==16
    # Use the visible shoulder (stage 3 starts at 0.20), its possible 0.30 m warp, then a full 1.20 m verge.
    road=expand(channel('road')>=51,1.50);field=channel('farmland')>=128
    wet=polygons([survey['water']]) | (channel('stream_bed')>=128)
    hard=road | expand(house,2.5+1.5*max(STEP)) | expand(wet,.27)
    art=np.zeros((h,w),bool)
    for p in survey['clues']:art |= disk(p,1.45)
    for p in eyes.values():art |= disk(p,1.50)
    soft=hard | art | field
    trees=soft | expand(wet,3.3) | expand(house,4.0)
    for key,r in [('01',11.),('02',13.),('03',11.),('04',8.),('05',10.),('06',11.)]:trees |= disk(sites[key],r)
    for k in ('01','02','03','04','05','06'):trees |= disk(eyes[k],8.0)
    trees |= disk((81,146),32) | lane(eyes['01'],church,5.1) | lane(sites['01'],church,4.4)
    # Keep the oblique village and purple-wood sightlines, not a treeless rectangular swath across the map.
    for start in [(78,145),eyes['06']]:
        for dest in [(163,50),sites['01'],(228,51),(310,53),(341,64),(396,251)]:trees |= lane(start,dest,5.3)
    trees |= lane(eyes['02'],sites['03'],3.8) | lane(eyes['05'],(406,265),4.) | lane(eyes['04'],(390,189),4.)
    img=np.stack([trees,soft,field & ~hard & ~art],axis=-1).astype('uint8')*255
    with NamedTemporaryFile(dir=path.parent,suffix='.png',delete=False) as f:tmp=Path(f.name)
    try:
        Image.fromarray(img).save(tmp)
        with Image.open(tmp) as im: assert np.array_equal(np.asarray(im),img)
        assert (trees>=soft).all() and not np.any(img[:,:,2][road|wet|house]);tmp.replace(path)
    finally:tmp.unlink(missing_ok=True)
    print('Scatter atlas: 2048 x 1332 R/G/B; tree/ground exclusions and dry-bed eligibility %:',np.round(img.mean((0,1))/2.55,2),flush=True)


def bake(scene):
    """Measure the actual eaves/porches and stream lips before rasterizing in system Python."""
    import subprocess,shutil
    from mathutils import Vector
    data=json.loads((DATA/'placements.json').read_text('utf8'));rows=data['houses']+data['churches'];bodies=[]
    for row in rows:
        o=scene.objects[row['id']];points=[]
        for piece in o.instance_collection.all_objects:
            if piece.type=='MESH':points.extend([list((o.matrix_world@piece.matrix_world@Vector(v)).xy) for v in piece.bound_box])
        bodies.append(points)
    water=scene.objects['Stream_Water'];v=np.empty(len(water.data.vertices)*3,'f');water.data.vertices.foreach_get('co',v);rows=v.reshape(-1,5,3)
    clues=[list(o.location.xy) for col in scene.collection.children['03_Dioramas'].children for o in col.all_objects
           if o.instance_collection and o.instance_collection.name in ('Asset_Hemostasis_Herb','Asset_Supply_Basket','Asset_Rain_Barrel','Asset_Blighted_Trough','Asset_Pasture_Gate','Asset_Blight_Crystal')]
    survey=dict(sites={v['id']:v['xy'] for v in data['sites']}, eyes={s: list(scene.objects['Eye_'+s].location.xy) for s in ('01','02','03','04','05','06')},
                church=data['churches'][0]['xy'],buildings=bodies,water=np.r_[rows[:,0,:2],rows[::-1,-1,:2]].tolist(),clues=clues)
    python=shutil.which('py') or shutil.which('python3')
    if not python:raise RuntimeError('System Python with OpenCV/Pillow is required for atlas baking')
    subprocess.run([python,str(Path(__file__).resolve()),'--raster',str(OUT)],input=json.dumps(survey).encode(),check=True)
    return OUT


def seats(scene):
    from mathutils import Vector
    import bpy,importlib
    from stage4_site import MASTER,put,owned_folder,close_ground,ground
    poi=scene.collection.children['03_Dioramas'].children['POI_02'];col=owned_folder(poi,'02 • stage 5 trough footings');base=scene.objects['POI02_Feed_Blighted_Trough']
    # First two stones carry the exposed low sleeper. The rear two chock the independent feeder rack.
    for i,(u,v,size,yaw) in enumerate([(-.81,-.67,.25,14),(-.81,-.19,.20,73),(.81,-.79,.18,23),(.38,.08,.16,51),(1.02,.60,.18,95)],1):
        p=base.matrix_world@Vector((u,v,0));o=put(col,'Asset_Wet_Boulder_'+('B' if i%2 else 'A'),f'05 | trough chock {i}',p.x,p.y,yaw=yaw,scale=(size,size,.11),sink=.023)
        rock=next(m for m in o.instance_collection.all_objects if m.type=='MESH');ok,top,_,_=rock.ray_cast((0,0,3),(0,0,-1));assert ok and top.z>.1
        gap=p.z-o.location.z;o.scale.z=max(.11,(gap+.007)/top.z) if i<3 else .11
        if i<3:assert 0<o.location.z+top.z*o.scale.z-p.z<.02
    for i,(u,v) in enumerate([(-1.0,-.24),(.99,-.72),(.45,.68)],1):
        p=base.matrix_world@Vector((u,v,0));put(col,'Asset_Forest_Grass',f'05 | trough weed {i}',p.x,p.y,yaw=87*i,scale=(.52,.54,.44),sink=.015)
    assert len(col.objects)==8
    if Path(bpy.data.filepath).resolve()==MASTER:
        sites=json.loads((DATA/'placements.json').read_text('utf8'))['sites'];xy=next(p['xy'] for p in sites if p['id']=='02');importlib.import_module('04b_dress_dioramas').publish_pois({'02':poi},{'02':xy})
    close_ground()


if __name__=='__main__' and sys.argv[1:2]==['--raster']:raster(json.load(sys.stdin),Path(sys.argv[2]))
