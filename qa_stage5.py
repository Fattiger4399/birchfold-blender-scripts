"""阶段 5 只读验收；在指定 Blender 5.2 后台运行，绝不回写总装。"""
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import bpy
import numpy as np
import OpenImageIO as oiio
from mathutils import Vector
from mathutils.bvhtree import BVHTree

ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'01_data';OUT=ROOT/'renders/stage_5';MASTER=ROOT/'04_master/birchfold_master.blend'
sys.path.insert(0,str(ROOT/'scripts'))
from qa_stage1 import png, sample, xyz

FRAMES=('01_plate02_church_ridge_vista','02_bg3_tactical_village','03_bg3_tactical_birch_gate','04_hero_rift_hollow_05')
GRASS='Asset_Forest_Grass';FERN='Asset_Fern_Cluster';SEDGE='Asset_Curled_Sedge';DRY='Eco_Dry_Stubble'
ROCKS={'Asset_Wet_Boulder_A','Asset_Wet_Boulder_B','Asset_Stream_Pebbles'}
CHECK={}


def check(key,ok,**details):
    row={'通过':bool(ok),**details};json.dumps(row,ensure_ascii=False,allow_nan=False);CHECK[key]=row
    print(f"[{'通过' if ok else '未通过'}] {key}：{json.dumps(details,ensure_ascii=False)}",flush=True)


def test(name,fn,*args):
    try:return fn(*args)
    except Exception as e:check(name,False,错误=f'{type(e).__name__}: {e}')


def stamp(ns):return datetime.fromtimestamp(ns/1e9,timezone.utc).astimezone().isoformat(timespec='milliseconds')


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def image(name):return png(DATA/(name+'.png'),oiio.UINT8)[1][...,0]


def at(a,xy):return sample(a,xy[:,0],xy[:,1])


def texture(a,xy):
    # GN texture sampling maps normalized UV to texel centres; the original survey maps to texel endpoints.
    h,w=a.shape;uv=xy/[500,325];coords=(uv*[w,h]-.5)/[w-1,h-1]*[500,325];return at(a,coords)/255


def hull(points):
    p=sorted(set(map(tuple,points)))
    def side(seq):
        h=[]
        for x,y in seq:
            while len(h)>1:
                a,b=h[-2:]
                if (b[0]-a[0])*(y-a[1])>(b[1]-a[1])*(x-a[0]):break
                h.pop()
            h.append((x,y))
        return h[:-1]
    return np.array(side(p)+side(reversed(p)))


def strip(a,b,step=.4):
    a,b=np.asarray(a),np.asarray(b);return np.linspace(a,b,1+max(1,math.ceil(np.linalg.norm(b-a)/step)))


def masks(s):
    header,img=png(DATA/'scatter_exclusion_mask.png',oiio.UINT8);r,g,b=img.transpose(2,0,1)
    check('蒙版/通道',header==(2048,1332,8,2) and np.all((img==255)|(img==0)) and np.all(r>=g) and np.all(b<=g) and all(0<v<100 for v in img.mean((0,1))/2.55),布局='北朝上；R 白禁树、G 白禁草蕨莎与岸石、B 白仅准干田点缀',白域百分比=np.round(img.mean((0,1))/2.55,3).tolist())
    road=image('road_mask')>=128;field=image('farmland_mask')>=128;bed=image('stream_bed_mask')>=128
    # Check every source road pixel and its 1.2 m circle, not just road-centre transects.
    edge=np.argwhere(road & ~(np.roll(road,1,0)&np.roll(road,-1,0)&np.roll(road,1,1)&np.roll(road,-1,1)));h,w=r.shape
    roaderr=int(np.count_nonzero(road&(g!=255)))
    for i in range(-5,6):
        for j in range(-5,6):
            if math.hypot(i*500/(w-1),j*325/(h-1))>1.2:continue
            y=np.clip(edge[:,0]+j,0,h-1);x=np.clip(edge[:,1]+i,0,w-1);roaderr+=int(np.count_nonzero(g[y,x]!=255))
    rows=json.loads((DATA/'placements.json').read_text('utf8'));buildings=rows['houses']+rows['churches'];houses={}
    for row in buildings:
        o=s.objects[row['id']];c=o.instance_collection;mw=np.asarray(o.matrix_world);cloud=[]
        for piece in c.all_objects:
            if piece.type=='MESH':
                local=(np.asarray(piece.bound_box)@np.asarray(piece.matrix_world)[:3,:3].T+np.asarray(piece.matrix_world)[:3,3]-np.asarray(c.instance_offset));cloud.extend((local@mw[:3,:3].T+mw[:3,3])[:,:2])
        ring=hull(cloud);rim=np.vstack([strip(a,z) for a,z in zip(ring,np.roll(ring,-1,axis=0))]);angles=np.arange(24)*math.tau/24
        probes=(rim[:,None]+2.5*np.column_stack((np.cos(angles),np.sin(angles)))).reshape(-1,2);houses[o.name]=int(np.count_nonzero(at(g,probes)<127.5))
    water=xyz(s.objects['Stream_Water']).reshape(-1,5,3);wet=int((at(g,water[:,:,:2].reshape(-1,2))<127.5).sum())
    parcels=json.loads((DATA/'roads_water.json').read_text('utf8'))['farmlands'];mid=np.array([np.mean(p,axis=0) for p in parcels]);parcel=at(b,mid)>127.5
    check('蒙版/道路建筑溪水农田',roaderr==0 and len(houses)==16 and not any(houses.values()) and not wet and np.all(g[field|bed]==255) and not np.any((b>0)&~field) and parcel.all() and len(parcel)==8,路沿外扩米=1.2,道路违规样本=roaderr,建筑轮廓外扩米=2.5,逐栋违规=dict(houses),实水横断面违规=wet,八田中心准入=parcel.tolist())
    sites={row['id']:row['xy'] for row in rows['sites']};church=rows['churches'][0]['xy'];lines=[(sites['01'],church),(s.objects['Eye_01'].location.xy,church)]
    for k in ((78,145),s.objects['Eye_06'].location.xy):lines.extend((k,p) for p in (sites['01'],(310,53),(396,251)))
    misses=[]
    for start,end in lines:
        line=strip(start,end);axis=line[-1]-line[0];normal=axis[::-1]*np.array([-1,1])/np.linalg.norm(axis)
        misses.append(int(sum((at(r,line+v*normal)<127.5).sum() for v in (-2.,0.,2.))))
    check('蒙版/叙事视廊',not any(misses),逐线违规=misses,测带半宽米=2)
    return img,rows


def matrices(geo):
    pc=geo.instances_pointcloud();refs=geo.instance_references()
    if pc is None:raise ValueError('几何集没有实例点云')
    k=pc.attributes['.reference_index'];n=len(k.data);idx=np.empty(n,'i');k.data.foreach_get('value',idx);m=np.empty(16*n,'f');a=pc.attributes['instance_transform'];a.data.foreach_get('value',m)
    m=m.reshape(-1,4,4).transpose(0,2,1) # RNA Matrix is row-major in Python; the bulk buffer is column-major.
    if n and not np.allclose(m[0],np.asarray(a.data[0].value)):raise ValueError('变换缓冲区矩阵布局不符')
    if np.any((idx<0)|(idx>=len(refs))) or not np.isfinite(m).all():raise ValueError('无效实例句柄或矩阵')
    return refs,idx,m


def actual(land,dg):
    geo=land.evaluated_get(dg).evaluated_geometry();groups=defaultdict(list)
    def descend(ref,mm,depth=0):
        if depth>8:raise ValueError('实例原型嵌套异常')
        if isinstance(ref,bpy.types.Object):
            obj=ref.original
            if obj.type!='MESH':raise ValueError('实例不是实网格：'+obj.name)
            groups[obj].append(mm);return
        if isinstance(ref,bpy.types.Collection):raise ValueError('本生态合同为外链单网格原型，不得将整组当单株')
        rr,ii,tt=matrices(ref)
        for j in np.unique(ii):
            children=tt[ii==j];descend(rr[j],(mm[:,None]@children).reshape(-1,4,4),depth+1)
    rr,ii,mm=matrices(geo)
    for j in np.unique(ii):descend(rr[j],np.asarray(land.matrix_world)@mm[ii==j])
    blocks={o:np.concatenate(v) for o,v in groups.items()};mesh=geo.mesh
    used=set()
    def visit(group):
        if not group or group in used:return
        used.add(group)
        for n in group.nodes:
            if n.type=='GROUP':visit(n.node_tree)
    mods=[m for m in land.modifiers if m.type=='NODES' and m.show_render and m.show_viewport];[visit(m.node_group) for m in mods];ids=Counter(n.bl_idname for ng in used for n in ng.nodes)
    check('散布/原生几何集和未实化',bool(blocks) and mesh is not None and len(mesh.vertices)==len(land.data.vertices) and ids['GeometryNodeInstanceOnPoints']>0 and not(ids['GeometryNodeRealizeInstances'] or ids['GeometryNodeIsViewport']),地表顶点=len(mesh.vertices) if mesh else 0,实测实例数=sum(map(len,blocks.values())),计数来源='Blender 5.2 evaluated_geometry → instances_pointcloud / .reference_index / instance_transform；递归解析真实原型；不遍历依赖图的全部副本',实例原型={o.name:len(v) for o,v in blocks.items()})
    return blocks


def field_paths(land):
    def up(sockets):
        seen=set();todo=[l.from_socket for s in sockets for l in s.links if l.is_valid and not l.is_muted]
        while todo:
            sock=todo.pop()
            if sock in seen or sock.node.mute:continue
            seen.add(sock);todo.extend(l.from_socket for i in sock.node.inputs if i.enabled for l in i.links if l.is_valid and not l.is_muted)
        return seen
    groups={m.node_group for m in land.modifiers if m.type=='NODES' and m.show_render and m.show_viewport};audit={};atlas_matches=False
    for g in groups:
        dest=next(n for n in g.nodes if n.type=='GROUP_OUTPUT' and n.is_active_output);live={s.node for s in up(dest.inputs)}
        for n in live:
            if n.bl_idname!='GeometryNodeInstanceOnPoints':continue
            src=sorted(s.node.inputs['Object'].default_value.name for s in up([n.inputs['Instance']]) if s.node.bl_idname=='GeometryNodeObjectInfo');assert src
            walk=up([n.inputs[k] for k in ('Points','Selection')]);zs=set();channels=set()
            for sock in walk:
                node=sock.node
                if node.bl_idname=='ShaderNodeSeparateXYZ' and sock.name=='Z':zs.update(l.from_node.bl_idname for l in node.inputs[0].links if not l.is_muted)
                if node.bl_idname=='FunctionNodeSeparateColor':
                    img_node=next((l.from_node for l in node.inputs[0].links if l.from_node.bl_idname=='GeometryNodeImageTexture'),None);img=img_node.inputs['Image'].default_value if img_node else None
                    if img and img.name=='scatter_exclusion_mask.png':
                        channels.add(sock.name);atlas_matches=bool(img.packed_file and hashlib.sha256(img.packed_file.data).hexdigest()==sha(DATA/img.name) and img.colorspace_settings.name=='Non-Color')
            tree=src[0].startswith(('Asset_Spruce_','Asset_Birch_'));green=set(src)=={GRASS,FERN};is_fir=src[0].startswith('Asset_Spruce_');chan='Red' if tree else 'Blue' if src==[DRY] else 'Green'
            ok=(chan in channels and (not(tree or green) or 'GeometryNodeInputNormal' in zs) and (not is_fir or 'GeometryNodeInputPosition' in zs));audit['+'.join(src)]={'有效':ok,'蒙版通道':sorted(channels),'Z上游':sorted(zs)}
    check('散布/坡度海拔蒙版确实驱动输出',bool(audit) and all(d['有效'] for d in audit.values()) and atlas_matches,正式蒙版内外字节一致=atlas_matches,各群选择字段=audit)


def near_line(xy,line):
    # Vectorized over points; prune each source segment spatially without a positions × segments matrix.
    d=np.full(len(xy),np.inf);u=np.asarray(line[:-1]);v=np.diff(line,axis=0)
    for a,b in zip(u,v):
        if not np.any(b):continue
        active=np.all((xy>=np.minimum(a,a+b)-32)&(xy<=np.maximum(a,a+b)+32),axis=1)
        if not active.any():continue
        p=xy[active]-a;t=np.clip((p@b)/(b@b),0,1);d[active]=np.minimum(d[active],np.linalg.norm(p-t[:,None]*b,axis=1))
    return d


def ecology(land,blocks,atlas):
    r,g,b=atlas.transpose(2,0,1);blight=image('blight_mask');bank=image('stream_bank_mask');routes=json.loads((DATA/'roads_water.json').read_text('utf8'));water=np.asarray(routes['paths']['waterway']);bad={};tall=birch=grass=dry=0;scales=[];offsite={};maxerr=0;shape={};mixerr=0;provenance=[];slopes={};farmcounts=np.zeros(8,int);farms=routes['farmlands'];allnames={o.name for o in blocks}
    def inside(p,ring):
        hit=np.zeros(len(p),bool)
        for a,b in zip(ring,np.roll(ring,-1,axis=0)):
            if a[1]!=b[1]:hit^=((a[1]>p[:,1])!=(b[1]>p[:,1])) & (p[:,0]<(b[0]-a[0])*(p[:,1]-a[1])/(b[1]-a[1])+a[0])
        return hit
    fn=np.empty(len(land.data.polygons)*3,'f');land.data.polygons.foreach_get('normal',fn);face_z=fn.reshape(-1,3)[:,2];tri_slopes={}
    for obj,mat in blocks.items():
        name=obj.name;xy=mat[:,:2,3];z=mat[:,2,3];tree=name.startswith(('Asset_Spruce_','Asset_Birch_'));is_spruce=name.startswith('Asset_Spruce_');is_dry=name==DRY
        if not tree and name not in {GRASS,FERN,SEDGE,DRY,*ROCKS}:raise ValueError('未知实例原型：'+name)
        allowed=at(b if is_dry else r if tree else g,xy);bad[name]=int(np.sum(allowed<127.5 if is_dry else allowed>=127.5));n=len(z)
        if is_dry:
            green=next(k for k in blocks if k.name==GRASS)
            if obj.data!=green.data or not obj.material_slots or obj.material_slots[0].material==green.material_slots[0].material:provenance.append(name)
            dry+=n;rim_distance=np.full(n,np.inf)
            for i,polygon in enumerate(farms):
                farmcounts[i]+=inside(xy,polygon).sum();p=np.asarray(polygon);rim_distance=np.minimum(rim_distance,near_line(xy,np.vstack((p,p[0]))))
            check('散布/收割田沿而非田心',max(rim_distance)<5,田沿最远米=round(float(max(rim_distance)),3),测量='所有干草簇至源图八个农田多边形最近边的平面距离')
        expected='nature_trees.blend' if tree else 'nature_foliage_rocks.blend';lib=obj.library
        if not is_dry and (not lib or Path(bpy.path.abspath(lib.filepath,library=lib.parent)).resolve()!=ROOT/'02_assets/foliage'/expected or obj.is_missing):provenance.append(name)
        if is_spruce:
            tall+=n;d=near_line(xy,water);offsite[name]=int(((z<31.99)&(d>32)).sum());scales.extend(np.linalg.norm(mat[:,:3,:3],axis=1).ravel());p=texture(blight,xy)
            mixerr+=int(((p<.35-1e-5) if 'Blighted' in name else (p>.35+1e-5)).sum())
        elif tree:birch+=n
        elif name in (GRASS,FERN):grass+=n
        elif name==SEDGE or name in ROCKS:
            dist=near_line(xy,water);offsite[name]=int((dist>20).sum());shape[name]={'最远距溪线米':float(min(1e4,dist.max())), '污染范围':(np.round(np.percentile(at(blight,xy)/255,[0,50,100]),3)).tolist()}
            offsite[name]+=int((texture(bank,xy)<.09-1e-5).sum())
            if name==SEDGE:offsite[name]+=int((texture(blight,xy)<.35-1e-5).sum())
        low_z=tri_z=1.
        for pos in mat[:,:,3]:
            hit,p,normal,fi=land.ray_cast((float(pos[0]),float(pos[1]),180),(0,0,-1),distance=220)
            if not hit and 0<=pos[0]<=500 and 0<=pos[1]<=325:
                # Blender can miss an exact outer edge; move the ray 0.1 mm inward, never accept off-map roots.
                x,y=np.clip(pos[:2],[.0001,.0001],[499.9999,324.9999]);hit,p,normal,fi=land.ray_cast((x,y,180),(0,0,-1),distance=220)
            if not hit:raise ValueError(f'{name} 地形外实例：{pos.tolist()}')
            maxerr=max(maxerr,abs(pos[2]-p.z));low_z=min(low_z,float(face_z[fi]));tri_z=min(tri_z,float(normal.z))
        if tree or name in (GRASS,FERN):slopes[name]=round(low_z,4);tri_slopes[name]=round(tri_z,4)
    check('散布/实地坡度',all(v>=(.60 if k in (GRASS,FERN) else .705)-.001 for k,v in slopes.items()),根部射线命中四边面法线Z最小值=slopes,对应子三角法线Z最小值=tri_slopes,说明='GN在面域按原始四边面法线选择；真实子三角法线分列，不混为同一门限。')
    expected={f'Asset_{family}_{v}' for v in 'ABC' for family in ('Spruce_Healthy','Spruce_Blighted','Birch_Autumn')}|{FERN,GRASS,SEDGE,DRY,*ROCKS};missing=sorted(expected-allnames)
    check('散布/源库计数',not missing and not provenance and 600<=tall<=1200 and 180<=birch<=300 and grass>=8000,云杉=tall,秋桦=birch,草蕨=grass,缺少原型=missing,错误外链=provenance)
    check('散布/锚点禁止区与接地',not any(bad.values()) and maxerr<.15,违规锚点=bad,最大垂直接地偏差米=round(float(maxerr),5),门限米=.15,采样='每个真实GN实例，以世界XY对地形网格垂直射线，含所有树与地被')
    check('散布/云杉生境与污染换种',not mixerr and not any(offsite.values()) and min(scales)>=.7999 and max(scales)<=1.3501,越界实例=offsite,云杉缩放范围=[float(min(scales)),float(max(scales))],健康病变错配=mixerr,换种阈值=.35,换种容差=.00001,低位河岸林带最大米=32,岸带=shape)
    area=float((b==255).sum()*500*325/b.size);check('散布/八田干草',np.all(farmcounts>0) and 0<dry/area<.07,逐田点簇=farmcounts.tolist(),田内总簇=dry,每平方米=round(dry/area,5),可用田面积平方米=round(area,2))


def coverage(blocks,atlas,rows):
    from mathutils.kdtree import KDTree
    prototypes=[o for o in blocks if o.name in (GRASS,FERN)];ms=np.concatenate([blocks[o] for o in prototypes]);types=np.repeat(np.arange(len(prototypes)),[len(blocks[o]) for o in prototypes]);trees=[];edges=[];radius=[]
    assert len(prototypes)==2 and np.max(np.abs(ms[:,:2,2]))<1e-5,'当前覆盖足迹仅定义于直立草蕨'
    for o in prototypes:
        verts=xyz(o);p=hull(verts[:,:2]);v=np.roll(p,-1,axis=0)-p;edges.append((p,v));radius.append(float(np.linalg.norm(p,axis=1).max()*np.linalg.norm(blocks[o][:,:3,:3],axis=1).max()));trees.append(BVHTree.FromPolygons(verts,[poly.vertices[:] for poly in o.data.polygons]))
    kd=KDTree(len(ms));xy=ms[:,:2,3]
    for i,(x,y) in enumerate(xy):kd.insert((x,y,0),i)
    kd.balance();inv=np.linalg.inv(ms[:,:2,:2]);rmax=max(radius);g=atlas[:,:,1];rng=np.random.default_rng(257163);N=6144
    land=bpy.context.scene.objects['Terrain_Surface'];vertices=xyz(land);nx=np.unique(vertices[:,0]).size;ny=np.unique(vertices[:,1]).size;assert nx*ny==len(vertices) and np.all(np.diff(vertices.reshape(ny,nx,3)[:,:,0],axis=1)>0)
    herb=[]
    for name in ('05_FirHabitat','05_BirchHabitat'):
        a=np.empty(len(vertices),'f');land.data.attributes[name].data.foreach_get('value',a);herb.append(a.reshape(ny,nx)[::-1])
    habitat=np.maximum(*herb);Y,X=np.mgrid[.5:325:1,.5:500:1];cells=np.column_stack((X.ravel(),Y.ravel()));green=(at(g,cells)<127.5).reshape(X.shape);hab=at(habitat,cells).reshape(X.shape)
    roots=np.vstack([v[:,:2,3] for o,v in blocks.items() if o.name.startswith(('Asset_Spruce_','Asset_Birch_'))]);near=np.zeros_like(green)
    for x,y in roots:
        sl=np.s_[max(0,int(y-25)):min(325,int(y+26)),max(0,int(x-25)):min(500,int(x+26))];near[sl]|=(X[sl]-x)**2+(Y[sl]-y)**2<=24**2
    density=np.histogram2d(roots[:,1],roots[:,0],bins=(325,500),range=((0,325),(0,500)))[0];kernel=np.exp(-.5*(np.arange(-28,29)/7)**2);kernel/=kernel.sum()
    for axis in (0,1):density=np.apply_along_axis(lambda a:np.convolve(a,kernel,mode='same'),axis,density)
    village=np.zeros_like(green)
    for row in rows['houses']:
        if row['id']!='house_15':x,y=row['xy'];village|=(X-x)**2+(Y-y)**2<=18**2
    for key,area,meaning in [('近村',village,'14座农舍各18米半径的并集'),('林缘',near&(hab>=.20)&(hab<=.70),'全图连续杉/桦生境属性最大值0.20至0.70，24米内有真实树根；不读取地被生成密度'),('树根密度过渡带（参考）',(density>=.003)&(density<=.008),'独立于生境属性；全图真实树根以sigma=7米高斯平滑，密度0.003至0.008株/平方米')]:
        grid=cells[(green&area).ravel()];size=len(grid);assert size>200,'抽样域过小';samples=[]
        while len(samples)<N:
            p=grid[rng.integers(0,size,4096)]+rng.uniform(-.5,.5,(4096,2));samples.extend(p[at(g,p)<127.5].tolist())
        cover=leaf=0
        for x,y in samples[:N]:
            hit=False;foot=False
            for _,i,_ in kd.find_range((x,y,0),rmax):
                j=types[i];q=inv[i]@(np.array((x,y))-xy[i]);p,v=edges[j];u=q-p
                if np.any(v[:,0]*u[:,1]-v[:,1]*u[:,0]<0):continue
                foot=True
                if trees[j].ray_cast((q[0],q[1],5),(0,0,-1),6)[0] is not None:hit=True;break
            cover+=foot;leaf+=hit
        def interval(k):
            p=k/N;z=1.959964;d=1+z*z/N;mu=(p+z*z/(2*N))/d;e=z*math.sqrt(p*(1-p)/N+z*z/(4*N*N))/d;return [round(100*(mu-e),3),round(100*(mu+e),3)]
        ci=interval(leaf);check('覆盖/'+key,ci[0]>=65 or '参考' in key,全图有效面积约平方米=size,四象限面积平方米=[int(np.sum(((grid[:,0]>=250)==east)&((grid[:,1]>=162.5)==north))) for north,east in ((False,False),(False,True),(True,False),(True,True))],有效样本=N,抽样域=meaning+'；扣G白，1米网格定域后面积均匀抖动，边界面积仅约数',随机种子=257163,叶片几何命中率百分比=round(100*leaf/N,3),叶片几何百分比95置信区间=ci,点簇凸包覆盖百分比=round(100*cover/N,3),精度说明='每点将垂直射线逆变换至共享草/蕨原型，BVH实际三角面命中即覆盖。按并集不重计；不含草簇内部空隙、不估Alpha。点簇凸包仅作对照，不作65%门限；以Wilson 95%下限验收。')


def clips(tri,planes):
    # Polygon clipping catches triangles crossing the whole frustum even when all three vertices are outside.
    poly=list(tri)
    for plane in planes:
        if not poly:return False
        new=[];a=poly[-1];da=a@plane[:3]+plane[3]
        for b in poly:
            db=b@plane[:3]+plane[3]
            if (da>=0)!=(db>=0):new.append(a+(b-a)*(da/(da-db)))
            if db>=0:new.append(b)
            a=b;da=db
        poly=new
    return bool(poly)


def crown(s,cam,blocks):
    from mathutils import Matrix
    frame=np.array(cam.data.view_frame(scene=s));ext=frame[:,:2]/-frame[:,2:3];(l,b),(r,t)=ext.min(0),ext.max(0)
    planes=np.array([(1,0,l,0),(-1,0,-r,0),(0,1,b,0),(0,-1,-t,0),(0,0,-1,-.0001),(0,0,1,15)])
    proto={o:list(ms) for o,ms in blocks.items() if o.name.startswith(('Asset_Spruce_','Asset_Birch_'))}
    for o in s.objects:
        c=o.instance_collection
        if o.hide_render or not c or not c.name.startswith(('Asset_Spruce_','Asset_Birch_')):continue
        for m in c.all_objects:
            if m.type=='MESH':proto.setdefault(m,[]).append(np.asarray(o.matrix_world@Matrix.Translation(-c.instance_offset)@m.matrix_world))
    count=candidates=0;violations=[];vc=np.asarray(cam.matrix_world.inverted())
    for o,ms in proto.items():
        matrices=np.asarray(ms);count+=len(ms);trans=vc@matrices;corners=np.array(o.bound_box);p=corners@trans[:,:3,:3].transpose(0,2,1)+trans[:,None,:3,3];inside=np.all((p@planes[:,:3].T+planes[:,3]).max(1)>=0,axis=1);candidates+=int(inside.sum())
        if not np.any(inside):continue
        geo=xyz(o);mesh=o.data;mesh.calc_loop_triangles();ind=np.empty(len(mesh.loop_triangles)*3,'i');mesh.loop_triangles.foreach_get('vertices',ind);ind=ind.reshape(-1,3)
        for i in np.flatnonzero(inside):
            verts=geo@trans[i,:3,:3].T+trans[i,:3,3];h=verts@planes[:,:3].T+planes[:,3];possible=np.all(h[ind].max(1)>=0,axis=1)
            if any(clips(tri,planes) for tri in verts[ind[possible]]):violations.append([o.name,matrices[i,:3,3].round(3).tolist()])
    check('主镜/前方15米无树冠',count>800 and not violations,视锥深度米=[0,15],计入='全部GN树和手摆树，含树冠插片、枝干；先真实包围盒粗筛，再逐三角裁切。不忽略透明边、也不以树根代树冠。',实际树实例=count,包围盒待精测=candidates,实际侵入=violations[:20])


def footings(s,land):
    from qa_stage4 import cast
    poi=s.collection.children['03_Dioramas'].children['POI_02'];c=poi.children['02 • stage 5 trough footings'];base=s.objects['POI02_Feed_Blighted_Trough'];rocks=[o for o in c.objects if o.instance_collection and o.instance_collection.name in ROCKS];weeds=[o for o in c.objects if o.instance_collection and o.instance_collection.name==GRASS];gaps={};grades=[];dg=bpy.context.evaluated_depsgraph_get()
    def parts(o):
        from mathutils import Matrix
        col=o.instance_collection;return [(p.evaluated_get(dg),o.matrix_world@Matrix.Translation(-col.instance_offset)@p.matrix_world) for p in col.all_objects if p.type=='MESH']
    for obj in [*rocks,*weeds]:
        x,y,z=obj.matrix_world.translation;hit,p,_,_=land.ray_cast((x,y,180),(0,0,-1));grades.append(float(z-p.z) if hit else 1000.)
        if math.dist(obj.matrix_world.translation,base.matrix_world.translation)>3:raise ValueError('槽脚物件超出槽体范围：'+obj.name)
    for o in sorted(rocks,key=lambda q:q.name)[:2]:
        x,y,z=o.location;low=(x,y,z-3);high=(x,y,z+3);top=cast(parts(o),high,low);bottom=cast(parts(base),low,high);gaps[o.name]=round(bottom[1]-top[1],4) if bottom and top else None
    check('牲口院/槽下真石垫脚',len(rocks)==5 and len(weeds)>=1 and max(map(abs,grades),default=1000)<.15 and len(gaps)==2 and all(v is not None and -.03<=v<=.025 for v in gaps.values()),近槽湿石=len(rocks),脚边杂草=len(weeds),接地偏差范围米=[round(min(grades),4),round(max(grades),4)],槽底减两块石顶实面高度米=gaps)


def measures(s,land):
    config=s.render.engine=='CYCLES' and 96<=s.cycles.samples<=128 and s.cycles.use_denoising and s.cycles.denoiser=='OPENIMAGEDENOISE' and s.view_settings.view_transform=='AgX'
    check('成像/终版设置',config and (s.render.resolution_x,s.render.resolution_y,s.render.resolution_percentage)==(1920,1080,100),引擎=s.render.engine,最终采样=s.cycles.samples,降噪=s.cycles.denoiser,显示变换=s.view_settings.view_transform)
    lamps=[o for o in s.objects if o.type=='LIGHT' and not o.hide_render and o.data.energy>0];sun=max((o for o in lamps if o.data.type=='SUN'),key=lambda o:o.data.energy);axis=np.asarray(sun.matrix_world.to_quaternion()@Vector((0,0,1)));elev=math.degrees(math.asin(np.clip(axis[2],-1,1)));temp={o.name:float(o.data.temperature) for o in lamps if o.data.type in ('POINT','AREA','SPOT') and o.data.use_temperature and abs(o.data.temperature-2600)<=50};poi=s.collection.children['03_Dioramas'];centres=[s.objects['house_01'].matrix_world@Vector((.76,-4.773,1.705)),s.objects['church_01'].matrix_world@Vector((-8.34,1.52,2.36))];dists=[min((math.dist(s.objects[n].location,centre) for n in temp),default=9999) for centre in centres];crystal=next(o for o in poi.children['POI_05'].objects if o.instance_collection and o.instance_collection.name=='Asset_Blight_Crystal');purple=[o.name for o in lamps if o.data.type=='POINT' and math.dist(o.location,crystal.location)<10 and min(o.data.color.r,o.data.color.b)>1.4*o.data.color.g]
    check('成像/斜阳与叙事局部灯',axis[0]<0 and 13<=elev<=16 and max(dists)<1.5 and bool(purple),主太阳= sun.name,高度角度=round(elev,3),光源方向=axis.round(3).tolist(),暖灯色温K=temp,距叙事目标米=[round(v,2) for v in dists],近晶紫灯=purple)
    def linked(out):
        nodes=set();todo=[out]
        while todo:
            n=todo.pop()
            if n in nodes:continue
            nodes.add(n);todo.extend(l.from_node for inp in n.inputs for l in inp.links if inp.enabled and l.is_valid and not l.is_muted)
        return nodes
    world=s.world.node_tree;wo=next(n for n in world.nodes if n.type=='OUTPUT_WORLD' and n.is_active_output);wn=linked(wo);skies=[n.name for n in wn if n.type=='TEX_SKY'];tree=s.compositing_node_group;co=next(n for n in tree.nodes if n.type=='GROUP_OUTPUT' and n.is_active_output);live=linked(co);mist=any(l.from_socket.name=='Mist' and l.from_node in live and l.to_node in live and not l.is_muted for l in tree.links)
    check('成像/天空与雾',bool(skies) and mist and any(v.use_pass_mist for v in s.view_layers),天空=skies,雾通道到合成输出=mist,有效合成节点=len(live))
    markers={m.frame:m.camera for m in s.timeline_markers};cams=[]
    for i,name in enumerate(FRAMES):
        cam=s.objects[name];cams.append(cam);pitch=math.degrees(math.asin(np.clip(-(cam.matrix_world.to_quaternion()@Vector((0,0,-1))).z,-1,1)));x,y,z=cam.matrix_world.translation;hit,p,_,_=land.ray_cast((x,y,300),(0,0,-1));agl=z-p.z if hit else None
        ok=abs(pitch-45)<.2 if i in (1,2) else (agl is not None and abs(agl-1.7)<.025) if i==3 else cam.data.type=='PERSP'
        check('镜头/'+name,ok and markers.get(21+i)==cam,镜头类型=cam.data.type,俯角度=round(pitch,3),眼高米=None if agl is None else round(agl,4),帧=21+i,真实坐标=list(cam.location))
    return cams


def composition(s,land,blocks):
    from bpy_extras.object_utils import world_to_camera_view
    cam=s.objects[FRAMES[0]];eye=cam.matrix_world.translation.copy();targets=defaultdict(list)
    def put(k,p,target):targets[k].append((Vector(p),target))
    for k,names in [('教堂',['church_01']),('西组农舍',[f'house_{i:02}' for i in range(1,6)]),('中组农舍',[f'house_{i:02}' for i in range(6,11)]),('东组农舍',['house_11','house_12','house_13'])]:
        for name in names:
            o=s.objects[name];parts=[m for m in o.instance_collection.all_objects if m.type=='MESH' and any(n in m.name.lower() for n in ('roof','shakes','spire','thatch','nave','shingles'))]
            if not parts:parts=[m for m in o.instance_collection.all_objects if m.type=='MESH']
            clouds=[]
            for m in parts:
                mat=np.asarray(o.matrix_world@m.matrix_world);v=xyz(m);clouds.append(v@mat[:3,:3].T+mat[:3,3]);
            v=np.concatenate(clouds);upper=v[v[:,2]>np.percentile(v[:,2],90)]
            for p in [v[np.argmax(v[:,2])],*upper[::max(1,len(upper)//10)][:10]]:put(k,p,o.instance_collection)
    for polygon in json.loads((DATA/'roads_water.json').read_text('utf8'))['farmlands']:
        x,y=np.mean(polygon,axis=0);ok,p,_,_=land.ray_cast((x,y,180),(0,0,-1));assert ok;put('麦田中心',p,land)
    water=s.objects['Stream_Water'];transects=xyz(water).reshape(-1,5,3)
    for p in transects[::max(1,len(transects)//128),1:4].reshape(-1,3):put('溪流水线',p,water)
    for obj,ms in blocks.items():
        if 'Spruce_Blighted' not in obj.name:continue
        geom=xyz(obj);top=geom[geom[:,2].argmax()];
        for mat in ms:
            for f in (.74,.90,.995):put('病杉冠层',mat[:3,:3]@(top*f)+mat[:3,3],obj)
    dg=bpy.context.evaluated_depsgraph_get();summary={}
    for k,probes in targets.items():
        candidates=[];framed=0
        for end,obj in probes:
            u,v,d=world_to_camera_view(s,cam,end)
            if not (.002<u<.998 and .002<v<.998 and d>0):continue
            framed+=1;delta=end-eye
            if not land.ray_cast(eye,delta.normalized(),distance=max(.001,delta.length-.04))[0]:candidates.append((end,obj))
        # A few independent first-hit rays distinguish framing/terrain visibility from actual scene occlusion.
        confirmed=0;tested=0;limit=160 if k in ('病杉冠层','溪流水线') else 10
        for end,obj in candidates[::max(1,len(candidates)//limit)][:limit]:
            delta=end-eye;ok,p,_,_,who,_=s.ray_cast(dg,eye,delta.normalized(),distance=delta.length+.25);tested+=1
            if ok and (who.original==obj or (isinstance(obj,bpy.types.Collection) and who.original.name in obj.all_objects) or (k=='病杉冠层' and who.original.name.startswith('Asset_Spruce_Blighted_'))):confirmed+=1
        summary[k]={'投点':len(probes),'入幅':framed,'地形未遮':len(candidates),'全场首命中目标':confirmed,'全场抽射':tested}
    check('主镜/地标入幅与遮挡',len(summary)==7 and all(v['全场首命中目标']>0 for v in summary.values()),视认指标=summary,注='首命中是针对候选地标的抽射，非可见面积。每类至少一处在画幅内、未被地形遮住且全场射线首先击中目标，不把草叶或前景物当水面/房屋。最终可读性仍需看图。')


def plates(s):
    manifest=json.loads((OUT/'render_times.json').read_text('utf8'));rows=manifest['frames'];mtime=MASTER.stat().st_mtime_ns;backend=manifest['device']['backend'];signatures=[]
    probes=manifest['device']['probes'];ordered=('OPTIX','CUDA','CPU');prefix=[p['backend'] for p in probes];hardware=backend in ordered and prefix==list(ordered[:ordered.index(backend)+1]) and probes[-1]['ok'] and not any(p['ok'] for p in probes[:-1]);check('成图/清单锁定正式总装',hardware and Path(manifest['master']).resolve()==MASTER.resolve() and manifest['master_sha256']==sha(MASTER) and manifest['master_mtime_ns']==mtime and manifest['engine']==s.render.engine=='CYCLES' and manifest['samples']==s.cycles.samples and manifest['denoising'] and [r['file'] for r in rows]==[n+'.png' for n in FRAMES] and backend in ('CUDA','OPTIX','CPU') and (backend!='CPU' or bool(manifest['device']['probes'])),总装时间=stamp(mtime),引擎=manifest['engine'],实用设备=manifest['device'],相机数=len(rows),清单总装哈希=manifest['master_sha256'])
    for i,(name,row) in enumerate(zip(FRAMES,rows)):
        path=OUT/(name+'.png');head,pixels=png(path);rgb=pixels[:,:,:3];lum=rgb@[.2126,.7152,.0722];p1,p99=np.percentile(lum,[1,99]);stdev=float(lum.std());ns=path.stat().st_mtime_ns;run=datetime.fromisoformat(row['started_at']);end=datetime.fromisoformat(row['finished_at']);oktime=bool(run.tzinfo and end.tzinfo and end>=run and run.timestamp()+1>=mtime/1e9 and run.timestamp()-1<=ns/1e9<=end.timestamp()+2)
        if lum.shape==(1080,1920):signatures.append(lum.reshape(36,30,64,30).mean((1,3)))
        ok=head[:2]==(1920,1080) and head[3] in (2,6) and p99-p1>.06 and stdev>.018 and mtime<ns==row['mtime_ns'] and sha(path)==row['sha256'] and row['frame']==21+i and row['camera']==name and row['device']==backend and row['seconds']>0 and oktime
        check('成图/'+name,ok,像素=list(head[:2]),生成时间=stamp(ns),生成时间纳秒=ns,渲染秒数=round(row['seconds'],2),亮度百分位1至99=[round(p1,4),round(p99,4)],亮度标准差=round(stdev,4),哈希=row['sha256'])
    distances=[float(np.mean(np.abs(a-b))) for i,a in enumerate(signatures) for b in signatures[i+1:]]
    check('成图/四镜内容不重复',len(distances)==6 and min(distances)>.012,两两缩略亮度平均差=np.round(distances,4).tolist())


def main():
    CHECK.clear();bpy.ops.wm.open_mainfile(filepath=str(MASTER),load_ui=False);s=bpy.context.scene;land=s.objects['Terrain_Surface'];dg=bpy.context.evaluated_depsgraph_get();print(f'只读重开 {MASTER}，修改于 {stamp(MASTER.stat().st_mtime_ns)}',flush=True)
    measured=test('蒙版/读取',masks,s);blocks=test('散布/解析',actual,land,dg)
    test('散布/有效字段链',field_paths,land)
    if measured and blocks:
        atlas,rows=measured;test('散布/生态量测',ecology,land,blocks,atlas);test('覆盖/量测',coverage,blocks,atlas,rows)
    test('牲口院/实测',footings,s,land);test('成像/实测',measures,s,land)
    if blocks:
        test('主镜/裁切量测',crown,s,s.objects.get(FRAMES[0]),blocks);test('主镜/地标测量',composition,s,land,blocks)
    test('成图/清单与图像',plates,s)
    failures=[k for k,v in CHECK.items() if not v['通过']];report={'阶段':5,'结果':'未通过' if failures else '通过','Blender':bpy.app.version_string,'总装':str(MASTER),'核验时间':datetime.now().astimezone().isoformat(timespec='seconds'),'失败项':failures,'检查':CHECK};OUT.mkdir(parents=True,exist_ok=True);path=OUT/'qa_stage5.json';path.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8');print(f'阶段5：{report["结果"]}，{len(CHECK)-len(failures)}/{len(CHECK)} 项；{path}',flush=True)
    if failures:raise RuntimeError('未通过：'+'；'.join(failures))


if __name__=='__main__':main()

