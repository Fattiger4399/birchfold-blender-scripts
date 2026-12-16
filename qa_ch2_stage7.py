"""Read back the published WO-013 package with the locked system Python and Blender."""
from datetime import datetime, timezone
import os
import subprocess
import sys
import tempfile
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0,str(Path(__file__).resolve().parent))

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from asset_library_paths import library_paths, migrated_path
from ch2_07_common import (ROOT, PYTHON, REVIEW, PACKAGE, DATA, MASTER, REGISTRY, MANIFEST, META,
                           TERRAIN, RAW, N, COLLECTIONS, OBJECTS, read, write, digest, blender_command)


def inventory(m):
    registry=read(REGISTRY)
    expected={"buildings":("id",{r["id"] for r in read(DATA/"placements.json")["buildings"]},44),
              "pois":("site_id",{r["site_id"] for r in registry["sites"]},18),
              "interior_anchors":("id",{r["id"] for r in registry["enterable_anchors"]},6),
              "monster_zones":("zone_id",set(registry["monster_zones"]),10),
              "resource_zones":("zone_id",set(registry["resource_zones"]),12),
              "cables":("id",{"haulage_1","haulage_2"},2),
              "bridge_parts":("id",{"ch2_"+part+"_"+side for part in ("bridge","viaduct") for side in ("west","east")},4),
              "cable_terminals":("id",{"ch2_terminal_north","ch2_terminal_slag"},2),
              "memorial_lights":("id",{f"Memorial wick {i:02d}" for i in range(1,14)},13)}
    for group,(field,ids,count) in expected.items():
        assert {row[field] for row in m[group]}==ids and len(m[group])==count,group
    assert len(m["cameras"])==len({r["id"] for r in m["cameras"]})==6
    keys=set(COLLECTIONS)|set(OBJECTS)
    assert set(m["assets"])==keys=={p.stem for p in (PACKAGE/"meshes").glob("*.fbx")}
    assert all(k in m["materials"] for a in m["assets"].values() for k in a["materials"])
    assert m["materials"]["MAT_BA_quench_vapour"]["alpha"]==0
    paths=[MASTER,REGISTRY,*DATA.glob("*.*"),*library_paths('ch02')]
    assert {migrated_path(p).relative_to(ROOT).as_posix(): h for p,h in m["source_sha256"].items()}=={p.relative_to(ROOT).as_posix():digest(p) for p in paths}
    return {k:len(m[k]) for k in (*expected,"cameras","assets")}


def terrain(m):
    meta=read(META)
    assert m["terrain"]==META.relative_to(PACKAGE).as_posix() and meta["heightmap"]==RAW.name
    assert meta["terrain_origin"]==[0,10,0] and meta["terrain_size"]==[1000,185,650]
    assert meta["resolution"]==N and meta["world_size_m"]==[1000,650] and (meta["min_height_m"],meta["max_height_m"])==(10,195)
    assert N==1025 and (N-1)&(N-2)==0 and RAW.stat().st_size==N*N*2
    h=np.fromfile(RAW,"<u2").reshape(N,N)
    assert h.min()==0 and h.max()==65535
    with Image.open(TERRAIN/meta["heightmap_preview"]) as preview:
        assert preview.mode=="I;16" and np.array_equal(preview,h[::-1])
    assert meta["pois"]==[dict(site_id=s["site_id"],position=s["position"]) for s in m["pois"]]
    meters=10+h.astype(float)*(185/65535)

    def at(position):
        x,_,z=position
        u,v=x/1000*(N-1),z/650*(N-1)
        i,j=int(u),int(v)
        a,b=u-i,v-j
        return (1-b)*((1-a)*meters[j,i]+a*meters[j,i+1])+b*((1-a)*meters[j+1,i]+a*meters[j+1,i+1])

    offsets=[at(r["position"])-r["position"][1] for r in m["buildings"]]
    assert all(.10<=offset<.15 for offset in offsets)
    poi_error=max(abs(at(r["position"])-r["position"][1]) for r in m["pois"])
    assert poi_error<.15
    masks={}
    for name in ("cinder","roads","river"):
        with Image.open(TERRAIN/(name+"_mask.png")) as im:
            assert im.mode=="L" and im.size==(1024,1024)
            mask=np.array(im)
            assert mask.min()==0 and mask.max()==255 and len(np.unique(mask))>8
            masks[name]=mask
    with Image.open(DATA/"cinder_mask.png") as src:
        assert np.array_equal(src.resize((1024,1024),Image.Resampling.BILINEAR),masks["cinder"])
    def sample(layer,p):
        return masks[layer][np.clip(int((1-p[1]/650)*1024),0,1023),np.clip(int(p[0]/1000*1024),0,1023)]
    routes=read(DATA/"roads_water.json")
    sites={r["site_id"]:r["blender_xy"] for r in read(DATA/"placements.json")["sites"]}
    high=routes["walkhigh"][0]
    paths=routes["walklow"]+routes["walkspur"][1:]+[high[:high.index(sites["05"])+1],high[high.index(sites["18"]):]]
    assert min(sample("roads",p) for path in paths for p in path)>200
    assert min(sample("river",p) for p in routes["waterway"][0][1:-1])>240
    assert sample("roads",[520,277])==0
    assert all(sample(layer,[15,15])==0 for layer in ("roads","river"))
    return dict(raw_bytes=RAW.stat().st_size,raw_sha256=digest(RAW),resolution=N,
                min_y_m=meters.min(),max_y_m=meters.max(),raw_building_embed_range_m=[min(offsets),max(offsets)],
                max_poi_error_vs_interpolated_raw_m=poi_error,
                mask_coverage={k:float((v>127).mean()) for k,v in masks.items()})


def label_plate(src, order):
    with Image.open(src) as im:
        image=im.convert("RGB")
    draw=ImageDraw.Draw(image)
    font=ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf",19)
    for i,key in enumerate(order):
        x,y=(i%7)*300,(i//7)*300
        patch=np.asarray(image.crop((x+5,y+5,x+295,y+257)),dtype=float)
        assert patch.std()>3 and np.max(patch)-np.min(patch)>15, key
        draw.text((x+150,y+281),key.removeprefix("ch2_").replace("_"," "),fill=(232,235,238),font=font,anchor="mm")
    image.save(REVIEW/"fbx_readback.png")


def write_handoff(report):
    metrics=report["terrain_and_scene"]
    n=report["counts"]
    total=sum(item["triangles"] for item in report["meshes"].values())
    (REVIEW/"export_summary.md").write_text(f"""# WO-013 黑砧矿镇 Unity 导出验收

**PASS** · Blender {report['blender_version']} · 源母版 `04_master/ch2_blackanvil_master.blend`。

| 验收项 | 实测 |
| --- | --- |
| Terrain RAW | 1025 × 1025，16-bit Little-Endian，{RAW.stat().st_size:,} 字节；世界高程 10–195 m |
| 高程回读 | {metrics['raw_ray_samples']:,} 个网格点与母版射线比对，最大误差 {metrics['max_raw_vertex_error_m']:.5f} m |
| 遮罩 | 3 张 1024² 线性灰度图，核对污染源图、地面路线、断桥缺口和冰河中心线 |
| FBX | {n['assets']} 个，累计 {total:,} 三角面（含整桥及拆件）；逐文件验证源几何、底部原点、UV、材质槽、轴向和米制尺寸 |
| 建筑 | {n['buildings']} 处按母版实例回读；底座对母版地形最大接地距离 {metrics['max_building_contact_m']:.5f} m |
| 调查与触发 | {n['pois']} 个 POI，{n['interior_anchors']} 个室内入口，{n['monster_zones']} 个怪物区，{n['resource_zones']} 个资源区 |
| 空中绞运与断桥 | 2 条线路，各含两股 97 点悬链线；2 个终端、4 个桥体分段 |
| 镜头 | 6 个 Stage 5 机位，与原母版镜头、渲染分辨率及验收帧逐项对齐 |

[FBX 回读审片](fbx_readback.png) · [结构化 QA](qa_ch2_stage7.json) · [交接说明](../../05_unity_export/ch2_blackanvil/CR_02-blender_to_03-world.md)
""",encoding="utf8")
    (PACKAGE/"CR_02-blender_to_03-world.md").write_text("""# [CR] 02-blender -> 03-world

WO-013 已通过导出验收。WO-014 从本目录的 `ch2_unity_manifest.json` 读取实例、模型和镜头。所有世界坐标单位为米。

1. **地形。** 将 Terrain 放在 `(0,10,0)`，设置 `TerrainData.size=(1000,185,650)`、高度图分辨率 1025。以 Little-Endian UInt16 读取 `terrain/ch2_heightmap_1025.raw`，按 `h[z,x]=value/65535f` 调用 SetHeights。首样本为西南角，列向东，行向北。预览图和三张遮罩的顶边为北，Unity UV 为 `(x/1000,z/650)`。遮罩导入使用线性、Clamp、无损，独立读取污染、地面道路和冰河权重。
2. **模型与材质。** FBX 使用 -Z Forward、Y Up、Apply Transform。沿用第一章 Model Importer 设置，打开 Bake Axis Conversion 和 Convert Units，Scale Factor 为 1。根据 `assets[prefab_key].fbx` 取模型，按材质槽名重映射。源程序化部件在导出副本中生成米制平铺 UV0。FBX 携带基础材质；`materials` 给出线性色板、金属度、粗糙度及发光参考值，供 WO-014 配置 URP/Lit。光滑度为 1 减粗糙度。水力锻坊的 `MAT_BA_quench_vapour` 为体积代理槽，表面透明，用 Unity 蒸汽特效表现。
3. **建筑与触发。** 将 `buildings` 的 44 组 `position / rotation_xyzw / scale` 直接赋给世界变换，坐标已换为 Unity 的东 X、上 Y、北 Z。底座已按射线地面下沉 0.12 m。复核接地时以地表高程减一次 embed_m 为目标。普通车间用 forge_hall，北崖哨钟用 bell_tower。18 个 POI、6 个入口、10 个多边形怪物区及 12 个圆形资源区各自按契约 ID 读取。`forge_watermill_04` 同时是建筑和入口，按各自用途实例化。
4. **断桥和钢索。** 在场景中放置 `bridge_parts` 的四个分段，已计入重设底部原点的位移。完整 ch2_broken_bridge 是资产库母体。保留分段世界高度和桥下净空。按 `cable_terminals` 放置末端支架。两条 `cables` 从 05 分别至 18、15，start/end 为线路中心，实际钢索沿两股 strands.points 绘制，按 radius_m 设半径。13 盏纪念铜灯点光源位于 memorial_lights，blender_power_w 供 Unity 标定亮度。
5. **验收镜头。** 按 cameras 的世界 position 和 rotation_xyzw 放置，使用 16:9 构图，复制 near_m/far_m。正交镜头用 orthographic_size_m，透视镜头用 vertical_fov_deg。Stage 5 对照图位于工作区 `renders/ch2_stage_5/<相机 id>.png`。场景搭建、URP 光照及六张 Unity 实机图归 WO-014。

独立复验使用指定系统 Python 执行 `-B scripts/qa_ch2_stage7.py`；完整重导执行 `-B scripts/ch2_07_export.py`。报告与回读审片写入 `renders/ch2_stage_7/`。
""",encoding="utf8")


def main():
    assert Path(sys.executable).samefile(PYTHON) and not sys.flags.optimize
    REVIEW.mkdir(parents=True,exist_ok=True)
    report={"work_order":"WO-013","status":"FAIL","checks":{}}
    try:
        m=read(MANIFEST)
        report["counts"]=inventory(m)
        report["checks"]["contract_ids_counts_sources_and_prefabs"]="PASS"
        report["terrain"]=terrain(m)
        report["checks"]["raw_encoding_extents_mask_registration_ground_contacts"]="PASS"
        with tempfile.TemporaryDirectory(prefix="qa-",dir=REVIEW) as temp:
            scratch=Path(temp)
            subprocess.run(blender_command("ch2_07_inspect.py","--",str(scratch)),check=True,cwd=ROOT,
                           env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1"))
            readback=read(scratch/"readback.json")
            label_plate(scratch/"plate.png",readback.pop("plate_order"))
            report.update(readback)
        report["checks"]["source_transforms_cables_zones_and_stage5_camera_projection"]="PASS"
        report["checks"]["all_binary_mesh_geometry_pivots_axes_materials_and_uvs"]="PASS"
        report["checks"]["fbx_reimport_dimensions_and_nonempty_plate"]="PASS"
        write_handoff(report)
        report["status"]="PASS"
    except Exception as exc:
        report["error"]=f"{type(exc).__name__}: {exc}"
        raise
    finally:
        report["utc"]=datetime.now(timezone.utc).isoformat()
        write(REVIEW/"qa_ch2_stage7.json",report)
    print("PASS WO-013",report["counts"],flush=True)


if __name__=="__main__":
    main()
