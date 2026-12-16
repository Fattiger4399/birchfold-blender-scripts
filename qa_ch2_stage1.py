"""WO-008 release gate. Run with the specified CPython. Scene checks reopen the saved file."""
from pathlib import Path
import collections
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import traceback
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"01_data/ch2_blackanvil"
PREV = ROOT/"renders/ch2_stage_1"
MASTER = ROOT/"04_master/ch2_blackanvil_blockout.blend"
REPORT = PREV/"qa_ch2_stage1.json"
BLENDER = Path(r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe")
PYTHON = Path(r"D:\MotionCapture\FreeMocap\runtime\cpython-3.12.13-windows-x86_64-none\python.exe")
VIEWS = ["01_ortho_north_up","02_canyon_profile_south_to_north","03_west_town_overlooking_pit",
         "04_central_pit_shaft03_closeup","05_east_processing_terraces","06_north_overlook_poi18_vista"]
COLLS = ["01_Terrain","02_Architecture","03_Foliage","04_Props","05_Lighting_Cam"]
checks = {}


def read(path):
    return json.loads(path.read_text("utf8"))


def check(name,condition,measurement):
    checks[name] = {"status":"PASS" if condition else "FAIL","measured":measurement}


def scene_audit():
    import bpy
    import numpy as np
    from mathutils import Vector
    scene=bpy.context.scene
    check("saved_scene",Path(bpy.data.filepath).resolve()==MASTER and bpy.app.version[:2]==(5,2)
          and scene.render.engine=="BLENDER_EEVEE",
          {"blender":bpy.app.version_string,"engine":scene.render.engine,"file":MASTER.name})
    p=read(DATA/"placements.json")
    terrain=bpy.data.objects["Blackanvil | surveyed terrain"]
    collections_size={k:len(bpy.data.collections[k].all_objects) for k in COLLS}
    check("five_populated_collections",all(collections_size.values()),collections_size)
    cameras={o.name:o for o in scene.objects if o.type=="CAMERA"}
    check("six_authored_cameras",set(cameras)==set(VIEWS) and scene.camera==cameras[VIEWS[0]]
          and cameras[VIEWS[0]].data.type=="ORTHO"
          and max(abs(a) for a in cameras[VIEWS[0]].rotation_euler)<1e-6,sorted(cameras))
    buildings={o["building_id"]:o for o in scene.objects if "building_id" in o}
    exp={b["id"]:b for b in p["buildings"]}
    check("building_ids_and_types",set(buildings)==set(exp) and len(buildings)==44
          and all(o["type"]==exp[k]["type"] for k,o in buildings.items()),
          dict(collections.Counter(o["type"] for o in buildings.values())))
    signs={o["site_id"]:o for o in scene.objects if "site_id" in o}
    numbers={o.data.body for o in bpy.data.collections["Survey | tactical overlays"].objects if o.type=="FONT"}
    ids={s["site_id"] for s in p["sites"]}
    check("scene_poi_stations",set(signs)==ids and numbers>=ids and len(signs)==18,sorted(signs))
    regions=[o["zone_id"] for o in scene.objects if "zone_id" in o]
    expected_zones=[z["zone_id"] for k in ("monster_zones","resource_zones") for z in p[k]]
    check("scene_zone_boundaries",sorted(regions)==sorted(expected_zones) and numbers>=set(regions),sorted(regions))
    verts=np.empty(len(terrain.data.vertices)*3,np.float32)
    terrain.data.vertices.foreach_get("co",verts)
    verts=verts.reshape(-1,3)
    bounds=np.ptp(verts,axis=0)
    check("terrain_mesh",np.isfinite(verts).all() and np.max(np.abs(bounds[:2]-[1000,650]))<.001
          and bounds[2]>=165 and len(verts)>=150000,
          {"vertices":len(verts),"quads":len(terrain.data.polygons),"dimensions_m":bounds.tolist()})
    # Only the loaded terrain participates in the rays. Ground measurements
    # cannot accidentally hit roofs, badges or elevated crossing geometry.
    for child in bpy.context.view_layer.layer_collection.children:
        child.exclude = child.name!="01_Terrain"
    bpy.context.view_layer.update()
    deps=bpy.context.evaluated_depsgraph_get()
    def hit(x,y):
        ok,point,_,_,ob,_=scene.ray_cast(deps,(x,y,500),(0,0,-1),distance=750)
        if not ok or ob.original!=terrain:
            raise ValueError(f"No terrain under {x,y}")
        return point.z
    records=[]
    for k,o in buildings.items():
        mat=o.matrix_world
        x,y,z=mat.translation
        b=exp[k]
        local=np.array([list(v.co) for v in o.data.vertices])
        base=local[local[:,2]<local[:,2].min()+.015]
        corners=[mat@Vector(v) for v in base]
        surface=hit(x,y)
        gaps=[v.z-hit(v.x,v.y) for v in corners]
        records.append({"id":k,"surface_z":surface,"origin_z":z,
                        "xy_error_m":math.dist([x,y],b["blender_xy"]),
                        "rotation_error_deg":abs(math.degrees(o.rotation_euler.z)-b["rotation_deg"]),
                        "unit_scale":max(abs(v-1) for v in o.scale)<1e-6,
                        "pivot_error_m":float(max(abs(local[:,2].min()),*abs((local.min(0)+local.max(0))[:2]/2))),
                        "insertion_error_m":abs(z-(surface-.15)),
                        "max_unsupported_base_m":max(0,*gaps)})
    err=max(row["insertion_error_m"] for row in records)
    gap=max(row["max_unsupported_base_m"] for row in records)
    check("building_ground_rays",err<.15 and gap<.15 and all(
          r["xy_error_m"]<.01 and r["rotation_error_deg"]<.001 and r["unit_scale"] and r["pivot_error_m"]<.001
          for r in records),{"count":len(records),"design_sink_m":.15,"maximum_insertion_error_m":err,
                             "maximum_unsupported_base_m":gap,"buildings":records})
    gauges={s["site_id"]:hit(*s["blender_xy"]) for s in p["sites"]}
    signed_err=max(abs(signs[s["site_id"]].location.z-gauges[s["site_id"]]) for s in p["sites"])
    check("poi_ground_rays",signed_err<.15 and all(math.dist(list(signs[s["site_id"]].location)[:2],s["blender_xy"])<.01 for s in p["sites"]),
          {"max_error_m":signed_err,"elevations_m":gauges})
    furnace=next(o for o in buildings.values() if o["type"]=="furnace")
    furnace_height=max(v.co.z for v in furnace.data.vertices)-min(v.co.z for v in furnace.data.vertices)
    check("landmark_heights",abs(furnace_height-10)<.001 and abs(hit(*furnace.location[:2])-192)<.25
          and all(abs(gauges[k]-z)<1 for k,z in [("05",114),("09",18),("15",138),("18",168)]),
          {"furnace_height_m":furnace_height,"furnace_footing_elevation_m":hit(*furnace.location[:2])})
    # Verify the physical ends of both decks from their vertices, and compare
    # the real deck surface at the fracture to a fresh terrain ray in the gap.
    banks={o["bridge_bank"]:o for o in scene.objects if "bridge_bank" in o}
    road=read(DATA/"roads_water.json")
    tip_xy=[road["bridge_stubs"][0][-1],road["bridge_stubs"][1][0]]
    gap_center=np.mean(tip_xy,axis=0)
    axis=np.subtract(tip_xy[1],tip_xy[0])
    axis/=np.linalg.norm(axis)
    edges=[]
    clear=[]
    bank_errors=[]
    for i,k in enumerate(["06","12"]):
        o=banks[k]
        pts=np.array([list(o.matrix_world@v.co) for v in o.data.vertices])
        projected=pts[:,:2]@axis
        edges.append(float(projected.max() if i==0 else projected.min()))
        end=pts[np.linalg.norm(pts[:,:2]-tip_xy[i],axis=1)<5]
        clear.append(float(end[:,2].max())-hit(*gap_center))
        xy=next(s["blender_xy"] for s in p["sites"] if s["site_id"]==k)
        bank_errors.append(max(math.dist(o.location[:2],xy),abs(o.location.z-hit(*xy))))
    check("bridge_gap_and_grounded_banks",set(banks)=={"06","12"} and 85<edges[1]-edges[0]<120
          and all(40<v<50 for v in clear) and max(bank_errors)<.15,
          {"open_gap_m":edges[1]-edges[0],"deck_above_valley_floor_m":clear,"bank_error_m":bank_errors})
    wires={o["terminal_sites"]:o for o in scene.objects if "terminal_sites" in o}
    mast={o["cable_station"]:o for o in scene.objects if "cable_station" in o}
    clearance=[]
    terminal_errors=[]
    for pair,o in wires.items():
        pts=np.array([list(v.co) for v in o.data.vertices])
        clearance.append(min(float(z)-hit(float(x),float(y)) for x,y,z in pts))
        for k in pair.split(","):
            anchor=mast[k]
            top=max(v.co.z for v in anchor.data.vertices)+anchor.location.z
            target=np.array([*anchor.location[:2],top])
            terminal_errors.append(float(np.linalg.norm(pts-target,axis=1).min()))
    check("haulage_cable_spans",set(wires)=={"05,15","05,18"} and min(clearance)>0
          and max(terminal_errors)<2.5 and all(abs(o.location.z-hit(*o.location[:2]))<.15 for o in mast.values()),
          {"minimum_clearances_m":clearance,"mast_attachment_distances_m":terminal_errors})
    print("CH2_SCENE_JSON="+json.dumps(checks,ensure_ascii=True))


def upstream():
    import numpy as np
    from PIL import Image
    registry=read(ROOT/"00_studio/contracts/ch2_poi_registry.json")
    gaz=read(ROOT/"00_studio/world_bible/chapter2/locations/blackanvil_gazetteer.json")
    html=(ROOT/"00_source/黑砧矿镇-交互地图.html").read_text("utf8")
    svg=ET.fromstring(re.search(r'<svg\b[^>]*id="terrain".*?</svg>',html,re.S)[0])
    for e in svg.iter():
        e.tag=e.tag.split("}")[-1]
    p=read(DATA/"placements.json")
    sites={s["site_id"]:s["blender_xy"] for s in p["sites"]}
    expected={s["site_id"]:s["blender_xy"] for s in registry["sites"]}
    check("registry_poi_identity",len(p["sites"])==18 and sites==expected=={s["site_id"]:s["blender_xy"] for s in gaz["sites"]},
          {"matched":len(sites),"ids":sorted(sites)})
    for k,n in [("monster",10),("resource",12)]:
        rows=p[k+"_zones"]
        ids=sorted(z["zone_id"] for z in rows)
        upstream_ids=sorted(z.attrib["data-area"] for z in svg.find(f'.//*[@id="zones-{k}"]'))
        check(k+"_registry_identity",len(ids)==n and ids==upstream_ids==sorted(registry[k+"_zones"])
              and all(len(z["polygon_xy"])>=3 if k=="monster" else z["radius_m"]>0 for z in rows),ids)
    uses=[e for e in svg.iter("use") if e.get("href") in ("#house","#minehead","#chapel","#foundry","#furnace")]
    source=[b for b in p["buildings"] if b["source"]=="svg"]
    supplement=[b for b in p["buildings"] if b["source"]!="svg"]
    check("building_provenance",len(p["buildings"])==44 and len(source)==len(uses)==43
          and [(b["type"],b["svg_transform"]) for b in source]==[(e.get("href")[1:],e.get("transform")) for e in uses]
          and len(supplement)==1 and any(supplement[0]["id"]==a["id"] and supplement[0]["blender_xy"]==a["blender_xy"]
          for a in registry["enterable_anchors"]),{"svg_uses":len(uses),"supplement":supplement})
    meta=read(DATA/"terrain_meta.json")
    levels=sorted({int(e.get("data-elevation")) for e in svg.find('.//*[@id="terrain-contours"]').findall("path")})
    check("contours",levels==list(range(15,196,3))==meta["contour_levels_m"],{"levels":len(levels),"range":[min(levels),max(levels)]})
    im=Image.open(DATA/"heightmap_16bit.png")
    raw=np.asarray(im)
    check("heightmap_format",raw.dtype==np.uint16 and im.size==(2048,1332),{"pixels":im.size,"dtype":str(raw.dtype)})
    z=raw.astype(np.float64)*(meta["max_z"]-meta["min_z"])/65535+meta["min_z"]
    slope=float(np.hypot(*np.gradient(z,650/(len(z)-1),1000/(z.shape[1]-1))).max())
    impulse=float(abs(z[1:-1,1:-1]-(z[1:-1,:-2]+z[1:-1,2:]+z[:-2,1:-1]+z[2:,1:-1])/4).max())
    check("finite_smooth_relief",np.isfinite(z).all() and np.ptp(z)>=165 and slope<4 and impulse<.35,
          {"min_z":float(z.min()),"max_z":float(z.max()),"relief_m":float(np.ptp(z)),
           "max_slope_m_per_m":slope,"max_four_neighbor_residual_m":impulse})
    def at(x,y):
        return float(z[round((650-y)*(len(z)-1)/650),round(x*(z.shape[1]-1)/1000)])
    west=[at(*b["blender_xy"]) for b in p["buildings"] if b["blender_xy"][0]<320]
    pit=at(*sites["09"])
    furnace=at(*next(b["blender_xy"] for b in p["buildings"] if b["type"]=="furnace"))
    check("three_region_elevations",min(west)>=42 and max(west)<=114.01 and pit<=20 and furnace>=185,
          {"west_building_range_m":[min(west),max(west)],"central_shaft_m":pit,"furnace_m":furnace})
    mask=np.asarray(Image.open(DATA/"cinder_mask.png"))
    check("feathered_cinder",mask.shape==raw.shape and mask.dtype==np.uint8 and np.unique(mask).size>128
          and mask[:,:800].max()==0 and mask[:,1400:].max()>185,{"levels":np.unique(mask).size,"maximum":int(mask.max())})
    routes=read(DATA/"roads_water.json")
    path_counts={k:len(routes[k]) for k in ("waterway","walklow","walkhigh","walkspur")}
    check("disconnected_svg_routes",path_counts=={"waterway":1,"walklow":1,"walkhigh":1,"walkspur":4}
          and all(np.isfinite(a).all() and len(a)>=2 for k in path_counts for a in routes[k]),path_counts)


def previews():
    import numpy as np
    from PIL import Image
    paths=sorted(PREV.glob("*.png"))
    check("six_named_pngs",[p.stem for p in paths]==VIEWS,[p.name for p in paths])
    digests=[]
    for name in VIEWS:
        path=PREV/(name+".png")
        with Image.open(path) as im:
            im.load()
            rgb=np.asarray(im.convert("RGB"))
            lo,hi=np.percentile(rgb.mean(axis=2),[1,99])
            bright=float(np.any(rgb>10,axis=2).mean())
            camera=im.info.get("Camera")
            digest=hashlib.sha256(rgb.tobytes()).hexdigest()
            digests.append(digest)
            check(name,im.size==(1280,720) and path.stat().st_size>0 and bright>.2 and hi-lo>20 and camera==name,
                  {"pixels":im.size,"bytes":path.stat().st_size,"nonblack_fraction":bright,
                   "luminance_p01_p99":[float(lo),float(hi)],"render_camera":camera,"pixel_sha256":digest})
    check("distinct_camera_images",len(set(digests))==6,len(set(digests)))


def restored_scene():
    result=subprocess.run([str(BLENDER),"--background",str(MASTER),"--python-exit-code","1","--python",
                           str(Path(__file__).resolve()),"--","--scene-audit"],capture_output=True,encoding="utf8",errors="replace")
    if result.returncode:
        raise RuntimeError((result.stdout+result.stderr)[-3000:])
    payload=next(line for line in result.stdout.splitlines() if line.startswith("CH2_SCENE_JSON="))
    checks.update(json.loads(payload.split("=",1)[1]))


def main():
    for test in (upstream,restored_scene,previews):
        try:
            test()
        except Exception:
            check(test.__name__,False,traceback.format_exc())
    failed=[name for name,c in checks.items() if c["status"]!="PASS"]
    doc={"work_order":"WO-008","status":"FAIL" if failed else "PASS","passed":len(checks)-len(failed),
         "total":len(checks),"failed":failed,"python":sys.version.split()[0],"checks":checks}
    PREV.mkdir(parents=True,exist_ok=True)
    REPORT.write_text(json.dumps(doc,indent=2,ensure_ascii=False),encoding="utf8")
    print(f'{doc["status"]} {doc["passed"]}/{doc["total"]} | {REPORT}')
    for key in failed:
        print(key,str(checks[key]["measured"])[:850])
    return bool(failed)


if __name__=="__main__":
    if "--scene-audit" in sys.argv:
        scene_audit()
    elif Path(sys.executable).resolve()!=PYTHON:
        sys.exit(subprocess.call([str(PYTHON),"-B",str(Path(__file__).resolve())]))
    else:
        sys.exit(main())
