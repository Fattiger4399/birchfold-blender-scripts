"""Stage 5.5 | fields(scene) adjusts the loaded Stage 5 master in memory; no save or render."""
import hashlib
import importlib
import json
import math
from pathlib import Path

import bpy
import numpy as np
import OpenImageIO as oiio
from mathutils import Quaternion, Vector

from qa_stage1 import png, sample
from qa_stage5 import matrices, near_line

DATA = Path(__file__).resolve().parents[1] / '01_data'
DRY = 'Eco_Dry_Stubble'
GRADE = '5.5 • warm ochre / linear Y × 0.82'
SHEAVES = '5.5 • three bound harvest sheaves'


def _shade(land):
    mat = land.active_material
    root = mat.node_tree
    group = root.nodes['02 Stubble']
    t = group.node_tree
    assert not mat.library and not t.library and mat.users == t.users == 1
    factor = root.nodes['02 Stubble • albedo'].inputs[0].links[0].from_node
    weight = factor.inputs['Value'].links[0].from_node
    assert weight.inputs[0].links[0].from_node == root.nodes['farmland_mask']
    assert root.nodes['02 Stubble • albedo'].inputs[7].links[0].from_node == group
    out = next(n for n in t.nodes if n.type == 'GROUP_OUTPUT' and n.is_active_output)
    albedo = out.inputs['Albedo']; original = albedo.links[0].from_socket
    low = out.inputs['Relief (m)'].links[0].from_node
    high = low.inputs[2].links[0].from_node
    assert (low.operation, high.operation) == ('MULTIPLY_ADD', 'MULTIPLY')
    assert np.allclose([low.inputs[1].default_value, high.inputs[1].default_value], [.060, .040])
    assert high.inputs[0].links[0].from_node == t.nodes['Short broken stalks · 29 cm drills']
    swath = low.inputs[0].links[0].from_node
    assert swath.inputs[1].links[0].from_node == t.nodes['Cut swaths · 1.78 m']
    # The original lodged-crop factor controls both swath relief and albedo contrast around 0.52.
    intact = swath.inputs[0].links[0].from_node; laid = t.nodes['Interrupted windrows and lodged patches']
    assert intact.inputs['Value'].links[0].from_node == laid and len(intact.outputs[0].links) == 2
    stretch = laid.inputs['Vector'].links[0].from_node; assert stretch.operation == 'MULTIPLY'
    stretch.inputs[1].default_value = (1/4.3, 1/3.2, 1/3.8)
    for name, value in [('From Min', .405), ('From Max', .57), ('To Min', .035), ('To Max', .72)]:
        intact.inputs[name].default_value = value
    # A chroma offset perpendicular to Rec.709 Y warms the straw without changing the 18% cut.
    y = np.array([.2126, .7152, .0722]); dr, db = .062, -.068
    grade = t.nodes.new('ShaderNodeVectorMath'); grade.operation = 'MULTIPLY_ADD'; grade.name = grade.label = GRADE
    grade.location = out.location.copy(); out.location.x += 255
    grade.inputs[1].default_value = (.82,) * 3
    grade.inputs[2].default_value = (dr, -(dr*y[0] + db*y[2])/y[1], db)
    t.links.new(original, grade.inputs[0]); t.links.new(grade.outputs['Vector'], albedo)
    low.inputs[1].default_value = .096; high.inputs[1].default_value = .084
    ramp = original.node.inputs[6].links[0].from_node.color_ramp
    old = np.array([e.color[:3] for e in ramp.elements] + [original.node.inputs[7].default_value[:3]])
    new = old * grade.inputs[1].default_value[:] + grade.inputs[2].default_value[:]
    assert ramp.color_mode == 'RGB' and ramp.interpolation == 'LINEAR' and original.node.blend_type == 'MIX'
    assert new.min() > 0 and new.max() < 1 and np.allclose((new @ y)/(old @ y), .82, atol=2e-7, rtol=0)
    return dict(linear_luminance_ratio=round(float((new[2] @ y)/(old[2] @ y)), 8),
                gold_linear_rgb_before=old[2].tolist(), gold_linear_rgb_after=new[2].tolist(),
                lodged_patch_axes_m=[4.3, 3.2, 3.8], swath_contrast_range=[.035, .72],
                relief_coefficients_m={'1.78m_swath':[.060, .096], '29cm_drills_and_grain':[.040, .084]})


def _scatter(land, polygons, blue):
    def snapshot():
        geo = land.evaluated_get(bpy.context.evaluated_depsgraph_get()).evaluated_geometry()
        refs, ids, mm = matrices(geo)
        other = {r.name: (int((ids == i).sum()), hashlib.sha256(mm[ids == i].tobytes()).digest())
                 for i, r in enumerate(refs) if r.name != DRY}
        return other, mm[ids == [r.name for r in refs].index(DRY)]

    tree = land.modifiers['05a • Birchfold living ground'].node_group
    assert not tree.library and tree.users == 1
    d = next(n for n in tree.nodes if n.type == 'DISTRIBUTE_POINTS_ON_FACES' and n.label == 'Harvest remnants')
    assert d.distribute_method == 'RANDOM' and abs(d.inputs['Density'].default_value - .034) < 1e-6
    other0, old = snapshot(); d.inputs['Density'].default_value = .057; other1, new = snapshot()
    assert len(other0) == 15 and other0 == other1
    assert {m.tobytes() for m in old} <= {m.tobytes() for m in new}
    def survey(mm):
        xy = mm[:, :2, 3]; dist = np.full(len(xy), np.inf); counts = []
        for p in polygons:
            inside = np.zeros(len(xy), bool)
            for a, b in zip(p, np.roll(p, -1, axis=0)):
                if a[1] != b[1]:
                    inside ^= ((a[1] > xy[:, 1]) != (b[1] > xy[:, 1])) & (xy[:, 0] < a[0]+(b[0]-a[0])*(xy[:, 1]-a[1])/(b[1]-a[1]))
            counts.append(int(inside.sum())); dist = np.minimum(dist, near_line(xy, np.vstack((p, p[0]))))
        assert sum(counts) == len(xy) and max(dist) < 3.5 and min(sample(blue, *xy.T)) >= 127.5
        return counts, float(max(dist))
    before, _ = survey(old); after, farthest = survey(new)
    assert all(b > a for a, b in zip(before, after))
    return dict(dry_before=len(old), dry_after=len(new), dry_added=len(new)-len(old),
                dry_per_parcel_before=before, dry_per_parcel_after=after, farthest_edge_m=farthest,
                preserved_non_dry_original_matrices=sum(v[0] for v in other0.values())), new[:, :3, 3]


def _bundles(scene, polygons, blue, dry_positions):
    ground = importlib.import_module('05b_lookdev_and_render').ground_eyes
    shed = bpy.data.collections['Asset_Hay_Shed']; stalks = shed.all_objects['Hay · hand-gathered sheaves']
    rope = shed.all_objects['Hay · twisted binding rope']; assert shed.library and stalks.library == rope.library == shed.library
    # Both library meshes retain their original authored transforms, materials, bevels and three bindings.
    proto = bpy.data.collections.new(SHEAVES); proto.objects.link(stalks); proto.objects.link(rope)
    proto.instance_offset = stalks.matrix_world.translation
    feet = [stalks.matrix_world @ v.co - proto.instance_offset for v in stalks.data.vertices if v.co.z < .001]
    assert len(feet) >= 3*43 and max(abs(p.z) for p in feet) < .001
    placements = []
    for i, side, frac, yaw in ((3, 0, .35, 34), (4, 1, .73, -48)):
        ring = polygons[i]; a, b = ring[side], ring[side+1]; mid = a + frac*(b-a)
        inward = (b-a)[::-1] * [-1, 1]; inward *= np.sign(inward @ (ring.mean(axis=0)-a))
        x, y = mid + 2.55*inward/np.linalg.norm(inward)
        h, w = blue.shape; u, v = round(x*(w-1)/500), round((325-y)*(h-1)/325)
        # Every texel beneath the prop plus a margin must be eligible, not just its anchor.
        assert blue[v-7:v+8, u-7:u+8].min() == 255
        z, zx, zy = ground(scene, [(x,y), (x+.5,y), (x,y+.5)])
        normal = Vector(((z-zx)*2, (z-zy)*2, 1)).normalized(); assert normal.z > .85
        rot = Vector((0,0,1)).rotation_difference(normal) @ Quaternion((0,0,1), math.radians(yaw))
        world = np.array([Vector((x,y,z)) + rot @ pt for pt in feet]); xy = world[:, :2]
        assert np.max(abs(xy-[x,y])) < 1.25
        gap = world[:, 2] - ground(scene, xy); sink = float(max(gap)) + .006
        error = float(max(abs(gap-sink))); assert error < .10
        o = bpy.data.objects.new(f'5.5 • parcel {i+1:02d} bound sheaves', None)
        o.instance_type = 'COLLECTION'; o.instance_collection = proto; o.empty_display_size = .25
        o.location = (x, y, z-sink); o.rotation_mode = 'QUATERNION'; o.rotation_quaternion = rot
        scene.collection.children['04_Props'].objects.link(o)
        placements.append(dict(parcel=i+1, location=list(o.location), max_foot_contact_error_m=error))
    z_error = float(np.max(abs(dry_positions[:, 2]-ground(scene, dry_positions[:, :2])))); assert z_error < .015
    return dict(bundle_groups=len(placements), bound_sheaves=3*len(placements), placements=placements,
                dry_max_ground_error_m=z_error, source_asset=shed.name)


def fields(scene):
    """Return JSON-ready measurements. Accept only the original, active Stage 5 field branches."""
    land = scene.objects['Terrain_Surface']
    if scene != bpy.context.scene or bpy.data.collections.get((SHEAVES, None)) or GRADE in land.active_material.node_tree.nodes['02 Stubble'].node_tree.nodes:
        raise ValueError('Expected an active Stage 5 master without the 5.5 field pass')
    polygons = [np.asarray(p) for p in json.loads((DATA/'roads_water.json').read_text('utf8'))['farmlands']]
    assert len(polygons) == 8
    blue = png(DATA/'scatter_exclusion_mask.png', oiio.UINT8)[1][:, :, 2]
    grade = _shade(land); scatter, positions = _scatter(land, polygons, blue)
    return {**grade, **scatter, **_bundles(scene, polygons, blue, positions)}
