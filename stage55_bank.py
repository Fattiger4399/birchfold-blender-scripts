"""Station 05 left-bank dressing; call bank(scene) on the open master, without saving it."""
from math import radians

import bpy
from mathutils import Quaternion, Vector


# Surveyed from the locked hero camera. Rock long axes follow strata rather than the camera plane.
_ROCKS = (
    (399.3203, 253.8136, 165, (.85, .68, .60)),
    (399.5230, 255.0432, 177, (1.56, .64, .54)),
    (399.7551, 257.8139,  -4, (1.75, .94, .69)),
    (400.7990, 260.8089, 163, (1.58, .86, .64)),
    (398.5456, 260.7688, 195, (1.55, 1.0, .65)),
    (401.6554, 261.8108, -11, (1.42, .67, .54)),
)
_FERNS = (
    (399.2640, 254.3974,  18, (1.28, 1.03, 1.20)),
    (398.6758, 257.1614, 141, (1.82, 1.44, 1.55)),
    (400.1989, 260.0200, -83, (1.63, 1.32, 1.51)),
    (399.7381, 261.1084, -32, (1.35, 1.61, 1.38)),
    (399.7126, 254.9262, 151, (1.15, 1.10, 1.19)),
)


def bank(scene):
    """Instance existing linked assets; return only the new objects. No frame or camera changes."""
    if any(o.name.startswith('S55 Bank ') for o in scene.objects):
        raise ValueError('Left bank already present; use a fresh master')
    land = scene.objects['Terrain_Surface']
    probe = bpy.data.scenes.new('S55 temporary bare bank survey')
    bare = bpy.data.objects.new('S55 survey surface', land.data)
    probe.collection.objects.link(bare)
    bare.matrix_world = land.matrix_world
    up = Vector((0, 0, 1))
    out = []
    try:
        with bpy.context.temp_override(scene=probe, view_layer=probe.view_layers[0]):
            graph = bpy.context.evaluated_depsgraph_get()
            for kind, target, rows, sink, upright in (
                ('Wet_Boulder_A', '04_Props', _ROCKS, .285, .10),
                ('Fern_Cluster', '03_Foliage', _FERNS, .105, .64),
            ):
                asset = bpy.data.collections['Asset_' + kind]
                assert asset.library, f'{kind} must stay library-linked'
                for i, (x, y, spin, scale) in enumerate(rows, 1):
                    hit, point, normal, _, owner, _ = probe.ray_cast(graph, (x, y, 250), -up, distance=420)
                    if not hit or owner.original != bare or normal.z <= 0:
                        raise ValueError(f'No upward bank surface at {(x, y)}')
                    # Rock follows the measured face; fern crowns also respond to gravity.
                    tilt = normal.lerp(up, upright).normalized()
                    tangent = up.cross(normal).normalized()
                    obj = bpy.data.objects.new(f'S55 Bank {kind} {i:02}', None)
                    obj.instance_type = 'COLLECTION'; obj.instance_collection = asset
                    obj.location = point - sink * tilt
                    obj.rotation_mode = 'QUATERNION'
                    obj.rotation_quaternion = up.rotation_difference(tilt) @ Quaternion(up, radians(spin)) @ tangent.to_track_quat('X', 'Z')
                    obj.scale = scale
                    obj['ground_z'], obj['sink'], obj['bank_normal'] = point.z, sink, tuple(normal)
                    scene.collection.children[target].objects.link(obj)
                    out.append(obj)
    finally:
        bpy.data.objects.remove(bare, do_unlink=True)
        bpy.data.scenes.remove(probe)
    return out
