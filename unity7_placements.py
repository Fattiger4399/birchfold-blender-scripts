"""Stage 7: export Blender world placements without realizing the terrain's GN geometry."""
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import bpy
import numpy as np
from mathutils import Matrix

from qa_stage5 import matrices


COLUMNS = ['x', 'y', 'z', 'rx', 'ry', 'rz', 'sx', 'sy', 'sz']
HEADER = {
    'version': 1, 'space': 'Blender world, metres, right-handed, +Y north, +Z up',
    'rotation': 'XYZ Euler radians; column vectors: M = T @ Rz @ Ry @ Rx @ S',
    'unity': 'Use H(x,y,z)=(x,z,y): M_unity=H @ M @ inverse(H) for a mesh already in Unity basis. Never apply the Blender Euler angles directly in Unity.',
    'pivot': 'Collection: member world matrices minus collection.instance_offset. Object: evaluated mesh in object-local space. Apply the placement only once.',
    'scale': 'Signed world TRS; equivalent sign/Euler decompositions are possible. Reflections retain determinant sign; shear is not representable.',
}


def _static(scene):
    memberships = defaultdict(list)

    def visit(collection, path):
        for obj in collection.objects:
            memberships[obj].append(path)
        for child in collection.children:
            visit(child, (*path, child.name))

    visit(scene.collection, ())
    for obj in sorted(memberships, key=lambda o: o.name):
        if obj.name in {'Terrain_Surface', 'Stream_Water'} or obj.type in {'CAMERA', 'LIGHT'}:
            continue
        if obj.instance_type == 'COLLECTION' and obj.instance_collection:
            proto = obj.instance_collection
        elif obj.type == 'MESH' and obj.instance_type == 'NONE':
            proto = obj
            # POI_01 repeats individual sole-centred kit meshes, NOT the kit's display offsets.
            if obj.data.library and (part := obj.get('source_part')):
                src = bpy.data.objects.get((part, obj.data.library.filepath))
                if (src and src.data == obj.data and not (src.modifiers or obj.modifiers or obj.data.shape_keys)
                        and [s.material for s in src.material_slots] == [s.material for s in obj.material_slots]):
                    proto = src
        elif obj.type == 'EMPTY' and obj.instance_type == 'NONE':
            continue
        else:
            raise ValueError(f'Unclassified scene geometry: {obj.name} ({obj.type}, {obj.instance_type})')
        # A POI is authoritative even if the artist also linked this same object into props/foliage.
        paths = sorted(memberships[obj], key=lambda p: (p[:1] != ('03_Dioramas',), p[:1] != ('02_Architecture',), p))
        path = paths[0]
        sites = {p[1][4:] for p in paths if len(p) > 1 and p[0] == '03_Dioramas' and p[1].startswith('POI_')}
        if len(sites) > 1:
            raise ValueError(f'{obj.name} belongs to multiple stations: {sorted(sites)}')
        category = {'02_Architecture': 'architecture', '03_Dioramas': 'diorama', '03_Foliage': 'foliage',
                    '04_Props': 'props', '05_Lighting_Cam': 'backdrop'}.get(path[0] if path else '', 'static')
        row = dict(name=obj.name, asset=proto.name, site_id=next(iter(sites), None), category=category,
                   source_collection='/'.join(path) or scene.collection.name)
        if len(paths) > 1:
            row['source_collections'] = ['/'.join(p) or scene.collection.name for p in paths]
        if building := obj.get('building_id') or obj.get('source_id'):
            row['building_id'] = building
        yield obj, proto, row


def _catalog(scene):
    if scene != bpy.context.scene:
        raise ValueError('Expected the loaded master as the active scene')
    graph = bpy.context.evaluated_depsgraph_get()
    entries = list(_static(scene))
    prototypes = {}

    def register(proto):
        if proto.is_missing or prototypes.setdefault(proto.name, proto) != proto:
            raise ValueError(f'Missing or conflicting asset ID: {proto.name}')

    for _, proto, _ in entries:
        register(proto)
    emitter = scene.objects['Terrain_Surface'].evaluated_get(graph)
    geom = emitter.evaluated_geometry()
    blocks = defaultdict(list)

    def descend(geometry, parents):
        refs, ids, transforms = matrices(geometry)
        for i in np.unique(ids):
            ref = refs[i]
            world = (parents[:, None] @ transforms[ids == i]).reshape(-1, 4, 4)
            if not isinstance(ref, (bpy.types.Object, bpy.types.Collection)):
                descend(ref, world)
                continue
            proto = ref.original
            existing = prototypes.get(proto.name)
            # GN references an object, whereas static placements reference its single-mesh collection.
            if isinstance(existing, bpy.types.Collection) and isinstance(proto, bpy.types.Object):
                if (list(existing.all_objects) != [proto]
                        or Matrix.Translation(-existing.instance_offset) @ proto.evaluated_get(graph).matrix_world != Matrix.Identity(4)):
                    raise ValueError(f'{proto.name}: collection and GN object have different prototype frames')
                proto = existing
            register(proto)
            blocks[proto.name].append(world)

    descend(geom, np.asarray(emitter.matrix_world, dtype='f')[None])
    if not blocks or geom.mesh is None or len(geom.mesh.vertices) != len(emitter.original.data.vertices):
        raise ValueError('Expected intact survey terrain plus non-realized GN instances')
    return graph, entries, prototypes, blocks


def inventory(scene) -> dict[str, bpy.types.Collection | bpy.types.Object]:
    """Exact placement asset IDs; never treat a direct-mesh object's matrix_world as part of the FBX."""
    return _catalog(scene)[2]


def _trs(matrices_world):
    """Decompose with Blender, then verify every float32 row independently using Rz @ Ry @ Rx."""
    m = np.asarray(matrices_world, dtype='f')
    if not np.isfinite(m).all() or not (m[:, 3] == [0, 0, 0, 1]).all():
        raise ValueError('Invalid affine placement matrix')
    rows = np.empty((len(m), 9), dtype='f')
    for i, matrix in enumerate(m):
        loc, rot, scale = Matrix(matrix.tolist()).decompose()
        rows[i] = (*loc, *rot.to_euler('XYZ'), *scale)
    x, y, z = rows[:, 3:6].T.astype('d')
    cx, cy, cz = np.cos((x, y, z)); sx, sy, sz = np.sin((x, y, z))
    r = np.stack((cz*cy, cz*sy*sx-sz*cx, cz*sy*cx+sz*sx,
                  sz*cy, sz*sy*sx+cz*cx, sz*sy*cx-cz*sx, -sy, cy*sx, cy*cx), axis=1).reshape(-1, 3, 3)
    linear = r * rows[:, None, 6:9]
    delta = np.abs(linear - m[:, :3, :3]); max_error = float(delta.max())
    if (not np.array_equal(rows[:, :3], m[:, :3, 3]) or np.any(rows[:, 6:] == 0)
            or not np.allclose(linear, m[:, :3, :3], atol=2e-6, rtol=2e-6)):
        raise ValueError(f'Degenerate, sheared or non-reconstructible placement; basis error {max_error:g}')
    return rows, max_error


def export_placements(scene, out):
    """Write both compact JSON tables under <out>/data; return measured counts and matrix errors."""
    graph, entries, prototypes, blocks = _catalog(scene)
    header = dict(HEADER, source_blend=Path(bpy.data.filepath).name, frame=scene.frame_current)
    rows, static_error = _trs([np.asarray(o.evaluated_get(graph).matrix_world) for o, _, _ in entries])
    static = []
    for (_, _, record), row in zip(entries, rows):
        values = [float(format(v, '.9g')) for v in row]
        static.append(dict(record, position=values[:3], rotation_euler_xyz=values[3:6], scale=values[6:9]))
    static_doc = dict(header=dict(header, count=len(static)), placements=static)
    count = sum(len(chunk) for chunks in blocks.values() for chunk in chunks)
    scatter_header = dict(header, columns=COLUMNS, count=count, group_count=len(blocks),
                          emitter='Terrain_Surface', source_collection='03_Foliage', site_id=None,
                          precision='9 significant decimal digits round-trip float32')
    dump = lambda obj: json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    dest = Path(out) / 'data'; dest.mkdir(parents=True, exist_ok=True)
    scatter_error = 0.
    with TemporaryDirectory(dir=dest) as tmp:
        root = Path(tmp)
        (root / 'unity_placements.json').write_text(dump(static_doc) + '\n', encoding='utf8')
        with (root / 'unity_scatter_instances.json').open('w', encoding='utf8', newline='\n') as f:
            f.write('{"header":' + dump(scatter_header) + ',"groups":[')
            for j, name in enumerate(sorted(blocks)):
                chunks = blocks[name]
                rows, error = _trs(chunks[0] if len(chunks) == 1 else np.concatenate(chunks))
                scatter_error = max(scatter_error, error)
                f.write((',' if j else '') + '{"asset":' + dump(name) + ',"count":' + str(len(rows)) + ',"instances":[')
                fmt = '[' + ','.join(['%.9g'] * 9) + ']'
                f.writelines((',' if i else '') + fmt % tuple(row) for i, row in enumerate(rows))
                f.write(']}')
            f.write(']}\n')
        for file in root.iterdir():
            file.replace(dest / file.name)
    return dict(static_count=len(static), scatter_count=count, scatter_groups=len(blocks), prototype_count=len(prototypes),
                static_max_basis_error=static_error, scatter_max_basis_error=scatter_error)
