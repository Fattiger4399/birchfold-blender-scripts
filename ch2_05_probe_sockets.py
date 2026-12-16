"""Record the actual active Blender sockets before building the scatter graph."""
import bpy
import json
from pathlib import Path

assert bpy.app.background and bpy.app.version[:2] == (5, 2)
out = Path(__file__).resolve().parents[1] / 'renders/ch2_stage_5/verification'
out.mkdir(parents=True, exist_ok=True)
group = bpy.data.node_groups.new('Socket inspection', 'GeometryNodeTree')
for role in ('INPUT', 'OUTPUT'):
    group.interface.new_socket(name='Geometry', in_out=role, socket_type='NodeSocketGeometry')
records = {}
for kind, settings in [
    ('NodeGroupInput', {}), ('NodeGroupOutput', {}),
    ('GeometryNodeDistributePointsOnFaces', {'distribute_method': 'RANDOM'}),
    ('GeometryNodeInstanceOnPoints', {}), ('GeometryNodeJoinGeometry', {}),
    ('GeometryNodeObjectInfo', {}), ('GeometryNodeInputNamedAttribute', {'data_type': 'FLOAT'}),
    ('GeometryNodeInputNormal', {}), ('GeometryNodeInputPosition', {}), ('ShaderNodeSeparateXYZ', {}),
    ('FunctionNodeCompare', {'data_type': 'FLOAT', 'operation': 'GREATER_THAN'}),
    ('FunctionNodeBooleanMath', {'operation': 'AND'}), ('ShaderNodeMath', {'operation': 'MULTIPLY'}),
    ('FunctionNodeRandomValue', {'data_type': 'FLOAT'}), ('FunctionNodeRandomValue', {'data_type': 'FLOAT_VECTOR'}),
    ('ShaderNodeTexNoise', {}), ('ShaderNodeValToRGB', {})]:
    n = group.nodes.new(kind)
    for key, value in settings.items():
        setattr(n, key, value)
    entry = {s: [(i.name, i.identifier) for i in getattr(n, s) if i.enabled and i.type != 'CUSTOM'] for s in ('inputs', 'outputs')}
    records[kind + str(settings)] = entry
    print(kind, settings, entry)
(out/'geometry_sockets.json').write_text(json.dumps({'version': bpy.app.version_string, 'sockets': records}, indent=2), encoding='utf8')
