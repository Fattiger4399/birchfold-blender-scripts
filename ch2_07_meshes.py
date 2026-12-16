"""Evaluate original mesh parts, preserve slots and UVs, and export metre-scale FBX."""
import bpy
import numpy as np
from mathutils import Matrix, Vector

from ch2_07_common import COLLECTIONS, OBJECTS, MIN_TRIS, PACKAGE, unity


def values(elements, prop, columns, dtype="f"):
    result = np.empty((len(elements), columns), dtype=dtype)
    elements.foreach_get(prop, result.ravel())
    return result


def supply_uv(mesh):
    """Only procedural-only source meshes need new UV0. One repeat per metre."""
    if mesh.uv_layers:
        return
    xyz = values(mesh.vertices, "co", 3)
    indices = values(mesh.loops, "vertex_index", 1, "i").ravel()
    corners = xyz[indices]
    normals = values(mesh.polygons, "normal", 3)
    axis = np.abs(normals).argmax(axis=1)
    faces = np.repeat(np.arange(len(axis)), values(mesh.polygons, "loop_total", 1, "i").ravel())
    u = (axis[faces] + 1) % 3
    v = (u + 1) % 3
    i = np.arange(len(corners))
    uv = np.column_stack((corners[i, u] * np.where(normals[faces, axis[faces]] < 0, -1, 1), corners[i, v]))
    mesh.uv_layers.new(name="UV0").uv.foreach_set("vector", np.ascontiguousarray(uv, dtype="f").ravel())


def portable_materials(sources):
    originals = {slot.material for parts in sources.values() for obj in parts for slot in obj.material_slots}
    recipes = {}
    names = {m: m.name for m in originals}
    # FBX can carry a constant Principled material. Capture the procedural ramp and
    # emission for the URP remapper, using the exact source slot names as its keys.
    for m in originals:
        bs = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bs is None:
            assert any(n.type == "PRINCIPLED_VOLUME" or n.bl_idname == "ShaderNodeVolumePrincipled" for n in m.node_tree.nodes), m.name
            recipes[names[m]] = dict(base_color_linear=[1,1,1], metallic=0, roughness=1,
                                      emission_color_linear=[0,0,0], emission_strength=0,
                                      alpha=0, role="volume_proxy_quench_vapour")
            continue
        ramp = next(n.color_ramp for n in m.node_tree.nodes if n.type == "VALTORGB")
        color = list(ramp.evaluate(.5))[:3]
        recipes[names[m]] = dict(base_color_linear=color, metallic=bs.inputs["Metallic"].default_value,
                                 roughness=bs.inputs["Roughness"].default_value,
                                 emission_color_linear=color if bs.inputs["Emission Color"].is_linked else [0, 0, 0],
                                 emission_strength=bs.inputs["Emission Strength"].default_value,
                                 color_ramp=[dict(position=e.position, rgba_linear=list(e.color)) for e in ramp.elements])
    for name in set(names.values()):
        local = bpy.data.materials.get((name, None))
        if local:
            local.name = "WO013 source " + name
    portable = {}
    for name, recipe in sorted(recipes.items()):
        mat = bpy.data.materials.new(name)
        assert mat.name == name
        mat.diffuse_color = (*recipe["base_color_linear"], 1)
        mat.use_nodes = True
        bs = mat.node_tree.nodes.get("Principled BSDF")
        bs.inputs["Base Color"].default_value = mat.diffuse_color
        bs.inputs["Alpha"].default_value = recipe.get("alpha", 1)
        bs.inputs["Metallic"].default_value = recipe["metallic"]
        bs.inputs["Roughness"].default_value = recipe["roughness"]
        bs.inputs["Emission Color"].default_value = (*recipe["emission_color_linear"], 1)
        bs.inputs["Emission Strength"].default_value = recipe["emission_strength"]
        portable[name] = mat
    return {m: portable[name] for m, name in names.items()}, recipes


def export_meshes():
    source = {key: sorted(bpy.data.collections[name].all_objects, key=lambda ob: ob.name)
              for key, name in COLLECTIONS.items()}
    source.update({key: [bpy.data.objects[name]] for key, name in OBJECTS.items()})
    material_map, recipes = portable_materials(source)
    scene = bpy.data.scenes.new("WO013 mesh export")
    bpy.context.window.scene = scene
    out = PACKAGE / "meshes"
    out.mkdir(parents=True, exist_ok=True)
    rows = {}
    for key, parts in source.items():
        col = bpy.data.collections[COLLECTIONS[key]] if key in COLLECTIONS else None
        copies = []
        for part in parts:
            # The upstream high-poly parts are already realized. Fail on future
            # procedural or parented sources instead of silently dropping detail.
            assert part.type == "MESH" and not part.modifiers and part.parent is None, part.name
            mesh = part.data.copy()
            if col:
                mesh.transform(Matrix.Translation(-col.instance_offset) @ part.matrix_local)
            mesh.update()
            supply_uv(mesh)
            for i, slot in enumerate(part.material_slots):
                mesh.materials[i] = material_map[slot.material]
            ob = bpy.data.objects.new("WO013 copy", mesh)
            scene.collection.objects.link(ob)
            ob.select_set(True)
            copies.append(ob)
        obj = copies[0]
        bpy.context.view_layer.objects.active = obj
        if len(copies) > 1:
            assert bpy.ops.object.join() == {"FINISHED"}
        obj.name = key
        mesh = obj.data
        p = values(mesh.vertices, "co", 3)
        assert np.isfinite(p).all() and mesh.uv_layers.active
        lo, hi = p.min(0), p.max(0)
        pivot = (lo + hi) / 2
        pivot[2] = lo[2]
        mesh.transform(Matrix.Translation(-Vector(pivot)))
        mesh.update()
        mesh.calc_loop_triangles()
        tris = len(mesh.loop_triangles)
        assert tris >= MIN_TRIS.get(key, 1), (key, tris)
        assert len(mesh.materials) and np.ptp(values(mesh.uv_layers.active.uv, "vector", 2), axis=0).min() > 0
        path = out / (key + ".fbx")
        result = bpy.ops.export_scene.fbx(filepath=str(path), use_selection=True, object_types={"MESH"},
                     axis_forward="-Z", axis_up="Y", global_scale=1, apply_unit_scale=True,
                     apply_scale_options="FBX_SCALE_NONE", bake_space_transform=True,
                     use_triangles=True, bake_anim=False, use_mesh_modifiers=False, add_leaf_bones=False)
        assert result == {"FINISHED"}
        rows[key] = dict(fbx="meshes/" + path.name, triangles=tris, vertices=len(p),
                         materials=[m.name for m in mesh.materials], size_xyz_m=unity(hi-lo),
                         pivot_offset_blender_m=pivot.tolist(), source=COLLECTIONS.get(key) or OBJECTS[key])
        bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.meshes.remove(mesh)
    return rows, recipes
