"""Camera backdrop only: continuous foothills outside the surveyed map; no change to the playable terrain."""
import bpy
import numpy as np
from stage4_site import folder
from terrain_channel import _grain,_smooth,_sample


def horizon(scene):
    label='Beyond the survey • evening foothills';col=folder(scene.collection.children['05_Lighting_Cam'],'05 • distant scenery')
    if (existing:=col.objects.get(label)) is not None:
        if existing.get('ridge_revision')==4:return existing
        if existing.get('survey_area_m2')!=0.:raise ValueError(f'Foreign backdrop: {existing.name}')
        old=existing.data;bpy.data.objects.remove(existing,do_unlink=True)
        if not old.users:bpy.data.meshes.remove(old)
    land=scene.objects['Terrain_Surface'];a=np.empty(3*len(land.data.vertices),'f');land.data.vertices.foreach_get('co',a);grid=a.reshape(666,1024,3)
    # Follow the actual edge counterclockwise. The first row is inside it by 2 cm vertically, making a hairline join.
    edge=np.concatenate([grid[0,:-1:2],grid[:-1:2,-1],grid[-1,:0:-2],grid[:0:-2,0]])
    norm=edge[:,:2]-[250,162.5];norm/=np.linalg.norm(norm,axis=1)[:,None];theta=np.arctan2(norm[:,1],norm[:,0]);n=len(edge)
    d=np.r_[0,1.5,4,8,15,24,38,np.arange(52,1201,14)][:,None];x=edge[:,0]+d*norm[:,0];y=edge[:,1]+d*norm[:,1]
    f=_grain(x/154,y/154,15);g=_grain(x/57,y/57,41);small=_grain(x/14,y/14,39)
    border=edge[:,2];inner=edge[:,:2]-3*norm;grade=(border-_sample(grid[:,:,2],inner[:,0],inner[:,1]))/3
    kernel=np.exp(-.5*(np.arange(-58,59)/18)**2);smooth=np.convolve(np.pad(border,58,mode='wrap'),kernel/kernel.sum(),mode='valid')
    # Match the near slope but let the surveyed creek notch die away before it draws a trench up the distant ridge.
    z=border-.02+np.clip(grade,-.6,.6)*d*np.exp(-d/12)+(smooth-border)*_smooth(5,85,d)+(9*f+3*g+.75*small)*_smooth(0,65,d)
    for radius,width,height,phase in [(155,110,23,1),(468,168,56,3.8),(920,205,107,6.8)]:
        crest=radius+30*np.sin(4*theta+phase)+16*np.sin(8*theta-phase)
        z+=height*(1+.22*f+.085*g+.012*small)*np.exp(-((d-crest)/width)**2)*_smooth(0,75,d)
    coords=np.stack((x,y,z),axis=-1).astype('f');j=np.arange(n)  # quads wrap exactly once around each ring
    lo=(np.arange(len(d)-1)[:,None]*n+j).ravel();right=(np.arange(len(d)-1)[:,None]*n+(j+1)%n).ravel();quads=np.column_stack((lo,lo+n,right+n,right)).astype('i')
    mesh=bpy.data.meshes.new(label);mesh.vertices.add(coords.size//3);mesh.vertices.foreach_set('co',coords.ravel());mesh.loops.add(quads.size);mesh.loops.foreach_set('vertex_index',quads.ravel());mesh.polygons.add(len(quads));mesh.polygons.foreach_set('loop_start',np.arange(0,quads.size,4,dtype='i'));mesh.polygons.foreach_set('use_smooth',np.ones(len(quads),bool));mesh.update(calc_edges=True)
    ob=bpy.data.objects.new(label,mesh);col.objects.link(ob);ob.visible_shadow=False;ob.visible_diffuse=False;ob['survey_area_m2']=0.
    # On the skyline the cool granite and needle forest should be silhouettes, not a second detailed game map.
    t=_smooth(20,240,d)[...,None];turf=np.array([.165,.192,.096]);pine=np.array([.062,.096,.082]);colors=(turf*(1-t)+pine*t)*(1+.36*f+.30*g+.085*small)[...,None];colors+=np.array([.040,.047,.049])*_smooth(280,940,d)[...,None]
    c=mesh.color_attributes.new(name='Foothill tint',type='FLOAT_COLOR',domain='POINT');c.data.foreach_set('color',np.concatenate([colors,np.ones_like(x)[...,None]],axis=-1).astype('f').ravel())
    haze=mesh.attributes.new('Distant air','FLOAT','POINT');haze.data.foreach_set('value',np.broadcast_to(.36*_smooth(130,880,d),x.shape).astype('f').ravel())
    mat=bpy.data.materials.get(label) or bpy.data.materials.new(label);mat.use_nodes=True;tree=mat.node_tree;tree.nodes.clear();n=tree.nodes.new;link=tree.links.new
    v=n('ShaderNodeVertexColor');v.layer_name=c.name;air=n('ShaderNodeAttribute');air.attribute_name=haze.name;bs=n('ShaderNodeBsdfPrincipled')
    noise=n('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=.075;noise.inputs['Detail'].default_value=4;link(n('ShaderNodeNewGeometry').outputs['Position'],noise.inputs['Vector']);shade=n('ShaderNodeValToRGB');ramp=shade.color_ramp.elements;ramp[0].position=.29;ramp[0].color=(.42,.53,.49,1);ramp[1].position=.65;ramp[1].color=(1.,1.,.94,1);link(noise.outputs['Fac'],shade.inputs[0]);mix=n('ShaderNodeMixRGB');mix.blend_type='MULTIPLY';mix.inputs[0].default_value=.72;link(v.outputs['Color'],mix.inputs[1]);link(shade.outputs[0],mix.inputs[2]);link(mix.outputs[0],bs.inputs['Base Color']);bs.inputs['Roughness'].default_value=.98;bs.inputs['Emission Color'].default_value=(.30,.38,.43,1);link(air.outputs['Fac'],bs.inputs['Emission Strength']);link(bs.outputs[0],n('ShaderNodeOutputMaterial').inputs['Surface']);mesh.materials.append(mat);ob['ridge_revision']=4
    transition=mesh.attributes.new('Edge blend','FLOAT','POINT');transition.data.foreach_set('value',np.broadcast_to(_smooth(3,100,d),x.shape).astype('f').ravel());mask=n('ShaderNodeAttribute');mask.attribute_name=transition.name
    meadow=n('ShaderNodeGroup');meadow.node_tree=bpy.data.node_groups['Birchfold • 01 Meadow'];position=n('ShaderNodeNewGeometry').outputs['Position'];link(position,meadow.inputs['Position'])
    for port,scale,detail in [('Macro',.047,3.),('Patch',.72,2.5),('Grain',15.,1.6)]:
        sample=n('ShaderNodeTexNoise');sample.inputs['Scale'].default_value=scale;sample.inputs['Detail'].default_value=detail;link(position,sample.inputs['Vector']);link(sample.outputs['Fac'],meadow.inputs[port])
    fade=n('ShaderNodeMixRGB');link(mask.outputs['Fac'],fade.inputs[0]);link(meadow.outputs['Albedo'],fade.inputs[1]);link(mix.outputs[0],fade.inputs[2]);link(fade.outputs[0],bs.inputs['Base Color'])
    assert np.all((x<=.001)|(y<=.001)|(x>=499.999)|(y>=324.999)) and np.isfinite(coords).all()
    return ob
