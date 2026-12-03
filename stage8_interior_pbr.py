"""Bake repeatable interior stock in UV space. RGB is sRGB; relief and roughness are data."""
import struct
import zlib
from pathlib import Path

import bpy
import numpy as np

# Family, sRGB shadow / highlight, metalness. Normal and roughness tiles are shared by family.
STOCK = {
    'oak': ('wood','4f3526','957354',0), 'limewood': ('wood','796044','c3a27a',0),
    'walnut': ('wood','342820','73543f',0), 'char': ('wood','211d1b','493a32',0),
    'granite': ('stone','62605b','a89d89',0), 'slate': ('stone','363637','74716b',0),
    'iron': ('forge','302e2a','625d53',.76), 'bronze': ('forge','68503a','ac8b54',.69),
    'linen': ('weave','b5a78b','ecddbd',0), 'flax': ('weave','7b6348','b59a70',0),
    'madder': ('weave','5a242c','923e3d',0), 'ochre': ('weave','966f48','caa872',0),
    'woad': ('weave','455863','81918b',0), 'wax': ('wax','bba170','eed4a1',0),
    'ember': ('wax','a03a0c','ed8c25',0), 'flame': ('wax','f18f37','ffdf98',0),
    'clay': ('stone','80543c','b28a60',0), 'page': ('weave','bca581','eddfb9',0),
}
SCALE = {'wood':1.04,'weave':.34,'stone':.70,'forge':.30,'wax':.27}


def png(file, values):
    data = np.uint8(np.clip(values*255+.5,0,255)); h,w = data.shape[:2]
    def chunk(code, payload):
        return struct.pack('>I',len(payload))+code+payload+struct.pack('>I',zlib.crc32(code+payload))
    scan = b''.join(b'\x00'+row.tobytes() for row in data[::-1])
    file.write_bytes(b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>2I5B',w,h,8,2 if data.ndim==3 else 0,0,0,0))+chunk(b'IDAT',zlib.compress(scan,6))+chunk(b'IEND',b''))


def surface(family, n=512):
    rng=np.random.default_rng({'wood':853,'stone':499,'weave':927,'forge':738,'wax':731}[family]); y,x=np.mgrid[:n,:n]/n
    def noise(c,r):
        a=rng.random((r,c)); xx=x*c; yy=y*r; i=xx.astype(int);j=yy.astype(int)
        u=xx-i; v=yy-j;u=u*u*(3-2*u);v=v*v*(3-2*v)
        return (1-v)*((1-u)*a[j,i]+u*a[j,(i+1)%c])+v*((1-u)*a[(j+1)%r,i]+u*a[(j+1)%r,(i+1)%c])
    tau=2*np.pi; small=noise(83,79); broad=noise(6,5); speck=rng.random(x.shape)
    if family=='wood':
        knot=np.exp(-(((x-.42)/.11)**2+((y-.62)/.045)**2))
        f=39*y+1.7*noise(3,8)+.53*noise(9,14)-2.5*knot
        ring=np.exp(-((np.sin(np.pi*f))/.40)**2); fibres=noise(11,159)
        shade=.19+.40*fibres+.28*broad+.22*noise(4,29)-.22*ring-.22*knot+.06*speck
        height=.00063*(.56*fibres+.25*small-.37*ring+.09*speck); rough=.46+.27*small+.075*ring
    elif family=='weave':
        wu=(x+.0004*np.sin(tau*3*y))*108; wv=(y+.0006*np.sin(tau*4*x))*96
        warp=.5+.5*np.cos(tau*wu);weft=.5+.5*np.cos(tau*wv);over=.5+.5*np.cos(np.pi*wu)*np.cos(np.pi*wv)
        weave=warp**.65*over+weft**.65*(1-over); shade=.22+.36*weave+.12*small+.20*broad+.09*speck
        height=.00030*(.78*weave+.10*small+.12*speck);rough=.70+.18*weave+.06*broad
    elif family=='stone':
        inclusion=np.exp(-(np.sin(tau*(4*y+1*x+1.46*broad+.16*noise(12,13)))/.27)**2)
        shade=.12+.26*broad+.22*noise(22,21)+.25*small+.18*speck+.08*inclusion
        height=.00155*(.44*noise(30,33)+.26*small+.18*speck+.12*inclusion);rough=.61+.24*small+.07*speck
    elif family=='forge':
        hammered=noise(13,17); oxide=noise(33,28); shade=.13+.38*hammered+.17*oxide+.18*broad+.13*speck
        height=.00054*(.65*hammered+.18*oxide+.11*small+.06*speck);rough=.30+.25*oxide+.14*broad
    else:
        shade=.26+.30*broad+.22*noise(12,17)+.11*small+.08*speck; height=.00011*small;rough=.45+.15*broad
    du=(np.roll(height,-1,1)-np.roll(height,1,1))*(n/(2*SCALE[family]));dv=(np.roll(height,-1,0)-np.roll(height,1,0))*(n/(2*SCALE[family]))
    normal=np.stack((-du,-dv,np.ones_like(du)),axis=-1);normal/=np.linalg.norm(normal,axis=-1,keepdims=True)
    return np.clip(shade,0,1),rough,normal*.5+.5


def materials(folder, names):
    folder=Path(folder).resolve();folder.mkdir(parents=True,exist_ok=True);fields={};result={}
    for name in sorted(names):
        family,dark,light,metal=STOCK[name]; keys=('base_color','roughness','normal');paths={k:folder/('BF8_'+(name if k=='base_color' else family)+'_'+k+'.png') for k in keys}
        if any(not p.is_file() for p in paths.values()):
            if family not in fields: fields[family]=surface(family)
            shade,rough,norm=fields[family];a,b=(np.array(list(bytes.fromhex(h)))/255. for h in (dark,light))
            for k,values in zip(keys,(a+(b-a)*shade[:,:,None],rough,norm)):
                if not paths[k].is_file():png(paths[k],values)
        m=bpy.data.materials.get('BF8_INT_'+name)
        # The caller may build two separate export packages in one Blender process.
        if m and not any(n.type=='TEX_IMAGE' and Path(bpy.path.abspath(n.image.filepath)).resolve()==paths['base_color'] for n in m.node_tree.nodes):m=None
        if m is None:
            m=bpy.data.materials.new('BF8_INT_'+name);tree=m.node_tree;p=tree.nodes['Principled BSDF'];p.inputs['Metallic'].default_value=metal
            rgb=np.array(list(bytes.fromhex(light)))/255.;m.diffuse_color=(*(((rgb+.055)/1.055)**2.4),1.)
            for k in keys:
                im=bpy.data.images.load(str(paths[k]),check_existing=True);im.colorspace_settings.name='sRGB' if k=='base_color' else 'Non-Color'
                n=tree.nodes.new('ShaderNodeTexImage');n.image=im;n.label=k;out=n.outputs['Color']
                if k=='normal':
                    n=tree.nodes.new('ShaderNodeNormalMap');tree.links.new(out,n.inputs['Color']);out=n.outputs['Normal']
                tree.links.new(out,p.inputs[{'normal':'Normal','roughness':'Roughness','base_color':'Base Color'}[k]])
            if family=='weave':p.inputs['Sheen Weight'].default_value=.22
            if name in ('flame','ember'):
                p.inputs['Emission Color'].default_value=(1.,.40,.065,1.) if name=='flame' else (.93,.13,.008,1.)
                p.inputs['Emission Strength'].default_value=2.5 if name=='flame' else .55
        result[name]=m
    return result
