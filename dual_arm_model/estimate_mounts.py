"""Estimate printed shell/infill masses from STL in metres. Run with numpy/scipy."""
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt
ROOT=Path(__file__).resolve().parent
def mesh(name):
    return np.fromfile(ROOT/'modules'/(name+'.stl'),dtype='3f4,(3,3)f4,u2',offset=84)['f1'].astype(float)
def volume(t):
    return np.linalg.det(t).sum()/6
def printed(name,axis,step=.25):
    t=mesh(name)*1000
    v=volume(t)
    # Scan along the thin axis, toggling inside/outside at triangle crossings.
    order=[i for i in range(3) if i!=axis]+[axis]
    t=t[:,:,order]
    lo=t.min((0,1))
    grid=[np.arange(l+.50003*step,h,step) for l,h in zip(lo,t.max((0,1)))]
    mask=np.zeros([len(g)+1 for g in grid],bool)
    for a,b,c in t:
        u,w=b-a,c-a
        det=u[0]*w[1]-u[1]*w[0]
        if abs(det)<1e-10:continue
        i,j=[np.arange(*grid[k].searchsorted([min(a[k],b[k],c[k]),max(a[k],b[k],c[k])])) for k in (0,1)]
        x=grid[0][i,None]-a[0];y=grid[1][j]-a[1]
        s=(x*w[1]-y*w[0])/det
        r=(u[0]*y-u[1]*x)/det
        inside=(s>=0)&(r>=0)&(s+r<1)
        m,n=np.where(inside)
        z=a[2]+s[inside]*u[2]+r[inside]*w[2]
        mask[i[m],j[n],grid[2].searchsorted(z)] ^= True
    mask=np.logical_xor.accumulate(mask,axis=2)
    mask=mask[:-1,:-1,:-1]
    assert abs(mask.sum()*step**3/v-1)<.03
    depth=distance_transform_edt(np.pad(mask,1))[1:-1,1:-1,1:-1][mask]*step-step/2
    print(name,round(v/1000,3),'cm3')
    for shell in (.8,1.,1.2):
        fill=np.where(depth<shell,1.,.30)
        print(shell,round(v*1.05e-3*fill.mean(),3),'g')
    pts=np.column_stack([g[idx] for g,idx in zip(grid,np.where(mask))])[:,np.argsort(order)]*.001
    weights=np.where(depth<1.,1.,.30)*v*1.05e-6/len(pts)
    com=np.average(pts,axis=0,weights=weights)
    q=pts-com
    cov=q.T@(weights[:,None]*q)
    return weights.sum(),com,np.eye(3)*cov.trace()-cov
from scipy.spatial.transform import Rotation
import xml.etree.ElementTree as ET
import argparse

def metal(name,factor=1.,rotation=None):
    t=mesh(name)
    if rotation is not None:
        t=t@rotation.T
    weights=np.linalg.det(t)*(2700*factor/6)
    mass=weights.sum()
    sums=t.sum(axis=1)
    center=np.average(sums/4,axis=0,weights=weights)
    second=(sums.T@(weights[:,None]*sums)+np.einsum('i,ijk,ijl->kl',weights,t,t))/20
    cov=second-mass*np.outer(center,center)
    return mass,center,np.eye(3)*np.trace(cov)-cov

def combine(parts):
    mass=sum(m for m,c,I in parts)
    center=sum(m*c for m,c,I in parts)/mass
    inertia=np.zeros((3,3))
    for m,c,I in parts:
        delta=c-center
        inertia+=I+m*(np.eye(3)*np.dot(delta,delta)-np.outer(delta,delta))
    return mass,center,inertia

def apply(root,name,props):
    mass,center,I=props
    ev=np.linalg.eigvalsh(I)
    assert mass>0 and ev[0]>0 and ev[0]+ev[1]>=ev[2]
    link=root.find(f"link[@name='{name}']")
    inertial=link.find('inertial')
    if inertial is None:
        inertial=ET.Element('inertial')
        link.insert(0,inertial)
        for tag in ('origin','mass','inertia'):
            ET.SubElement(inertial,tag)
    inertial.find('mass').set('value',f'{mass:.10g}')
    inertial.find('origin').attrib.update(xyz=' '.join(f'{x:.10g}' for x in center),rpy='0 0 0')
    for key,val in zip('ixx ixy ixz iyy iyz izz'.split(),I[np.triu_indices(3)]):
        inertial.find('inertia').set(key,f'{val:.10g}')
    print(name,round(mass,6),'kg')

def hollow_desk(mass=50.0):
    """Approximate the hollow cabinet by uniform surface mass on its STL."""
    t=mesh('platform/base_desk_159_5')
    areas=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)/2
    weights=mass*areas/areas.sum()
    center=np.average(t.mean(axis=1),axis=0,weights=weights)
    q=t-center
    sums=q.sum(axis=1)
    # Exact second moment for a uniform triangular lamina.
    cov=(sums.T@(weights[:,None]*sums)+np.einsum('i,ijk,ijl->kl',weights,q,q))/12
    return mass,center,np.eye(3)*cov.trace()-cov

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--write',action='store_true',help='update dual_pgi.urdf')
    parser.add_argument('--left-g',type=float)
    parser.add_argument('--right-g',type=float)
    args=parser.parse_args()
    path=ROOT/'dual_pgi.urdf'
    tree=ET.parse(path,parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))
    root=tree.getroot()
    apply(root,'base_desk_link',hollow_desk())
    apply(root,'base_connector_link',metal('platform/base_connector',.8,Rotation.from_euler('x',90,degrees=True).as_matrix()))
    head=combine([metal('camera_stand/post'),metal('camera_stand/beam'),printed('camera_stand/bracket',1)])
    apply(root,'base_camera_link',head)
    est,center,inertia=printed('wrist_camera/d435_bracket_inward',0)
    for side,arm,grams in [('left','ur3',args.left_g),('right','ur3e',args.right_g)]:
        name=side+'_wrist_bracket'
        link=root.find(f"link[@name='{name}']")
        if link is None:
            joint=ET.SubElement(root,'joint',name=side+'_tool_to_bracket',type='fixed')
            ET.SubElement(joint,'parent',link=arm+'_robottool0')
            ET.SubElement(joint,'child',link=name)
            ET.SubElement(joint,'origin',xyz='0 0 0.0115',rpy='0 -1.5707963267948966 0')
            link=ET.SubElement(root,'link',name=name)
            for tag in ('visual','collision'):
                g=ET.SubElement(link,tag)
                ET.SubElement(ET.SubElement(g,'geometry'),'mesh',filename='modules/wrist_camera/d435_bracket_inward.stl')
                if tag=='visual':
                    ET.SubElement(ET.SubElement(g,'material',name=''),'color',rgba='0.18 0.45 0.65 1')
        elif grams is None:
            print(name,'keeping existing mass')
            continue
        mass=est if grams is None else grams/1000
        apply(root,name,(mass,center,inertia*(mass/est)))
    if args.write:
        from xml.dom import minidom
        buf=minidom.parseString(ET.tostring(root)).toprettyxml(indent='    ',encoding='utf-8')
        path.write_bytes(b'\n'.join(line for line in buf.splitlines() if line.strip())+b'\n')
if __name__=='__main__':
    main()
