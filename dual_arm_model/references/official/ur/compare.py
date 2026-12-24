"""Compare six moving links in the local URDF with the UR ROS 2 snapshot."""
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import yaml
from scipy.spatial.transform import Rotation
D=Path(__file__).resolve().parent
robot=ET.parse(D.parents[2]/'dual_pgi.urdf')
def read(f):
    return yaml.safe_load((D/f).read_text())
def xyz(s):
    return np.fromstring(s,sep=' ')
def vector(d,keys):
    return np.array([d[k] for k in keys.split()])
def rot(v):
    return Rotation.from_euler('xyz',v).as_matrix()
def tensor(d,r):
    x,a,b,y,c,z=map(float,vector(d,'ixx ixy ixz iyy iyz izz'))
    return r @ np.array([[x,a,b],[a,y,c],[b,c,z]]) @ r.T
def six(t):
    return t[np.triu_indices(3)]
def fmt(v):
    return ', '.join(f'{x:.8g}' if abs(x)>1e-14 else '0' for x in v)
def transform(j,angle=0):
    t=np.eye(4)
    origin=j.find('origin')
    t[:3,3]=xyz(origin.get('xyz'))
    t[:3,:3]=rot(xyz(origin.get('rpy'))) @ rot([0,0,angle])
    return t

def world_pose(child):
    if child=='world':
        return np.eye(4)
    j=next(j for j in robot.findall('joint') if j.find('child').get('link')==child)
    return world_pose(j.find('parent').get('link')) @ transform(j)

rows=['# UR 官方 ROS 2 与本地双臂 URDF 对比','',
'比较 dual_pgi.urdf 的六个活动连杆，不含固定基座、腕部附件与负载。参考 [UR 官方 rolling 配置](https://github.com/UniversalRobots/Universal_Robots_ROS2_Description/tree/rolling/config)。本目录保留下载时的参数快照。运行 python compare.py 可复算。','',
'惯量均绕各自质心，按 R I Rᵀ 旋转到对应连杆轴。相对差为差矩阵 Frobenius 范数除以官方张量范数，不能直接当作力矩误差。UR3 官方张量为圆柱近似。','']
for arm in ('ur3','ur3e'):
    kin=read(arm+'_default_kinematics.yaml')['kinematics']
    ref=read(arm+'_physical_parameters.yaml')['inertia_parameters']
    limits=yaml.safe_load((D/(arm+'_joint_limits.yaml')).read_text(encoding='utf-8-sig').replace('!degrees',''))['joint_limits']
    for key,values in limits.items():
        joint=robot.find(f"joint[@name='{arm}_robot{key}']")
        lim=joint.find('limit')
        assert float(lim.get('effort')) == values['max_effort']
        assert np.isclose(float(lim.get('velocity')),np.deg2rad(values['max_velocity']))
        if values['has_position_limits']:
            assert joint.get('type')=='revolute'
            for field,bound in [('lower','min_position'),('upper','max_position')]:
                assert np.isclose(float(lim.get(field)),np.deg2rad(values[bound]))
        else:
            assert joint.get('type')=='continuous' and lim.get('lower') is None and lim.get('upper') is None
    rows+=['## '+arm.upper(),'','| 连杆 | 本地 kg | 官方 kg | 质心距离 mm | 惯量相对差 |','|---|---:|---:|---:|---:|']
    details=['','以下依次为关节原点 XYZ（mm）、质心 XYZ（mm）与惯量 xx、xy、xz、yy、yz、zz（kg·m²）。','',
             '| 连杆 | 来源 | 关节原点 | 质心 | 惯量 |','|---|---|---|---|---|']
    totals=np.zeros(2)
    origins=[]
    torque=np.zeros((2,6))
    zero_origins=[]
    zero_torque=np.zeros((2,6))
    initial=read('initial_positions.yaml')
    for link in ['shoulder','upper_arm','forearm','wrist_1','wrist_2','wrist_3']:
        name=arm+'_robot'+link+'_link'
        j=next(j for j in robot.findall('joint') if j.find('child').get('link')==name)
        o=j.find('origin')
        pos=xyz(o.get('xyz'))
        assert np.allclose(pos,vector(kin[link],'x y z'),atol=1e-10,rtol=0)
        assert np.allclose(rot(xyz(o.get('rpy'))),rot(vector(kin[link],'roll pitch yaw')),atol=1e-9,rtol=0)
        assert np.array_equal(xyz(j.find('axis').get('xyz')),[0,0,1])
        i=robot.find(f"link[@name='{name}']/inertial")
        a=float(i.find('mass').get('value')); b=ref[link+'_mass']
        totals += [a,b]
        if not origins:
            pose=world_pose(j.find('parent').get('link'))
            zero_pose=pose.copy()
        zero_pose=zero_pose @ transform(j)
        zero_origins.append(zero_pose)
        pose=pose @ transform(j,initial[j.get('name').split('_robot')[-1]])
        origins.append(pose)
        local=xyz(i.find('origin').get('xyz'))*1000
        official=vector(ref['center_of_mass'][link+'_cog'],'x y z')*1000
        t=tensor(i.find('inertia').attrib,rot(xyz(i.find('origin').get('rpy'))))
        u=tensor(ref['tensor'][link],rot(vector(ref['rotation'][link],'roll pitch yaw')))
        for k,(mass,com) in enumerate([(a,local),(b,official)]):
            pt=zero_pose[:3,3]+zero_pose[:3,:3] @ (com/1000)
            for idx,frame in enumerate(zero_origins):
                zero_torque[k,idx]+=frame[:3,2] @ np.cross(pt-frame[:3,3],[0,0,9.81*mass])
            point=pose[:3,3]+pose[:3,:3] @ (com/1000)
            for idx,frame in enumerate(origins):
                torque[k,idx]+=frame[:3,2] @ np.cross(point-frame[:3,3],[0,0,9.81*mass])
        diff=np.linalg.norm(t-u)/np.linalg.norm(u)
        rows.append(f'| {link} | {a} | {b} | {np.linalg.norm(local-official):.3f} | {diff:.5%} |')
        for label,c,m in [('本地',local,t),('官方',official,u)]:
            details.append(f'| {link} | {label} | {fmt(pos*1000)} | {fmt(c)} | {fmt(six(m))} |')
    rows+=['',f'六段总质量（本地、官方）为 {fmt(totals)} kg。六个关节原点、旋转和局部轴向一致。']+details+['',
    '本地倾斜基座，六段自重静态补偿力矩（J1 至 J6，N·m，g=9.81）。忽略夹具、工件、摩擦和外力。','',
    '- 官方初始姿态，本地参数 '+fmt(torque[0]),'- 官方初始姿态，官方参数 '+fmt(torque[1]),'- 初始姿态差值（官方减本地） '+fmt(torque[1]-torque[0]),'- 全零位差值（官方减本地） '+fmt(zero_torque[1]-zero_torque[0]),'']
print('\n'.join(rows))
