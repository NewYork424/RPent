"""LIBERO OSC only. Hold the measured pose, never resume the interrupted goal."""
import numpy as np
from scipy.spatial.transform import Rotation

def hold(p, tick, record):
    def pose():
        raw=p.env.raw_obs()
        return (np.array(raw["robot0_eef_pos"],dtype=float,copy=True),
                Rotation.from_quat(raw["robot0_eef_quat"]))
    xyz,rot=pose()
    start,orientation=xyz.copy(),rot
    stable=0
    for i in range(1,61):
        if p.env.terminated or p.env.truncated:break
        a=np.zeros(7,dtype=np.float32)
        a[:3]=np.clip((start-xyz)*0.75,-0.004,0.004)/0.05
        diff=(orientation*rot.inv()).as_rotvec()
        a[3:6]=diff * min(.65,.025/max(1e-12,float(np.linalg.norm(diff))))/.10
        p._step_env(a)
        tick()
        pos,q=pose()
        dx=float(np.linalg.norm(pos-xyz))
        da=float((q*rot.inv()).magnitude())
        stable=stable+1 if dx<.0002 and da<.005 else 0
        record(step=i,delta_mm=dx*1000,angle_rad=da,drift_mm=float(np.linalg.norm(pos-start))*1000,stable=stable)
        if stable>=3:return True
        xyz,rot=pos,q
    return False
