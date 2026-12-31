"""LIBERO only. One original visual command owns one rolling XYZ endpoint."""
import time
import numpy as np

class Follow:
    def __init__(self,point,goal,log):
        self.origin=np.array(point['world_xyz'],float)
        self.initial=np.array(goal,float)
        self.offset=self.initial-self.origin
        self.goal=self.initial.copy()
        self.last=None
        self.accepted=self.origin.copy()
        self.pending=None
        self.uid=point['target_id']
        self.log=log
        self.count=0
        self.next_frame=0.

    def tick(self,cur,fix,now):
        if fix is None or (self.last is not None and fix.stamp<=self.last):
            return
        point=np.asarray(fix.point,float)
        if point.shape!=(3,) or not np.isfinite(point).all():
            self.log('anchor_invalid_data',None,uid=self.uid)
            return
        self.last=fix.stamp
        jump=float(np.linalg.norm(point-self.accepted))
        if jump>0.040 and (self.pending is None or np.linalg.norm(point-self.pending)>0.015):
            self.pending=point.copy()
            self.log('anchor_hold',None,uid=self.uid,source=fix.camera,
                     candidate=point.tolist(),target=self.goal.tolist(),jump_mm=1000*jump,age=now-fix.stamp)
            return
        self.pending=None
        self.accepted=point.copy()
        self.goal[:]=point+self.offset
        self.count+=1
        self.log('anchor_redirect',None,uid=self.uid,source=fix.camera,
                 target=self.goal.tolist(),age=now-fix.stamp)

    def frame(self,kit,reg,camera):
        from robots.libero.lento.observation import MUJOCO_CAMERA_MAP,CameraFrame,convert_libero_rgbd
        env=kit._observations._env
        size=kit._observations.image_size
        kw=dict(camera_name=MUJOCO_CAMERA_MAP[camera],height=size,width=size)
        stamp=time.monotonic()
        rgb,z=env.render_camera(**kw,depth=True)
        data=convert_libero_rgbd(rgb,z,env.get_camera_meta(**kw))
        frame=CameraFrame('follow_'+str(time.monotonic_ns()),camera,*data[:3],world_from_camera=data[4],intrinsics=data[3])
        reg.publish(frame.rgb,frame,stamp,camera)
        self.log('anchor_frame',None,uid=self.uid,source=camera,elapsed=time.monotonic()-stamp)

def bind(kit,point,goal,grip,base):
    import stream_protocol
    reg=stream_protocol.registry
    uid=point.get('target_id')
    if not uid:return base
    with reg.cv:
        e=reg.targets.get(reg.ids.get(uid))
    if e is None:return base
    track=Follow(point,goal,reg.log)
    reg.log('anchor_bind',None,uid=uid,offset=track.offset.tolist())
    def step():
        base()
        with reg.cv:
            fix=e.world if not e.disproved else None
            camera=e.next_camera
        now=time.monotonic()
        track.tick(None,fix,now)
        goal[:]=track.goal.tolist()
        if now>=track.next_frame:
            track.next_frame=now+.65
            try:track.frame(kit,reg,camera)
            except Exception as exc:
                reg.log('anchor_capture_error',None,uid=uid,error=str(exc)[:200])
    step.anchor_target=track.goal
    kit._anchor_track=track
    return step
