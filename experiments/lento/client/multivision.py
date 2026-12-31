"""Episode-local latest-frame Molmo candidate cache for LIBERO only."""
from __future__ import annotations
import ast, hashlib, re, threading, time
from collections import OrderedDict
from dataclasses import dataclass
import numpy as np
from PIL import Image

def key_for(query, camera):
    # Only spelling variants. Do not conflate different object instances or surfaces.
    q = " ".join(query.casefold().split()).rstrip(".")
    q = re.sub(r"^(centre|midpoint|middle) of ", "center of ", q)
    return q

def mentions(code,actions_only=False):
    if not code or len(code)>16384:
        return
    try:
        nodes = ast.walk(ast.parse(code))
        for n in nodes:
            if not (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                    and isinstance(n.func.value, ast.Name) and n.func.value.id=="robo"):
                continue
            kw = {k.arg:k.value for k in n.keywords}
            if n.func.attr=="move_pose":
                target=kw.get("target")
                if not isinstance(target, ast.Dict): continue
                kw={k.value:v for k,v in zip(target.keys,target.values) if isinstance(k,ast.Constant)}
            elif n.func.attr=="ground" and not actions_only:
                kw.update(zip(("query","camera"),n.args))
            else: continue
            q=kw.get("query")
            cam=kw.get("camera",ast.Constant("agentview"))
            if (isinstance(q,ast.Constant) and isinstance(q.value,str) and q.value.strip()
                    and isinstance(cam,ast.Constant) and cam.value in ("agentview","wrist")):
                yield q.value,cam.value
    except (SyntaxError,ValueError,RecursionError,TypeError):
        return

@dataclass
class Shot:
    seq:int
    stamp:float
    rgb:np.ndarray
    depth_frame:object=None
    pose:object=None
    camera:str="agentview"

@dataclass
class Entry:
    query:str
    seen:float
    last:float=-1e6
    seq:int=-1
    in_flight:bool=False
    sample:object=None
    world:object=None
    uid:str=""
    verified:int=0
    next_camera:str="agentview"
    disproved:bool=False

def pixel(answer, rgb):
    h,w=rgb.shape[:2]
    if not answer.found or tuple(answer.image_size or ())!=(w,h):return None
    p=np.asarray(answer.point_xy,dtype=float)
    if p.shape!=(2,) or not np.isfinite(p).all():return None
    x,y=map(int,np.rint(p))
    return (x,y) if 0<=x<w and 0<=y<h else None

def xyz(frame,pt):
    x,y=pt
    d=frame.depth_meters[y,x]
    v=frame.world_xyz[y,x]
    return v if np.isfinite(d) and d>0 and np.isfinite(v).all() else None

def validate(sample, frame, now, pose=None):
    if sample is None:return None,'missing'
    shot,(x,y)=sample
    if getattr(frame,'camera','')=='wrist':
        if shot.depth_frame is None:
            if pose is None or shot.pose is None:return None,'wrist_no_pose'
            if not np.allclose(pose,shot.pose,rtol=0,atol=.0005):return None,'wrist_moved'
        elif not np.allclose(frame.world_from_camera,shot.depth_frame.world_from_camera,rtol=0,atol=.001):
            return None,'wrist_moved'
    src=shot.rgb
    h,w=src.shape[:2]
    H,W=frame.rgb.shape[:2]
    if w*H!=W*h:return None,'shape'
    if min(x,y,w-1-x,h-1-y)<16:return None,'edge'
    # Compare at the lower resolution. Reject changes near and around the surface.
    cur=frame.rgb
    if (h,w)!=(H,W):
        cur=np.asarray(Image.fromarray(cur).resize((w,h),Image.Resampling.BILINEAR))
    box=np.s_[y-16:y+16,x-16:x+16]
    diff=np.abs(src[box].astype(np.int16)-cur[box])
    if diff.reshape(4,8,4,8,3).mean(axis=(1,3,4)).max()>12 or diff[13:19,13:19].mean()>8:
        return None,'changed'
    pt=(int((x+.5)*W/w),int((y+.5)*H/h))
    v=xyz(frame,pt)
    if v is None:return None,'depth'
    if shot.depth_frame is not None:
        prev=xyz(shot.depth_frame,(x,y))
        if prev is None or np.linalg.norm(prev-v)>.005:return None,'drift'
    return pt,'hit'

class Registry:
    def __init__(self, factory, log, workers=2):
        self.cv=threading.Condition()
        self.targets=OrderedDict()
        self.shots={}
        self.ids={}
        self.last_result=None
        self.serial=self.epoch=self.foreground=0
        self.closed=False
        self.log=log
        self.threads=[threading.Thread(target=self.worker,args=(factory,),daemon=True,
                    name=f"molmo-bg-{i}") for i in range(workers)]
        for t in self.threads:t.start()

    def canonical(self,q,c):
        if not q.strip().startswith('@'):return q
        with self.cv:
            key=self.ids.get(q.strip())
            if not key:return None
            return self.targets[key].query

    def catalog(self):
        with self.cv:
            return [[e.uid,e.query[:120]] for k,e in list(self.targets.items())[-12:]]

    def register(self,query,camera='agentview'):
        if camera not in ('agentview','wrist') or not query.strip():return
        with self.cv:
            query=self.canonical(query,camera)
            if not query:return
            key=key_for(query,camera)
            if key not in self.targets:
                e=self.targets[key]=Entry(query,time.monotonic())
                e.uid='@T'+str(len(self.ids)+1)
                self.ids[e.uid]=key
                self.log('register',key,uid=e.uid,camera=camera,active=len(self.targets))
            else:
                self.targets[key].seen=time.monotonic()
                self.targets.move_to_end(key)
            self.cv.notify_all()

    def publish(self,rgb,frame=None,stamp=None,camera="agentview",pose=None):
        with self.cv:
            if self.closed:return
            self.serial+=1
            if rgb.ndim!=3 or min(rgb.shape[:2])<2 or rgb.shape[2]!=3:
                self.log("skip_placeholder",None,camera=camera,shape=list(rgb.shape))
                return
            self.shots[camera]=Shot(self.serial,time.monotonic() if stamp is None else stamp,rgb,frame,pose,camera)
            self.cv.notify_all()

    def invalidate(self):
        with self.cv:
            self.epoch+=1
            self.shots={}

    def worker(self,factory):
        try: client=factory()
        except Exception as exc:
            self.log('worker_error',None,error=type(exc).__name__)
            return
        try:
            while True:
                with self.cv:
                    while True:
                        if self.closed:return
                        now=time.monotonic()
                        if not self.foreground:
                            eligible=[]
                            for rank,(k,e) in enumerate(reversed(self.targets.items())):
                                s=self.shots.get(e.next_camera) or self.shots.get("agentview")
                                period=.65 if rank<2 else min(12,2+rank)
                                if s and not e.in_flight and e.seq!=s.seq and now-e.last>=period:
                                    eligible.append(((now-e.last)/period,k,e,s))
                            if eligible:
                                _,key,entry,s=max(eligible,key=lambda item:item[0])
                                entry.in_flight=True
                                entry.last,entry.seq=now,s.seq
                                epoch=self.epoch
                                break
                        self.cv.wait(.1)
                hint=None
                reason='ok'
                pt=None
                try:
                    from locate import locate
                    fix=entry.world
                    if fix and not entry.disproved and s.depth_frame is not None:
                        hint=project_hint(s.depth_frame,fix.point)
                    xy=locate(s.rgb,entry.query,hint)['xy']
                    pt=tuple(xy) if xy else None
                    if pt is None:reason='invalid'
                except Exception as exc:
                    import traceback
                    reason=type(exc).__name__
                    self.log("poll_error",key,error=traceback.format_exc(),shape=list(s.rgb.shape))
                with self.cv:
                    entry.in_flight=False
                    if self.closed:return
                    if epoch!=self.epoch or (entry.sample and entry.sample[0].stamp>=s.stamp):reason='superseded'
                    else:
                        if pt:entry.sample=(s,pt);entry.verified=epoch
                        if not pt:entry.next_camera="wrist" if s.camera=="agentview" else "agentview"
                        if pt and s.depth_frame is not None:
                            v=xyz(s.depth_frame,pt)
                            remember(entry,s.camera,s.depth_frame.observation_id,s.stamp,v,pt)
                    self.cv.notify_all()
                self.log('poll',key,camera=s.camera,worker=threading.current_thread().name,seq=s.seq,reason=reason,elapsed=time.monotonic()-now,
                         age=time.monotonic()-s.stamp,point=pt,hint=hint)
        finally:
            client.close()

    def project(self,frame,stamp):
        # Only the owner of the simulator reads RGB-D. No background rendering.
        with self.cv:
            samples=[(k,e,e.sample) for k,e in self.targets.items() if e.sample and e.verified==self.epoch and e.sample[0].camera==frame.camera]
        for k,e,s in samples:
            pt,why=validate(s,frame,time.monotonic())
            v=xyz(frame,pt).tolist() if pt else None
            with self.cv:
                if e.sample is s:
                    if v is not None:remember(e,frame.camera,frame.observation_id,stamp,v,pt)

            self.log('project',k,frame=frame.observation_id,reason=why,world=v)

    def close(self):
        with self.cv:
            self.closed=True
            self.cv.notify_all()
        for t in self.threads:t.join(4)

@dataclass(frozen=True)
class Fix:
    camera:str
    observation_id:str
    stamp:float
    point:tuple
    pixel:tuple

def remember(entry,camera,oid,stamp,v,pt):
    if v is None or not np.isfinite(v).all():return
    if entry.world and entry.world.stamp>stamp:return
    entry.world=Fix(camera,oid,stamp,tuple(map(float,v)),tuple(map(int,pt)))
    entry.next_camera=camera
    entry.disproved=False

def project_hint(frame,world):
    T=frame.world_from_camera
    p=T[:3,:3].T @ (np.asarray(world)-T[:3,3])
    if not np.isfinite(p).all() or p[2]<=0:return None
    uv=frame.intrinsics@p
    x,y=map(int,np.rint(uv[:2]/uv[2]))
    h,w=frame.rgb.shape[:2]
    return [x,y] if 0<=x<w and 0<=y<h else None

def visibility(frame,fix):
    # Camera convention matches LIBERO's top-down depth backprojection.
    pose=frame.world_from_camera
    p=pose[:3,:3].T @ (np.asarray(fix.point)-pose[:3,3])
    if not np.isfinite(p).all() or p[2]<=0:return 'outside',None
    uv=frame.intrinsics @ p
    x,y=map(int,np.rint(uv[:2]/uv[2]))
    h,w=frame.depth_meters.shape
    if not (0<=x<w and 0<=y<h):return 'outside',None
    z=frame.depth_meters[y,x]
    if not np.isfinite(z) or z<=0:return 'unknown',None
    if z<p[2]-.01:return 'occluded',None
    if z>p[2]+.01:return 'vacant',None
    v=xyz(frame,(x,y))
    if v is None or np.linalg.norm(v-fix.point)>.005:return 'unknown',None
    return 'consistent',(x,y)

def resolve(reg,grounder,query,camera,original):
    from copy import copy
    from types import SimpleNamespace
    start=time.monotonic()
    raw=query
    query=reg.canonical(raw,camera)
    if not query:
        reg.log('invalid_id',None,camera=camera)
        return dict(found=False,error='Unknown target ID',query=raw)
    key=key_for(query,camera)
    with reg.cv:
        reg.foreground+=1
        reg.register(query)
        e=reg.targets[key]
    try:
        obs=grounder.observations.get()
        with reg.cv:
            if e.in_flight and not e.sample and not e.world:reg.cv.wait_for(lambda:not e.in_flight,.1)
            sample=e.sample if e.verified==reg.epoch else None
            fix=None if e.disproved else e.world
            epoch=reg.epoch
        frames={f.camera:f for f in obs.frames}
        checks={c:visibility(f,fix) for c,f in frames.items()} if fix else {}
        cam=sample[0].camera if sample else (fix.camera if fix else 'agentview')
        reg.log('request',key,camera=cam,by_id=raw!=query)
        stamp=obs.captured_at_monotonic
        age=start-sample[0].stamp if sample else None
        def finish(result,reason,source,history=False):
            if grounder.observations.current is not obs or epoch!=reg.epoch:
                result=dict(found=False,error='observation changed',query=query)
                reason='stale'
            if result.get('found'):
                ts=fix.stamp if history else stamp
                result.update(target_id=e.uid,camera=source,source_camera=source,
                    prior_source_camera=fix.camera if reason=='reprojected' else None,
                    observed_at_monotonic=ts,age_s=max(0,time.monotonic()-ts),
                    historical=history,location_status=reason,checked_on=obs.observation_id)
                if not history:
                    with reg.cv:
                        remember(e,source,obs.observation_id,stamp,result['world_xyz'],result['pixel_xy'])
                with reg.cv:
                    reg.last_result=dict(target=e.uid,source=source,status=reason,prior_source=result["prior_source_camera"],
                        observation=result['observation_id'],xyz_m=result['world_xyz'],historical=history,
                        observed_at_monotonic=round(ts,3))
            reg.log('lookup',key,reason=reason,age=age,camera=source,elapsed=time.monotonic()-start,
                    found=result.get('found'),world=result.get('world_xyz'),historical=history,
                    visibility={k:v[0] for k,v in checks.items()})
            return result
        states=[v[0] for v in checks.values()]
        if 'vacant' in states:
            with reg.cv:
                if e.world is fix:e.disproved=True
        if 'occluded' in states and all(v in ('occluded','outside','unknown') for v in states):
            return finish(dict(query=query,found=True,world_xyz=list(fix.point),
                frame='world',units='meter',observation_id=fix.observation_id,
                episode_id=obs.episode_id,scope='last known position, currently occluded',
                molmo_s=0.0), 'occluded_last_known',fix.camera,True)
        pt=None
        why='missing'
        if sample and cam in frames:
            pt,why=validate(sample,frames[cam],start,wrist_pose(obs) if cam=='wrist' else None)
        if not pt and 'consistent' in states and 'vacant' not in states and why!='changed':
            cam,pt=next((c,p) for c,(state,p) in checks.items() if state=='consistent')
            why='reprojected'
        if pt:
            clone=copy(grounder)
            answer=SimpleNamespace(found=True,point_xy=pt,image_size=frames[cam].rgb.shape[1::-1])
            clone.client=SimpleNamespace(ground_surface=lambda *a:answer)
            result=clone.ground_on_observation(obs,query,cam,record=True,check_current=True)
            if result.get('found'):return finish(result,why,cam)
            why='rejected'
        order=sorted(frames,key=lambda c:(checks.get(c,('',))[0] in ('outside','occluded'),c!=cam))
        for c in order:
            result=original(grounder,query,c)
            if grounder.observations.current is not obs or epoch!=reg.epoch:break
            if result.get('found'):
                f=frames[c]
                with reg.cv:
                    if not e.sample or e.sample[0].stamp<=stamp:
                        e.sample=(Shot(reg.serial,stamp,f.rgb,f,camera=c),tuple(result['pixel_xy']))
                        e.verified=epoch
                break
        return finish(result,why if not result.get('found') else 'fresh_'+why,c)
    finally:
        with reg.cv:
            reg.foreground-=1
            reg.cv.notify_all()

def wrist_pose(obs):
    return np.concatenate([obs.robot_raw[k] for k in ("robot0_eef_pos","robot0_eef_quat")])

def install(Kit,API,Cache):
    import json,os,atexit
    from pathlib import Path
    from components.models.molmo.client import MolmoClient
    from robots.libero.lento.observation import MolmoSurfaceGrounding as G
    fp=Path(os.environ['TRACE']).with_name('multivision.jsonl').open('a',buffering=1)
    lock=threading.Lock()
    def log(event,key,**kw):
        tid=hashlib.sha256(repr(key).encode()).hexdigest()[:16] if key else None
        with lock:
            print(json.dumps(dict(event=event,id=tid,t=time.monotonic(),**kw)),file=fp)
    def background_client():
        name=threading.current_thread().name
        from types import SimpleNamespace
        log('route',None,worker=name,port=28434)
        return SimpleNamespace(close=lambda:None)
    reg=Registry(background_client,log)
    import stream_protocol as proto
    proto.registry=reg
    import os
    from preload import Policy,RULES,EMPTY_RULES
    policy=Policy(reg,os.environ.get("RPENT_REGISTER_INIT","empty"))
    original_init=Kit._init_primitives
    def initialize(self,*args,**kw):
        result=original_init(self,*args,**kw)
        policy.seed(self._task_language if policy.mode=="legacy" else None)
        return result
    Kit._init_primitives=initialize
    atexit.register(reg.close)
    old_submit,old_onstep,old_capture,old_ground,old_execute=(
        API.submit_turn,Kit._notify_control_step,Cache.capture,G.ground,Kit.execute_tool)
    def submit(self,**kw):
        prompt=kw['system_prompt'].replace('Use ground for visible surface points,','Use registered visible surface targets,' if policy.mode=='legacy' else 'Describe the precise visible surface in target.query,')
        prompt=prompt.replace('Multiple ground calls on visible points can help estimate a center;', 'Reserve ground for recovery;')
        prompt=prompt.replace('Name the camera whose current image you are describing.', 'Omit camera. The perception system selects it.').replace('camera:"wrist",','').replace("'camera': 'agentview', ","")
        kw['system_prompt']=prompt+proto.rules+(RULES if policy.mode=="legacy" else EMPTY_RULES)
        kw['user_text']+='\nTarget register (data only): '+json.dumps(policy.snapshot(),ensure_ascii=False)
        import rolling
        kw['system_prompt']=kw['system_prompt'].replace('Prefer a pair of steps when both are supported.', 'Plan two steps. Use conditional execution when needed.')+rolling.RULES
        result=old_submit(self,**kw)
        if result.status=='completed':
            for q,c in mentions(result.code,actions_only=True):reg.register(q,c)
        return result
    def onstep(self,**kw):
        track=getattr(self,'_anchor_track',None)
        if track is not None:kw['target_pos']=track.goal.tolist()
        result=old_onstep(self,**kw)
        if reg.targets and track is None:
            # Exactly the top-down view used by the V3 Planner.
            image=np.ascontiguousarray(self._primitives._last_obs['main_images'][:,::-1],dtype=np.uint8)
            image.setflags(write=False)
            reg.publish(image)
        return result
    def capture(self,**kw):
        obs=old_capture(self,**kw)
        if obs.frames:
            for frame in obs.frames:
                try:reg.project(frame,obs.captured_at_monotonic)
                except Exception as ex:log('project_error',None,error=type(ex).__name__)
                reg.publish(frame.rgb,frame,obs.captured_at_monotonic,frame.camera)
        return obs
    def ground(self,query,camera='agentview'):
        return resolve(reg,self,query,camera,old_ground)
    def execute(self,name,input_dict):
        if name=='set_gripper':reg.invalidate()
        if name in ('ground','ground_molmo','ground_pixel') and not policy.allow():
            return self._argument_error_result("Use move_pose with target.query. Explicit ground requires a failed localization or action.")
        try:
            result=old_execute(self,name,input_dict)
            if name in ('move_pose','move_delta','set_gripper','ground','ground_molmo'):
                policy.receipt(name,(result.data.get('result') or {}).get('status'))
            return result
        finally:
            if name=='move_pose':
                track=getattr(self,'_anchor_track',None)
                if track is not None:
                    self._anchor_track=None
                    log('anchor_end',None,uid=track.uid,redirects=track.count,
                        applied_m=float(np.linalg.norm(track.goal-track.initial)))
            if name=='set_gripper':reg.invalidate()
    finalize=Kit._finalize_motion_capture
    def boundary(self,*args,**kw):
        result=finalize(self,*args,**kw)
        obs=self._observations.current
        if obs and not obs.frames and self._primitives._last_obs is not None:
            for name,camera in (("wrist_images","wrist"),("main_images","agentview")):
                rgb=np.ascontiguousarray(self._primitives._last_obs[name][:,::-1],dtype=np.uint8)
                reg.publish(rgb,camera=camera,pose=wrist_pose(obs))
        return result
    Kit._finalize_motion_capture=boundary
    Kit._notify_control_step=onstep
    API.submit_turn=submit
    Cache.capture=capture
    G.ground=ground
    Kit.execute_tool=execute
    log('installed',None,workers=2)
