import isolation
"""LIBERO bridge for RPent 70c401b. One simulator, one control thread.
Frames come from completed OSC steps. No model/observer RPC on the step path.
"""
import hashlib,os,json,time,threading
from collections import deque
from copy import deepcopy
from pathlib import Path
import numpy as np
from robots.libero.env_client import LiberoEnvClient as Env
from robots.libero.lento.surface import LentoLiberoToolkit as Kit, ToolResult
from robots.libero.lento.observation import encode_png_bytes
from rpent.stateless.backends import ApiStatelessBackend as API
from rpent.stateless import continuous as cp
from rpent import experiment_metrics as metrics
from rpent.cli.main import main

clock=time.monotonic
trace=Path(os.environ['TRACE'])
metrics.path=str(trace.with_name("events.jsonl"))
file=trace.open("a",buffering=1)
write=threading.Lock()
def log(op,start,**data):
    with write:
        print(json.dumps(dict(op=op,start=start,end=clock(),**data),default=str),file=file)
lock=threading.RLock()
motion=None
serial=0
metrics.action_count=0
ACTION_LIMIT=80
next_frame=0.
old_reset,old_step=Env.reset,Env.step
def reset(self):
    result=old_reset(self)
    log("reset",clock(),image=hashlib.sha256(result[0]["main_images"].tobytes()).hexdigest(),state=result[0]["states"].tolist())
    return result
def step(self,action):
    t=clock()
    result=old_step(self,action)
    if motion is not None and not motion.get("charged"):
        motion["charged"]=True
        metrics.action_count+=1
        log("action_charge",t,index=metrics.action_count,motion_id=motion["id"])
    log("submit",t,turn=getattr(metrics,"executing_turn",None),terminal=bool(self.terminated),xyz=result[0]["states"][:3].tolist())
    return result
Env.reset,Env.step=reset,step

from robots.libero.lento.observation import LentoObservationCache, LentoObservation
def paired(obs,oid):
    pairs=[]
    for key,cam in [("main_images","agentview"),("wrist_images","wrist")]:
        rgb=np.ascontiguousarray(obs[key][:,::-1],dtype=np.uint8)
        pairs.append((dict(camera=cam,width=rgb.shape[1],height=rgb.shape[0],observation_id=oid),encode_png_bytes(rgb)))
    return tuple(pairs)

# Like W/V3, reuse measured state at a successful boundary. Acquire depth
# only before visual grounding. Reuse the final step RGB for planner reads.
capture=LentoObservationCache.capture
finalize=Kit._finalize_motion_capture
light=threading.local()
def boundary(self,result,**kw):
    with lock:
        if motion is not None:motion["ending"]=True
    light.enabled=bool(kw.get("motion_attempted") and not kw.get("cancelled") and result.get("status")=="completed" and self._semantic_map is None and self._primitives._last_obs is not None)
    try:return finalize(self,result,**kw)
    finally:light.enabled=False
def measure(self,*,control_steps=None):
    if not getattr(light,"enabled",False):return capture(self,control_steps=control_steps)
    t=clock()
    raw=self._env.raw_obs()
    data={k:np.asarray(raw[k]).copy() for k in ("robot0_eef_pos","robot0_eef_quat","robot0_gripper_qpos")}
    data["contact"]=self._env.get_pad_contacts()
    self.current=LentoObservation(self.episode_id,"state_"+str(control_steps),(),data,clock()-t,control_steps,clock())
    log("state_receipt",t,step=control_steps)
    return self.current
Kit._finalize_motion_capture=boundary
LentoObservationCache.capture=measure
def cached_result(self,cached):
    if cached.frames:metas,pngs=cached.observe_images()
    else:
        pairs=paired(self._primitives._last_obs,cached.observation_id)
        metas,pngs=map(list,zip(*pairs))
    state=dict(task=self._task_language,robot=cached.robot(),observation_id=cached.observation_id)
    return ToolResult(data=dict(state=state,images=metas),images=pngs)


old_exec=Kit.execute_tool
def execute(self,name,input_dict):
    global motion,serial
    if name in {"move_pose","ground","ground_molmo","ground_pixel"} and not self._observations.get().frames:
        self._observations.capture(control_steps=self._control_steps)
    if name not in {"move_delta","move_pose","set_gripper"}:
        return old_exec(self,name,input_dict)
    t=clock()
    with lock:
        if metrics.action_count>=ACTION_LIMIT:
            return ToolResult(data=self._terminal_fields(stop_reason="action_budget",status="failure",summary="80 executed actions"))
        serial+=1
        start=self._observations.get().robot()["eef_position_world_m"]
        m=motion=dict(id=serial,name=name,start=start,frame=None,stopping=False,stopped=False,samples=deque(maxlen=5))
    try:
        import p1
        p1.begin(m["id"],name,input_dict)
        res=old_exec(self,name,input_dict)
        with lock:
            receipt=res.data.get("result",{})
            if receipt.get("status")=="execution_failed":receipt["ok"]=False
            if m["stopped"] and receipt.get("error")=="LIBERO verified stop" and receipt.get("status")=="execution_failed":
                receipt.update(status="planner_stopped",aborted=True,stationary=True,motion_id=m["id"])
                receipt.pop("error")
            if metrics.action_count>=ACTION_LIMIT and not res.data.get("_finish") and not m["stopped"] and not res.execution_uncertain:
                res.data.update(self._terminal_fields(stop_reason="action_budget",status="failure",summary="80 executed actions"))
            p1.end(receipt.get("status")=="completed" and not m["stopping"])
            log("primitive",t,name=name,turn=getattr(metrics,"executing_turn",None),motion_id=m["id"],status=receipt.get("status"),args=input_dict)
        return res
    finally:
        with lock:motion=None
Kit.execute_tool=execute

notify=Kit._notify_control_step
def onstep(self,**kw):
    notify(self,**kw)
    obs=self._primitives._last_obs
    with lock:
        m=motion
        if m is None:return
        xyz=obs["states"][:3].tolist()
        m["samples"].append((time.monotonic_ns(),xyz))
        m["frame"]=(obs,m.get("goal",kw["target_pos"]),kw["control_steps"],list(m["samples"]))
        stopping=m["stopping"]
    if stopping:
        from brake import hold
        def tick():
            self._control_steps+=1
            obs=self._primitives._last_obs
            with lock:
                m["braking"]=True
                m["frame"]=(obs,None,self._control_steps,[])
                __import__("v6").poses[m["id"]]=tuple(obs["states"][:3])
        def record(**row):
            log("brake_step",clock(),motion_id=m["id"],**row)
        if hold(self._primitives,tick,record):
            with lock:m["stopped"]=True
            raise ValueError("LIBERO verified stop")
        raise RuntimeError("unconfirmed LIBERO stop")
Kit._notify_control_step=onstep
def interrupt(self,mid):
    with lock:
        m=motion
        ok=bool(m and not m.get("ending") and m["id"]==mid and m["frame"] and m["frame"][1] is not None and not m["stopping"])
        if ok:m["stopping"]=True
        log("stop_request",clock(),motion_id=mid,ok=ok)
        return dict(ok=ok,motion_id=mid)
Kit.interrupt_motion=interrupt

def observe(self):
    global next_frame
    time.sleep(max(0,next_frame-clock()))
    next_frame=clock()+.125
    with lock:
        m=motion
        frame=m and m["frame"]
        if frame is None:
            cached=self._observations.get()
            if m is None and cached.frames:return self.observe()
            res=cached_result(self,cached)
            if m:res.data["state"]["execution"]=dict(phase="gripper_feedback_pending" if m["name"]=="set_gripper" else "locating_target")
            return res
        obs,target,index,samples=frame
        oid="osc_"+str(index)
        robot=dict(eef_position_world_m=obs["states"][:3].tolist(),gripper_qpos_m=obs["states"][6:8].tolist(),control_steps=index)
        progress=dict(phase="gripper_feedback_pending")
        if target is not None:
            progress=dict(phase="motion_in_progress",motion_id=m["id"],start_xyz_m=m["start"],target_xyz_m=target,tcp_samples=samples)
        if m.get("braking") and target is None:
            progress=dict(phase="braking",motion_id=m["id"],tcp=robot["eef_position_world_m"],step=index)
        state=dict(task=self._task_language,robot=robot,execution=progress,observation_id=oid)
    metas,pngs=map(list,zip(*paired(obs,oid)))
    log("live_frame",clock(),step=index,phase=progress["phase"],motion_id=m["id"])
    return ToolResult(data=dict(state=state,images=metas),images=pngs)
Kit.planner_observation=observe
# V3 can transfer an adjacent pure translation while the servo still owns
# the motion. Keep both waypoints and the original OSC tolerance. Never fold
# gripper changes, rotations, or an unresolved visual target into this path.
from robots.libero.lento import motion as servo
single=servo.move_to_lento
def chain(primitives,xyz,**kw):
    with lock:
        m=motion
        if m is not None and m["name"]=="move_delta" and kw.get("gripper","hold")=="hold":
            m.update(goal=list(xyz),segment=0,via=None,open=True)
        else:m=None
    if m is None:return single(primitives,xyz,**kw)
    count=0
    try:
        while True:
            r=single(primitives,xyz,**kw)
            count+=r["steps_used"]
            with lock:
                if not m["via"] or not r["ok"] or r["terminated"] or r["truncated"]:
                    m["open"]=False
                    if m["via"]:r["ok"]=False
                    r.update(steps_used=count,joined_segments=m["segment"])
                    return r
                xyz=m["via"]
                m["via"]=None
                log("waypoint",clock(),motion_id=m["id"],target=xyz)
    finally:
        with lock:m["open"]=False
def extend(self,mid,first,packet):
    ack=dict(ok=False,motion_id=mid)
    with lock:
        m=motion
        if not m or not m.get("open") or m["stopping"] or m["id"]!=mid or m["via"] or not m["frame"]:return ack
        if packet.get("tool")!="move_delta" or packet.get("segment")!=m["segment"] or m["segment"]>0:return ack
        if not np.allclose(np.subtract(m["goal"],m["start"]),first,atol=1e-6,rtol=0):return ack
        delta=np.asarray(packet.get("dxyz"),dtype=float)
        if delta.shape!=(3,) or not 0<np.linalg.norm(delta)<=servo.MAX_DELTA_NORM_M:return ack
        m["via"]=m["goal"]=(np.array(m["goal"])+delta).tolist()
        m["segment"]+=1
        return dict(ok=True,motion_id=mid,segment=m["segment"],target=m["goal"])
servo.move_to_lento=chain
Kit.extend_translation=extend

def gripper(entry,cell):
    data=entry.get("result") or {}
    robot=(data.get("state") or {}).get("robot") or {}
    return dict(cell=cell,ok=(data.get("result") or {}).get("status")=="completed",
                xyz=robot.get("eef_position_world_m"),qpos_m=robot.get("gripper_qpos_m"),contact=robot.get("contact"))
cp._gripper_record=gripper
original=API.submit_turn
def request(self,**kw):
    t=clock()
    result=original(self,**kw)
    log("planner_api",t,turn=kw["turn"],status=result.status)
    return result
API.submit_turn=request
if __name__=="__main__":
    import multivision
    multivision.install(Kit,API,LentoObservationCache)
    main()
