"""LIBERO P1. A read-only velocity preview, never a second command queue."""
import ast
from functools import lru_cache
import numpy as np
import time
from rpent import experiment_metrics as metrics

preview=None
active=None
carry=None

@lru_cache(maxsize=128)
def literal(line):
    node,=ast.parse(line).body
    if not isinstance(node,(ast.Assign,ast.Expr)):return
    if isinstance(node,ast.Assign) and (len(node.targets)!=1 or not isinstance(node.targets[0],ast.Name)):return
    c=node.value
    if not isinstance(c,ast.Call) or c.args or not isinstance(c.func,ast.Attribute) or not isinstance(c.func.value,ast.Name) or c.func.value.id!='robo':return
    if c.func.attr not in ('move_pose','move_delta'):return
    args={k.arg:ast.literal_eval(k.value) for k in c.keywords}
    if None in args or len(args)!=len(c.keywords):return
    return c.func.attr,args

def publish(plan,event):
    global preview,carry
    preview=None
    if event in ('interrupt','stopped','failed','closed'):carry=None
    if not plan.running or not plan.pending or plan._stopping or plan._review or plan.closed:return
    try:
        if not literal(plan.running):return
        turn,line=plan.pending[0]
        nxt=literal(line)
        if nxt:preview=(turn,line,*nxt)
    except (SyntaxError,ValueError,TypeError,RecursionError,OverflowError):return

def vec(a):
    a=np.asarray(a,float)
    if a.shape!=(3,) or not np.all(np.isfinite(a)):raise ValueError
    return a

def direction(nxt,goal,grip):
    _,_,name,kw=nxt
    if kw.get('gripper','hold')!=grip:return
    if name=='move_delta':
        if set(kw)-{'dxyz','gripper','tol','max_steps','step_clip'}:return
        v=vec(kw['dxyz'])
        if np.linalg.norm(v)>.30:return
    else:
        if set(kw)-{'target','position_xyz','gripper','tol','max_steps','step_clip'}:return
        if 'target' in kw:
            import stream_protocol,multivision
            reg=stream_protocol.registry
            target=kw['target']
            if not isinstance(target,dict):return
            q=target['query']
            with reg.cv:
                key=reg.ids.get(q.strip()) if q.startswith('@') else multivision.key_for(q,None)
                entry=reg.targets.get(key)
                if not entry or entry.disproved or entry.world is None:return
                world=vec(entry.world.point)
            v=world+vec(target.get('offset_xyz',[0,0,0]))-goal
        else:v=vec(kw['position_xyz'])-goal
    length=np.linalg.norm(v)
    if length>=.01:return v/length

def begin(mid,name,args):
    global active,carry
    grip=args.get('gripper','hold')
    active=None
    if name in ('move_pose','move_delta'):
        active=dict(mid=mid,grip=grip,steps=0,approach=None,out=None,incoming=None)
        if carry:
            nxt,u,t=carry
            if (nxt[0]==getattr(metrics,'executing_turn',None) and nxt[2]==name and nxt[3]==args
                    and time.monotonic()-t<.5):
                active['incoming']=u
    carry=None

def end(ok):
    global active,carry
    if ok and active and active['out'] is not None:
        nxt,cmd=active['out']
        carry=(nxt,cmd,time.monotonic())
        metrics.log('p1_ready',motion_id=active['mid'],turn=nxt[0])
    active=None

def shape(action,diff,target,tol,limit,scale):
    m=active
    if not m:return
    m['steps']+=1
    m['out']=None
    length=float(np.linalg.norm(diff))
    if length<tol or not length or np.linalg.norm(action[3:6])>1e-5:return
    cmd=action[:3]*scale
    # Ease into the next controller's command over its first two simulator steps.
    prev=m['incoming']
    if prev is not None and m['steps']<=2 and length>2*tol:
        if np.dot(prev,cmd)>=0:
            w=.45 if m['steps']==1 else .2
            cmd=(1-w)*cmd+w*prev
            if m['steps']==1:metrics.log('p1_join',motion_id=m['mid'])
        else:m['incoming']=None
    if m['approach'] is None or length>.025:m['approach']=diff.copy()
    nxt=preview
    if nxt and length<=.025:
        try:u=direction(nxt,target,m['grip'])
        except (TypeError,ValueError,KeyError,AttributeError,OverflowError):u=None
        # Limit the turn inside the original waypoint tolerance. No reverse motion.
        if u is not None and np.dot(u,m['approach'])>=-1e-8 and np.dot(u,diff)>=-.4*length:
            radius=min(.025,max(3*tol,.012))
            w=max(0.,1-length/radius)
            cmd=cmd+u*(min(.35*tol,.002)*w)
            m['out']=(nxt,np.clip(cmd,-limit,limit))
    action[:3]=np.clip(np.clip(cmd,-limit,limit)/scale,-1.,1.)
