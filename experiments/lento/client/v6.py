"""Single planner, single consumer. All state transitions under ContinuousPlan.cv."""
import ast,re
from rpent import experiment_metrics as metrics

def directive(code):
    if not isinstance(code,str) or not code.strip():return 'invalid'
    tags=list(re.finditer(r'(?im)^[ \t]*(?:#[ \t]*)?(KEEP|INTERRUPT|APPEND|REPLACE|CLEAR|CONFIRM|PLAN)\b',code.strip()))
    if not tags:return 'replace'
    if len(tags)!=1 or tags[0].start():return 'invalid'
    tag=tags[0][1].lower()
    if tag=='keep' and not code.strip()[tags[0].end():].strip():return tag
    if tag=='interrupt' and not code.strip().splitlines()[0][tags[0].end():].strip():return tag
    return 'invalid'

def literal(source):
    try:
        n,=ast.parse(source).body
        if not isinstance(n,(ast.Assign,ast.Expr)):return False
        if isinstance(n,ast.Assign) and (len(n.targets)!=1 or not isinstance(n.targets[0],ast.Name)):return False
        c=n.value
        if not isinstance(c,ast.Call) or c.args or not c.keywords:return False
        if ast.unparse(c.func) not in ('robo.move_pose','robo.move_delta','robo.set_gripper'):return False
        kw={k.arg:ast.literal_eval(k.value) for k in c.keywords}
        if None in kw or len(kw)!=len(c.keywords):return False
        return True
    except (SyntaxError,ValueError,TypeError,RecursionError):return False

bound=None
def bind(plan,turn,boundary):
    global bound
    with plan.cv:
        bound=(plan,turn,boundary['version'],boundary.get('progress') or {})
        plan._v6early=None

def partial(turn,code):
    if not bound or bound[1]!=turn or '\n' not in code:return
    p,_,v,progress=bound
    head=code.split('\n',1)[0].strip()
    with p.cv:
        if p._v6early or p.version!=v or p.closed:return
        if directive(head)=='interrupt':
            ans=p.submit(v,turn,head,progress=progress)
            if ans=='interrupt':p._v6early=(turn,head,p.version,ans)
        elif not p.running and not p.pending and not p._review and literal(head):
            ans=p.submit(v,turn,head,progress=progress)
            if ans=='replace':p._v6early=(turn,ast.unparse(ast.parse(head)),p.version,ans)
        if p._v6early:metrics.log('v6_stream',turn=turn,result=ans)

def event(p,name):
    __import__("p1").publish(p,name)
    # Only structural edits invalidate a proposal. Remember the latest claim, not a history.
    if name=='claim':
        p._v6previous=getattr(p,'_v6edit',0)
        p._v6edit=p.version
        p._v6claim=p.running
    elif name!='result':
        p._v6edit=p.version
        p._v6claim=None

def apply(p,version,turn,code,progress,original,parse):
    def reject(reason):
        metrics.log('v6_stale',turn=turn,submitted=version,current=p.version,reason=reason)
        return 'stale'
    if progress and progress.get("phase")=="braking":
        return stage(p,turn,code,progress,parse)
    tag=directive(code)
    if tag=='invalid':return 'invalid'
    if tag=='keep':return 'keep'
    early=getattr(p,'_v6early',None)
    if early and early[0]==turn and early[3]=='interrupt':
        return 'interrupt'
    if version<getattr(p,'_failure_floor',-1):return reject('failure')
    if version>p.version:return reject('future')
    if tag=='interrupt':
        if version!=p.version:return reject('motion_changed')
        return original(p,version,turn,'# INTERRUPT',progress=progress)
    try:_,lines=parse(code)
    except (SyntaxError,ValueError,RecursionError,OverflowError):return 'invalid'
    if early and early[0]==turn:
        if not lines or lines[0]!=early[1]:return reject('stream_mismatch')
        version=early[2]
        lines=lines[1:]
        if not lines:return 'replace'
        streamed=True
    else:streamed=False
    changed=version<getattr(p,'_v6edit',0)
    if changed:
        # Reuse a claimed prefix only if this request saw that exact pending statement.
        claim=p._v6claim
        if not claim or version<p._v6previous:return reject('edited')
        if not streamed:
            if not lines or lines[0]!=claim:return reject('conflict')
            lines=lines[1:]
            if not lines:return 'keep'
        metrics.log('v6_rebase',turn=turn)
    if not lines:
        if code.strip()!='pass':return 'invalid'
        code='# CLEAR\npass'
    elif streamed and not changed:
        if p.pending!=[(turn,early[1])]:return reject('first_changed')
        code='# APPEND\n'+'\n'.join(lines)
    else:code='\n'.join(lines)
    return original(p,version,turn,code,progress=progress)

poses={}
def promote(p,req,item):
    import math
    turn,code,x=item
    mid=req['motion_id']
    if p.closed or p.stop.is_set() or p._review is not req or p.running or p.pending or p._stopping:
        return 'stale'
    dist=math.dist(poses.get(mid,(float('inf'),)*3),x['tcp'])
    if not dist<=0.005:
        metrics.log('p0_drift',turn=turn,motion_id=mid,drift=dist)
        return 'stale'
    p._review_frame=p.version
    ans=p._submit_raw(p.version,turn,code,progress=None)
    metrics.log('p0_release',turn=turn,motion_id=mid,step=x['step'],drift=dist,result=ans)
    return ans

def confirmed(p,req):
    item=req.pop('_p0',None)
    if item:promote(p,req,item)

def stage(p,turn,code,x,parse):
    req=p._stopping or p._review
    if not req or req['motion_id']!=x.get('motion_id') or p.closed or p.stop.is_set():return 'stale'
    tag=directive(code)
    if tag=='keep':return 'keep'
    if tag!='replace':return 'stopping'
    try:mode,lines=parse(code)
    except (SyntaxError,ValueError,RecursionError,OverflowError):return 'invalid'
    if code.strip()=='pass':
        req.pop('_p0',None)
        return 'keep'
    if not lines:return 'invalid'
    item=(turn,code,x)
    if p._stopping:
        req['_p0']=item
        metrics.log('p0_stage',motion_id=req['motion_id'],turn=turn,step=x['step'])
        return 'stopping'
    return promote(p,req,item)
