from pathlib import Path
from types import SimpleNamespace
import tempfile,threading
from rpent.stateless.continuous import ContinuousPlan,PROFILES,INSTRUCTIONS
from rpent.stateless.ablation import instructions
import v6,stream_protocol as proto,rolling
proto.registry=SimpleNamespace(log=lambda *a,**kw:None)
move="r = robo.move_delta(dxyz=[0, 0, -0.02], gripper=-1)"
close="robo.set_gripper(gripper=1, steps=20)"
pose="robo.move_pose(xyz=[0.2, 0.1, 0.9], gripper=-1)"
prompt=instructions(PROFILES['V3'],INSTRUCTIONS)+proto.rules+rolling.RULES
assert 'V6 MANDATORY' in prompt and not PROFILES['V3'].compare_translation
for tag in ['APPEND','REPLACE','CONFIRM','CLEAR','INTERRUPT moved','INTERRUPT lost']:
    assert '# '+tag not in prompt,tag
    assert v6.directive('# '+tag+'\n'+move)=='invalid'
assert v6.directive('KEEP\n'+move)=='invalid'
class Robot:
    finish_result=None
    def interrupt_cell_for_replan(self):pass
    def cancel_active_and_wait(self):pass
for mode in ['replace','late','conflict','rebase','relative','failure','stream','tail','stop','empty','finish']:
 with tempfile.TemporaryDirectory() as d:
    p=ContinuousPlan(Robot(),Path(d),threading.Event(),80,None,profile=PROFILES['V3'])
    try:
     with p.cv:
        def claim():
            _,p.running=p.pending.pop(0)
            p._save('claim')
        def send(s):return p.submit(v,2,s)
        v=0
        v6.bind(p,2,p.snapshot()[0])
        if mode in ['stream','tail']:
            v6.partial(2,move+'\nif')
            assert len(p.pending)==1
            if mode=='stream':claim()
            assert send(move+'\n'+close) in ('replace','append')
            assert [a[1] for a in p.pending]==([close] if mode=='stream' else [move,close]),p.pending
        elif mode=='stop':
            p.current_action=dict(tool='move_delta',cell=1,call=2,arguments={})
            p.running=move
            p._interrupt=lambda mid:dict(motion_id=mid,ok=True)
            progress=dict(phase='motion_in_progress',motion_id=4)
            v6.bind(p,2,dict(version=0,progress=progress))
            v6.partial(2,'INTERRUPT\n'+pose)
            assert p._stopping and not p.pending
            assert send('INTERRUPT\n'+pose)=='interrupt' and not p.pending
            p._stopping=None
        elif mode=='failure':
            p._failure_floor=1;p.version=1
            assert send(close)=='stale'
        elif mode=='finish':
            p._save('result')
            assert send(close)=='replace'
        else:
            assert send(move if mode=='relative' else pose)=='replace'
            if mode=='late':assert send(close)=='stale'
            else:
                v=p.version
                assert send('KEEP')=='keep' and p.pending
                if mode=='replace':assert send(close)=='replace' and p.pending==[(2,close)]
                elif mode=='empty':assert send('pass')=='clear' and not p.pending
                else:
                    claim()
                    if mode=='rebase':assert send(pose+'\n'+close)=='replace' and p.pending==[(2,close)]
                    elif mode=='relative':assert send(move+'\n'+close)=='replace' and p.pending==[(2,close)]
                    else:assert send(close)=='stale'
        print('PASS',mode)
    finally:
        p.pending.clear();p.running=None;p.close()
for mode in ['early','inflight','drift','cleared','wrong','late','closed']:
 with tempfile.TemporaryDirectory() as d:
    p=ContinuousPlan(Robot(),Path(d),threading.Event(),80,None,profile=PROFILES['V3'])
    try:
     with p.cv:
        assert p.profile.progress
        req=dict(motion_id=4,action=dict(arguments={}))
        p._stopping=req
        p.running=move
        prog=dict(phase='braking',motion_id=4,tcp=[0,0,0],step=3)
        v6.poses[4]=(.007 if mode=='drift' else .002,0,0)
        if mode=='wrong':assert p.submit(0,3,move,progress=dict(prog,motion_id=7))=='stale'
        elif mode!='inflight':
            assert p.submit(0,3,move,progress=prog)=='stopping'
            if mode=='cleared':p.submit(0,4,'pass',progress=prog)
        assert not p.pending
        p._review=req;p._stopping=None;p.running=None;p._failure_floor=1;p._save("stopped")
        if mode=='closed':p.closed=True
        v6.confirmed(p,req)
        if mode=='inflight':assert p.submit(0,3,move,progress=prog)=='replace'
        if mode=='late':assert p.submit(0,4,close,progress=prog)=='stale'
        assert len(p.pending)==int(mode in ('early','inflight','late')),(mode,p.pending)
        print('PASS P0',mode)
    finally:
        p.pending.clear();p.running=None;p.close()
