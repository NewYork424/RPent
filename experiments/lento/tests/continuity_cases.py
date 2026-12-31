import p1, numpy as np
from types import SimpleNamespace as NS
import stream_protocol,multivision
p1.metrics.log=lambda *a,**k:None
a="robo.move_pose(target={'query':'x'},gripper=-1)"
b="robo.move_delta(dxyz=[0,.1,0],gripper=-1)"
def run(nextline,expect):
 p1.carry=None
 p1.begin(1,'move_pose',{'gripper':-1})
 plan=NS(running=a,pending=[(2,nextline)],_stopping=None,_review=None,closed=False)
 p1.publish(plan,'replace')
 x=np.array([.08,0,0])
 target=np.array([.1,0,0])
 for i in range(60):
    d=target-x
    if np.linalg.norm(d)<.003:break
    act=np.zeros(7);act[:3]=np.clip(d,-.008,.008)/.05
    p1.shape(act,d,target,.003,.008,.05)
    assert np.max(abs(act[:3]))<=.161 and not act[3:].any()
    x+=act[:3]*.025
 assert np.linalg.norm(target-x)<.003
 p1.end(True)
 assert bool(p1.carry)==expect,(nextline,p1.carry)
 if expect:
    p1.metrics.executing_turn=2
    name,args=p1.literal(nextline)
    p1.begin(2,name,args)
    act=np.array([0.,.16,0,0,0,0,-1])
    p1.shape(act,np.array([0,.10,0]),target,.003,.008,.05)
    assert act[0]>0 and 0<act[1]<.16 and act[-1]==-1
run(b,True)
run("robo.set_gripper(gripper=1)",False)
run(b.replace('-1','1'),False)
run(b.replace('0,.1','-.1,0'),False)
run("if ok: "+b,False)
run("robo.move_delta(dxyz=unknown)",False)
run("robo.move_pose(position_xyz=[.1,.1,0], gripper=-1)",True)
import threading
stream_protocol.registry=NS(cv=threading.RLock(),targets={'x':NS(disproved=False,world=NS(point=[.1,.1,0]))},ids={'@T1':'x'})
run(a,True)
run(a.replace("'x'","'@T1'"),True)
stream_protocol.registry.targets['x'].disproved=True
run(a,False)
print('PASS P1 preview, bounded corner, gripper, reversal, conditional, dynamic, pose, registry, invalidated')
