"""Task language only. No simulator object IDs, poses or task-index lookup."""
import re
from threading import Lock

def targets(text):
    text=' '.join(text.lower().replace('_',' ').split()).strip(' .')
    # Preserve multiword descriptions, including relative parts and colour conjunctions.
    verb=r'(?:pick up|turn on|turn off|put|place|close|open|move|push|pull|pick|grab|insert|take|lift|stack|slide|bring)'
    text=re.sub(r'\bto the (?:right|left) of\b',' beside ',text)
    clauses=re.split(r'\s+and\s+(?=(?:the |a |an |'+verb+r'\b))|[,;.]',text)
    out=[]
    for clause in clauses:
        clause=re.sub(r'^\s*'+verb+r'\s+','',clause)
        for part in re.split(r'\s+(?:in|into|inside|onto|on top of|on|beside|from|to|under|next to|above|behind|near)\s+',clause):
            phrase=re.sub(r'^(?:both |the |a |an )+','',part.strip())
            if phrase in ('it','them','there','both','that','this','one','') or len(phrase)>100:continue
            if not re.fullmatch(r"[a-z0-9][a-z0-9 '–-]*",phrase):continue
            if phrase not in out:out.append(phrase)
    return out[:8]

class Policy:
    def __init__(self,reg,mode="empty"):
        if mode not in ("empty","legacy"):raise ValueError(mode)
        self.mode=mode
        self.reg=reg
        self.lock=Lock()
        self.failure=None
        self.seeded=[]
    def seed(self,text):
        phrases=targets(text) if self.mode=="legacy" else []
        with self.reg.cv:
            for phrase in phrases:
                query='center of the visible surface of the '+phrase
                self.reg.register(query,'agentview')
                self.seeded.append(self.reg.catalog()[-1])
            self.reg.log('preload',None,mode=self.mode,targets=self.seeded)
    def snapshot(self):
        rows=self.reg.catalog()
        pinned={r[0] for r in self.seeded}
        others=[r for r in rows if r[0] not in pinned]
        with self.lock:
            return dict(targets=self.seeded+others[-(12-len(pinned)):],recovery=self.failure,last_location=self.reg.last_result)
    def allow(self):
        with self.lock:
            cause=self.failure
            self.failure=None
        self.reg.log('explicit_ground',None,allowed=bool(cause),cause=cause)
        return bool(cause)
    def receipt(self,name,status):
        if name not in ('move_pose','move_delta','set_gripper','ground','ground_molmo'):return
        with self.lock:
            if status in ('localization_failed','execution_failed'):
                self.failure=status
            elif status=='completed':
                self.failure=None

RULES="""
Action-first protocol. Target register contains [id,visible surface]. IDs are requests,
not proof of visibility or success. Use move_pose(target={'query':'@T1',
'offset_xyz':[0,0,0.08]},gripper=-1) only as a syntax example. Choose the matching registered
ID and safe offset for this task. Do NOT call ground before moving. The executor localizes and
checks depth on demand. For a different surface (rim, handle, knob), or new object, put its exact description directly into move_pose.target.query instead of ground.
Never select a camera. last_location.source reports the camera used. When historical is true,
this is the last known location under occlusion, not a new sighting.
Use move_delta, set_gripper, KEEP and finish normally. Inspect receipts and current evidence.
Only if recovery is non-null after a failed action or localization, one explicit ground call
is permitted for diagnosis. No direct xyz. Never assume an object's center is a grasp pose.
"""

EMPTY_RULES="""
Action-first protocol. The register starts empty. Choose the precise physical surface or contact
part required by your action. Put its short unambiguous description directly in move_pose
target.query. No separate ground call is needed. The perception loop registers and tracks it.
Use an existing ID only for the same physical point on the same object. For a different part
write a new description. Reuse must never change the grasp or placement geometry.
"""+RULES[RULES.index("Never select a camera."):]
