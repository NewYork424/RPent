import csv,json,statistics as st
from collections import Counter
from pathlib import Path
def rows(g):
 d=Path(g)
 if not (d/'stability.csv').exists():return {}
 return {(x['task'],x['seed']):x for x in csv.DictReader((d/'stability.csv').open()) if (d/('end-'+x['task']+'-'+x['seed'])).exists()}
def lines(p):return [json.loads(x) for x in p.open() if x.strip()]
def median(v):return round(1000*st.median(v),1) if v else None
a,b='fusion_v6p1','fusion_main551'
A,B=rows(a),rows(b)
keys=sorted(A.keys() & B.keys())
assert all(A[k]['initial'] and A[k]['initial']==B[k]['initial'] for k in keys)
if not keys:quit()
for g,D in [(a,A),(b,B)]:
 R=[D[k] for k in keys];gaps=[];total=[];brake=[];wait=[];cnt=Counter();used=set();drift=set();possible=set()
 for r in R:
  p=Path(g)/r['folder']
  gaps+=json.load((p/'timing.json').open())['turn_gaps_s']
  E=lines(p/'events.jsonl');T=sorted(lines(p/'trace.jsonl'),key=lambda x:x['start'])
  ack={x['motion_id']:x['ns']/1e9 for x in E if x['kind']=='planner_stopped'}
  stops={x['motion_id']:x['start'] for x in T if x['op']=='stop_request' and x['ok']}
  steps=[x for x in T if x['op']=='submit' and not x.get('error')]
  for mid,t in ack.items():
   n=next((x for x in steps if x['start']>=t),None)
   if not n:continue
   total.append(n['start']-stops[mid]);brake.append(t-stops[mid]);wait.append(n['start']-t)
   v=[x for x in E if t<=x['ns']/1e9<=n['start']]
   cnt['stale_recoveries']+=any(x['kind']=='v6_stale' for x in v)
   cnt['first_action_p0']+=any(x['kind']=='p0_release' and x['result']=='replace' and x['turn']==n['turn'] for x in v)
  for x in E:
   k=(p,x.get('motion_id'))
   if x['kind']=='p0_stage':possible.add(k)
   if x['kind']=='p0_release' and x['result']=='replace':used.add(k)
   if x['kind']=='p0_drift':drift.add(k)
 def avg(k):return round(st.mean(float(r[k]) for r in R),2)
 print(g,json.dumps(dict(keys=keys,native=sum(int(x['native']) for x in R),action_pct=avg('action_planner_overlap_pct'),planner_pct=avg('planner_overlap_pct'),episode_s=avg('episode_s'),gap_n=len(gaps),gap_ms=median(gaps),gap_mean_ms=round(st.mean(gaps)*1000,1) if gaps else None,gap_gt_1s=sum(x>1 for x in gaps),recovery_n=len(total),stop_next_ms=median(total),stop_ack_ms=median(brake),ack_next_ms=median(wait),stage_stops=len(possible),released_stops=len(used),drift_stops=len(drift),**cnt)))
