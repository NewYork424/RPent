from pathlib import Path
import csv,math,json,statistics as st
def read(d):
 p=Path(d)/'stability.csv'
 return {(r['task'],r['seed']):r for r in csv.DictReader(p.open()) if (p.parent/('end-'+r['task']+'-'+r['seed'])).is_file()} if p.exists() else {}
def lines(p):
 return [json.loads(line) for line in p.open() if line.strip()]
def diff(a,b):
 return [1000*(x-y) for x,y in zip(a,b)]
def stats(group,table,keys):
 allg=[];normal=[];change=[];tip=[];first=[];joined=[];n=0
 for k in keys:
  d=Path(group)/table[k]['folder']
  t=sorted(lines(d/'trace.jsonl'),key=lambda x:x['start'])
  ps=[p for p in t if p['op']=='primitive' and not p.get('error')]
  steps=[x for x in t if x['op']=='submit' and not x.get('error')]
  active=[(p,[s for s in steps if p['start']<=s['start'] and s['end']<=p['end']]) for p in ps]
  active=[(p,s) for p,s in active if s]
  j={x['motion_id'] for x in lines(d/'events.jsonl') if x['kind']=='p1_join'}
  for (p,x),(q,y) in zip(active,active[1:]):
   gap=1000*(y[0]['start']-x[-1]['end']);allg.append(gap)
   if q['motion_id'] in j:n+=1
   if any(z['name'] not in ('move_pose','move_delta') or z['status']!='completed' for z in (p,q)):continue
   normal.append(gap)
   if len(x)<2:continue
   u=diff(x[-1]['xyz'],x[-2]['xyz']);v=diff(y[0]['xyz'],x[-1]['xyz'])
   change.append(math.dist(u,v));tip.append(math.hypot(*u));first.append(math.hypot(*v))
   if q['motion_id'] in j:joined.append(gap)
 def summ(x):return [len(x),round(st.median(x),3),round(sorted(x)[math.ceil(.95*len(x))-1],3)] if x else [0,None,None]
 print(group, 'n,p50,p95',json.dumps(dict(all_gap_ms=summ(allg),completed_moves_ms=summ(normal),joins=n,joined_completed_ms=summ(joined),last_mm_step=summ(tip),first_mm_step=summ(first),delta_vector_change_mm_step=summ(change),below_one_mm=sum(x<1 for x in tip))))
a,b='fusion_v6p1','fusion_main551'
A,B=read(a),read(b)
keys=sorted(A.keys()&B.keys())
assert all(A[k]['initial'] and A[k]['initial']==B[k]['initial'] for k in keys)
if keys:
 for g,d in [(a,A),(b,B)]:stats(g,d,keys)
