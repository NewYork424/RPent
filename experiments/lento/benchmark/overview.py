from pathlib import Path as P
import json,csv,math,statistics as st,sys,collections
root=P(sys.argv[1] if len(sys.argv)>1 else '.').resolve()
old=root.parent/'fusion1'
def csvdata(p):return list(csv.DictReader(p.open()))
def read(p):
 with p.open() as f:
  for line in f:
   if line.strip(): yield json.loads(line)
def key(r):return r['task'],r['seed']
def write(name,rows):
 t=P(name+'.tmp')
 with t.open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]))
  w.writeheader();w.writerows(rows)
 t.replace(name)
def pct(a,b):return round(100*a/b,3) if b else None
def mean(a):return round(st.mean(a),3) if a else None
def summary(label,S):
 o=dict(group=label,n=len(S),success=sum(int(x['native']) for x in S))
 o['success_pct']=pct(o['success'],len(S))
 def total(k):return sum(int(x[k]) for x in S if x[k]!='')
 for k in ('closes','empty','unmatched','first_empty','hits','queries','redirects','jump20','jump100','measured_updates','execution_failed','planner_stopped'):
  o[k]=total(k)
 o['first_valid']=sum(x['first_empty']!='' for x in S)
 for n,a,b in [('empty','empty','closes'),('first_empty','first_empty','first_valid'),('location_hit','hits','queries'),('jump100','jump100','measured_updates')]:
  o[n+'_pct']=pct(o[a],o[b])
 for k in ('episode_s','first_s','actions','planner_n','keep','action_planner_overlap_pct','planner_overlap_pct','planner_prefix_pct'):
  o['avg_'+k]=mean([float(x[k]) for x in S if x[k]!=''])
 for k in ('cross','action','planner'):
  a=sorted(v for x in S for v in x[k])
  o[k+'_n']=len(a)
  o[k+'_mean_ms']=mean(a)
  o[k+'_p50_ms']=round(st.median(a),2) if a else None
  o[k+'_p95_ms']=round(a[math.ceil(.95*len(a))-1],2) if a else None
  if k!='planner':
   o[k+'_under500_pct']=pct(sum(v<500 for v in a),len(a))
   o[k+'_ge1000_n']=sum(v>=1000 for v in a)
   o[k+'_ge1000_pct']=pct(o[k+'_ge1000_n'],len(a))
 o['stops']=json.dumps(collections.Counter(x['status'] for x in S))
 return o
ref={key(r):r for r in csvdata(old/'stability.csv') if r.get('folder')}
grips={key(r):r for r in csvdata(root/(root.name+'-grips.csv'))}
rows=[];cache=P('aggregate_cache');cache.mkdir(exist_ok=True)
for r in csvdata(root/'stability.csv'):
 if not r.get('folder') or key(r) not in grips:continue
 d=root/r['folder'];f=cache/(d.name+'.json')
 if not f.exists():
  tm=json.load((d/'timing.json').open())
  req=[a['elapsed_s']*1000 for a in read(d/'events.jsonl') if a['kind']=='request' and a['role']=='planner' and a['ok']]
  steps=[];idx=0;pr=[]
  for x in read(d/'trace.jsonl'):
   if x['op']=='primitive':pr.append(x)
   if x['op']=='action_charge':idx=x['index']
   if x['op']=='submit' and idx and not x.get('error'):
    if not steps or steps[-1][0]!=idx:steps.append([idx,x['start'],x['end']])
    else:steps[-1][2]=x['end']
  m=[x for x in read(d/'multivision.jsonl') if x['event'] in ('lookup','anchor_bind','anchor_redirect')]
  ds=[]
  for x in pr:
   if x['name']!='move_pose':continue
   z=[a for a in m if x['start']<=a['t']<=x['end']]
   loc=next((a for a in z if a['event']=='lookup' and a['found']),None)
   off=next((a['offset'] for a in z if a['event']=='anchor_bind'),None)
   if not loc or off is None:continue
   v=[a+b for a,b in zip(loc['world'],off)]
   for a in z:
    if a['event']=='anchor_redirect':
     ds.append(math.dist(v,a['target'])*1000);v=a['target']
  extra=dict(cross=[v*1000 for v in tm['turn_gaps_s']],action=[(b[1]-a[2])*1000 for a,b in zip(steps,steps[1:])],planner=req,measured_updates=len(ds),jump20=sum(v>20 for v in ds),jump100=sum(v>100 for v in ds),execution_failed=sum(x['status']=='execution_failed' for x in pr),planner_stopped=sum(x['status']=='planner_stopped' for x in pr))
  tmp=f.with_suffix('.tmp');tmp.write_text(json.dumps(extra));tmp.replace(f)
 grp='repeat10' if key(r) in ref else ('new_initial15' if r['task'] in {'0','1','2','3','5'} else 'new_task25')
 rows.append(dict(r,**grips[key(r)],**json.loads(f.read_text()),subset=grp,initial_match=(ref[key(r)]['initial']==r['initial'] if key(r) in ref else '')))
out=[summary('all',rows)]
for field in ('subset','task','seed'):
 for v in sorted({x[field] for x in rows}):
  out.append(summary(field+'_'+v,[x for x in rows if x[field]==v]))
write('overview.csv',out)
write('episodes.csv',[{k:v for k,v in r.items() if k not in ('action','cross','planner')} for r in rows])
print(json.dumps(out[0]))
