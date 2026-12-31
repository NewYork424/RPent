from pathlib import Path
import csv,json,statistics as st,sys
def records(p):
 with p.open() as f:
  for line in f:
   if line.strip():yield json.loads(line)
def metrics(d):
 rows=[];gaps=[]
 for row in csv.DictReader((d/'stability.csv').open()):
  if not row.get('folder'):continue
  a=d/row['folder']
  if not (a/'timing.json').exists() or not (a/'rc').exists():continue
  ev=[e for e in records(a/'events.jsonl') if e['kind']=='primitive_completed' and e.get('gripper_result')]
  first=None;empty=n=skip=0
  for t in records(a/'trace.jsonl'):
   if t['op']!='primitive' or t['name']!='set_gripper' or t['args'].get('gripper')!=1:continue
   matches=[e['gripper_result'] for e in ev if abs(e['ns']/1e9-t['end'])<.5]
   if len(matches)!=1 or not (matches[0].get('contact') or {}).get('available'):
    skip+=1;continue
   y=matches[0];q=y['qpos_m'];c=y['contact']['contacts']
   miss=int(not c['left'] and not c['right'] and abs(q[0]-q[1])<.005)
   empty+=miss;n+=1
   if first is None:first=miss
  gaps.extend(json.loads((a/'timing.json').read_text())['turn_gaps_s'])
  m=[x for x in records(a/'multivision.jsonl') if x['event'] in ('anchor_redirect','anchor_end','lookup','preload','anchor_candidate')]
  rows.append(dict(task=row['task'],seed=row['seed'],status=row['status'],success=int(row['native']),closes=n,empty=empty,unmatched=skip,first_empty=first,action_overlap=float(row['action_planner_overlap_pct']),planner_overlap=float(row['planner_overlap_pct']),gap_p50_s=row['cross_p50_s'],redirects=sum(e['event']=='anchor_redirect' for e in m),max_change_m=max((e['applied_m'] for e in m if e['event']=='anchor_end'),default=0),candidates=sum(e['event']=='anchor_candidate' for e in m),queries=sum(e['event']=='lookup' for e in m),hits=sum(e.get('reason') in ('hit','reprojected') for e in m if e['event']=='lookup')))
 if not rows:return
 def total(k):return sum(r[k] for r in rows)
 print(d.name,len(rows),'success',total('success'),'empty',total('empty'),total('closes'),'first',sum(r['first_empty'] or 0 for r in rows),'valid first',sum(r['first_empty']!=None for r in rows),'overlap',total('action_overlap')/len(rows),total('planner_overlap')/len(rows),'gaps',len(gaps),st.median(gaps) if gaps else None,st.mean(gaps) if gaps else None,'redirects',total('redirects'),'max change',max(r['max_change_m'] for r in rows),'hits',total('hits'),total('queries'))
 with Path(d.name+'-grips.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
for arg in sys.argv[1:]:metrics(Path(arg))
