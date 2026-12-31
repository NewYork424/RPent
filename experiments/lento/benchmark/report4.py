from pathlib import Path
import csv,json,sys,statistics
p=Path(sys.argv[1])
score=p/'comparison.csv'
rows={r['folder']:r for r in csv.DictReader(score.open())} if score.exists() else {}
result=[]
for line in (p/'plan.txt').read_text().splitlines():
 t,s=line.split()
 end=p/f'end-{t}-{s}'
 record=dict(task=t,seed=s,status='pending')
 for a in p.glob(f'V4-libero-r{s}-t{t}-*'):
  record['status']='running'
  if not end.exists(): continue
  record['status']='missing_report'
  if (a/'rc').exists() and (a/'rc').read_text().strip()=='124':record['status']='timeout'
  if a.name in rows:
   r=rows[a.name]
   record.update(r)
   rec=json.load((a/'agent/stateless/report.json').open())
   gaps=json.load((a/'timing.json').open())['turn_gaps_s']
   record.update(status=r['stop'],rejected=len(rec.get('rejected_proposals',[])),gap_mean_s=statistics.mean(gaps) if gaps else None,gap_max_s=max(gaps,default=None),under500=sum(g<.5 for g in gaps),over1000=sum(g>=1 for g in gaps))
 result.append(record)
with (p/'stability.csv.tmp').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in result for k in r)))
 w.writeheader();w.writerows(result)
(p/'stability.csv.tmp').replace(p/'stability.csv')
print('completed',sum(r['status'] not in ('pending','running') for r in result),'native success',sum(r['status']=='native_task_success' for r in result))
