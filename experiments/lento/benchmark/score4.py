"""Compute from immutable episode copies. Missing evidence stays missing."""
import sys, json, csv, collections, statistics, bisect
from pathlib import Path
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(Path(__file__).with_name("jobs").joinpath("current").read_text().strip())
def lines(p):
    return list(map(json.loads,p.open())) if p.exists() else []
def med(xs):
    return round(statistics.median(xs),4) if xs else None
def ratio(a,b):
    return round(100*a/b,2) if b else None
def usage(d,port):
    def val(k,time):
        path=d/(time+str(port))
        if not path.exists():return None
        values=[float(x.split()[-1]) for x in path.read_text().splitlines() if x.startswith("vllm:prefix_cache_"+k+"_total{")]
        return sum(values) if values else None
    def delta(k):
        a,b=val(k,"before"),val(k,"after")
        return b-a if a is not None and b is not None else None
    h,q=delta("hits"),delta("queries")
    return ratio(h,q) if h is not None else None
def score(d):
    g=d.name.split("-")[0]
    report=d/"agent/stateless/report.json"
    if not report.exists():return
    r=json.load(report.open())
    ev=sorted(lines(d/"trace.jsonl"),key=lambda x:x["start"])
    def get(op):return [e for e in ev if e['op']==op and not e.get('error')]
    steps=get('submit')
    starts=[e["start"] for e in steps]
    cs=get('consume')
    turns=[e['start'] for e in cs]
    adopted={e["request_start"] for e in cs}
    if g=='V4':
        req=[e for e in lines(d/'events.jsonl') if e['kind']=='request' and e['role']=='planner' and e['ok']]
        planners=[dict(turn=e['turn'],start=e['start_ns']/1e9,end=e['start_ns']/1e9+e['elapsed_s']) for e in req]
        owner=[s.get("turn") for s in steps]
    else:
        planners=[e for e in get('planner_sse') if e['start'] in adopted]
        owner=[cs[i-1]['turn'] if i else None for i in (bisect.bisect_right(turns,t) for t in starts)]
    gaps=[b["start"]-a["end"] for a,b,u,v in zip(steps,steps[1:],owner,owner[1:]) if u!=v and u and v]
    def overlap(events):
        return ratio(sum(max(0,min(s["end"],e["end"])-max(s["start"],e["start"])) for e in events for s in steps),sum(e["end"]-e["start"] for e in events))
    acts=[]
    for p in get('primitive'):
        subset=[s for s in steps if p["start"]<=s["start"] and s["end"]<=p["end"]]
        if subset:acts.append((subset[0]['start'],subset[-1]['end']))
    agaps=[b[0]-a[1] for a,b in zip(acts,acts[1:])]
    updates=collections.Counter(json.load(p.open()).get("plan_update") for p in report.parent.glob("turn_*.json")) if g=="V4" else {}
    detail=dict(owners=owner,turn_gaps_s=gaps,action_gaps_s=agaps,updates=updates)
    (d/"timing.json").write_text(json.dumps(detail,indent=2))
    initial=get("reset")
    return dict(group=g,stop=r["stop_reason"],native=int(r["stop_reason"]=="native_task_success"),episode_s=r["elapsed_s"],turns=r["turns"],requests=r.get("requests"),actions=len(acts),steps=len(steps),cross_n=len(gaps),cross_p50_s=med(gaps),cross_total_s=round(sum(gaps),4) if gaps else None,action_p50_s=med(agaps),planner_n=len(planners),planner_overlap_pct=overlap(planners),action_planner_overlap_pct=overlap([e for e in planners if e["turn"] in owner]),observer_overlap_pct=overlap(get("query_text")),planner_prefix_pct=usage(d,26863),observer_prefix_pct=usage(d,26794),first_s=round(starts[0]-planners[0]["start"],4) if starts and planners else None,keep=updates.get("keep",0) if updates else None,stops=len(get("stop_request")) if updates else None,initial=initial[-1]['image'] if initial else None,error=r.get("error"),folder=d.name)
rows=[row for d in sorted(root.glob("*-libero-r*")) if (row:=score(d))]
if rows:
    with (root/"all_attempts.csv").open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    rows=[r for r in rows if not (root/r["folder"]/"excluded.txt").exists()]
if rows:
    with (root/"comparison.csv").open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:print(" ".join(str(v) for v in list(r.values())[:18]))
    print("unique init frames:",len({r["initial"] for r in rows}))
