"""Per-episode Planner prefix isolation for API and legacy HTTP SSE."""
import secrets,hashlib,http.client,json,os
from pathlib import Path
salt=secrets.token_hex(32)
def prepare(obj):
    obj['cache_salt']=salt
    count=0
    for msg in obj['messages']:
        parts=msg.get('content')
        if isinstance(parts,list):
            for part in parts:
                if isinstance(part,dict) and part.get('type')=='image_url':
                    part['uuid']=hashlib.sha256((salt+part['image_url']['url']).encode()).hexdigest()
                    count+=1
    with Path(os.environ['TRACE']).with_name('isolation.jsonl').open('a') as f:
        print(json.dumps(dict(key=hashlib.sha256(salt.encode()).hexdigest(),images=count)),file=f)
if os.getenv("RPENT_CONTINUOUS_PLANNER"):
    from rpent.cold_trial import isolate
    isolate()
else:
    original=http.client.HTTPConnection.request
    def request(self,method,url,body=None,headers=None,**kw):
        headers=dict(headers or {})
        if self.port==26793 and method=='POST' and url.endswith('/chat/completions'):
            data=json.loads(body)
            prepare(data)
            body=json.dumps(data).encode()
            headers={k:v for k,v in headers.items() if k.lower()!='content-length'}
        return original(self,method,url,body,headers,**kw)
    http.client.HTTPConnection.request=request
