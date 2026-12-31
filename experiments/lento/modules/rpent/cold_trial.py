"""Per-episode vLLM cache isolation for the dedicated measurement worker."""
import hashlib
import secrets
from functools import wraps

def isolate():
    from openai.resources.chat.completions import Completions, AsyncCompletions
    from rpent.experiment_metrics import log
    salt = secrets.token_hex(32)
    digest=hashlib.sha256(salt.encode()).hexdigest()
    log("isolation", key=digest)
    def prepare(kwargs):
        extra=dict(kwargs.get("extra_body") or {})
        extra["cache_salt"]=salt
        kwargs["extra_body"]=extra
        messages=[]
        count=0
        for msg in kwargs["messages"]:
            content=msg.get("content")
            if isinstance(content,list):
                parts=[]
                for part in content:
                    if isinstance(part,dict) and part.get("type")=="image_url":
                        url=part["image_url"]["url"]
                        if not url.startswith("data:"):
                            raise ValueError("Experiment requires inline image data")
                        part=dict(part,uuid=hashlib.sha256((salt+url).encode()).hexdigest())
                        count+=1
                    parts.append(part)
                msg=dict(msg,content=parts)
            messages.append(msg)
        kwargs["messages"]=messages
        log("isolated_request", key=digest, images=count)
    old=Completions.create
    aold=AsyncCompletions.create
    @wraps(old)
    def create(self,*args,**kwargs):
        prepare(kwargs)
        return old(self,*args,**kwargs)
    @wraps(aold)
    async def acreate(self,*args,**kwargs):
        prepare(kwargs)
        return await aold(self,*args,**kwargs)
    Completions.create=create
    AsyncCompletions.create=acreate

if __name__=="__main__":
    from rpent.experiment_metrics import worker
    isolate()
    raise SystemExit(worker())
