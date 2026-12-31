"""Observe partial arguments. Only the validated final tool call can alter the queue."""
import ast,json,re,time
registry=None
rules="""
Use one directive only. KEEP alone means no change, never put actions after KEEP.
Ordinary Python replaces the entire unstarted tail. INTERRUPT stops the active motion. If idle, propose a justified action.
After a failed grasp or blocked motion inspect fresh evidence and change approach before retrying.
"""
def directive(code):
    if not isinstance(code,str):return 'invalid'
    lines=code.strip().splitlines()
    tags=[(i,m[1]) for i,line in enumerate(lines)
          if (m:=re.match(r'^\s*(?:#\s*)?(KEEP|CLEAR|APPEND|INTERRUPT|CONFIRM|REPLACE)\b',line,re.I))]
    if not tags:return 'replace'
    i,tag=tags[0]
    if i or len(tags)!=1:return 'invalid'
    tag=tag.lower()
    head=lines[0].strip()
    tail='\n'.join(lines[1:]).strip()
    if tag=='keep':
        return 'keep' if re.fullmatch(r'(?:#\s*)?KEEP',head,re.I) and tail in ('','pass') else 'invalid'
    if tag=='interrupt':return tag if head in ('# INTERRUPT moved','# INTERRUPT lost','# INTERRUPT blocked') else 'invalid'
    if head!='# '+tag.upper():return 'invalid'
    if tag=='confirm' and tail:return 'invalid'
    if tag=='clear' and tail not in ('','pass'):return 'invalid'
    return tag

from v6 import directive

def partial(args):
    if isinstance(args,dict):return args.get('code','')
    if not isinstance(args,str):return ''
    m=re.search(r'"code"\s*:\s*"',args)
    if not m:return ''
    raw=args[m.end()-1:]
    for end in ('','"'):
        try:return json.JSONDecoder().raw_decode(raw+end)[0]
        except ValueError:pass
    return ''

def early(code):
    # Only prefetch literal, fully delimited arguments, never evaluate generated Python.
    for m in re.finditer(r'robo\.(?:ground|move_pose)\s*\([^()]{0,1000}?[)}]',code):
        text=m[0]
        if text.endswith('}'):text+=')'
        from multivision import mentions
        yield from mentions(text,actions_only=True)
async def stream_request(model,messages,settings,params,turn):
    reg=registry
    start=time.monotonic()
    seen=set()
    first=None
    async with model.request_stream(messages,settings,params) as st:
        async for event in st:
            for part in st.get().parts:
                if getattr(part,'tool_name',None)!='python':continue
                code=partial(part.args)
                if not isinstance(code,str):continue
                __import__("v6").partial(turn,code)
                if first is None and (('\n' in code and code.strip()) or
                    (code.strip() in ('KEEP','# KEEP') and (isinstance(part.args,dict) or part.args.rstrip().endswith('"') or part.args.rstrip().endswith('}')))):
                    first=time.monotonic()
                    reg.log('header',None,turn=turn,label=directive(code.strip().splitlines()[0]),elapsed=first-start)
                if not code.endswith((')', '}', '\n')) and not any(c in code for c in ')}'):continue
                for q,c in early(code):
                    if (q,c) not in seen:
                        seen.add((q,c))
                        reg.register(q,c)
                        reg.log('prefetch',None,turn=turn,elapsed=time.monotonic()-start)
        result=st.get()
    reg.log('drained',None,turn=turn,lead_s=time.monotonic()-first if first else None)
    return result
