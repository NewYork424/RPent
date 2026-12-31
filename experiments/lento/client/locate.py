import base64,json,http.client,time,io
from PIL import Image
def locate(rgb,label,hint=None,side=512,scale=1000):
 t=time.monotonic()
 im=Image.fromarray(rgb);buf=io.BytesIO();im.save(buf,format='BMP')
 url='data:image/bmp;base64,'+base64.b64encode(buf.getvalue()).decode()
 if hint is not None:
  u,v=[round(a*1000/b) for a,b in zip(hint,im.size)]
  label+=f" (previous projection [x,y]=[{u},{v}] in 0-999 coordinates from top left; verify against the current image and correct if needed)"
 body=dict(method='grounder.ground',kwargs=dict(image=url,query=label,mode='manipulation'))
 while True:
  c=http.client.HTTPConnection('127.0.0.1',28434,timeout=15)
  try:
   c.request('POST','/',json.dumps(body),{'Content-Type':'application/json'})
   r=c.getresponse();data=r.read()
   if r.status==200:break
   if r.status!=200:raise ValueError(data[:320])
   print('service waiting',data[:200],flush=True)
  except (OSError,http.client.HTTPException):
   raise
  finally:c.close()

 result=json.loads(data)['result'];xy=None
 points=[list(map(round,p)) for p in result['points_xy'] if len(p)==2 and all(0<=round(i)<n for i,n in zip(p,im.size))]
 if points:xy=points[0] if hint is None else min(points,key=lambda p:sum((x-y)**2 for x,y in zip(p,hint)))
 return dict(xy=xy,raw=result,ms=1000*(time.monotonic()-t))
