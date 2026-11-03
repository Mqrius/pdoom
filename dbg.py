import numpy as np,torch
from world import Level
from scene import compile_scene,camera_inputs
from refcheck import trace
lv=Level('wad_in/freedoom-0.13.0/freedoom1.wad'); c=compile_scene(lv)
W,H=80,50; cam=camera_inputs(-416,256,57,np.deg2rad(90),W,H)
i=25*80+45
for k in('u','v'): cam[k]=cam[k][i:i+3]
x=c.embed(**cam)
# run keeping raw x
g=c.rms_ref
import torch.nn.functional as F
def run(x):
    for L in range(1,c.L+1):
        if L in c.mats:
            G,U,D=c.mats[L]; xn=(x*torch.rsqrt(x.pow(2).mean(-1,keepdim=True)+1e-6)*g).T
            x=x+(D@(F.silu((G@xn).T)*(U@xn).T).T).T
    return x
y=run(x); 
idx,t=trace(c,cam,W,H); print('ref idx',idx,t)
for p in range(1):
    on=[(j,s['kind'],s['leaf'],round(float(y[p,next(iter(s['c']))]),3),round(float(y[p,next(iter(s['hit']))]),3)) for j,s in enumerate(c.surfaces) if abs(y[p,next(iter(s['c']))])>.01 or abs(y[p,next(iter(s['hit']))])>.01]
    print('on',on)
    r=c.surfaces[idx[p]]; print('ref surf',r['kind'],r['leaf'],r.get('w',{}).get('tex'),r.get('h'),'hit',float(y[p,next(iter(r['hit']))]),'c',float(y[p,next(iter(r['c']))]))
    for o in on[:6]:
        s=c.surfaces[o[0]]; print(o,s.get('w',{}).get('tex'),s.get('h'),s.get('w',{}).get('light'),s.get('sec',{}).get('ft'),s.get('sec',{}).get('ct'),s.get('sec',{}).get('light'),len(s.get('poly',[])))
