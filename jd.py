import numpy as np,torch
from world import Level
from scene import compile_scene,camera_inputs
from shade import textured,BALL
from jit import Fast
lv=Level('wad_in/freedoom-0.13.0/freedoom1.wad',focus=(-416,256),maxleaves=60)
c=compile_scene(lv,shade=textured);c.reads[0]['ball']=BALL
W,H=160,100; cam=camera_inputs(-416,256,57,0.,W,H)
fx=Fast(c,c.atlas_state.astype(np.float32),BALL)
x=c.embed(**cam); o=c.run_sparse(x,{'atlas':torch.tensor(c.atlas_state)})

A,n,fr,st=c.frs[1]

items=[('a%d'%ch,ch) for ch in list(A)[:10]]
gk=c.units
# find clamp units that feed the 60th comb step
st60=list(n)[60]
L=c.level[st60]
for m,(g,u,o_) in enumerate(c.units[L]):
    if st60 in o_ and o_[st60]>0:
        print('step gate',dict(list(g.items())[:4]));cl=[k for k in g if k!=0][0]; break
items+=[('st',st60),('clamp',cl)]
print('clamp level',c.level[cl],'kind',[c.kinds.get((c.level[cl],m)) for m,(g,u,o_) in enumerate(c.units[c.level[cl]]) if cl in o_][:2])
for m,(g,u,o_) in enumerate(c.units[c.level[cl]]):
    if cl in o_: print('clamp unit',dict(g),dict(u),o_)
fx.outs=np.array([ch for _,ch in items],np.int32)
im,st_=fx.render(cam,W,H)
i=90*W+80
print('A',dict(A))
for j,(k,ch) in enumerate(items): print(k,ch,round(float(o[i,ch]),5),round(float(im[90,80,j]),5))
for tile in (1000,16):
    im,st_=fx.render(cam,W,H,tile=tile); print('tile',tile,'clamp',im[90,80,-1],'step',im[90,80,-2],st_)
import jit
f=fx.f
lo=np.zeros(c.H);hi=np.zeros(c.H);lo[0]=hi[0]=5e4
for k,ch in c.inputs.items():
    v=np.array(cam[k]);lo[ch]=v.min();hi[ch]=v.max()
cb=np.zeros(c.H)
for L in range(c.L):
    us=np.arange(f['lay'][L],f['lay'][L+1],dtype=np.int32)
    if len(us)==0: continue
    a=jit.spec(us,f['gp'],f['gi'],f['gv'],f['up'],f['ui'],f['uv'],f['op'],f['oi'],f['ov'],f['kind'],lo,hi,cb)
    print('L',L+1,'alive',len(a),'nan',int(np.isnan(lo).sum()+np.isnan(hi).sum()),'maxabs',float(np.nanmax(np.abs(np.r_[lo[1:],hi[1:]]))),'A iv',sum(v*lo[k] for k,v in A.items() if v>0)+sum(v*hi[k] for k,v in A.items() if v<0),sum(v*hi[k] for k,v in A.items() if v>0)+sum(v*lo[k] for k,v in A.items() if v<0))
