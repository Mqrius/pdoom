import sys,time,torch,numpy as np
from PIL import Image
from world import Level
from scene import compile_scene,camera_inputs,SC
from shade import textured,BALL
from stock import build_tex,forward_tex
from jit import Fast
wad='wad_in/freedoom-0.13.0/freedoom1.wad'
ml,W,H=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]); start=(-416,256)
lv=Level(wad,focus=start,maxleaves=ml)
c=compile_scene(lv,shade=textured,control=True)
for r in c.reads: r['ball']=BALL
print(c.stats(),'tex',len(c.atlas),'sprites',c.n_sprites,flush=True)
cam=camera_inputs(start[0],start[1],41,0.0,W,H); cam.update(fwd=1.,turn=1.,tabs=1.)
x=c.embed(**cam)
fx=Fast(c,c.states,BALL); names=list(c.outputs); ch=[next(iter(c.outputs[k])) for k in names]
t=time.time(); ji,_=fx.render(cam,W,H); t=time.time(); ji,_=fx.render(cam,W,H); print('jit s',round(time.time()-t,3),flush=True)
t=time.time(); m,st=build_tex(c); P=sum(p.numel() for p in m.parameters()); nz=sum((p!=0).sum().item() for p in m.parameters()); print('built',round(time.time()-t,1),'params',P,'GB',round(P*4/1e9,2),'nonzero',nz,flush=True)
t=time.time(); o=forward_tex(m,x,st); print('STOCK s',round(time.time()-t,1),flush=True)
print(type(m).__module__,type(m).__name__)
a=o[:,ch].reshape(H,W,-1).numpy()
rgb=[names.index(k) for k in 'rgb']
dif=np.abs(a[...,rgb]-ji[...,rgb]).max(-1)
print('stock vs jit: mean',float(np.abs(a[...,rgb]-ji[...,rgb]).mean()),'px>8/255 %.2f%%'%(100*(dif>8/255).mean()))
for k in names:
    if k not in 'rgb': print(k,float(a[0,0,names.index(k)])*(SC if k in('nx','ny','ne') else 1),float(ji[0,0,names.index(k)])*(SC if k in('nx','ny','ne') else 1))
Image.fromarray((a[...,rgb].clip(0,1)*255).astype('uint8')).resize((W*6,int(H*6*1.2)),0).save('stock_full.png')
print('DONE')
