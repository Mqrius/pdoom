import sys,time,torch,numpy as np
from PIL import Image
from world import Level
from scene import compile_scene,camera_inputs
from shade import textured,BALL
from stock import build_tex,forward_tex
wad='wad_in/freedoom-0.13.0/freedoom1.wad'
W,H=int(sys.argv[1]),int(sys.argv[2])
start=(-416,256)
lv=Level(wad,focus=start,maxleaves=60)
c=compile_scene(lv,shade=textured); r=c.reads[0]; r['ball']=BALL; print(c.stats(),flush=True)
x=c.embed(**camera_inputs(start[0],start[1],57,0.0,W,H))
o=c.run_sparse(x,{'atlas':torch.tensor(c.atlas_state)})
t=time.time(); m,st=build_tex(c); P=sum(p.numel() for p in m.parameters()); print('built',round(time.time()-t,1),'params',P,'GB',P*4/1e9,flush=True)
nz=sum((p!=0).sum().item() for p in m.parameters()); print('nonzero',nz,flush=True)
t=time.time(); o2=forward_tex(m,x,st,r['layer']); print('STOCK frame s',round(time.time()-t,1),flush=True)
ch=[next(iter(c.outputs[k])) for k in 'rgb']
a=o[:,ch].reshape(H,W,3).numpy(); b=o2[:,ch].reshape(H,W,3).numpy()
print('stock vs sparse: max diff',np.abs(a-b).max(),'mean',np.abs(a-b).mean(),'pixels off by >2/255',(np.abs(a-b).max(-1)>2/255).mean())
Image.fromarray((b.clip(0,1)*255).astype('uint8')).resize((W*6,int(H*6*1.2)),0).save('stock_tex.png')
print('DONE')
