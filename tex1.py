import sys,time,torch,numpy as np
from PIL import Image
from world import Level
from scene import compile_scene, camera_inputs
from shade import textured, BALL
wad='wad_in/freedoom-0.13.0/freedoom1.wad'
ml=int(sys.argv[1]); W,H=int(sys.argv[2]),int(sys.argv[3]); angd=float(sys.argv[4]); out=sys.argv[5]
start=(-416,256)
lv=Level(wad,focus=start if ml else None,maxleaves=ml or None)
t=time.time(); c=compile_scene(lv,shade=textured)
r=c.reads[0]; r['ball']=BALL
print('compile',round(time.time()-t,1),c.stats(),'textures',len(c.atlas),'read layer',r['layer'])
x=c.embed(**camera_inputs(start[0],start[1],57,np.deg2rad(angd),W,H))
st=torch.tensor(c.atlas_state)
t=time.time(); o=c.run_sparse(x,{'atlas':st}); print('sparse frame s',round(time.time()-t,2))
rgb=o[:,[next(iter(c.outputs[k])) for k in 'rgb']].reshape(H,W,3).numpy()
print('range',rgb.min(),rgb.max())
Image.fromarray((rgb.clip(0,1)*255).astype('uint8')).resize((W*3,int(H*3*1.2)),0).save(out)

ev=lambda e,i: float(sum(o[i,k]*v for k,v in e.items()))
for row,cl in ((50,80),(90,80),(20,30),(60,120)):
    i=row*W+cl; print(row,cl,{k:round(ev(e,i),4) for k,e in c.dbg.items()})

i=90*W+80
print('ov',[round(ev(e,i),3) for e in c.ov if abs(ev(e,i))>.01],[j for j,e in enumerate(c.ov) if abs(ev(e,i))>.01])
print('ou',[round(ev(e,i),3) for e in c.ou if abs(ev(e,i))>.01],[j for j,e in enumerate(c.ou) if abs(ev(e,i))>.01])
print('q',[j for j,e in enumerate(c.qq) if abs(ev(e,i))>.01])
print('col',[round(ev(e,i),3) for e in c.col][:12], max(ev(e,i) for e in c.col))
