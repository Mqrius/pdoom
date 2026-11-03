import sys,time,torch,numpy as np
from PIL import Image
from world import Level
from scene import compile_scene,camera_inputs
from shade import textured,BALL
from jit import Fast
wad='wad_in/freedoom-0.13.0/freedoom1.wad'
ml=int(sys.argv[1]); W,H=int(sys.argv[2]),int(sys.argv[3]); ang=float(sys.argv[4]); n=sys.argv[5]; ref=int(sys.argv[6]) if len(sys.argv)>6 else 0
start=(-416,256)
lv=Level(wad,focus=start if ml else None,maxleaves=ml or None)
t=time.time(); c=compile_scene(lv,shade=textured); r=c.reads[0]; r['ball']=BALL; print('compile',round(time.time()-t,1),c.stats(),'tex',len(c.atlas),flush=True)
fx=Fast(c,c.atlas_state.astype(np.float32),BALL)
cam=camera_inputs(start[0],start[1],57,np.deg2rad(ang),W,H)
for i in range(3):
    t=time.time(); im,st=fx.render(cam,W,H); print('jit frame',round(time.time()-t,3),st,flush=True)
Image.fromarray((im.clip(0,1)*255).astype('uint8')).resize((W*3,int(H*3*1.2)),0).save(n)
if ref:
    x=c.embed(**cam); o=c.run_sparse(x,{'atlas':torch.tensor(c.atlas_state)})
    a=o[:,[next(iter(c.outputs[k])) for k in 'rgb']].reshape(H,W,3).numpy()
    print('jit vs sparse: mean',np.abs(a-im).mean(),'px>4/255',(np.abs(a-im).max(-1)>4/255).mean())
