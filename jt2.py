import sys,time,torch,numpy as np
from PIL import Image
from world import Level
from scene import compile_scene,camera_inputs,SC
from shade import textured,BALL
from jit import Fast
wad='wad_in/freedoom-0.13.0/freedoom1.wad'
W,H,x,y,z,ang=int(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),float(sys.argv[5]),float(sys.argv[6]); n=sys.argv[7]
lv=Level(wad)
t=time.time(); c=compile_scene(lv,shade=textured,control=True)
for r in c.reads: r['ball']=BALL
print('compile',round(time.time()-t,1),c.stats(),'tex',len(c.atlas),'sprites',c.n_sprites,'reads',[(r['name'],r['layer']) for r in c.reads],flush=True)
fx=Fast(c,c.states,BALL)
cam=camera_inputs(x,y,z,np.deg2rad(ang),W,H); cam.update(fwd=0.,turn=0.,tabs=0.)
names=list(c.outputs)
t=time.time(); im,st=fx.render(cam,W,H); print('frame',round(time.time()-t,2),st,flush=True)
t=time.time(); im,st=fx.render(cam,W,H); print('frame',round(time.time()-t,2),flush=True)
Image.fromarray((im[...,[names.index(k) for k in 'rgb']].clip(0,1)*255).astype('uint8')).resize((W*3,int(H*3*1.2)),0).save(n)
