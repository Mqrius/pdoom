import numpy as np,json
from PIL import Image
from world import Level
from scene import compile_scene,camera_inputs,SC
from shade import textured,BALL
from jit import Fast
from refcheck import trace
lv=Level('wad_in/freedoom-0.13.0/freedoom1.wad')
c=compile_scene(lv,shade=textured,control=True)
for r in c.reads: r['ball']=BALL
print(c.stats(),'sprites',c.n_sprites,flush=True)
fx=Fast(c,c.states,BALL); names=list(c.outputs); rgb=[names.index(k) for k in 'rgb']
log=json.load(open('play_log.json'))
def shot(i,th,n,W=320,H=200):
    x,y,e,_=log[i]
    cam=camera_inputs(0,0,0,0,W,H); cam.update(px=x/SC,py=y/SC,e=e/SC,ca=np.cos(th),sa=np.sin(th),fwd=0.,turn=0.,tabs=0.)
    im,st=fx.render(cam,W,H); Image.fromarray((im[...,rgb].clip(0,1)*255).astype('uint8')).resize((W*3,int(H*3*1.2)),0).save(n)
    return cam,im,st
# heading along the script: 30 forward, 7 left, 10 forward, 12 right ...
th=np.deg2rad(7*(7-12+8))
cam,im,st=shot(len(log)-1,th,'final.png'); print(st,flush=True)
th2=np.deg2rad(7*(7-12))
cam,im,st=shot(68,th2,'mid.png')
W,H=320,200
idx,t=trace(c,cam,W,H)
g=im[...,rgb].sum(-1).reshape(-1)
dark=np.where((g<0.03)&(cam['v']>-0.42)&(idx>=0))[0]; print('dark px',len(dark))
from collections import Counter
cnt=Counter()
for i in dark:
    s=c.surfaces[idx[i]]; cnt[(s['kind'],s.get('w',{}).get('tex') or s['sec']['ft'],s.get('w',{}).get('light') or s['sec']['light'])]+=1
print(cnt.most_common(6))
