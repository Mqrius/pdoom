"""Scripted play: the weights render the frame and compute the next camera. The host only copies vectors."""
import sys,time,numpy as np
from PIL import Image
from world import Level
from scene import compile_scene,camera_inputs,SC
from shade import textured,BALL
from jit import Fast
wad='wad_in/freedoom-0.13.0/freedoom1.wad'
W,H=int(sys.argv[1]),int(sys.argv[2]); out=sys.argv[3]
lv=Level(wad)
c=compile_scene(lv,shade=textured,control=True); 
for r in c.reads: r['ball']=BALL
print(c.stats(),flush=True)
fx=Fast(c,c.states,BALL)
names=list(c.outputs)
state=dict(px=-416/SC,py=256/SC,e=41/SC,ca=1.0,sa=0.0)
script=[('f',30),('l',7),('f',10),('r',12),('f',12),('l',8),('f',10)]
frames=[];log=[]
t0=time.time()
for act,n in script:
    for _ in range(n):
        inp=camera_inputs(0,0,0,0,W,H)
        inp.update(state); inp['fwd']=1.0 if act=='f' else 0.0; inp['turn']=-1.0 if act=='r' else (1.0 if act=='l' else 0.0); inp['tabs']=abs(inp['turn'])
        im,st=fx.render(inp,W,H)
        i0=im[0,0]; v=dict(zip(names,i0))
        frames.append(Image.fromarray((im[...,[names.index(k) for k in 'rgb']].clip(0,1)*255).astype('uint8')).resize((W*2,int(H*2*1.2)),0))
        state=dict(px=float(v['nx']),py=float(v['ny']),e=float(v['ne']),ca=float(v['nca']),sa=float(v['nsa']))
        log.append((round(state['px']*SC,1),round(state['py']*SC,1),round(state['e']*SC,1),round(float(np.hypot(state['ca'],state['sa'])),5)))
        if len(frames)%10==1: print(len(frames),round(time.time()-t0,1),log[-1],flush=True)
frames[0].save(out,save_all=True,append_images=frames[1:],duration=70,loop=0)
import json;json.dump(log,open('play_log.json','w'))
W2,H2=frames[0].size;pick=[frames[int(i*(len(frames)-1)/7)] for i in range(8)];m=Image.new('RGB',(W2*4,H2*2))
for i,f in enumerate(pick): m.paste(f,(W2*(i%4),H2*(i//4)))
m.save('montage.png')
frames[-1].save(out.replace('.gif','_last.png'))
print('done',len(frames),'frames',round((time.time()-t0)/len(frames),2),'s/frame',log[-1])
