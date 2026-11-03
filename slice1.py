import sys,time,torch,numpy as np
from PIL import Image
from world import Level
from scene import compile_scene, camera_inputs
W=sys.argv[1] if len(sys.argv)>1 else None
wad='wad_in/freedoom-0.13.0/freedoom1.wad'
ml=int(sys.argv[1]); W,H=int(sys.argv[2]),int(sys.argv[3])
start=(-416,256)
t=time.time(); lv=Level(wad,focus=start if ml else None,maxleaves=ml or None); print('leaves',len(lv.leaves),'nodes',len(lv.tree),'walls',sum(len(l['walls']) for l in lv.leaves),time.time()-t)
t=time.time(); c=compile_scene(lv); print('compile',time.time()-t, c.stats())
sec=[l['sec'] for l in lv.leaves][0]
z=sec['f']+41; print('floor guess',sec['f'])
ang=np.deg2rad(0)
x=c.embed(**camera_inputs(start[0],start[1],z,ang,W,H)); print(x.shape)
t=time.time()
with torch.no_grad(): o=c.run_sparse(x)
print('frame s',time.time()-t,'mem GB',x.numel()*4/1e9)
rgb=torch.stack([o[:,c.outputs[k].__iter__().__next__()] for k in 'rgb'],1).reshape(H,W,3).numpy()
print('range',rgb.min(),rgb.max(),'nonblack',(rgb.sum(-1)>.01).mean())
Image.fromarray((rgb.clip(0,1)*255).astype('uint8')).resize((W*4,int(H*4*1.2)),0).save('slice1.png')
