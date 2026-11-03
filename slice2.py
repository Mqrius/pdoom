import sys,time,torch,numpy as np
from PIL import Image
from world import Level
from scene import compile_scene, camera_inputs
from stock import build, forward
from refcheck import trace
wad='wad_in/freedoom-0.13.0/freedoom1.wad'
ml=int(sys.argv[1]); W,H=int(sys.argv[2]),int(sys.argv[3]); dense=int(sys.argv[4]); angd=float(sys.argv[5]) if len(sys.argv)>5 else 0
start=(-416,256)
lv=Level(wad,focus=start if ml else None,maxleaves=ml or None); print('leaves',len(lv.leaves),'walls',sum(len(l['walls']) for l in lv.leaves))
t=time.time(); c=compile_scene(lv); print('compile',round(time.time()-t,2), c.stats())
z=16+41; cam=camera_inputs(start[0],start[1],z,np.deg2rad(angd),W,H)
x=c.embed(**cam)
t=time.time(); o=c.run_sparse(x); print('sparse frame s',round(time.time()-t,3))
ch=[next(iter(c.outputs[k])) for k in 'rgb']
rgb=o[:,ch].reshape(H,W,3).numpy()
if dense:
    t=time.time(); m=build(c); print('build',round(time.time()-t,1),'params M',sum(p.numel() for p in m.parameters())/1e6)
    t=time.time(); o2=forward(m,x); print('STOCK frame s',round(time.time()-t,2))
    rgb2=o2[:,ch].reshape(H,W,3).numpy()
    print('stock vs sparse max abs diff',np.abs(rgb-rgb2).max())
    rgb=rgb2
# reference: which surface does each pixel show?
idx,_=trace(c,cam,W,H)
sid=np.stack([ (o[:,next(iter(s['c']))]>0.5).numpy() for s in c.surfaces],1) if False else None
pal=np.zeros((len(c.surfaces)+1,3))
for i,s in enumerate(c.surfaces):
    for j in range(3):
        pass
# surface colours from the output weights: rebuild the same flat colours
from scene import flat_shade
ref=np.zeros((W*H,3))
cols=np.stack([[c.outputs_raw[k].get(next(iter(s['c'])),0.0) for k in 'rgb'] for s in c.surfaces])
ok=idx>=0; ref[ok]=cols[idx[ok]]
ref=ref.reshape(H,W,3)
diff=np.abs(ref-rgb).max(-1)
print('pixels differing from reference: %.3f%%'%(100*(diff>0.02).mean()))
big=lambda a,n:Image.fromarray((a.clip(0,1)*255).astype('uint8')).resize((W*4,int(H*4*1.2)),0).save(n)
big(rgb,'w_%d.png'%ml); big(ref,'r_%d.png'%ml); big((diff>0.02)[...,None].repeat(3,-1)*1.0,'d_%d.png'%ml)
