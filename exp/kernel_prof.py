"""GPU kernels by total time over one planned frame (torch.profiler). kernel_prof.py W H K [top]"""
import sys, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af
from engine import Engine
from torch.profiler import profile, ProfilerActivity
top = int(sys.argv[4]) if len(sys.argv) > 4 else 25
c = af.compile_vis(tex=True, control=True); eng = Engine(af.build_attn(c, lazy='cuda')); lay = af.layout(c)
npix = af.HT * af.W; OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')]
P = np.array([-416., 256.]); x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + 41, 0.0); x = x.cuda()
eng.plan(x, list(range(lay['pix'], lay['pix'] + npix)) + [lay['final']], OC)
for _ in range(2): eng(x, OC)
torch.cuda.synchronize()
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    eng(x, OC); torch.cuda.synchronize()
ka = prof.key_averages()
print(ka.table(sort_by='cuda_time_total', row_limit=top, max_name_column_width=60))
tot = sum(e.cuda_time_total for e in ka if e.device_type.name == 'CUDA') if hasattr(ka[0], 'device_type') else None
print('kernel launches', sum(e.count for e in ka if getattr(e, 'device_type', None) is not None and e.device_type.name == 'CUDA'))
