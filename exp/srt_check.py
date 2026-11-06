"""The bucket binary search vs the full bucket scan, head by head on a real frame (exactness check for
engine.FusedHead._sort_buckets): per sorted head, the residual rows its queries write, with and without the search.
srt_check.py W H K   -> DONE"""
import sys, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af
c = af.compile_vis(tex=True, control=True); lay = af.layout(c); npix = af.HT * af.W
P = np.array([-416., 256.]); x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + 41, 0.0); x = x.cuda()
fb = af.Feedback(c, x, 4)
OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')] + fb.OC
eng = af.planned(c, x, [(list(range(lay['pix'], lay['pix'] + npix)), OC[:4])] + fb.plan_outs())
xs, ss = eng.start(x)
for li in range(len(eng.layers)):
    L = eng.layers[li]
    if L['kind'] == 'attn':
        sc = eng._scale(ss)
        for h in range(len(L['heads'])):
            f = eng._fhead.get((li, h))
            if f is None or not f.srt[0]: continue
            outs = []
            for on in (True, False):
                x2 = xs.clone(); keep = f.srt
                if not on: f.srt = (0,) + tuple(f.srt[1:])
                f.prep(x2, sc); f(x2); f.srt = keep
                outs.append(x2[f.tok.long()][:, f.o[1].long()].clone()); del x2
            d = (outs[0] - outs[1]).abs().max(1).values
            bad = (d > 0).nonzero(as_tuple=True)[0]
            print(f'layer {li} head {h}: {len(f.tok)} queries, {len(bad)} differ (max {float(d.max()):.3g})', flush=True)
            torch.cuda.empty_cache()
    eng.layer(xs, ss, li)
print('DONE')
