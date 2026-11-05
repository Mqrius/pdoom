"""MLP work per layer by token kind (tokens x units of each planned group), for the first layers or chosen ones.
layer_work.py W H K [L0-L1]   -> DONE"""
import sys, bisect, collections, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af
r = sys.argv[4] if len(sys.argv) > 4 else '0-12'; L0, L1 = map(int, r.split('-'))
c = af.compile_vis(tex=True, control=True); lay = af.layout(c); npix = af.HT * af.W
P = np.array([-416., 256.]); x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + 41, 0.0); x = x.cuda()
fb = af.Feedback(c, x, 4)
OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')] + fb.OC
eng = af.planned(c, x, [(list(range(lay['pix'], lay['pix'] + npix)), OC[:4])] + fb.plan_outs())
groups = sorted((v - (eng.P if '-P' in sys.argv else 0), k) for k, v in lay.items() if isinstance(v, int) and k not in ('n', 'N', 'P'))
starts = [g[0] for g in groups]
def kind(t): return groups[max(0, bisect.bisect_right(starts, int(t)) - 1)][1]
for li in range(L0, L1 + 1):
    w = collections.Counter()
    for sel, plans in eng.groups:
        if li not in plans: continue
        t = torch.arange(sel.start, sel.stop) if isinstance(sel, slice) else sel.cpu()
        nu = len(plans[li][2].c.unique()) if hasattr(plans[li][2], 'c') else 0
        for k_, n_ in collections.Counter(kind(v) for v in t[::max(1, len(t) // 200)].tolist()).items():
            w[k_] += nu * len(t) * n_ / len(t[::max(1, len(t) // 200)])
    tot = sum(w.values())
    print(f'layer {li}: {tot / 1e6:.1f}M token-units: ' + ', '.join(f'{k} {v / 1e6:.1f}M' for k, v in w.most_common(5)))
print('DONE')
