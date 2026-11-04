"""Where the GPU time goes once frames replay as graphs: each layer's graph timed on its own, with what the layer
holds (heads: open queries x visible keys, MLP units). graph_prof.py W H K [top]"""
import sys, time, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af
from engine import Engine
top = int(sys.argv[4]) if len(sys.argv) > 4 else 20
c = af.compile_vis(tex=True, control=True); eng = Engine(af.build_attn(c, lazy='cuda')); lay = af.layout(c)
npix = af.HT * af.W; OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')]
P = np.array([-416., 256.]); x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + 41, 0.0); x = x.cuda()
eng.plan(x, list(range(lay['pix'], lay['pix'] + npix)) + [lay['final']], OC, prefix=lay['sec']); eng.capture(x); print('prefix:', eng.prefix_info)
for k_, v_ in sorted(eng.lookups.items()): print('lookup', k_, v_)
for _ in range(2): eng(x, OC)
T = np.zeros(len(eng._graph))
for _ in range(5):
    for li, g in enumerate(eng._graph):
        torch.cuda.synchronize(); t = time.perf_counter(); g.replay(); torch.cuda.synchronize(); T[li] += time.perf_counter() - t
T /= 5
print(f'sum {1000 * T.sum():.0f} ms over {len(T)} layers')
for li in np.argsort(-T)[:top]:
    L = eng.layers[li]; hs = []
    if L['kind'] == 'attn':
        for h in range(len(L['heads'])):
            op, last, cand, vi, inv_ = eng.roles[(li, h)][:5]
            hs.append(f"{len(op)}x{0 if vi is None else len(vi)}{'+inv' if inv_ else ''}")
    units = sum(len(p[li][0].rows) * (len(sel) if not isinstance(sel, slice) else sel.stop - sel.start)
                for sel, p in eng.groups if li in p)
    print(f'  layer {li:2d} {1000 * T[li]:6.1f} ms  heads {hs}  mlp token-units {units / 1e6:.1f}M')
