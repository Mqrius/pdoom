"""Where the pixel tokens' MLP work comes from: the planned pixel group's units, by the source line that made them,
and per layer. pixel_units.py W H K [top]"""
import sys, collections, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af
from engine import Engine
top = int(sys.argv[4]) if len(sys.argv) > 4 else 20
c = af.compile_vis(tex=True, control=True); eng = af.engine(c); lay = af.layout(c)
npix = af.HT * af.W; OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')]
P = np.array([-416., 256.]); x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + 41, 0.0); x = x.cuda()
eng.plan(x, list(range(lay['pix'], lay['pix'] + npix)), OC)
p0 = lay['pix'] + npix // 2                                 # a pixel token: its group
sel, plans = next((s_, p_) for s_, p_ in eng.groups if (s_.start <= p0 < s_.stop if isinstance(s_, slice) else bool((s_ == p0).any())))
n = (sel.stop - sel.start) if isinstance(sel, slice) else len(sel)
by_site, by_layer = collections.Counter(), collections.Counter()
for li, (gp, up, dn) in plans.items():
    us = c.units[li + 1]
    for u in gp.rows.tolist():
        out = next(iter(us[u][2]))
        kind, where = c.op.get(out, ('?', ''))
        site = where.split(' < ')[0] if where else kind
        by_site[site] += 1; by_layer[li] += 1
tot = sum(by_site.values())
print(f'pixel group: {n} tokens, {tot} units per token over {len(by_layer)} layers')
for site, k in by_site.most_common(top): print(f'  {k:5d}  {100 * k / tot:4.1f}%  {site}')
print('per layer:', sorted(by_layer.items()))
