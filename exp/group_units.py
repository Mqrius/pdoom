"""Which token groups run how many MLP units in which layers (play_live's planned engine, from the cache).
group_units.py W H K [imp] [layers...]   (layers: default the 8 busiest)"""
import sys, bisect, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
IMP = 'imp' in sys.argv[1:]; sys.argv = [a for a in sys.argv if a != 'imp']
import attn_full as af
if IMP:
    spr = af.tex_data()[3]; i_ = next(j for j, o in enumerate(spr) if 'mon' in o); S_ = af.lv.m['S']
    spr[i_]['x'], spr[i_]['y'] = -300.0, 256.0; sec_ = af.lv.sector_at(-300.0, 256.0)
    spr[i_]['sec'] = next(j for j, s_ in enumerate(S_) if s_ is sec_)
c = af.compile_vis(tex=True, control=True); lay = af.layout(c); npix = af.HT * af.W
P = np.array([-416., 256.]); x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + 41, 0.0); x = x.cuda()
mrows = torch.nonzero(x[:, c.inputs['ismon']] > 0.5).flatten(); fb = af.Feedback(c, x, 4)
OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')] + fb.OC
eng = af.planned(c, x, [(list(range(lay['pix'], lay['pix'] + npix)), OC[:4])] + fb.plan_outs())
groups = sorted((v, k) for k, v in lay.items() if isinstance(v, int) and k not in ('n', 'N', 'P'))
starts = [g[0] for g in groups]
def kinds(sel):
    rows = range(sel.start, sel.stop) if isinstance(sel, slice) else sel.tolist()
    names = {}
    for r in rows: n_ = groups[max(0, bisect.bisect_right(starts, int(r)) - 1)][1]; names[n_] = names.get(n_, 0) + 1
    return ', '.join(f'{k} {v}' for k, v in sorted(names.items(), key=lambda kv: -kv[1]))
tot = {}
for sel, p in eng.groups:
    n = (sel.stop - sel.start) if isinstance(sel, slice) else len(sel)
    for li in p: tot[li] = tot.get(li, 0) + n * len(p[li][0].rows)
LS = [int(a) for a in sys.argv[4:]] or sorted(tot, key=lambda li: -tot[li])[:8]
for gi, (sel, p) in enumerate(eng.groups):
    n = (sel.stop - sel.start) if isinstance(sel, slice) else len(sel)
    us = {li: len(p[li][0].rows) for li in LS if li in p}
    if not us: continue
    print(f'group {gi}: {n} tokens [{kinds(sel)}]  units ' + ', '.join(f'L{li} {u} ({n * u / 1e6:.1f}M)' for li, u in us.items()))
print('DONE')
# the units a group runs in a layer, by the source line of the value they write (c.op), for one group: GU=gi:li
import os, collections
if os.environ.get('GU'):
    gi, li = (int(v) for v in os.environ['GU'].split(':'))
    sel, p = eng.groups[gi]; rows = p[li][0].rows.tolist()
    us = c.units[li + 1]; cnt = collections.Counter()
    for r in rows:
        if r < len(us):
            for ch in us[r][2]: cnt[c.op.get(ch, ('?', '?'))[1].split(' < ')[0]] += 1
    for site, n in cnt.most_common(15): print(f'  {n:5d}  {site}')
    print('DONE2')
