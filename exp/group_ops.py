"""Which compiler ops the planned MLP units of one token kind come from, per layer (by the op's place in our code).
group_ops.py W H K kind L0-L1   (kind: a layout block, e.g. pix, cols, mpair)   -> DONE"""
import sys, collections, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af
kind, (L0, L1) = sys.argv[4], map(int, sys.argv[5].split('-'))
c = af.compile_vis(tex=True, control=True); lay = af.layout(c); npix = af.HT * af.W
P = np.array([-416., 256.]); x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + 41, 0.0); x = x.cuda()
fb = af.Feedback(c, x, 4)
OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')] + fb.OC
eng = af.planned(c, x, [(list(range(lay['pix'], lay['pix'] + npix)), OC[:4])] + fb.plan_outs())
t0 = lay[kind]
for li in range(L0, L1 + 1):
    cnt = collections.Counter(); ntok = 0
    for sel, plans in eng.groups:
        if li not in plans: continue
        st = sel.start if isinstance(sel, slice) else int(sel[0])
        if not (t0 <= st < t0 + 10): continue                  # the group holding this block's first tokens
        n = (sel.stop - sel.start) if isinstance(sel, slice) else len(sel); ntok = max(ntok, n)
        us = c.units.get(li + 1, [])
        for u in plans[li][2].c.unique().tolist():
            if u >= len(us): continue
            out = next(iter(us[u][2])); w = c.op.get(out, ('?', ''))[1].split(' < ')
            cnt[' < '.join(w[:2])[:110]] += n
    print(f'layer {li} ({ntok} tokens): ' + '; '.join(f'{k} x{v // max(ntok, 1)}' for k, v in cnt.most_common(6)))
print('DONE')
