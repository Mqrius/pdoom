"""The most per-token routing could skip (exact): per token kind, the share of planned (token, unit) pairs whose gate
or up input is exactly 0 on a real frame (such a unit adds exactly 0), per layer and in all.
zero_units.py W H K kind   -> DONE"""
import sys, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af
kind = sys.argv[4]
c = af.compile_vis(tex=True, control=True); lay = af.layout(c); npix = af.HT * af.W
P = np.array([-416., 256.]); x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + 41, 0.0); x = x.cuda()
fb = af.Feedback(c, x, 4)
OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')] + fb.OC
eng = af.planned(c, x, [(list(range(lay['pix'], lay['pix'] + npix)), OC[:4])] + fb.plan_outs()); eng.capture(x)
xs, ss = eng.start(x)
t0, t1 = lay[kind], lay[kind] + {'pix': npix}.get(kind, 2000)
tot = zer = 0
for li in range(len(eng.layers)):
    sc = eng._scale(ss)
    if eng.layers[li]['kind'] == 'attn': eng._attn(xs, ss, eng.layers[li], li)      # heads first, as layer() does
    for sel, plans in eng.groups:
        if li not in plans: continue
        t = torch.arange(sel.start, sel.stop, device=xs.device) if isinstance(sel, slice) else sel
        t = t[(t >= t0) & (t < t1)]
        if len(t) == 0: continue
        gp, up, dn = plans[li]
        g = gp(xs, sc, t, compact=True); u = up(xs, sc, t, compact=True)
        z = (g == 0) | (u == 0)
        n_, z_ = z.numel(), int(z.sum()); tot += n_; zer += z_
        if n_ > 1e6: print(f'layer {li}: {len(t)} tokens x {z.shape[1]} units, exactly-zero {100 * z_ / n_:.0f}%', flush=True)
    sc = eng._scale(ss)
    if eng._fmlp is not None and li in eng._fmlp: eng._fmlp[li](xs, sc, eng._act)
print(f'{kind}: {tot / 1e6:.1f}M planned token-units, {100 * zer / max(tot, 1):.0f}% exactly zero on this frame')
print('DONE')
