"""Debugging the see-through runs: one column's post tokens, their values right after each is made (exact: evaluated
on the residual at its own layer, before channel reuse can overwrite it).   post_dbg.py W H K column [view]   -> DONE"""
import sys, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af
col = int(sys.argv[4])
c = af.compile_vis(tex=True, control=True); lay = af.layout(c); npix = af.HT * af.W
P = np.array([-416., 256.]); x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + 41, 0.0); x = x.cuda()
fb = af.Feedback(c, x, 4)
OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')] + fb.OC
eng = af.planned(c, x, [(list(range(lay['pix'], lay['pix'] + npix)), OC[:4])] + fb.plan_outs())
xs, ss = eng.start(x)
rows = torch.arange(lay['posts'] + col * af.NPOST, lay['posts'] + (col + 1) * af.NPOST, device=xs.device)
D = {k: e for k, (e, _) in c.dbg_post.items()}; lv = {k: l_ for k, (_, l_) in c.dbg_post.items()}
DC = {k: e for k, (e, _) in getattr(c, 'dbg_col', {}).items()}; lvc = {k: l_ for k, (_, l_) in getattr(c, 'dbg_col', {}).items()}; gotc = {}
crow = lay['cols'] + col
DP = {k: e for k, (e, _) in c.dbg_pix.items()}; lvp = {k: l_ for k, (_, l_) in c.dbg_pix.items()}; gotp = {}
prow = torch.tensor([lay['pix'] + y * af.W + col for y in range(af.HT)], device='cuda')
got = {}
def ev(e):
    v = torch.zeros(len(rows), dtype=torch.float64, device=xs.device)
    for ch, w in e.items(): v += xs[rows, ch].double() * w
    return v.cpu().numpy()
for li in range(len(eng.layers)):
    eng.layer(xs, ss, li)
    for k, l_ in lv.items():
        if l_ == li and k not in got: got[k] = ev(D[k])
    for k, l_ in lvp.items():
        if l_ == li and k not in gotp: gotp[k] = sum(xs[prow, ch].double() * w for ch, w in DP[k].items()).cpu().numpy()
    for k, l_ in lvc.items():
        if l_ == li and k not in gotc: gotc[k] = float(sum(xs[crow, ch].double() * w for ch, w in DC[k].items()))
np.set_printoptions(linewidth=250, precision=4, suppress=True)
for slot in range(af.KS + af.KG):
    sl = slice(slot * af.MAXP, (slot + 1) * af.MAXP)
    if abs(got['pres'][sl]).max() < 0.5: continue
    print(f'slot {slot}:')
    for k in got: print(f'   {k:7s}', got[k][sl])
print('nothing:', {k: round(float(got[k][-1]), 4) for k in got})
print('pixels of this column, rows 120-150:'); [print('  ', k, gotp[k][120:151]) for k in gotp]
print('DONE')
