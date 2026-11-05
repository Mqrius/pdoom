"""Which wall each pixel shows vs a brute-force ray cast (truth25: the first map line that stops the ray, static
heights), for a play_live snapshot or a pose; prints the columns that disagree (outside the status bar and the gun),
and per such column the network's wall and the true one with their distances along the ray.
col_check.py snap.npz | x y angle_deg   (W H K from the snapshot, else env W H K)"""
import sys, os, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
a = sys.argv[1:]
d = dict(np.load(a[0])) if a[0].endswith('.npz') else None
W, H, K = (int(d['W']), int(d['H']), int(d['K'])) if d is not None else (int(os.environ.get('W', 320)), int(os.environ.get('H', 200)), int(os.environ.get('K', 24)))
sys.argv = [sys.argv[0], str(W), str(H), str(K)]
import attn_full as af, control as ct
from compiler import B as BALL
c = af.compile_vis(tex=True, control=True); lay = af.layout(c); npix = af.HT * af.W; pl = lay['player']
P0 = np.array([-416., 256.]); x, u, v = af.embed(c, P0, af.lv.floor_under(*P0) + 41, 0.0)
if d is not None:
    x[int(d['pl'])] = torch.as_tensor(d['prow']); x[torch.as_tensor(d['mrows'])] = torch.as_tensor(d['mvals'])
    P = np.array([float(x[pl, c.inputs['px']]), float(x[pl, c.inputs['py']])]) * af.SC; eye = float(x[pl, c.inputs['e']]) * af.SC
    ang = float(np.arctan2(x[pl, c.inputs['sa']], x[pl, c.inputs['ca']]))
else:
    P = np.array([float(a[0]), float(a[1])]); ang = np.radians(float(a[2])); eye = af.lv.floor_under(*P) + 41
    x, u, v = af.embed(c, P, eye, ang)
x = x.cuda()
OC = [0] + [next(iter(c.outputs[k])) for k in ('d0', 'd1', 'd2', 'dbg_tw')]
eng = af.planned(c, x, [(list(range(lay['pix'], lay['pix'] + npix)), OC)])
o = eng(x, OC)[lay["pix"]:lay["pix"] + npix]; o = (o[:, 1:] * (BALL / o[:, :1])).double().cpu().numpy()
nid = (np.rint(o[:, :3]) @ np.array([256, 16, 1])).astype(int).reshape(af.HT, af.W) - 1
tw = o[:, 3].reshape(af.HT, af.W) * af.SC
HV = int(round(af.HT * 168 / 200))
tid, tpart, hit = af.ml.truth(P, eye, ang, u, v[:HV])
bad = (nid[:HV] != tid) & (tid >= 0) & (nid[:HV] < af.NL) & ~(np.asarray(af.invisible_lines()) > 0.5)[np.maximum(tid, 0)]   # (invisible lines: the ray cast credits floors to them)
cols = np.nonzero(bad.sum(0) >= 3)[0]
print(f'pose ({P[0]:.2f}, {P[1]:.2f}) eye {eye:.1f} angle {np.degrees(ang):.2f}: {len(cols)} columns with >= 3 wrong-wall pixels: {cols.tolist()}')
f = np.array([np.cos(ang), np.sin(ang)]); l = np.array([-np.sin(ang), np.cos(ang)])
for cx in cols[:12]:
    rows = np.nonzero(bad[:, cx])[0]; r = rows[len(rows) // 2]
    dd = f + u[cx] * l; E_ = af.ml.B - af.ml.A; AP = af.ml.A - P
    den = dd[0] * E_[:, 1] - dd[1] * E_[:, 0]
    with np.errstate(all='ignore'):
        t = (AP[:, 0] * E_[:, 1] - AP[:, 1] * E_[:, 0]) / den; sg = (AP[:, 0] * dd[1] - AP[:, 1] * dd[0]) / den
    near = [j for j in np.argsort(np.abs(np.where(np.isfinite(t), t, 1e9) - t[tid[r, cx]]))[:6]]
    print(f'  column {cx}: {len(rows)} rows (e.g. row {r}); network wall {nid[r, cx]} at t {tw[r, cx]:.2f}, truth {tid[r, cx]} '
          f'at t {t[tid[r, cx]]:.2f} (along {sg[tid[r, cx]]:.4f}); lines near: ' +
          ', '.join(f'{j}: t {t[j]:.2f} s {sg[j]:.4f}{" os" if af.ml.os[j] else ""}' for j in near))
if af.DBGCOL and len(cols):                                 # each bad column's wall list (DBGCOL=1 builds the outputs)
    names = [f'dbg_c{k}_{n}' for k in range(af.K) for n in ('id', 't', 'th0', 'th1', 'th2', 'th3')]
    OC2 = [0] + [next(iter(c.outputs[n])) for n in names]
    crow = [lay['cols'] + int(cx) for cx in cols[:4]]
    eng2 = af.planned(c, x, [(crow, OC2)])
    o2 = eng2(x, OC2); o2 = (o2[:, 1:] * (BALL / o2[:, :1])).double().cpu().numpy()
    for cx, r_ in zip(cols[:4], crow):
        print(f'column {cx} (u {u[cx]:.4f}): its list, nearest first (id - 1 = line; thresholds on v: lower top, upper bottom, floor, ceiling)')
        for k in range(af.K):
            vals = o2[r_, 6 * k:6 * k + 6]
            print(f'   {k:2d}: line {int(round(vals[0])) - 1:5d}  t {vals[1] * af.SC:8.2f}  thr ' + ' '.join(f'{z:9.4f}' for z in vals[2:]))
    OC3 = [0] + [next(iter(c.outputs['dbg_s_' + n])) for n in ('a', 'b', 'valid', 'id')]
    for cx in cols[:2]:
        srow = [lay['spans'] + int(cx) * af.NSPAN + j for j in range(af.NSPAN)]
        eng3 = af.planned(c, x, [(srow, OC3)])
        o3 = eng3(x, OC3); o3 = (o3[:, 1:] * (BALL / o3[:, :1])).double().cpu().numpy()
        print(f'column {cx}: its runs (span tokens: per entry from below, from above, then the middle)')
        for j, r_ in enumerate(srow):
            a_, b_, va, id_ = o3[r_]
            if va > 0.5: print(f'   span {j:2d}: line {int(round(id_)) - 1:5d}  v in [{a_:8.4f}, {b_:8.4f})')
    pr = np.nonzero(bad[:, cols[0]])[0]
    OC4 = [0] + [next(iter(c.outputs[n])) for n in ('dbg_pa', 'dbg_pb', 'dbg_pvalid', 'd0', 'd1', 'd2')]
    prow_ = [lay['pix'] + int(r) * af.W + int(cols[0]) for r in pr[::6]]
    eng4 = af.planned(c, x, [(prow_, OC4)])
    o4 = eng4(x, OC4); o4 = (o4[:, 1:] * (BALL / o4[:, :1])).double().cpu().numpy()
    for r, rr in zip(pr[::6], prow_):
        pa, pb, pv = o4[rr, :3]; nid_ = int(round(o4[rr, 3] * 256 + o4[rr, 4] * 16 + o4[rr, 5])) - 1
        print(f'   row {r} v {v[r]:.4f}: matched [{pa:.4f}, {pb:.4f}) valid {pv:.2f} line {nid_}  score v(a+b)-ab = {v[r] * (pa + pb) - pa * pb:.5f}')
    print(f'   wrong rows of column {cols[0]}: v {v[pr].min():.4f} .. {v[pr].max():.4f}')
print('DONE')
