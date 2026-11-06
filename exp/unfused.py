"""Which planned heads run unfused, and why (no timing): MAP=E1Mn unfused.py W H K. Planned as play_live plans it;
per head that does not fit FusedHead's shared memory: its layer, queries x keys, query / key / value / score dims,
and the shared-memory floats it would need (the limit: 15,000). -> DONE"""
import sys, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af
from engine import FusedHead
c = af.compile_vis(tex=True, control=True); lay = af.layout(c); npix = af.HT * af.W
st1 = next(t for t in af.mp['T'] if int(t[3]) == 1)
P = np.array([float(st1[0]), float(st1[1])]); x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + 41, np.radians(float(st1[2]))); x = x.cuda()
fb = af.Feedback(c, x, 4)
OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')] + fb.OC
eng = af.planned(c, x, [(list(range(lay['pix'], lay['pix'] + npix)), OC[:4])] + fb.plan_outs())
n = 0
for key in sorted(eng.roles):
    L = eng.layers[key[0]]['heads'][key[1]]; open_, last, cand, vi, inv_ = eng.roles[key]
    if key in eng._fhead or len(open_) == 0 or vi is None: continue
    q, v, qk = len(L['q'].rows), len(L['v'].rows), len(L['qk'][0])
    need = 3 * FusedHead.CAP + 2048 + q + v + 2 * qk
    print(f'head {key}: {len(open_)} x {len(vi)}, dims q {q} k {len(L["k"].rows)} v {v} score {qk}; needs {need}', flush=True); n += 1
print(f'{n} unfused heads with open queries; {len(eng._fhead)} fused')
print('DONE')
