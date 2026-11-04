"""Time every attention head on its own (one planned frame): open queries, visible keys, ms.
head_time.py W H K [top]"""
import sys, time, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af
from engine import Engine

top = int(sys.argv[4]) if len(sys.argv) > 4 else 25
c = af.compile_vis(tex=True, control=True)
eng = Engine(af.build_attn(c, lazy='cuda'))
lay = af.layout(c); npix = af.HT * af.W
OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')]
import numpy as np
P = np.array([-416., 256.]); x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + 41, 0.0); x = x.cuda()
eng.plan(x, list(range(lay['pix'], lay['pix'] + npix)), OC)
heads = {}
for a in c.attns: heads.setdefault(a['layer'] - 1, []).append(a)
T = {}; orig = eng._head
def timed(x_, sc, L, key):
    torch.cuda.synchronize(); t = time.time(); r = orig(x_, sc, L, key); torch.cuda.synchronize()
    T[key] = T.get(key, 0) + time.time() - t; return r
eng._head = timed
for _ in range(2): eng(x, OC)
rows = []
for (li, h), dt in T.items():
    a = heads[li][h]; op, last, cand = eng.roles[(li, h)][:3]
    rows.append((dt / 2, li, h, len(op), 0 if cand is None else len(cand), len(a['query']), len(a['value']), a['beta']))
rows.sort(reverse=True)
print(f'{len(rows)} heads, {1000 * sum(r[0] for r in rows):.0f} ms in attention')
for dt, li, h, nq, nk, wq, wv, b in rows[:top]:
    print(f'  layer {li:2d} head {h}: {1000 * dt:5.1f} ms  queries {nq:5d}  keys {nk:5d}  q{wq} v{wv} beta {b:.0e}')
