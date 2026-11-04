"""The engine built from stock.build_attn's sparse view against the one read from dense layers: every layer's heads
and MLP must be the same matrices, entry for entry (and in the same order). setup_check.py W H K"""
import sys, time, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af
from engine import Engine
from stock import build_attn
c = af.compile_vis(tex=True, control=True)
t = time.time(); m1 = build_attn(c, lazy='cuda'); e1 = Engine(m1); t1 = time.time() - t
t = time.time(); m2 = build_attn(c, lazy='cuda'); del m2._sparse; e2 = Engine(m2); t2 = time.time() - t
print(f'sparse view {t1:.1f} s, dense {t2:.1f} s')
bad = 0
def same(a, b, what):
    global bad
    ok = (a.n_out == b.n_out and torch.equal(a.r, b.r) and torch.equal(a.c, b.c) and torch.equal(a.v, b.v))
    if not ok:
        bad += 1
        if bad <= 10: print('differs:', what, a.n_out, b.n_out, len(a.r), len(b.r))
for li, (A, B_) in enumerate(zip(e1.layers, e2.layers)):
    if A['kind'] != B_['kind']: bad += 1; print('kind differs', li); continue
    for k in ('gp', 'up', 'dn'): same(A[k], B_[k], (li, k))
    if A['kind'] == 'attn':
        if len(A['heads']) != len(B_['heads']): bad += 1; print('head count differs', li); continue
        for h, (x_, y_) in enumerate(zip(A['heads'], B_['heads'])):
            for k in ('q', 'g', 'k', 'kvar', 'v', 'o'): same(x_[k], y_[k], (li, h, k))
            for k in ('qn', 'kn', 'ginv'):
                if not torch.equal(x_[k], y_[k]): bad += 1; print('differs:', (li, h, k))
            for k in ('qk', 'ov'):
                if not all(torch.equal(p_, q_) for p_, q_ in zip(x_[k], y_[k])): bad += 1; print('differs:', (li, h, k))
print('engine setup, sparse view vs dense:', 'identical' if not bad else f'{bad} differences')
print('DONE')
