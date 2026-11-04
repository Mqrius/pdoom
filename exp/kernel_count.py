"""What one planned frame launches: every GPU op of each layer counted (torch's dispatcher, so it works where
torch.profiler doesn't), split into attention and MLP, with the token groups per layer. kernel_count.py W H K"""
import sys, collections, numpy as np, torch
from torch.utils._python_dispatch import TorchDispatchMode
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af

SKIP = {'aten.view', 'aten._unsafe_view', 'aten.t', 'aten.transpose', 'aten.expand', 'aten.slice', 'aten.select',
        'aten.unsqueeze', 'aten.squeeze', 'aten.detach', 'aten.alias', 'aten.as_strided', 'aten.permute',
        'aten.lift_fresh', 'aten.split', 'aten.unbind', 'aten._to_copy_noop', 'aten.empty', 'aten.empty_strided'}


class Count(TorchDispatchMode):
    """Ops that run a GPU kernel (views and allocations left out), by name."""
    def __init__(s): super().__init__(); s.ops = collections.Counter()
    def __torch_dispatch__(s, func, types, args=(), kwargs=None):
        n = str(func.overloadpacket)
        if n not in SKIP: s.ops[n] += 1
        return func(*args, **(kwargs or {}))


c = af.compile_vis(tex=True, control=True); eng = af.engine(c); lay = af.layout(c)
npix = af.HT * af.W; OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')]
P = np.array([-416., 256.]); x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + 41, 0.0); x = x.cuda()
eng.plan(x, list(range(lay['pix'], lay['pix'] + npix)) + [lay['final']], OC)
for _ in range(2): eng(x, OC)                                  # warm: the plan's per-head caches are made
xs, ss = eng.start(x)
tot = collections.Counter(); rows = []
for li, L in enumerate(eng.layers):
    sc = eng._scale(ss)
    with Count() as ca:
        if L['kind'] == 'attn': eng._attn(xs, ss, L, li)
    with Count() as cm:
        for sel, plans in eng.groups:
            if li in plans: eng._mlp(xs, ss, sc, *plans[li], sel)
    ng = sum(li in p for _, p in eng.groups)
    nh = sum(len(eng.roles[(li, h)][0]) > 0 for h in range(len(L.get('heads', []))))
    rows.append((li, nh, sum(ca.ops.values()), ng, sum(cm.ops.values())))
    tot.update(ca.ops); tot.update(cm.ops)
print('layer  heads  attn-ops  groups  mlp-ops')
for r in rows: print('%5d %6d %9d %7d %8d' % r)
A, M = sum(r[2] for r in rows), sum(r[4] for r in rows)
print(f'total {A + M} ops a frame: attention {A}, MLP {M} ({len(eng.groups)} token groups)')
print('by op:', ', '.join(f'{k.split(".")[-1]} {v}' for k, v in tot.most_common(20)))
sizes = sorted(((sel.stop - sel.start) if isinstance(sel, slice) else len(sel), len(p)) for sel, p in eng.groups)
print('groups (tokens, layers with units):', sizes)

# attention by head: path, size, ops, and time (each head alone, synchronised: an upper bound)
import time
print('\nlayer head  queries  keys  path        ops   ms')
tp = collections.Counter(); xs, ss = eng.start(x); sc = eng._scale(ss)
for li, L in enumerate(eng.layers):
    for h, Hd in enumerate(L.get('heads', [])):
        op, last, cand, vi, inv_ = eng.roles[(li, h)]
        if len(op) == 0: continue
        nk = len(vi); bk = (li, h) in eng._bucket
        path = 'lookup' if bk else 'topk' if nk > 256 and not inv_ else 'dense' if nk * Hd['v'].rows.numel() <= 2e6 else 'sparse'
        if inv_: path += '+inv'
        with Count() as ch: eng._head(xs, sc, Hd, (li, h))
        torch.cuda.synchronize(); t = time.perf_counter()
        for _ in range(3): eng._head(xs, sc, Hd, (li, h))
        torch.cuda.synchronize(); ms = 1000 * (time.perf_counter() - t) / 3
        n = sum(ch.ops.values()); tp[path] += n
        print(f'{li:5d} {h:4d} {len(op):8d} {nk:6d}  {path:10s} {n:4d} {ms:5.2f}')
print('ops by path', dict(tp))
