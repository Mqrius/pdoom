"""Frame time of the game network (textured, movement, status bar) on the engine.  frame_time.py W H K [frames] [prof] [graph]
Times the full host embed, and a frame where only the player token is rewritten on the GPU (what an interactive loop
would do), split into the network and the read-back of pixels and next state."""
import sys, time, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af, control as ct
from engine import Engine

n = int(sys.argv[4]) if len(sys.argv) > 4 else 8
t0 = time.time(); c = af.compile_vis(tex=True, control=True)
model = af.build_attn(c, lazy='cuda'); eng = Engine(model); del model; torch.cuda.empty_cache()
print(f'compile + build {time.time() - t0:.0f} s, {c.stats()}', flush=True)
lay = af.layout(c); npix = af.HT * af.W
SOUT = ['npx', 'npy', 'ne', 'nca', 'nsa', 'nmvx', 'nmvy', 'npz', 'npvz', 'npfz', 'npsf', 'npsc', 'npth']
OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')] + [next(iter(c.outputs[k])) for k in SOUT]
rows = list(range(lay['pix'], lay['pix'] + npix)) + [lay['final']]
if 'nobar' in sys.argv:                                    # upper bound: the status bar rows skipped entirely
    rows = list(range(lay['pix'], lay['pix'] + int(round(af.HT * 168 / 200)) * af.W)) + [lay['final']]
P = np.array([-416., 256.]); eye = af.lv.floor_under(*P) + 41
t0 = time.time(); x, _, _ = af.embed(c, P, eye, 0.0); te = time.time() - t0
x = x.cuda(); eng.plan(x, rows, OC, prefix=lay['sec']); print('prefix:', eng.prefix_info, flush=True)
if 'graph' in sys.argv:                                    # record the planned frame as one GPU graph, check it
    rr = torch.tensor(rows, device='cuda'); ref = eng(x, OC)[rr].clone(); t0 = time.time(); eng.capture(x); o = eng(x, OC)[rr]
    print(f'graph captured in {time.time() - t0:.1f} s; replay vs eager on the planned rows: max |diff| {float((o - ref).abs().max()):.3g}', flush=True)
print(f'tokens {len(x)}, host embed {1000 * te:.0f} ms (a full rebuild; not needed per frame)', flush=True)
pl = lay['player']; chans = [c.inputs[k] for k in ('px', 'ca', 'sa')]
tn, tr = [], []
for f in range(n + 2):
    ang = 0.05 * f
    torch.cuda.synchronize(); t0 = time.time()
    x[pl, chans[1]], x[pl, chans[2]] = float(np.cos(ang)), float(np.sin(ang))     # only the player token changes
    o = eng(x, OC); torch.cuda.synchronize(); t1 = time.time()
    img = o[lay['pix']:lay['pix'] + npix].cpu().numpy(); st = o[lay['final']].cpu().numpy(); t2 = time.time()
    if f >= 2: tn.append(t1 - t0); tr.append(t2 - t1)          # the first two warm up
tn, tr = np.array(tn) * 1000, np.array(tr) * 1000
print(f'{af.W}x{af.HT}, {n} frames: network {tn.mean():.0f} ms (min {tn.min():.0f}, max {tn.max():.0f}), read-back '
      f'{tr.mean():.1f} ms -> {1000 / (tn.mean() + tr.mean()):.1f} fps')

if 'prof' in sys.argv:                                     # time per layer, the slowest first
    T = {}; orig = eng.layer
    def timed(x_, ss, li):
        torch.cuda.synchronize(); t = time.time(); orig(x_, ss, li); torch.cuda.synchronize()
        T[li] = T.get(li, 0) + time.time() - t
    eng.layer = timed; eng(x, OC)
    at = {a['layer'] - 1: a for a in c.attns}
    for li, dt in sorted(T.items(), key=lambda kv: -kv[1])[:15]:
        a = at.get(li); kind = f"attn q{len(a['query'])} v{len(a['value'])} beta {a['beta']:.0e}" if a else 'mlp only'
        print(f'  layer {li:3d} {1000 * dt:6.1f} ms  {kind}')
    print(f'  sum {1000 * sum(T.values()):.0f} ms over {len(T)} layers')
    if eng.roles is not None:
        bounds = sorted((v, k) for k, v in lay.items() if k != 'n')
        for li in (17, 0, 2, 45):
            op, last, cand = eng.roles[(li, 0)][:3]; cand = cand.cpu().numpy()
            where = {}
            for t_ in cand:
                blk = max((b for b in bounds if b[0] <= t_), default=(0, '?'))[1]; where[blk] = where.get(blk, 0) + 1
            print(f'  layer {li}: {len(op)} open queries, keys by block {where}')
    TA = {}; oa = eng._attn
    def ta(x_, ss, L, li):
        torch.cuda.synchronize(); t = time.time(); oa(x_, ss, L, li); torch.cuda.synchronize(); TA[li] = time.time() - t
    eng._attn = ta; eng.layer = orig; eng(x, OC)
    print('  attention only:', {li: round(1000 * v, 1) for li, v in sorted(TA.items(), key=lambda kv: -kv[1])[:12]})
    print('  groups (tokens, units):', [(g[0], g[1]) for g in eng.plan(x, rows, OC)][:12])
    op = eng.roles[(17, 0)][0].cpu().numpy(); bounds = sorted((v, k) for k, v in lay.items() if k != 'n')
    blk = lambda t_: max(b for b in bounds if b[0] <= t_)[1]
    print('  layer 17 open:', {b: sum(blk(t_) == b for t_ in op) for b in set(blk(t_) for t_ in op)},
          [int(t_) for t_ in op if blk(t_) != 'cols'][:12], 'pix starts', lay['pix'], 'n', lay['n'])
