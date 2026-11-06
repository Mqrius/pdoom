"""The 35 FPS ceiling: times every layer of a planned full frame, and within it every head and the MLP replayed as
its own graph, and sums the heads whose queries are pixel tokens (>= half the pixels). Frame minus those = the frame
if every pixel lookup were free (an upper bound on what a faster att_out can win).   pix_ceiling.py W H K -> DONE"""
import sys, time, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af
c = af.compile_vis(tex=True, control=True); lay = af.layout(c); npix = af.HT * af.W
P = np.array([-416., 256.]); x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + 41, 0.0); x = x.cuda()
fb = af.Feedback(c, x, 4)
OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')] + fb.OC
eng = af.planned(c, x, [(list(range(lay['pix'], lay['pix'] + npix)), OC[:4])] + fb.plan_outs()); eng.capture(x)
xs, ss = eng.start(x)


def timed(fn, f, n=20):
    """fn replayed n times; a fused head writes only its output channels on its query tokens: those are restored"""
    r_, c_ = f.tok.long(), f.o[1].long(); keep = xs[r_][:, c_].clone()
    try: return _timed(fn, n)
    finally: xs[r_.unsqueeze(1), c_.unsqueeze(0)] = keep


def _timed(fn, n):
    st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st): fn()
    torch.cuda.current_stream().wait_stream(st)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    g.replay(); torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(n): g.replay()
    torch.cuda.synchronize(); return 1000 * (time.perf_counter() - t) / n


pix = 0.0; rows = []; skipped = 0
for li in range(len(eng.layers)):
    L = eng.layers[li]; sc = eng._scale(ss); pl = 0.0
    if L['kind'] == 'attn':
        for h, Hd in enumerate(L['heads']):
            f = eng._fhead.get((li, h)); op = eng.roles[(li, h)][0]
            if len(op) < npix // 2: continue
            if f is None: skipped += 1; continue
            pl += timed(lambda f=f: (f.prep(xs, sc), f(xs)), f)
    pix += pl; rows.append((pl, li))
    eng.layer(xs, ss, li)
for pl, li in sorted(rows, reverse=True)[:15]:
    if pl: print(f'layer {li:3d}: pixel heads {pl:6.3f} ms')
print(f'pixel heads {pix:.2f} ms (unfused pixel heads skipped: {skipped}); frame 48 ms, 41 of it layers -> '
      f'{48 - pix:.1f} ms with free pixel lookups (35 FPS: 28.6 ms)')
print('DONE')
