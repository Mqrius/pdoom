"""Splits chosen layers of a planned full frame into graphs per head (fused: prep + output kernels) and the MLP,
and times each replayed on its own.   layer_kern.py W H K L1,L2,...   -> DONE"""
import sys, time, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af
LS = [int(v) for v in sys.argv[4].split(',')]
c = af.compile_vis(tex=True, control=True); lay = af.layout(c); npix = af.HT * af.W
P = np.array([-416., 256.]); x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + 41, 0.0); x = x.cuda()
fb = af.Feedback(c, x, 4)
OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')] + fb.OC
eng = af.planned(c, x, [(list(range(lay['pix'], lay['pix'] + npix)), OC[:4])] + fb.plan_outs()); eng.capture(x)
xs, ss = eng.start(x)
from engine import _kern as hk
def timed(fn, n=20):
    st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st): fn()
    torch.cuda.current_stream().wait_stream(st)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    g.replay(); torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(n): g.replay()
    torch.cuda.synchronize(); return 1000 * (time.perf_counter() - t) / n
for li in range(max(LS) + 1):
    if li in LS:
        L = eng.layers[li]; sc = eng._scale(ss); parts = []
        if L['kind'] == 'attn':
            for h, Hd in enumerate(L['heads']):
                f = eng._fhead.get((li, h)); op, last, cand, vi, inv_ = eng.roles[(li, h)][:5]
                if len(op) == 0: continue
                if f is not None:
                    fn = lambda f=f: (f.prep(xs, sc), f(xs))
                    parts.append((f'   head {h} prep only', timed(lambda f=f: f.prep(xs, sc))))
                    H_ = xs.shape[1]
                    if len(f.kf): parts.append((f'   head {h} keys+values only ({len(f.kf)} keys)', timed(lambda f=f: hk['att_kv_w']((len(f.kf) + 7) // 8, 256, len(f.kf), xs, H_, sc, f.kf, f.D, f.eps, *f.k, *f.v, f.K, f.Vf, f.nP, f.K.shape[1]))))
                    if f.itok is not None and len(f.itok):
                        parts.append((f'   head {h} zero-score values only ({len(f.itok)} tokens x {f.v[0]} dims)', timed(lambda f=f: hk['att_iv'](len(f.itok), f.BD, xs, H_, sc, f.itok, *f.v, f.Vi))))
                    if f.nq: parts.append((f'   head {h} queries only', timed(lambda f=f: hk['att_q_w']((f.nq + 7) // 8, 256, f.nq, xs, xs.shape[1], sc, f.tok, f.D, f.eps, *f.q, *f.g, f.Q, f.Gt))))
                else: fn = lambda Hd=Hd, h=h: eng._head(xs, sc, Hd, (li, h))
                parts.append((f'head {h} {"fused" if f is not None else "torch"} {len(op)}x{0 if vi is None else len(vi)}'
                              f' qdims {len(Hd["q"].rows)} vdims {len(Hd["v"].rows)} qk {len(Hd["qk"][0])}', timed(fn)))
        if eng._fmlp is not None and li in eng._fmlp: parts.append(('mlp fused', timed(lambda: eng._fmlp[li](xs, sc, eng._act))))
        print(f'layer {li}:'); [print(f'   {t:6.3f} ms  {n}') for n, t in parts]
        for h in range(len(L.get('heads', []))):
            f = eng._fhead.get((li, h))
            if f is not None and getattr(f, 'kcap', 0):
                kn = f.KN[f.nP:].float()
                print(f'   head {h}: frame keys\' non-zero dims: mean {kn.mean():.1f}, max {kn.max():.0f}, over cap {(kn > f.kcap).float().mean() * 100:.1f}%')
    eng.layer(xs, ss, li)
print('DONE')
