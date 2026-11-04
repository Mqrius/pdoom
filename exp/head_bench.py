"""Each fused kernel of the given layers timed alone (GPU events, many repeats), with its launch shape.
head_bench.py W H K layer [layer ...]"""
import sys, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af
import engine as E

c = af.compile_vis(tex=True, control=True); eng = af.engine(c); lay = af.layout(c)
npix = af.HT * af.W; OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')]
P = np.array([-416., 256.]); x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + 41, 0.0); x = x.cuda()
eng.plan(x, list(range(lay['pix'], lay['pix'] + npix)) + [lay['final']], OC)
xs, ss = eng.start(x); sc = eng._scale(ss)


def tm(f, n=50):
    f(); torch.cuda.synchronize(); a, b = torch.cuda.Event(True), torch.cuda.Event(True)
    a.record()
    for _ in range(n): f()
    b.record(); torch.cuda.synchronize(); return 1000 * a.elapsed_time(b) / n     # microseconds


for li in map(int, sys.argv[4:]):
    for h in range(len(eng.layers[li].get('heads', []))):
        f = eng._fhead.get((li, h))
        if f is None: print(f'layer {li} head {h}: torch'); continue
        nk = f.att[2]; G = f.bk[0]
        print(f'layer {li} head {h}: {f.nq} queries, {len(f.kf)} frame keys of {nk}, {"%d patterns" % G if G else "no lookup"}, '
              f'dims q {f.q[0]} k {f.k[0]} v {f.v[0]} match {f.att[6]}, o rows {f.o[0]}')
        print(f'   q {tm(lambda: E._kern["att_q"](f.nq, f.BD, xs, xs.shape[1], sc, f.tok, f.D, f.eps, *f.q, *f.g, f.Q, f.Gt)):7.1f} us'
              f'   kv {tm(lambda: E._kern["att_kv"](len(f.kf), f.BD, xs, xs.shape[1], sc, f.kf, f.D, f.eps, *f.k, *f.v, f.K, f.Vf, f.nP, f.K.shape[1])) if len(f.kf) else 0:7.1f} us'
              f'   out {tm(lambda: f(xs)):7.1f} us   all prep {tm(lambda: f.prep(xs, sc)):7.1f} us'
              + (f'   ({len(f.itok)} zero-score tokens)' if f.itok is not None else ''))
    m = eng._fmlp.get(li)
    if m is not None:
        B = 256
        print(f'   mlp act {tm(lambda: E._kern["act"]((m.w1 + B - 1) // B, B, xs, xs.shape[1], sc, m.meta, m.G, m.w1, m.tok, m.ul, *m.g, *m.u, eng._act)):7.1f} us'
              f' ({m.w1} items)   out {tm(lambda: E._kern["out"]((m.w2 + B - 1) // B, B, xs, xs.shape[1], m.meta, m.G, m.w2, m.tok, m.rr, m.rp, m.rj, m.rv, eng._act)):7.1f} us ({m.w2} items)')
r = eng._rst
if r is not None:
    xin = x.contiguous()
    print(f'restore: {r.w / 1e6:.1f}M elements over {r.G} groups, channels per group {r.meta[:, 4].tolist()}, '
          f'tokens per group {r.meta[:, 2].tolist()}: {tm(lambda: r(xs, xin), 10):.0f} us')

# settings for the big pixel heads: block size and the lookup pattern index
for bo in (64, 128, 256):
    for idx in (False, True):
        E.FusedHead.BOM, E.FusedHead.IDX = bo, idx; r_ = []
        for li in map(int, sys.argv[4:]):
            for h in range(len(eng.layers[li].get('heads', []))):
                if (li, h) not in eng._fhead or eng._fhead[(li, h)].nq < 4096: continue
                f = E.FusedHead(eng, eng.layers[li]['heads'][h], (li, h), 'cuda'); f.prep(xs, sc)
                r_.append(f'{li}.{h} {tm(lambda: f(xs), 10):6.0f}')
        print(f'threads {bo:4d} index {idx:d}: ' + '  '.join(r_), flush=True)
