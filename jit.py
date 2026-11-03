"""A faster executor for the same weights. It only reads the compiled weights; nothing here knows about Doom.

specialise: interval-evaluate units over a set of pixels, proving which are constant there.
run: for each screen tile, specialise further, then evaluate only the units still alive per pixel.
"""
import math, numpy as np, numba as nb
from compiler import B, K


def flatten(c):
    gp=[0]; gi=[]; gv=[]; up=[0]; ui=[]; uv=[]; op=[0]; oi=[]; ov=[]; kind=[]; lay=[0]
    for L in range(1, c.L + 1):
        us = c.units.get(L, [])
        for m, (gate, u, out) in enumerate(us):
            for k, v in gate.items(): gi.append(k); gv.append(v)
            gp.append(len(gi))
            for k, v in u.items(): ui.append(k); uv.append(v)
            up.append(len(ui))
            for k, v in out.items(): oi.append(k); ov.append(v)
            op.append(len(oi))
            kind.append(c.kinds.get((L, m), 0))
        lay.append(len(kind))
    I=lambda a: np.array(a, np.int32); F=lambda a: np.array(a, np.float32)
    return dict(gp=I(gp), gi=I(gi), gv=F(gv), up=I(up), ui=I(ui), uv=F(uv), op=I(op), oi=I(oi), ov=F(ov), kind=I(kind), lay=I(lay))


@nb.njit(fastmath=True, inline='always')
def silu(x):
    if x > 30.0: return x
    if x < -60.0: return 0.0
    return x / (1.0 + math.exp(-x))


@nb.njit(fastmath=True, inline='always')
def ramp1(g):     # silu(g) - silu(g - 1), safe at any magnitude
    if g > 40.0: return 1.0
    if g < -60.0: return 0.0
    return silu(g) - silu(g - 1.0)


@nb.njit(fastmath=True, inline='always')
def ramp2(g):     # (silu(g) - silu(g - 128)) / 64
    if g > 168.0: return 2.0
    if g < -60.0: return 0.0
    return (silu(g) - silu(g - 128.0)) / 64.0


@nb.njit(fastmath=True)
def spec(units, gp, gi, gv, up, ui, uv, op, oi, ov, kind, lo, hi, cb):
    """One interval sweep over `units` (in order). lo/hi updated for written channels.
    Returns the units still alive, in order; constant units are folded into lo/hi."""
    alive = np.empty(len(units), np.int32); na = 0
    i = 0; n = len(units)
    while i < n:
        m = units[i]; k_ = kind[m]; pair = k_ > 0
        gl = 0.0; gh = 0.0
        for k in range(gp[m], gp[m + 1]):
            a = gv[k] * lo[gi[k]]; b = gv[k] * hi[gi[k]]
            gl += min(a, b); gh += max(a, b)
        ul = 0.0; uh = 0.0
        for k in range(up[m], up[m + 1]):
            a = uv[k] * lo[ui[k]]; b = uv[k] * hi[ui[k]]
            ul += min(a, b); uh += max(a, b)
        if k_ == 1:      # mul: gate = K + a, up = b, channel = a b
            al = gl - K; ah = gh - K
            p1 = al * ul; p2 = al * uh; p3 = ah * ul; p4 = ah * uh
            cl = min(p1, p2, p3, p4); ch = max(p1, p2, p3, p4)
        elif k_ == 2:    # step: channel = silu(g) - silu(g - 1), monotone in g
            cl = min(ramp1(gl), ramp1(gh)); ch = max(ramp1(gl), ramp1(gh))
            if gl < 1.5 and gh > -1.5: ch = max(ch, 1.03)
            if gl < 0.5 and gh > -3.0: cl = min(cl, -0.0)
        elif k_ == 3:    # clamp: both units share slope S0
            f1 = ramp2(gl); f2 = ramp2(gh)
            cl = min(f1, f2); ch = max(f1, f2)
        else:
            sl = silu(gl); sh = silu(gh)
            s1 = min(sl, sh); s2 = max(sl, sh)
            if gl < -1.278 < gh: s1 = min(s1, -0.2785)
            p1 = s1 * ul; p2 = s1 * uh; p3 = s2 * ul; p4 = s2 * uh
            cl = min(p1, p2, p3, p4); ch = max(p1, p2, p3, p4)
        c = oi[op[m]]; co = ov[op[m]]
        if k_ == 0:
            a = co * cl; b = co * ch
            lo[c] += min(a, b); hi[c] += max(a, b)
        else:            # the channel value is exact for a pair; coefficients already included
            lo[c] += cl; hi[c] += ch
        if ch - cl < 3e-7 and k_ != 0 or (k_ == 0 and abs(co) * (ch - cl) < 3e-7):
            cb[c] += 0.5 * (cl + ch) * (co if k_ == 0 else 1.0)  # constant part, kept for partly-alive channels
        else:
            alive[na] = m; na += 1
            if pair:
                alive[na] = units[i + 1]; na += 1
        i += 2 if pair else 1
    return alive[:na]


@nb.njit(fastmath=True, parallel=False)
def run_units(units, gp, gi, gv, up, ui, uv, op, oi, ov, xv, flag, lo, hi, N, ga, ua, cb):
    """Evaluate alive units on N pixels. Channel value is xv[n, ch] when flagged, else midpoint."""
    for m_ in range(len(units)):
        m = units[m_]
        gc = 0.0; uc = 0.0
        ga[:N] = 0.0; ua[:N] = 0.0
        for k in range(gp[m], gp[m + 1]):
            ch = gi[k]; v = gv[k]
            if flag[ch]:
                for n in range(N): ga[n] += v * xv[ch, n]
            else: gc += v * 0.5 * (lo[ch] + hi[ch])
        for k in range(up[m], up[m + 1]):
            ch = ui[k]; v = uv[k]
            if flag[ch]:
                for n in range(N): ua[n] += v * xv[ch, n]
            else: uc += v * 0.5 * (lo[ch] + hi[ch])
        c = oi[op[m]]; co = ov[op[m]]
        if not flag[c]:
            flag[c] = 1
            for n in range(N): xv[c, n] = cb[c]
        for n in range(N):
            g = ga[n] + gc
            xv[c, n] += co * (silu(g) * (ua[n] + uc))


@nb.njit(fastmath=True)
def do_read(qch, cch, state, ball, xv, flag, lo, hi, N):
    """state: rows of this read only; column 0 is the ballast."""
    vd = state.shape[1]; nq = len(qch)
    live = np.empty(nq, np.int32); nl = 0; base = -1; bv = 0.0
    for i in range(nq):
        ch = qch[i]
        if flag[ch]: live[nl] = i; nl += 1
        elif 0.5 * (lo[ch] + hi[ch]) > 0.5: base = i
    for j in range(len(cch)):
        c = cch[j]
        if not flag[c]:
            flag[c] = 1
        for n in range(N): xv[c, n] = 0.0
    for n in range(N):
        idx = base; best = 0.5
        for ii in range(nl):
            i = live[ii]
            if xv[qch[i], n] > best: best = xv[qch[i], n]; idx = i
        if idx >= 0:
            s = 0.0
            for j in range(vd): s += state[idx, j] * state[idx, j]
            g = ball / math.sqrt(s)
            for j in range(len(cch)): xv[cch[j], n] = state[idx, j + 1] * g


@nb.njit(fastmath=True)
def frame_tiles(tile_px, tile_st, inp_idx, inp, H, d_gp, d_gi, d_gv, d_up, d_ui, d_uv, d_op, d_oi, d_ov, kind, lay, plan, plan_st, base_lo, base_hi, base_cb, nl, rl_, q_st, qch_, c_st, cch_, st_st, state_, rch, rlo, rhi, ball, outs, rgb, stats):
    Nt = len(tile_st) - 1
    Nmax = 0
    for t in range(Nt): Nmax = max(Nmax, tile_st[t + 1] - tile_st[t])
    xv = np.zeros((H, Nmax), np.float32); ga = np.empty(Nmax, np.float32); ua = np.empty(Nmax, np.float32)
    lo = np.empty(H); hi = np.empty(H); flag = np.empty(H, np.uint8); cb = np.empty(H)
    for t in range(Nt):
        px = tile_px[tile_st[t]:tile_st[t + 1]]; N = len(px)
        lo[:] = base_lo; hi[:] = base_hi; flag[:] = 0; cb[:] = base_cb
        for j in range(len(inp_idx)):
            ch = inp_idx[j]; a = 1e30; b = -1e30
            for n in range(N):
                v = inp[j, px[n]]; a = min(a, v); b = max(b, v)
            lo[ch] = a; hi[ch] = b
            if b > a:
                flag[ch] = 1
                for n in range(N): xv[ch, n] = inp[j, px[n]]
        for L in range(nl):
            for ri in range(len(rl_)):
                if L + 1 == rl_[ri]:
                    qch = qch_[q_st[ri]:q_st[ri + 1]]; cch = cch_[c_st[ri]:c_st[ri + 1]]
                    do_read(qch, cch, state_[st_st[ri]:st_st[ri + 1]], ball, xv, flag, lo, hi, N)
                    for j in range(len(cch)): lo[cch[j]] = 0.0; hi[cch[j]] = 1.0
            for j in range(len(rch)):
                lo[rch[j]] = max(lo[rch[j]], rlo[j]) if lo[rch[j]] != 0.0 or hi[rch[j]] != 0.0 else 0.0
                hi[rch[j]] = min(hi[rch[j]], rhi[j]) if lo[rch[j]] != 0.0 or hi[rch[j]] != 0.0 else 0.0
            if plan_st[L + 1] > plan_st[L]:
                units = plan[plan_st[L]:plan_st[L + 1]]
                alive = spec(units, d_gp, d_gi, d_gv, d_up, d_ui, d_uv, d_op, d_oi, d_ov, kind, lo, hi, cb)
                stats[0] += len(alive) * N; stats[1] += len(units); stats[2 + L] += len(alive) * N
                run_units(alive, d_gp, d_gi, d_gv, d_up, d_ui, d_uv, d_op, d_oi, d_ov, xv, flag, lo, hi, N, ga, ua, cb)
        for k in range(len(outs)):
            ch = outs[k]
            for n in range(N):
                rgb[px[n], k] = xv[ch, n] if flag[ch] else 0.5 * (lo[ch] + hi[ch])


class Fast:
    def __init__(s, c, states=None, ball=1000.0):
        s.c = c; s.f = flatten(c); s.H = c.H; s.states = states; s.ball = ball
        s.outs = np.array([next(iter(c.outputs[k])) for k in c.outputs], np.int32)
        rg = getattr(c, 'ranges', {})
        s.rch = np.array(list(rg), np.int32); s.rlo = np.array([v[0] for v in rg.values()]); s.rhi = np.array([v[1] for v in rg.values()])

    def render(s, inp, W, H, tile=16):
        """inp: name -> array or scalar, for all pixels. Returns the image and stats."""
        c = s.c; f = s.f
        names = list(inp); N = W * H
        arr = np.zeros((len(names), N), np.float32)
        for j, k in enumerate(names): arr[j] = inp[k]
        idx = np.array([c.inputs[k] for k in names], np.int32)
        lo = np.zeros(s.H); hi = np.zeros(s.H); lo[0] = hi[0] = B
        for j, ch in enumerate(idx): lo[ch] = arr[j].min(); hi[ch] = arr[j].max()
        # whole-frame pass first: most units die here, once per frame
        plan = []; st = [0]; cb0 = np.zeros(s.H)
        for L in range(c.L):
            for cread in c.reads:
                if L + 1 == cread['layer']:
                    for ch in cread['chans']: lo[ch] = 0.0; hi[ch] = 1.0
            us = np.arange(f['lay'][L], f['lay'][L + 1], dtype=np.int32)
            if len(us):
                a = spec(us, f['gp'], f['gi'], f['gv'], f['up'], f['ui'], f['uv'], f['op'], f['oi'], f['ov'], f['kind'], lo, hi, cb0)
                plan.append(a)
                for ch, (a_, b_) in getattr(c, 'ranges', {}).items():
                    if c.level[ch] == L + 1: lo[ch] = max(lo[ch], a_); hi[ch] = min(hi[ch], b_)
            st.append(sum(len(p) for p in plan))
        plan = np.concatenate(plan) if plan else np.zeros(0, np.int32)
        # the tile pass restarts from a state where every plan unit's channel is unset
        base_lo = lo.copy(); base_hi = hi.copy()
        for m in plan:
            ch = f['oi'][f['op'][m]]; base_lo[ch] = cb0[ch]; base_hi[ch] = cb0[ch]
        for cread in c.reads:
            for ch in cread['chans']: base_lo[ch] = 0.0; base_hi[ch] = 0.0
        ys, xs = np.mgrid[0:H, 0:W]
        tid = (ys // tile) * (W // tile + 1) + (xs // tile); order = np.argsort(tid.reshape(-1), kind='stable').astype(np.int32)
        t_sorted = tid.reshape(-1)[order]; tst = np.searchsorted(t_sorted, np.unique(t_sorted)).astype(np.int32); tst = np.append(tst, N).astype(np.int32)
        rgb = np.zeros((N, len(s.outs)), np.float32); stats = np.zeros(2 + c.L, np.int64)
        R = c.reads
        rl_ = np.array([r['layer'] for r in R], np.int32)
        q_ = [np.array([next(iter(q)) for q in r['query']], np.int32) for r in R]; c_ = [np.array(r['chans'], np.int32) for r in R]
        st_ = [np.asarray(s.states[r['name']], np.float32) for r in R]
        ptr = lambda L: np.cumsum([0] + [len(x) for x in L]).astype(np.int32)
        frame_tiles(order, tst, idx, arr, s.H, f['gp'], f['gi'], f['gv'], f['up'], f['ui'], f['uv'], f['op'], f['oi'], f['ov'], f['kind'], f['lay'], plan, np.array(st, np.int32), base_lo, base_hi, cb0, c.L, rl_, ptr(q_), np.concatenate(q_), ptr(c_), np.concatenate(c_), ptr(st_), np.concatenate(st_), s.rch, s.rlo, s.rhi, s.ball, s.outs, rgb, stats)
        return rgb.reshape(H, W, len(s.outs)), dict(frame_alive=len(plan), units_total=len(f['kind']), pixel_unit_evals=int(stats[0]), tile_spec_units=int(stats[1]), per_pixel=stats[0] / N, per_layer=stats[2:] / N)
