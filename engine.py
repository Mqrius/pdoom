"""A fast forward pass for a Qwen3_5TextModel, read from its weights. It knows nothing about Doom.

It computes the same function as the stock module, but skips work that is provably (near) zero:
  * every projection is a sparse matrix: only non-zero weights are multiplied, in chunks of tokens;
  * RMSNorm never materialises the normalised state: each token keeps a running sum of squares (float64), updated
    only for the channels a layer writes, and projections scale the few inputs they gather;
  * a token-mixer layer whose weights are all zero is skipped;
  * attention runs only for queries whose output gate is open (sigmoid(gate) > ~1e-9 somewhere), and compares them
    only with keys that can score non-zero. All other keys score exactly 0; their softmax share is e^(-max score),
    added in closed form (and exactly 0 in float32 once the best score exceeds ~104, as in the stock kernel).
  * plan(): after one probe frame, tokens that open the same gates and supply keys to the same layers form a group.
    Working back from the requested outputs, each group keeps only the MLP units that can reach them; the rest are
    skipped for that group. Skipped units can still nudge the RMSNorm scale through the sum of squares; with the
    compiler's ballast at 1e7 that is ~1e-6 of the scale.
The one convention it relies on: channel 0 is the same for every token (the compiler's ballast), so a key that
reads nothing else is the same constant for every token.
"""
import os, time, torch
import numpy as np
import torch.nn.functional as F
from progress import log

GATE_SHUT = -20.0          # sigmoid(-20) = 2e-9: such a token's attention output is dropped
# Structural planning's notion of zero: a channel-reuse clear (x + (-x)) leaves a value of ~1e-35 (fp32 underflow inside
# the clear) where a cancelling product left dust; nothing meaningful is that small (values are >= ~1e-6)
DUST = 1e-20
STRUCT = os.environ.get('STRUCT', '1') != '0'   # STRUCT=0: plan from the probe frame alone (the old way; for comparison)
CHUNK = int(__import__('os').environ.get('CHUNK', 8192))   # tokens per chunk for sparse products
TOPK = int(__import__('os').environ.get('TOPK', 8))   # planned big heads: weights kept per query (the softmax is sharp)


def _chunks(sel, n):
    """Token selections in chunks: sel is None (all n tokens), a slice, or an index tensor."""
    if sel is None: sel = slice(0, n)
    if isinstance(sel, slice):
        for i in range(sel.start, sel.stop, CHUNK): yield slice(i, min(i + CHUNK, sel.stop))
    else:
        for i in range(0, len(sel), CHUNK): yield sel[i:i + CHUNK]


PK = 64                                                            # the probe's exact top-k shortcut (see _head)
# PROBE_PROF=1: time every head and MLP of the probe frame (synchronised); probe_report() lists the costliest
PROBE_PROF = {} if os.environ.get('PROBE_PROF') else None


def _pt(key=None, t0=None):
    """Probe timing: _pt() starts (returns a time), _pt(key, t0) adds the elapsed time to key. Off: no syncs."""
    if PROBE_PROF is None: return None
    torch.cuda.synchronize(); t = time.perf_counter()
    if key is not None: PROBE_PROF[key] = PROBE_PROF.get(key, 0.0) + t - t0
    return t


def probe_report(top=25):
    if not PROBE_PROF: return
    tot = sum(PROBE_PROF.values()); log(f'probe profile: {tot:.1f} s timed; costliest:')
    for k, v in sorted(PROBE_PROF.items(), key=lambda kv: -kv[1])[:top]: log(f'  {v:6.2f} s  {k}')


def _nz(t):
    """t.nonzero(as_tuple=True) for a 2-D t, in row blocks of at most 2^28 entries: ROCm's nonzero() miscounts past
    ~2^30 entries and asks for petabytes (seen at 4096 x 524k scores, and at 67k tokens x 16k channels)."""
    n = max(1, 2 ** 28 // max(1, t.shape[1]))
    if t.shape[0] <= n: return t.nonzero(as_tuple=True)
    parts = [t[i:i + n].nonzero(as_tuple=True) for i in range(0, t.shape[0], n)]
    return (torch.cat([r + i for (r, _), i in zip(parts, range(0, t.shape[0], n))]), torch.cat([c_ for _, c_ in parts]))


def _gather(x, t, cols):
    return x[t][:, cols] if isinstance(t, slice) else x[t[:, None], cols[None, :]]


def _len(t):
    return t.stop - t.start if isinstance(t, slice) else len(t)


def _buckets(qq, kq, vv, num, den, mm, scale):
    """A lookup by id, found on the probe frame. kq: (dims, keys). Id dimensions are those where every key is 0 or one
    and the same value (one-hot id digits); keys sharing their pattern on them form a bucket (one texture's columns).
    A query scores the patterns first (a few hundred, not every key), then only its best pattern's bucket. Used when
    that reproduces the probe's result for every query that has a real match (best score >= 104: its weight on any
    other bucket is exactly 0 in fp32); a query with no match gets its best bucket entry instead of a near-zero
    blend. Returns (bucket data or None, a summary)."""
    nz = kq != 0; nk = kq.shape[1]
    S, cval = [], []
    for d in range(kq.shape[0]):
        n_ = int(nz[d].sum())
        if n_ == 0 or n_ == nk: continue
        v = kq[d][nz[d]]
        if float((v.max() - v.min()).abs()) <= 1e-4 * float(v.abs().max()): S.append(d); cval.append(float(v.mean()))
    if len(S) < 2: return None, 'no id dims'
    pats, inv = torch.unique(nz[S].T, dim=0, return_inverse=True)
    G = len(pats); sizes = torch.bincount(inv, minlength=G); Bmax = int(sizes.max())
    if G < 8 or Bmax * 4 > nk: return None, f'{G} buckets of up to {Bmax}: not a lookup'
    order = torch.argsort(inv, stable=True); start = torch.cumsum(sizes, 0) - sizes
    pos = torch.arange(nk, device=kq.device) - start[inv[order]]
    bidx = torch.full((G, Bmax), nk, dtype=torch.long, device=kq.device)   # nk: an empty slot
    bidx[inv[order], pos] = order
    P = pats.to(kq.dtype) * torch.tensor(cval, dtype=kq.dtype, device=kq.device)
    bk = dict(S=torch.tensor(S, device=kq.device), P=P, bidx=bidx, Bmax=Bmax)
    n2, d2, m2 = _bucketed(qq, kq, vv, bk, scale)
    # a real match: the best score clears the zero-score keys (>= 104) and exactly one id pattern scores best (a tie of
    # patterns is a query between ids, e.g. a blend at a texel edge: garbage on both paths)
    ps = (qq[:, bk['S']] @ P.T).topk(2, 1).values
    hit = (mm >= 104.0) & (ps[:, 0] - ps[:, 1] > 1e-3 * ps[:, 0].abs())
    ref, got = num / den[:, None], n2 / d2[:, None]
    errq = (ref - got).abs().max(1).values / ref.abs().max(1).values.clamp(min=1e-30)
    # a query whose dense answer is itself a blend of two near-equal keys (top two within 104: both weights non-zero,
    # e.g. a texture column sampled exactly on the boundary between two columns) gets one of them from the lookup, as a
    # planned hard pick would: allowed, like hard picks' near-ties (the dense blend is garbage there anyway)
    amb = torch.zeros_like(hit); mis = (hit & (errq >= 1e-5)).nonzero(as_tuple=True)[0]   # (only the mismatches:
    for i in range(0, len(mis), 64):                                   # scoring every query against 459k keys at once
        t2 = (qq[mis[i:i + 64]] @ kq * scale).topk(2, 1).values       # raised the plan's peak to 21 GB)
        amb[mis[i:i + 64]] = (t2[:, 0] - t2[:, 1]) < 104.0
    good = hit & ((errq < 1e-5) | amb)
    err = float(errq[hit].max()) if hit.any() else 0.0
    info = (f'{G} buckets of up to {Bmax}, {int((~hit).sum())} of {len(hit)} queries without a unique match, '
            f'{int((hit & ~good).sum())} matched but not reproduced (max rel. diff {err:.2g}), '
            f'{int((hit & amb & (errq >= 1e-5)).sum())} near-ties picked')
    # a lookup is one where >= 99% of all queries have a unique match that reproduces the probe exactly: never vacuous (a
    # head whose "id" patterns tie for most queries, like the peels' "taken" channels, fails), and one pixel on a texel
    # block's edge (the full softmax blends two blocks, the lookup takes the better one) no longer turns off the lookup
    # for 64000 (it did at 320x200: 0.7 fps). But at most 1 in 10000 matched queries may differ: on a 320-query head
    # (per column) one is a whole wrong column, so there none may.
    ok = float(good.float().mean()) >= 0.99 and int((hit & ~good).sum()) <= 1e-4 * len(hit)
    return (bk if ok else None), info


def _bucketed(qq, kq, vv, bk, scale, hard=False):
    """num, den, m of a bucketed lookup (see _buckets): fixed shapes, no syncs. hard: the one best key."""
    S, P, bidx, Bmax = bk['S'], bk['P'], bk['bidx'], bk['Bmax']
    kT = torch.cat([kq.T, torch.zeros(1, kq.shape[0], dtype=kq.dtype, device=kq.device)])
    vx = torch.cat([vv, torch.zeros(1, vv.shape[1], dtype=vv.dtype, device=vv.device)])
    nums, dens, ms = [], [], []
    for i in range(0, len(qq), 4096):
        q_ = qq[i:i + 4096]
        idx = bidx[(q_[:, S] @ P.T).argmax(1)]                           # the best pattern's bucket
        sco = torch.einsum('qd,qbd->qb', q_, kT[idx]) * scale
        sco = sco.masked_fill(idx == len(kT) - 1, float('-inf'))
        if hard:                                                         # the best key; on a tie the lowest position
            best = sco.max(1, keepdim=True).values
            kpos = torch.where(sco == best, idx, torch.full_like(idx, len(kT))).min(1).values
            nums.append(vx[kpos]); dens.append(torch.ones(len(q_), dtype=vv.dtype, device=vv.device)); ms.append(best[:, 0])
            continue
        tv, ti = sco.topk(min(TOPK, Bmax), 1)
        mm = torch.clamp(tv[:, 0], min=0.0); p = torch.exp(tv - mm[:, None])
        nums.append((p[:, :, None] * vx[idx.gather(1, ti)]).sum(1)); dens.append(p.sum(1)); ms.append(mm)
    return torch.cat(nums), torch.cat(dens), torch.cat(ms)


FUSE = __import__('os').environ.get('FUSE', '1')    # planned fp32 frames as HIP kernels: '0' off, 'mlp' the MLP only
FUSE = False if FUSE == '0' else FUSE
WTOK = 4096          # fused heads with at least this many query (key) tokens build them 32 lanes per token, not a block
SORTB = __import__('os').environ.get('SORTB', '1') != '0'   # lookups by a nearest number: buckets sorted, peak searched
RARE = int(__import__('os').environ.get('RARE', '1') != '0')   # lookups pick their pattern from the rarest id dim's list first
INPLACE = __import__('os').environ.get('INPLACE', '1') != '0'   # plan's probe in the caller's input (Engine.adopt)
_MLP_SRC = r'''
#define M 9
typedef long long i64;
// meta per group: [act work start, out work start, token start, tokens, unit start, units, act start, row start, rows]
__device__ int grp(const int* meta, int G, i64 w, int col) {
    int g = 0; while (g + 1 < G && w >= meta[(g + 1) * M + col]) g++; return g;
}
// every (token, unit) of every group: silu(gate) * up, both sparse dot products with the token's norm scale
extern "C" __global__ void mlp_act(const float* x, int H, const float* sc, const int* meta, int G, int total,
        const int* tok, const int* ul, const int* gp, const int* gc, const float* gv,
        const int* up, const int* uc, const float* uv, float* act) {
    i64 w = blockIdx.x * (i64)blockDim.x + threadIdx.x; if (w >= total) return;
    const int* m = meta + grp(meta, G, w, 0) * M;
    i64 l = w - m[0]; int ti = (int)(l / m[5]), j = (int)(l - (i64)ti * m[5]);
    int t = tok[m[2] + ti], u = ul[m[4] + j]; const float* xr = x + (i64)t * H;
    float a = 0.0f, b = 0.0f;
    for (int p = gp[u]; p < gp[u + 1]; p++) a += gv[p] * xr[gc[p]];
    for (int p = up[u]; p < up[u + 1]; p++) b += uv[p] * xr[uc[p]];
    a *= sc[t]; b *= sc[t];
    act[m[6] + l] = a / (1.0f + expf(-a)) * b;
}
// every (token, written channel): the down projection's sum, added to the residual (one thread per element: no races)
extern "C" __global__ void mlp_out(float* x, int H, const int* meta, int G, int total, const int* tok,
        const int* rr, const int* rp, const int* rj, const float* rv, const float* act) {
    i64 w = blockIdx.x * (i64)blockDim.x + threadIdx.x; if (w >= total) return;
    const int* m = meta + grp(meta, G, w, 1) * M;
    i64 l = w - m[1]; int ti = (int)(l / m[8]), r = (int)(l - (i64)ti * m[8]);
    int t = tok[m[2] + ti], R = m[7] + r; const float* ar = act + m[6] + (i64)ti * m[5];
    float s = 0.0f;
    for (int p = rp[R]; p < rp[R + 1]; p++) s += rv[p] * ar[rj[p]];
    x[(i64)t * H + rr[R]] += s;
}
'''
_RESTORE_SRC = r'''
// dst[t, c] = src[t, c] for every (token, channel) a planned frame writes: meta per group [work start, token start,
// tokens, channel start, channels]
// (src null: dst[t, c] = 0, for frames run in place in the caller's input, Engine.adopt)
extern "C" __global__ void restore(float* dst, const float* src, int H, const int* meta, int G, int total,
                                   const int* tok, const int* ch) {
    long long w = blockIdx.x * (long long)blockDim.x + threadIdx.x; if (w >= total) return;
    int g = 0; while (g + 1 < G && w >= meta[(g + 1) * 5]) g++;
    const int* m = meta + g * 5; long long l = w - m[0]; int ti = (int)(l / m[4]), j = (int)(l - (long long)ti * m[4]);
    long long i = (long long)tok[m[1] + ti] * H + ch[m[3] + j]; dst[i] = src ? src[i] : 0.0f;
}
'''
_kern = {}


class Restore:
    """Undo a planned frame's writes in the work buffer (every channel any layer writes, per token group), so the
    next frame needs only its changed input rows copied, not the whole input."""
    def __init__(s, eng, dev):
        _kernels()
        meta, tok, ch = [], [], []; w = nt = nc = 0
        heads = [(eng.roles[k][0], eng.layers[k[0]]['heads'][k[1]]['o'].rows) for k in eng.roles if len(eng.roles[k][0])]
        for sel, plans in eng.groups:
            t = torch.arange(sel.start, sel.stop, device=dev) if isinstance(sel, slice) else sel
            cs = [p[2].rows for p in plans.values()] + [orow for op, orow in heads if bool(torch.isin(t[:1], op).any())]
            if not cs: continue
            cs = torch.unique(torch.cat(cs))
            meta.append([w, nt, len(t), nc, len(cs)]); tok.append(t); ch.append(cs)
            w += len(t) * len(cs); nt += len(t); nc += len(cs)
        s.meta = torch.tensor(meta, dtype=torch.int32, device=dev); s.G = len(meta); s.w = w
        s.tok = torch.cat(tok).int().contiguous(); s.ch = torch.cat(ch).int().contiguous()
        assert w < 2 ** 31

    def __call__(s, dst, src):
        if s.w: _kern['restore']((s.w + 255) // 256, 256, dst, src, dst.shape[1], s.meta, s.G, s.w, s.tok, s.ch)


def _csr(sp):
    """A Sparse's rows as CSR over all its output rows (int32 pointers and columns)."""
    o = torch.argsort(sp.r, stable=True)
    ptr = torch.zeros(sp.n_out + 1, dtype=torch.int32, device=sp.r.device)
    ptr[1:] = torch.cumsum(torch.bincount(sp.r, minlength=sp.n_out), 0)
    return ptr, sp.c[o].int(), sp.v[o].contiguous()


def _kernels():
    """Compile the fused kernels once per process (hiprtc; compiled code is not kept in a saved engine)."""
    if _kern: return
    import hipk
    _kern['act'], _kern['out'] = hipk.Kernel(_MLP_SRC, 'mlp_act'), hipk.Kernel(_MLP_SRC, 'mlp_out')
    for n in ('att_q', 'att_kv', 'att_out', 'att_iv', 'att_scan', 'att_q_w', 'att_kv_w'): _kern[n] = hipk.Kernel(_ATT_SRC, n)
    _kern['restore'] = hipk.Kernel(_RESTORE_SRC, 'restore')


class FusedMLP:
    """One layer's MLP over all its planned token groups as two kernel launches (instead of ~19 ops per group):
    every (token, unit) activation, then every (token, written channel) sum of the down projection."""
    def __init__(s, L, parts, dev):
        _kernels()
        s.g, s.u = _csr(L['gp']), _csr(L['up'])
        meta, tok, ul, rr, cnt, rj, rv = [], [], [], [], [], [], []
        w1 = w2 = nt = nu = nr = 0
        for sel, (_, _, dn) in parts:
            t = torch.arange(sel.start, sel.stop, device=dev) if isinstance(sel, slice) else sel
            U = torch.unique(dn.c); n = len(t); o = torch.argsort(dn.rpos, stable=True)
            meta.append([w1, w2, nt, n, nu, len(U), w1, nr, len(dn.rows)])   # (act start = act work start)
            tok.append(t); ul.append(U); rr.append(dn.rows); rj.append(torch.searchsorted(U, dn.c)[o]); rv.append(dn.v[o])
            cnt.append(torch.bincount(dn.rpos, minlength=len(dn.rows)))
            w1 += n * len(U); w2 += n * len(dn.rows); nt += n; nu += len(U); nr += len(dn.rows)
        I = lambda a: torch.cat(a).int().contiguous()
        s.meta = torch.tensor(meta, dtype=torch.int32, device=dev); s.G = len(meta)
        s.tok, s.ul, s.rr, s.rj, s.rv = I(tok), I(ul), I(rr), I(rj), torch.cat(rv).contiguous()
        c_ = torch.cat(cnt); s.rp = torch.zeros(len(c_) + 1, dtype=torch.int32, device=dev); s.rp[1:] = torch.cumsum(c_, 0)
        s.w1, s.w2 = w1, w2
        assert w1 < 2 ** 31 and w2 < 2 ** 31

    def __call__(s, x, sc, act):
        B = 256
        _kern['act']((s.w1 + B - 1) // B, B, x, x.shape[1], sc, s.meta, s.G, s.w1, s.tok, s.ul, *s.g, *s.u, act)
        _kern['out']((s.w2 + B - 1) // B, B, x, x.shape[1], s.meta, s.G, s.w2, s.tok, s.rr, s.rp, s.rj, s.rv, act)


_ATT_SRC = r'''
typedef long long i64;
#define NEG (-__builtin_huge_valf())
__device__ float bsum(float v, float* red) {          // block-wide sum (blockDim a power of two)
    int t = threadIdx.x; __syncthreads(); red[t] = v; __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) { if (t < s) red[t] += red[t + s]; __syncthreads(); }
    return red[0];
}
__device__ float bmax(float v, float* red) {
    int t = threadIdx.x; __syncthreads(); red[t] = v; __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) { if (t < s) red[t] = fmaxf(red[t], red[t + s]); __syncthreads(); }
    return red[0];
}
// the indices i < n with f(i) true, in order, into out (at most cap of them; all threads of the block call it);
// returns how many there are
template <typename F> __device__ int compact(int n, F f, int* out, int* scan, int cap = 0x7fffffff) {
    int tid = threadIdx.x, bd = blockDim.x, base = 0;
    for (int c = 0; c < n; c += bd) {
        int i = c + tid, fl = (i < n && f(i)) ? 1 : 0;
        __syncthreads(); scan[tid] = fl; __syncthreads();
        for (int o = 1; o < bd; o <<= 1) { int v = tid >= o ? scan[tid - o] : 0; __syncthreads(); scan[tid] += v; __syncthreads(); }
        if (fl && base + scan[tid] - 1 < cap) out[base + scan[tid] - 1] = i;
        base += scan[bd - 1];
    }
    __syncthreads(); return base;
}
// rows of a projection (CSR over all rows; rows[m]: the m-th compact row) of token row xr, times the norm scale s
__device__ float proj(const float* xr, float s, int r, const int* p, const int* c, const float* v) {
    float a = 0.0f; for (int j = p[r]; j < p[r + 1]; j++) a += v[j] * xr[c[j]]; return a * s;
}
// one block per token: n compact rows of a projection, RMS-normalised over the head dim D and weighted by w
__device__ void normed(const float* xr, float s, int n, const int* rows, const int* p, const int* c, const float* v,
                       const float* w, float D, float eps, float* out, float* red, int st = 1) {
    float ss = 0.0f;
    for (int m = threadIdx.x; m < n; m += blockDim.x) { float a = proj(xr, s, rows[m], p, c, v); out[(i64)m * st] = a; ss += a * a; }
    float f = rsqrtf(bsum(ss, red) / D + eps);
    for (int m = threadIdx.x; m < n; m += blockDim.x) out[(i64)m * st] = out[(i64)m * st] * f * w[m];
}
// the same per 32 lanes (one token each, 8 per block of 256: a 64000-token head launched 64000 blocks of 128 threads
// to build 3-number queries, ~0.4 ms of launch and reduction overhead), the norm's sum by lane shuffles
__device__ float wsum(float v) { for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32); return v; }
__device__ void normed_w(const float* xr, float s, int n, const int* rows, const int* p, const int* c, const float* v,
                         const float* w, float D, float eps, float* out, int lane, int st = 1) {
    float ss = 0.0f;
    for (int m = lane; m < n; m += 32) { float a = proj(xr, s, rows[m], p, c, v); out[(i64)m * st] = a; ss += a * a; }
    float f = rsqrtf(wsum(ss) / D + eps);
    for (int m = lane; m < n; m += 32) out[(i64)m * st] = out[(i64)m * st] * f * w[m];
}
extern "C" __global__ void att_q_w(int ntok, const float* x, int H, const float* sc, const int* tok, float D, float eps,
        int nq, const int* qr, const int* qp, const int* qc, const float* qv, const float* qw,
        int ng, const int* gr, const int* gp, const int* gc, const float* gv, float* Q, float* Gt) {
    int lane = threadIdx.x & 31, i = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); if (i >= ntok) return;
    int t = tok[i]; const float* xr = x + (i64)t * H; float s = sc[t];
    normed_w(xr, s, nq, qr, qp, qc, qv, qw, D, eps, Q + (i64)i * nq, lane);
    for (int j = lane; j < ng; j += 32) Gt[(i64)i * ng + j] = 1.0f / (1.0f + expf(-proj(xr, s, gr[j], gp, gc, gv)));
}
extern "C" __global__ void att_kv_w(int ntok, const float* x, int H, const float* sc, const int* tok, float D, float eps,
        int nk, const int* kr, const int* kp, const int* kc, const float* kv, const float* kw,
        int nv, const int* vr, const int* vp, const int* vc, const float* vv, float* K, float* V, int off, int nall) {
    int lane = threadIdx.x & 31, i = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); if (i >= ntok) return;
    int t = tok[i]; const float* xr = x + (i64)t * H; float s = sc[t];
    normed_w(xr, s, nk, kr, kp, kc, kv, kw, D, eps, K + off + i, lane, nall);
    for (int j = lane; j < nv; j += 32) V[(i64)i * nv + j] = proj(xr, s, vr[j], vp, vc, vv);
}
// queries: the normalised query and the sigmoid gate per value dim
extern "C" __global__ void att_q(const float* x, int H, const float* sc, const int* tok, float D, float eps,
        int nq, const int* qr, const int* qp, const int* qc, const float* qv, const float* qw,
        int ng, const int* gr, const int* gp, const int* gc, const float* gv, float* Q, float* Gt) {
    __shared__ float red[256];
    int i = blockIdx.x, t = tok[i]; const float* xr = x + (i64)t * H; float s = sc[t];
    normed(xr, s, nq, qr, qp, qc, qv, qw, D, eps, Q + (i64)i * nq, red);
    for (int j = threadIdx.x; j < ng; j += blockDim.x) Gt[(i64)i * ng + j] = 1.0f / (1.0f + expf(-proj(xr, s, gr[j], gp, gc, gv)));
}
// keys: the normalised key and the value (rows after the cached prefix's)
extern "C" __global__ void att_kv(const float* x, int H, const float* sc, const int* tok, float D, float eps,
        int nk, const int* kr, const int* kp, const int* kc, const float* kv, const float* kw,
        int nv, const int* vr, const int* vp, const int* vc, const float* vv, float* K, float* V, int off, int nall) {
    __shared__ float red[256];
    int i = blockIdx.x, t = tok[i]; const float* xr = x + (i64)t * H; float s = sc[t];
    normed(xr, s, nk, kr, kp, kc, kv, kw, D, eps, K + off + i, red, nall);  // K transposed: neighbouring keys adjacent
    for (int j = threadIdx.x; j < nv; j += blockDim.x) V[(i64)i * nv + j] = proj(xr, s, vr[j], vp, vc, vv);
}
// one block per query: scores over every visible key (or, for a lookup, the best id pattern's bucket), causal mask,
// softmax with the zero-score keys' count in the denominator (and, where they matter, their values: Vc is the running
// sum over the frame's zero-score tokens at positions ipos, VP the prefix's share), gate, and the output projection
// added to the residual. Scores are computed twice (max, then weights) rather than stored, and the weighted values
// summed over chunks of cap keys (only the non-zero weights of each): any number of keys fits.
extern "C" __global__ void att_out(float* x, int H, const int* tok, const float* Q, int nq, const float* Gt, int ng, const int* gi, int nv,
        const float* K, int nkd, const float* V, int nk, const int* vpos, const int* qi, const int* ki, int nm, float scale,
        int G, int nS, const int* S, const float* Pt, const int* bidx, int Bmax, const int* ip, const int* ig, const float* cnt,
        int nor, const int* orow, const int* op, const int* oj, const float* ov,
        int ni, const int* ipos, const float* Vc, const float* VP, int cap, int hard,
        int srt, const int* alw, int mb, const int* bcnt, const int* ub, const float* ua, int ma, float cb, int rare) {
    extern __shared__ float sh[];
    int i = blockIdx.x, t = tok[i], tid = threadIdx.x, bd = blockDim.x;
    float* red = sh; int* si = (int*)(red + bd); float* q = (float*)(si + bd); float* o = q + nq; float* pe = o + nv;
    int* ql = (int*)(pe + cap); int* sl = ql + nm; int* pl = sl + nS; float* ps = (float*)(pl + cap);
    for (int m = tid; m < nq; m += bd) q[m] = Q[(i64)i * nq + m];
    __syncthreads();
    // queries and softmax rows are mostly zeros: work on in-order lists of the non-zero entries (same sums, fixed order)
    int nql = compact(nm, [&](int m) { return q[qi[m]] != 0.0f; }, ql, si);
    const int* kl = 0; int n = nk; int bsel = -1;
    if (G) {                                           // a lookup: the best-scoring id pattern (lowest index on ties)
        int nsl = compact(nS, [&](int s) { return q[qi[S[s]]] != 0.0f; }, sl, si);
        auto pscore = [&](int g) {
            float a = 0.0f; for (int e = 0; e < nsl; e++) a += q[qi[S[sl[e]]]] * Pt[(i64)sl[e] * G + g]; return a;
        };
        auto argmax = [&](float best, int bi) {        // block-wide (best, lowest index)
            __syncthreads(); red[tid] = best; si[tid] = bi; __syncthreads();
            for (int s = bd / 2; s > 0; s >>= 1) {
                if (tid < s && (red[tid + s] > red[tid] || (red[tid + s] == red[tid] && si[tid + s] < si[tid]))) {
                    red[tid] = red[tid + s]; si[tid] = si[tid + s]; }
                __syncthreads();
            }
        };
        // only patterns sharing a non-zero id dim with the query can score above 0: score the union of those dims'
        // pattern lists (ip, ig: per id dim, its patterns); if none scores above 0, every pattern (garbage query)
        // first only the patterns of the query's rarest id dim: a pattern holding every one of the query's id dims
        // scores the most any can (all the query's id values positive; a pattern's value per dim is the same in every
        // pattern), so if one of those does, it is the answer, ties to the lowest index as before; else the union
        float full = 0.0f; bool pos = true; int emin = 0, lmin = 0x7fffffff;
        for (int e = 0; e < nsl; e++) {
            float qv = q[qi[S[sl[e]]]]; if (!(qv > 0.0f)) pos = false;
            int le = ip[sl[e] + 1] - ip[sl[e]]; if (le < lmin) { lmin = le; emin = e; }
        }
        float best = NEG; int bi = 0x7fffffff; bool done = false;
        if (rare && pos && nsl > 0) {
            for (int e = 0; e < nsl; e++) {            // (the full score, summed in pscore's order)
                float pv = 0.0f; int d = sl[e];        // a dim's value: any pattern of its list holds it
                if (ip[d + 1] > ip[d]) pv = Pt[(i64)d * G + ig[ip[d]]];
                full += q[qi[S[d]]] * pv;
            }
            for (int r = tid; r < lmin; r += bd) {
                int g = ig[ip[sl[emin]] + r]; float a = pscore(g);
                if (a > best || (a == best && g < bi)) { best = a; bi = g; }
            }
            argmax(best, bi);
            done = red[0] == full;
            best = NEG; bi = 0x7fffffff;
        }
        if (!done) {
            int L = 0; for (int e = 0; e < nsl; e++) L += ip[sl[e] + 1] - ip[sl[e]];
            for (int u = tid; u < L; u += bd) {
                int e = 0, r = u; while (r >= ip[sl[e] + 1] - ip[sl[e]]) { r -= ip[sl[e] + 1] - ip[sl[e]]; e++; }
                int g = ig[ip[sl[e]] + r]; float a = pscore(g);
                if (a > best || (a == best && g < bi)) { best = a; bi = g; }
            }
            argmax(best, bi);
        }
        if (!(red[0] > 0.0f)) {
            best = NEG; bi = 0x7fffffff;
            for (int g = tid; g < G; g += bd) { float a = pscore(g); if (a > best) { best = a; bi = g; } }
            argmax(best, bi);
        }
        int b = si[0]; if (b < 0 || b >= G) b = 0;   // a NaN query matches nothing: never index out of range
        kl = bidx + (i64)b * Bmax; n = Bmax; bsel = b;
        __syncthreads();
    }
    auto key = [&](int k) { return kl ? kl[k] : k; };
    auto score = [&](int k) {
        int kk = key(k); if (kk >= nk || vpos[kk] > t) return NEG;
        float a = 0.0f;                                // K is transposed: threads (keys) read adjacent addresses
        for (int e = 0; e < nql; e++) { int m = ql[e]; a += q[qi[m]] * K[(i64)ki[m] * nk + kk]; }
        return a * scale;
    };
    // all keys fit the list space: each score computed once and kept (ps); else computed again per pass
    if (hard) {                                        // a hard pick: the best key's value (on a tie the lowest
        float best = NEG; int bi = 0x7fffffff;          // position), no softmax
        int lo0 = 0, hi0 = n;
        if (srt && bsel >= 0) {                        // a bucket sorted by a nearest-number key (2 pos, -pos^2): its
            bool okq = q[qi[mb]] > 0.0f;               // score is a hill along the order (the query touches no other
            for (int e = 0; e < nql && okq; e++) if (!alw[ql[e]]) okq = false;   // varying dim): binary-search the
            int nb_ = bcnt[bsel];                      // peak (every thread alike: no syncs), then score +-4 exactly
            if (okq && nb_ > 0) {                      // (on the bucket's search list: one key per position, the
                kl = ub + (i64)bsel * Bmax; n = nb_;   // lowest, as the full scan's tie rule picks among equal scores)
                // the peak's position from the key structure: score = qa A + qb B, B = -cb A^2, so A* = qa / (2 cb qb);
                // a search over the sorted positions (scores near the peak are equal up to fp32 noise: a search on
                // them went the wrong way)
                const float* av = ua + (i64)bsel * Bmax; float as_ = q[qi[ma]] / (2.0f * cb * q[qi[mb]]);
                int lo = 0, hi = nb_ - 1;
                while (lo < hi) { int mid = (lo + hi + 1) >> 1; if (av[mid] <= as_) lo = mid; else hi = mid - 1; }
                lo0 = max(0, lo - 4); hi0 = min(nb_, lo + 5);
            }
        }
        for (int k = lo0 + tid; k < hi0; k += bd) {
            float v = score(k); int kk = key(k);
            if (kk < nk && (v > best || (v == best && kk < bi))) { best = v; bi = kk; }
        }
        __syncthreads(); red[tid] = best; si[tid] = bi; __syncthreads();
        for (int s = bd / 2; s > 0; s >>= 1) {
            if (tid < s && (red[tid + s] > red[tid] || (red[tid + s] == red[tid] && si[tid + s] < si[tid]))) {
                red[tid] = red[tid + s]; si[tid] = si[tid + s]; }
            __syncthreads();
        }
        int b = si[0]; bool ok = b >= 0 && b < nk;
        for (int j = tid; j < nv; j += bd) o[j] = ok ? V[(i64)b * nv + j] * Gt[(i64)i * ng + gi[j]] : 0.0f;
        __syncthreads();
        for (int r = tid; r < nor; r += bd) {
            float a = 0.0f; for (int j = op[r]; j < op[r + 1]; j++) a += ov[j] * o[oj[j]];
            x[(i64)t * H + orow[r]] += a;
        }
        return;
    }
    bool keep = n <= cap; float mx = NEG;
    for (int k = tid; k < n; k += bd) { float v = score(k); if (keep) ps[k] = v; mx = fmaxf(mx, v); }
    auto sc_ = [&](int k) { return keep ? ps[k] : score(k); };
    float M = fmaxf(bmax(mx, red), 0.0f), d = 0.0f;
    for (int j = tid; j < nv; j += bd) o[j] = 0.0f;
    for (int c0 = 0; c0 < n; c0 += cap) {
        int npl = compact(min(cap, n - c0), [&](int k) { float e = expf(sc_(c0 + k) - M); d += e; return e != 0.0f; }, pl, si);
        for (int e = tid; e < npl; e += bd) pe[e] = expf(sc_(c0 + pl[e]) - M);
        __syncthreads();
        for (int j = tid; j < nv; j += bd) {
            float a = o[j]; for (int e = 0; e < npl; e++) a += pe[e] * V[(i64)key(c0 + pl[e]) * nv + j]; o[j] = a;
        }
    }
    float z = expf(-M), den = bsum(d, red) + z * cnt[i];
    int c = 0;                                         // zero-score frame tokens at or before this query
    if (ni) { int lo = 0, hi = ni; while (lo < hi) { int m = (lo + hi) / 2; if (ipos[m] <= t) lo = m + 1; else hi = m; } c = lo; }
    for (int j = tid; j < nv; j += bd) {
        float a = o[j];
        if (VP) a += z * ((c ? Vc[(i64)(c - 1) * nv + j] : 0.0f) + VP[j]);
        o[j] = a / den * Gt[(i64)i * ng + gi[j]];
    }
    __syncthreads();
    for (int r = tid; r < nor; r += bd) {
        float a = 0.0f; for (int j = op[r]; j < op[r + 1]; j++) a += ov[j] * o[oj[j]];
        x[(i64)t * H + orow[r]] += a;
    }
}
// the values of the frame's zero-score tokens (one block each), then their running sum (one thread per value dim)
extern "C" __global__ void att_iv(const float* x, int H, const float* sc, const int* tok,
        int nv, const int* vr, const int* vp, const int* vc, const float* vv, float* V) {
    int i = blockIdx.x, t = tok[i]; const float* xr = x + (i64)t * H;
    for (int j = threadIdx.x; j < nv; j += blockDim.x) V[(i64)i * nv + j] = proj(xr, sc[t], vr[j], vp, vc, vv);
}
extern "C" __global__ void att_scan(float* V, int n, int nv) {   // one block per value dim: a chunked block scan
    __shared__ float sc[256];
    int j = blockIdx.x, tid = threadIdx.x; float carry = 0.0f;
    for (int c = 0; c < n; c += 256) {
        int k = c + tid; float v = k < n ? V[(i64)k * nv + j] : 0.0f;
        __syncthreads(); sc[tid] = v; __syncthreads();
        for (int o = 1; o < 256; o <<= 1) { float u = tid >= o ? sc[tid - o] : 0.0f; __syncthreads(); sc[tid] += u; __syncthreads(); }
        if (k < n) V[(i64)k * nv + j] = sc[tid] + carry;
        carry += sc[255];
    }
}
'''


class FusedHead:
    """One planned attention head as three kernel launches (instead of ~72 ops): queries and gates, the frame's
    keys and values (after the cached prefix's, copied in once), then scores, softmax, gate and output projection.
    The softmax is over every visible key (or the lookup's bucket), the stock function, not the top-k shortcut."""
    BD, CAP = 128, 2048                                                # threads per block; keys per chunk
    BOM, IDX = None, True       # output kernel's threads for many-query heads (None: by width); the pattern index

    def __init__(s, eng, L, key, dev):
        _kernels()
        open_, last, cand, vi, inv_ = eng.roles[key]
        pre = eng._pre.get(key); s.hard = int(key in eng._hard)
        qs, ks, vs, o = L['q'], L['k'], L['v'], L['o']
        s.D, s.eps = float(L['D']), float(eng.eps)
        f32 = lambda a: a.float().contiguous(); i32 = lambda a: a.int().contiguous()
        s.tok = i32(open_); s.nq = len(open_)
        s.q = (len(qs.rows), i32(qs.rows), *_csr(qs), f32(1.0 + L['qn'][qs.rows]))
        ug, gi = torch.unique(L['ginv'][vs.rows], return_inverse=True)   # distinct gate rows, and each value dim's
        s.g = (len(ug), i32(ug), *_csr(L['g'])); s.gi = i32(gi)
        s.kf = i32(vi if pre is None else pre[2]); nP = 0 if pre is None else len(pre[0])
        s.k = (len(ks.rows), i32(ks.rows), *_csr(ks), f32(1.0 + L['kn'][ks.rows]))
        s.v = (len(vs.rows), i32(vs.rows), *_csr(vs))
        nkd, nvd, nk = len(ks.rows), len(vs.rows), nP + len(s.kf)
        s.K = torch.zeros(nkd, nk, device=dev); s.V = torch.zeros(nk, nvd, device=dev)   # keys transposed
        if nP: s.K[:, :nP] = pre[0].T; s.V[:nP] = pre[1]
        s.nP, s.Vf = nP, s.V[nP:]
        s.Q = torch.zeros(s.nq, len(qs.rows), device=dev); s.Gt = torch.zeros(s.nq, len(ug), device=dev)
        qi, ki = L['qk']
        s.att = (nkd, s.V, nk, i32(vi), i32(qi), i32(ki), len(qi), float(L['D'] ** -0.5))
        bk = eng._bucket.get(key)
        if bk is not None and not s.IDX:                               # (no index: an empty list per id dim)
            s.bk = (len(bk['P']), len(bk['S']), i32(bk['S']), f32(bk['P'].T), i32(bk['bidx']), bk['Bmax'],
                    torch.zeros(len(bk['S']) + 1, dtype=torch.int32, device=dev), s.tok)
        elif bk is not None:                                           # + per id dim, the patterns using it
            nz = (bk['P'] != 0).T                                      # (nS, G)
            ip = torch.zeros(nz.shape[0] + 1, dtype=torch.int32, device=dev); ip[1:] = torch.cumsum(nz.sum(1), 0)
            s.bk = (len(bk['P']), len(bk['S']), i32(bk['S']), f32(bk['P'].T), i32(bk['bidx']), bk['Bmax'],
                    ip, i32(nz.nonzero(as_tuple=True)[1]))
        else: s.bk = (0, 0, s.tok, s.Q, s.tok, 0, s.tok, s.tok)     # (unused pointers)
        s.srt = (0, s.tok, 0, s.tok); s.ub = s.tok; s.ua = s.Q; s.ma = 0; s.cb = 1.0   # (no sorted buckets: unused)
        if bk is not None and s.hard and SORTB: s._sort_buckets(qi, ki, nk, dev)
        invf, cnt, VP = eng._invis(key, last, vi, open_); s.cnt = f32(cnt)
        if inv_:                                                       # zero-score keys whose values matter: theirs
            vz = (getattr(eng, '_vnz', None) or {}).get(key)          # (only tokens whose value can be non-zero:
            if vz is not None: invf = invf * vz[:len(invf)].to(invf.dtype)   # the rest add exact zeros)
            s.itok = i32(invf.nonzero(as_tuple=True)[0])               # (frame tokens), running sum, and the prefix's
            s.Vi = torch.zeros(len(s.itok), nvd, device=dev)
            s.inv = (len(s.itok), s.itok, s.Vi, f32(VP) if VP is not None else torch.zeros(nvd, device=dev))
        else: s.itok = None; s.inv = (0, None, None, None)
        orp, ov_, opos = L['ov']; oo = torch.argsort(orp, stable=True)
        optr = torch.zeros(len(o.rows) + 1, dtype=torch.int32, device=dev)
        optr[1:] = torch.cumsum(torch.bincount(orp, minlength=len(o.rows)), 0)
        s.o = (len(o.rows), i32(o.rows), optr, i32(opos[oo]), f32(ov_[oo]))
        # threads per query: few queries -> many each (fill the GPU); many queries -> few, more for wide value rows
        # (measured at 320x200: 64 best for narrow heads, 256 for 1080 value dims)
        s.BO = 1024 if s.nq < 4096 else s.BOM or (256 if nvd >= 512 else 64)                          # few queries: more threads each (fill the GPU)
        s.cap = min(FusedHead.cap_for(L), s.bk[5] if bk is not None else nk)   # list space: no more than the keys scanned
        s.shared = 4 * (s.BO * 2 + len(qs.rows) + nvd + 3 * s.cap + len(qi) + s.bk[1])

    def _sort_buckets(s, qi, ki, nk, dev):
        """A lookup whose keys (all static prefix keys) pick the nearest number within a bucket: two key dims a, b
        with b = -c a^2 (c > 0) on every key (the table trick's 2 pos, -pos^2, as k_norm scales them). Then within a
        bucket the score is c' (2 pos x - pos^2) + constants, a hill along pos: sort each bucket by a, and the kernel
        binary-searches the peak instead of scoring every key (a texture fetch: 256 keys -> ~20 scores). Exact: the
        peak's +-4 neighbours are scored as before (ties: the lowest position). Queries touching any other dim whose
        keys vary fall back to the full scan."""
        bidx = s.bk[4].long(); G, Bm = bidx.shape[0] if bidx.dim() == 2 else len(bidx) // s.bk[5], s.bk[5]
        bidx = bidx.view(G, Bm); valid = bidx < nk
        if bool((bidx[valid] >= s.nP).any()): return                    # frame keys: their values move, no static order
        S_ = set(int(v) for v in s.bk[2].tolist())
        Kk = s.K[ki.long()][:, bidx[valid]]                            # (pair dims, bucket keys)
        vary = [m for m in range(len(ki)) if m not in S_ and bool((Kk[m] != 0).any())]
        for a in vary:
            for b in vary:
                if a == b: continue
                A, Bv = Kk[a].double(), Kk[b].double(); nzA = A.abs() > 0
                if not bool(nzA.any()) or bool(((~nzA) & (Bv != 0)).any()): continue
                cc = -Bv[nzA] / A[nzA] ** 2
                if not bool((cc > 0).all()) or float((cc.max() - cc.min()) / cc.mean()) > 1e-4: continue
                Akey = torch.full((G, Bm), float('inf'), dtype=torch.float64, device=dev)
                Akey[valid] = s.K[int(ki[a])][bidx[valid]].double()
                # order by (position, key index); the search list keeps one key per position, the lowest index: keys at
                # one position differ only in dims these queries never touch, so they score alike and the full scan's
                # tie rule (lowest index) picks that one (a posts read asks for any block: 9 copies of each column)
                kix = torch.where(valid, bidx, torch.full_like(bidx, nk)).double()
                order = torch.from_numpy(np.lexsort((kix.cpu().numpy(), Akey.cpu().numpy()), axis=1)).to(dev)
                sb = torch.gather(bidx, 1, order); As = torch.gather(Akey, 1, order)
                first = torch.ones_like(sb, dtype=torch.bool); first[:, 1:] = As[:, 1:] != As[:, :-1]
                first &= torch.isfinite(As)
                ub = torch.full_like(sb, nk); ucnt = first.sum(1); ua = torch.full(sb.shape, float('inf'), device=dev)
                for g in range(G): ub[g, :int(ucnt[g])] = sb[g][first[g]]; ua[g, :int(ucnt[g])] = As[g][first[g]].float()
                alw = torch.ones(len(ki), dtype=torch.int32, device=dev)
                for m in vary:
                    if m not in (a, b): alw[m] = 0                     # (a query using another varying dim: full scan)
                s.bk = s.bk[:4] + (sb.reshape(-1).int().contiguous(),) + s.bk[5:]
                s.srt = (1, alw.contiguous(), int(b), ucnt.int().contiguous()); s.ub = ub.reshape(-1).int().contiguous()
                s.ua, s.ma, s.cb = ua.reshape(-1).contiguous(), int(a), float(cc.median())
                return

    @staticmethod
    def cap_for(L):
        """Keys per chunk: CAP, or less for wide heads so that the per-query data fits shared memory (64 KB). The
        kernel takes the keys in chunks of cap either way (more keys than cap: scores computed twice). E1M2's wall
        peels (a checklist dim per wall: ~2,500 query and value dims) did not fit with 2048 and ran unfused, 36 heads
        at ~2.8 ms each (2026-11-06); with 1024 / 512 they fuse."""
        rest = 2048 + len(L['q'].rows) + len(L['v'].rows) + 2 * len(L['qk'][0])
        for cap in (FusedHead.CAP, 1024, 512, 256):
            if 3 * cap + rest <= 15000: return cap
        return 0

    @staticmethod
    def fits(eng, L, key):
        """Planned heads with open queries whose per-query data fits shared memory (64 KB)."""
        open_, last, cand, vi, inv_ = eng.roles[key]
        if len(open_) == 0 or vi is None: return False
        return FusedHead.cap_for(L) > 0

    def prep(s, x, sc):
        """The reads of x: queries, gates, frame keys and values (all heads of a layer prep before any writes)."""
        H, BD = x.shape[1], s.BD
        if s.nq >= WTOK: _kern['att_q_w']((s.nq + 7) // 8, 256, s.nq, x, H, sc, s.tok, s.D, s.eps, *s.q, *s.g, s.Q, s.Gt)
        elif s.nq: _kern['att_q'](s.nq, BD, x, H, sc, s.tok, s.D, s.eps, *s.q, *s.g, s.Q, s.Gt)   # (few tokens: a block each)
        if len(s.kf) and getattr(s, 'kv_from', None) is None:          # (else an earlier head's, the same: see _share_kv)
            if len(s.kf) >= WTOK: _kern['att_kv_w']((len(s.kf) + 7) // 8, 256, len(s.kf), x, H, sc, s.kf, s.D, s.eps, *s.k, *s.v, s.K, s.Vf, s.nP, s.K.shape[1])
            else: _kern['att_kv'](len(s.kf), BD, x, H, sc, s.kf, s.D, s.eps, *s.k, *s.v, s.K, s.Vf, s.nP, s.K.shape[1])
        if s.itok is not None and len(s.itok):
            _kern['att_iv'](len(s.itok), BD, x, H, sc, s.itok, *s.v, s.Vi)
            _kern['att_scan'](s.v[0], 256, s.Vi, len(s.itok), s.v[0])

    def __call__(s, x):
        _kern['att_out'](s.nq, s.BO, x, x.shape[1], s.tok, s.Q, s.q[0], s.Gt, s.g[0], s.gi, s.v[0], s.K, *s.att, *s.bk, s.cnt, *s.o,
                         *s.inv, s.cap, s.hard, *s.srt, s.ub, s.ua, s.ma, s.cb, RARE, shared=s.shared)


class Sparse:
    """A weight (out, in) as its non-zeros, optionally with an RMSNorm weight folded into the inputs."""
    def __init__(s, w, norm=None, dtype=torch.float32):
        nz = _nz(w)
        s.r, s.c = nz[0], nz[1]; s.v = w[nz].to(dtype); s.n_out = w.shape[0]
        if norm is not None: s.v = s.v * (1.0 + norm[s.c].to(dtype))
        s._index()

    @staticmethod
    def coo(d, n_out, n_in, norm=None, dtype=torch.float32, device='cuda'):
        """From {(row, col): value} (stock.build_attn's sparse view): the same object Sparse(dense) makes, entries in
        nonzero()'s row-major order, values rounded to float32 as the dense weights hold them."""
        t = Sparse.__new__(Sparse)
        items = sorted((rc, v) for rc, v in d.items() if np.float32(v) != 0)
        r = torch.tensor([rc[0] for rc, _ in items], dtype=torch.long, device=device)
        c_ = torch.tensor([rc[1] for rc, _ in items], dtype=torch.long, device=device)
        t.r, t.c, t.n_out = r, c_, n_out
        t.v = torch.tensor([v for _, v in items], dtype=torch.float32, device=device).to(dtype)
        if norm is not None: t.v = t.v * (1.0 + norm[t.c].to(dtype))
        t._index(); return t

    def _index(s):
        s.rows, s.rpos = torch.unique(s.r, return_inverse=True)    # output rows in use, and each weight's slot
        s.cols = torch.unique(s.c)

    def subset(s, keep_rows):
        """The same matrix restricted to output rows in keep_rows (a bool mask over rows)."""
        m = keep_rows[s.r]; t = Sparse.__new__(Sparse)
        t.r, t.c, t.v, t.n_out = s.r[m], s.c[m], s.v[m], s.n_out; t._index(); return t

    def __call__(s, x, scale, sel=None, compact=False):
        """normalised(x[sel]) @ w.T; scale is every token's 1 / rms. compact: only rows in use (in s.rows order)."""
        n = len(s.rows) if compact else s.n_out
        idx = s.rpos if compact else s.r
        outs = []
        for t in _chunks(sel, x.shape[0]):
            o = torch.zeros(_len(t), n, device=x.device, dtype=x.dtype)
            if len(s.r): o.index_add_(1, idx, _gather(x, t, s.c) * scale[t][:, None].to(x.dtype) * s.v)
            outs.append(o)
        if not outs: return torch.zeros(0, n, device=x.device, dtype=x.dtype)    # no tokens selected
        return torch.cat(outs) if len(outs) != 1 else outs[0]


class Engine:
    def __init__(s, model, dtype=torch.float32):
        """dtype: the residual stream and all products (float32; bfloat16 breaks the compiler's arithmetic; float64 is the
        exact reference for precision.py)."""
        cfg = model.config; s.eps = cfg.rms_norm_eps; s.H = cfg.hidden_size; s.dt = dtype
        SP = lambda w, n=None: Sparse(w, n, dtype)
        s.final = model.norm.weight.detach().to(dtype)
        s.layers = []; s.groups = None; s._rec = None; s.roles = None; s._invc = {}; s._causal = {}; s._maskq = {}; s._sc = None
        s._bucket = {}; s.P = 0; s._pre = {}; s.bank = {}; s._full = False; s._N = None; s._fmlp = None; s._fhead = {}; s._rst = None; s._buf = None; s._hard = set()
        with torch.no_grad():
            fill = getattr(model, '_fill', None)                  # stock.build_attn(lazy=...): one layer at a time
            sparse = getattr(model, '_sparse', None)              # (and its sparse view: no dense round trip)
            for i, lay in enumerate(model.layers):
                if sparse is not None:
                    if i % 10 == 0: log(f'engine: reading layer {i} of {len(model.layers)} (sparse)')
                    t0 = _pt(); s.layers.append(s._layer_sparse(sparse(i), cfg, lay.block_type, dtype)); _pt(('setup', 'sparse'), t0)
                    continue
                if i % 10 == 0: log(f'engine: reading layer {i} of {len(model.layers)}')
                t0 = _pt()
                if fill: fill(i)
                t0 = _pt(('setup', 'fill'), t0)
                inn, post = lay.input_layernorm.weight.detach().float(), lay.post_attention_layernorm.weight.detach().float()
                L = dict()
                if lay.block_type == 'full_attention':
                    a = lay.self_attn; D = a.head_dim; NH = cfg.num_attention_heads
                    assert cfg.num_key_value_heads == NH, 'every head has its own keys and values'
                    rot = int(D * cfg.rope_parameters.get('partial_rotary_factor', 1.0))
                    qn, kn = a.q_norm.weight.detach().to(dtype), a.k_norm.weight.detach().to(dtype)
                    heads = []
                    for h in range(NH):                                          # heads with no output are skipped
                        qw, gw = a.q_proj.weight[2 * h * D:2 * h * D + D], a.q_proj.weight[2 * h * D + D:2 * h * D + 2 * D]
                        kw, vw = a.k_proj.weight[h * D:h * D + D], a.v_proj.weight[h * D:h * D + D]
                        ow = a.o_proj.weight[:, h * D:h * D + D]
                        if not vw.any() or not ow.any(): continue
                        assert not qw[:rot].any() and not kw[:rot].any(), 'rotated dims must be unused'
                        ug, ginv = torch.unique(gw, dim=0, return_inverse=True)   # identical gate rows computed once
                        kvar = kw.clone(); kvar[:, 0] = 0                           # the key minus its constant part
                        Hd = dict(D=D, q=SP(qw, inn), g=SP(ug, inn), ginv=ginv, k=SP(kw, inn), kvar=SP(kvar, inn),
                                  v=SP(vw, inn), o=SP(ow), qn=qn, kn=kn)
                        qs, ks, vs, os_ = Hd['q'], Hd['k'], Hd['v'], Hd['o']
                        common = qs.rows[torch.isin(qs.rows, ks.rows)]               # dims both q and k can fill
                        Hd['qk'] = (torch.searchsorted(qs.rows, common), torch.searchsorted(ks.rows, common))
                        om = torch.isin(os_.c, vs.rows)                              # o weights on dims v can fill
                        Hd['ov'] = (os_.rpos[om], os_.v[om], torch.searchsorted(vs.rows, os_.c[om]))   # masked once, here
                        heads.append(Hd)
                    L.update(kind='attn', heads=heads); t0 = _pt(('setup', 'heads'), t0)
                else:
                    la = lay.linear_attn
                    used = any(p.any() for p in (la.in_proj_qkv.weight, la.in_proj_z.weight, la.out_proj.weight))
                    assert not used, 'linear attention with weights is not supported yet'
                    L.update(kind='none')
                m = lay.mlp
                L.update(gp=SP(m.gate_proj.weight, post), up=SP(m.up_proj.weight, post), dn=SP(m.down_proj.weight))
                t0 = _pt(('setup', 'mlp'), t0)
                s.layers.append(L)
                if fill:
                    for k_ in ('qn', 'kn'):                           # keep these (views), then free the layer
                        for Hd in L.get('heads', []): Hd[k_] = Hd[k_].clone()
                    lay.to_empty(device='meta')

    def _layer_sparse(s, Lw, cfg, kind, dtype):
        """One layer from stock.build_attn's sparse view: the same heads and MLP as reading the dense layer."""
        dev = 'cuda'; H, M = s.H, cfg.intermediate_size
        norm = torch.full((H,), Lw['gain'], dtype=torch.float32, device=dev)
        SPc = lambda d, n_out, n_in, nrm=None: Sparse.coo(d, n_out, n_in, nrm, dtype, dev)
        L = dict()
        if kind == 'full_attention':
            D = cfg.head_dim; heads = []
            for hw in Lw['heads']:
                if not any(np.float32(v_) != 0 for v_ in hw['v'].values()) or not hw['o']: continue
                kvar = {rc: v_ for rc, v_ in hw['k'].items() if rc[1] != 0}   # the key minus its constant part
                Hd = dict(D=D, q=SPc(hw['q'], D, H, norm), g=SPc(hw['g'], 1, H, norm),
                          ginv=torch.zeros(D, dtype=torch.long, device=dev), k=SPc(hw['k'], D, H, norm),
                          kvar=SPc(kvar, D, H, norm), v=SPc(hw['v'], D, H, norm), o=SPc(hw['o'], H, D),
                          qn=torch.full((D,), np.float32(hw['qn']), dtype=torch.float32, device=dev).to(dtype),
                          kn=torch.zeros(D, dtype=dtype, device=dev))
                qs, ks, vs, os_ = Hd['q'], Hd['k'], Hd['v'], Hd['o']
                common = qs.rows[torch.isin(qs.rows, ks.rows)]
                Hd['qk'] = (torch.searchsorted(qs.rows, common), torch.searchsorted(ks.rows, common))
                om = torch.isin(os_.c, vs.rows)
                Hd['ov'] = (os_.rpos[om], os_.v[om], torch.searchsorted(vs.rows, os_.c[om]))
                heads.append(Hd)
            L.update(kind='attn', heads=heads)
        else: L.update(kind='none')
        def mat(t, n_out, nrm=None):                           # the compiler's sparse matrix (row-major once coalesced)
            if t is None: return SPc({}, n_out, 0, nrm)
            t = t.to_sparse_coo().coalesce(); ix = t.indices().to(dev); vv = t.values().to(dev).float()
            keep = vv != 0; r_ = Sparse.__new__(Sparse)
            r_.r, r_.c, r_.n_out = ix[0][keep], ix[1][keep], n_out; r_.v = vv[keep].to(dtype)
            if nrm is not None: r_.v = r_.v * (1.0 + nrm[r_.c].to(dtype))
            r_._index(); return r_
        G, U, Dn = Lw['mlp'] if Lw['mlp'] is not None else (None, None, None)
        L.update(gp=mat(G, M, norm), up=mat(U, M, norm), dn=mat(Dn, H))
        return L

    def _scale(s, ss):
        if s._sc is not None: return s._sc                         # constant norm (see plan)
        return torch.rsqrt(ss / s.H + s.eps).to(s.dt)

    def _write(s, x, ss, idx, rows, d):
        """x[idx, rows] += d (idx: token indices or a slice), keeping each token's sum of squares exact."""
        old = _gather(x, idx, rows); new = (old + d).to(x.dtype)
        if s._sc is None: ss[idx] += (new.double() ** 2 - old.double() ** 2).sum(1)
        if isinstance(idx, slice): x[idx, rows] = new
        else: x[idx[:, None], rows[None, :]] = new

    def _mlp(s, x, ss, sc, gp, up, dn, sel):
        if len(dn.r) == 0: return
        for t in _chunks(sel, x.shape[0]):
            act = F.silu(gp(x, sc, t)) * up(x, sc, t)
            d = torch.zeros(_len(t), len(dn.rows), device=x.device, dtype=x.dtype)
            d.index_add_(1, dn.rpos, act[:, dn.c] * dn.v)
            s._write(x, ss, t, dn.rows, d)

    def start(s, x, dirty=None):
        """The residual stream and each token's sum of squares (float64, over the non-zero inputs only). dirty: the
        only rows of x changed since the last call (planned, fused frames): the last frame's writes are undone and
        those rows copied, instead of copying all of x. In place (adopt): x is the work buffer; the last frame's writes
        are zeroed (adopt checked they start at 0) and nothing is copied."""
        if getattr(s, '_inplace', False):
            if getattr(s, '_buf', None) is not None and x.data_ptr() == s._buf.data_ptr() and x.shape == s._buf.shape:
                if getattr(s, '_rst', None) is not None and s.roles is not None and s.groups is not None: s._rst(x, None)
                else: s._zero_written(x)
                if getattr(s, '_ss', None) is None or s._ss.shape[0] != x.shape[0]:
                    s._ss = torch.zeros(x.shape[0], dtype=torch.float64, device=x.device)
                if s._sc is None or len(s._sc) != x.shape[0]:            # (probe frames track the norm)
                    r_, c_ = _nz(x); v_ = x[r_, c_].double()
                    s._ss = torch.zeros(x.shape[0], dtype=torch.float64, device=x.device).index_add_(0, r_, v_ * v_)
                    s._ss0 = s._ss.clone()
                return x, s._ss
            s._inplace = False; s._buf = None                            # another input: back to a work buffer
        if dirty is not None and getattr(s, '_rst', None) is not None and s._buf is not None and s._buf.shape == x.shape:
            s._rst(s._buf, x)
            if len(dirty): s._buf[dirty] = x[dirty]
            return s._buf, s._ss
        # reuse one work buffer (a fresh ~1 GB copy per frame costs more than the copy itself)
        if getattr(s, '_buf', None) is None or s._buf.shape != x.shape: s._buf = torch.empty_like(x, dtype=s.dt)
        x = s._buf.copy_(x)
        if s._sc is not None and len(s._sc) == x.shape[0]:         # constant norm: nothing to track
            if getattr(s, '_ss', None) is None or s._ss.shape[0] != x.shape[0]:
                s._ss = torch.zeros(x.shape[0], dtype=torch.float64, device=x.device)
            return x, s._ss
        r_, c_ = _nz(x); v_ = x[r_, c_].double()
        ss = torch.zeros(x.shape[0], dtype=torch.float64, device=x.device).index_add_(0, r_, v_ * v_)
        if getattr(s, '_ss', None) is None or s._ss.shape != ss.shape: s._ss = ss
        else: s._ss.copy_(ss)
        s._ss0 = ss.clone()                                            # (plan compares start and finish)
        return x, s._ss

    def _written(s, dev):
        """Every channel some layer may write (MLP outputs, head outputs), as a mask."""
        w = torch.zeros(s.H, dtype=torch.bool, device=dev)
        for L in s.layers:
            if len(L['dn'].r): w[L['dn'].rows] = True
            for Hd in L.get('heads', []): w[Hd['o'].rows] = True
        return w

    def _zero_written(s, x, B_=4096):
        w = s._written(x.device).nonzero(as_tuple=True)[0]
        for i in range(0, x.shape[0], B_): x[i:i + B_, w] = 0.0
        kp = getattr(s, '_keep', None)                           # (input entries in written channels: put back)
        if kp is not None and len(kp[0]): x[kp[0], kp[1]] = kp[2]

    def _inplace_ok(s, x, B_=4096):
        """Can frames run in place in x: undoing a frame is zeroing every channel a layer may write, then putting back
        the few input entries that sit in such channels (s._keep: an aliased input, e.g. the walls' ids on channels
        the ray tokens write: compiler.input alias), and no channel is one the host may write (s.writable)?
        (reason or None)"""
        w = s._written(x.device); wi = w.nonzero(as_tuple=True)[0]; kr, kc = [], []
        for i in range(0, x.shape[0], B_):
            r_, c_ = (x[i:i + B_, wi] != 0).nonzero(as_tuple=True)
            if len(r_): kr.append(r_ + i); kc.append(wi[c_])
        if kr:
            kr, kc = torch.cat(kr), torch.cat(kc)
            if len(kr) > 1_000_000: return 'a channel some layer writes is non-zero in the input (too many entries to keep)'
            s._keep = (kr, kc, x[kr, kc].clone())
        else: s._keep = None
        for _, ch in (getattr(s, 'writable', None) or []):
            if bool(w[torch.as_tensor(ch, device=x.device, dtype=torch.long)].any()): return 'the host may write a channel some layer writes'
        return None

    def adopt(s, x):
        """Run frames in place in x: x becomes the work buffer, so the frame is in GPU memory once, not twice (at full
        res with the see-through runs, two copies were 16.7 GB of the card's 20). Frames then start by zeroing what the
        last one wrote instead of copying x. Returns x; raises if that is not exact (see _inplace_ok)."""
        why = s._inplace_ok(x)
        if why: raise ValueError(f'adopt: {why}')
        s._buf, s._inplace = x, True
        return x

    @torch.no_grad()
    def layer(s, x, ss, li):
        """Decoder layer li, in place on (x, ss)."""
        L = s.layers[li]
        if L['kind'] == 'attn': s._attn(x, ss, L, li)
        sc = s._scale(ss)
        if s.groups is None:
            t0 = _pt(); s._mlp(x, ss, sc, L['gp'], L['up'], L['dn'], None); _pt(('mlp', li), t0)
        elif s._fmlp is not None:                                      # planned, fused: all groups in two kernels
            if li in s._fmlp: s._fmlp[li](x, sc, s._act)
        else:
            for sel, plans in s.groups:
                if li in plans: s._mlp(x, ss, sc, *plans[li], sel)

    @torch.no_grad()
    def __call__(s, x, out_chans=None, raw=False, dirty=None):
        """x: inputs_embeds (N, H). Returns last_hidden_state, or only its out_chans columns (raw: before the final
        norm, the circuit's own values)."""
        N, shape = x.shape[0], x.shape; full = s._dense_prefix(x)
        if dirty is not None:                                          # (frame rows: after the prefix, if x has it)
            dirty = torch.as_tensor(dirty, device=x.device) - (s.P if full else 0)
        x, ss = s.start(x[s.P:] if full else x, dirty)                 # a cached prefix: only the tokens after it
        if getattr(s, '_graph', None) is not None and s.roles is not None and shape == s._gshape:
            for g in s._graph: g.replay()
        else:
            for li in range(len(s.layers)):
                if s._rec is not None and li % 5 == 0: log(f'probe: layer {li} of {len(s.layers)}')
                s.layer(x, ss, li)
        if raw: o = x if out_chans is None else x[:, torch.as_tensor(out_chans, device=x.device)]
        else:
            sc = s._scale(ss)[:, None]
            if out_chans is None: o = x * sc * (1.0 + s.final)
            else:
                oc = torch.as_tensor(out_chans, device=x.device)
                o = x[:, oc] * sc * (1.0 + s.final[oc])
        if not full: return o
        out = torch.zeros(N, o.shape[1], device=o.device, dtype=o.dtype); out[s.P:] = o    # (the prefix rows: zeros)
        return out

    def _dense_prefix(s, x):
        """Is x a full input whose first P rows are the cached prefix (plan(x, prefix=P))?"""
        return bool(s.P and s._full and x.shape[0] == s._N)

    def _roles(s, x, sc, L, key=None):
        """Which queries are open, and which earlier tokens have a key with a non-constant part (for a head with
        declared key tokens, s.keyon[key]: those, whatever their keys are on this frame)."""
        g = L['g'](x, sc)                                              # unique gate rows only
        open_ = (g > GATE_SHUT).any(1).nonzero(as_tuple=True)[0]
        if len(open_) == 0: return open_, 0, None
        last = int(open_.max()) + 1                                    # causal: later keys cannot matter
        sk = (getattr(s, '_struct', None) or {}).get(key)
        if sk is not None:                                             # structure (plan): every token whose key can
            if not bool(sk['open_t'][open_].all()):                    # ever be non-zero, not only this frame's
                raise ValueError(f'structure: head {key}: a query opens that the analysis says stays shut (unsound)')
            kv = L['kvar']
            pc = torch.cat([(_gather(x, t, kv.cols).abs() > DUST).any(1).nonzero(as_tuple=True)[0] + t.start
                            for t in _chunks(slice(0, last), x.shape[0])])
            cand = sk['cand'][sk['cand'] < last]
            if not bool(torch.isin(pc, cand).all()):
                bad = pc[~torch.isin(pc, cand)]
                raise ValueError(f'structure: head {key}: a key is non-zero that the analysis says is always 0 (unsound): '
                                 f'{len(bad)} tokens, first {bad[:5].tolist()}, channels '
                                 f'{kv.cols[(x[bad[0], kv.cols].abs() > DUST)].tolist()[:8]}')
            if key in getattr(s, 'keyon', {}):                        # (a declaration should cover the analysis)
                ko = (x[:last, s.keyon[key]] != 0).any(1)
                if not bool(ko[cand].all()): log(f'structure: head {key}: {int((~ko[cand]).sum())} candidates outside its keyon flags')
            return open_, last, cand
        if key in getattr(s, 'keyon', {}):
            return open_, last, (x[:last, s.keyon[key]] != 0).any(1).nonzero(as_tuple=True)[0]
        kv = L['kvar']
        cand = torch.cat([(_gather(x, t, kv.cols) != 0).any(1).nonzero(as_tuple=True)[0] + t.start
                          for t in _chunks(slice(0, last), x.shape[0])])
        return open_, last, cand

    def _attn(s, x, ss, L, li):
        """Every head reads the residual from before the layer: all outputs first, then the writes."""
        sc = s._scale(ss)
        fh = [s._fhead.get((li, h)) if s.roles is not None else None for h in range(len(L['heads']))]
        for f in fh:                                                    # fused heads read first, then all write
            if f is not None: f.prep(x, sc)
        outs = []
        for h, Hd in enumerate(L['heads']):
            if fh[h] is None: t0 = _pt(); outs.append(s._head(x, sc, Hd, (li, h))); _pt(('head', li, h), t0)
        for f in fh:
            if f is not None: f(x)
        for o in outs:
            if o is not None: s._write(x, ss, *o)

    def _head(s, x, sc, L, key):
        """One head's (tokens, channels, increment), or None when no query is open. key: (layer, head)."""
        D = L['D']
        bank = s.bank.get(key)                                         # the cached prefix (set_prefix): keys,
        if s.roles is not None:                                        # values, positions (negative: before us)
            open_, last, cand, vi, inv_ = s.roles[key]                 # planned: roles are known, gate only the open
            if len(open_) == 0: return None
            g = L['g'](x, sc, open_)
        else:
            vi, inv_ = None, None
            open_, last, cand = s._roles(x, sc, L, key)
            if s._rec is not None: s._rec[key] = dict(open=open_, last=last, cand=cand)
            if len(open_) == 0: return None
            g = L['g'](x, sc, open_)
        # Only the head dimensions a projection can write are computed (compact); norms still divide by all D.
        qs, ks, vs, o = L['q'], L['k'], L['v'], L['o']
        q = qs(x, sc, open_, compact=True).to(s.dt)
        q = q * torch.rsqrt(q.pow(2).sum(-1, keepdim=True) / D + s.eps) * (1.0 + L['qn'][qs.rows])
        qi, ki = L['qk']                                               # dimensions both can be non-zero in
        knorm = lambda k: k * torch.rsqrt(k.pow(2).sum(-1, keepdim=True) / D + s.eps) * (1.0 + L['kn'][ks.rows])
        if vi is None:                                                 # probe: which keys some open query can see
            k, pos = knorm(ks(x, sc, cand, compact=True).to(s.dt)), cand
            nb = len(bank['pos']) if bank is not None else 0
            if nb: k, pos = torch.cat([bank['k'], k]), torch.cat([bank['pos'], cand])
            qd = (q[:, qi] != 0).any(0)
            vis_m = (k[:, ki[qd]] != 0).any(1)
            sk = (getattr(s, '_struct', None) or {}).get(key)
            if sk is not None:                                         # structure: the dims any open query can ever
                qd_ = (q[:, qi].abs() > DUST).any(0)
                if not bool(sk['qd'][qd_].all()):                      # use, and the frame keys that can ever meet them
                    raise ValueError(f'structure: head {key}: a query dim is non-zero that the analysis says is 0 (unsound)')
                probe_m = (k[:, ki[qd_]].abs() > DUST).any(1); probe_m[:nb] = False
                vis_m = (k[:, ki[sk['qd']]] != 0).any(1)               # (prefix keys: static, their values decide)
                vis_m[nb:] = sk['vis_t'][cand]
                if not bool(vis_m[probe_m].all()):
                    raise ValueError(f'structure: head {key}: a key is visible that the analysis says never is (unsound)')
                if s._rec is not None: s._rec[key]['vis_probe'] = int(probe_m.sum()) + int(vis_m[:nb].sum())
            elif key in getattr(s, 'keyon', {}): vis_m[nb:] = True                     # declared key tokens: all of them, always
            vi = pos[vis_m]; k = k[vis_m]; nP = int(vis_m[:nb].sum())
            vv = vs(x, sc, vi[nP:], compact=True).to(s.dt)
            if nb: vv = torch.cat([bank['v'][vis_m[:nb]], vv])
            if s._rec is not None: s._rec[key]['vis'] = vi
        else:                                                          # planned: only the visible keys (no syncs)
            pre = s._pre.get(key)                                      # (the visible prefix keys and values, the rest)
            vd = vi if pre is None else pre[2]
            k = knorm(ks(x, sc, vd, compact=True).to(s.dt)); vv = vs(x, sc, vd, compact=True).to(s.dt)
            if pre is not None: k = torch.cat([pre[0], k]); vv = torch.cat([pre[1], vv])
        vpos = vi
        kq = k[:, ki].T.to(s.dt)
        nums, dens, ms = [], [], []; big = len(vpos) * vv.shape[1] > 2e6   # by shape: the same every frame
        # planned lookups over many keys (sharp by construction: fetches, peels, the list read) keep only the TOPK best
        # keys; few-key heads (an average of 15 answers) and heads whose zero-score keys matter stay exact
        hard = s.roles is not None and key in s._hard and len(vpos) > 0       # a hard pick (see plan)
        planned_big = s.roles is not None and len(vpos) > 256 and not inv_ and not hard
        if planned_big and key not in s._causal:                       # once per plan: can any visible key come after
            s._causal[key] = bool(vpos.max() > open_.min())            # an open query? (textures first: no)
        bk = s._bucket.get(key) if s.roles is not None else None
        if bk is not None:                                             # a lookup: only the query's own bucket of keys
            num, den, m = _bucketed(q[:, qi], kq, vv, bk, D ** -0.5, hard); inv_ = False
        # bounded score matrices: at most 2^28 entries (4096 queries x 524k texture keys passed 2^31, where the GPU's
        # nonzero() overflows its count and asks for petabytes)
        # (2^28: a 2^30-entry block is 4 GB, which beside the residual and the plan filled the card and spilled into
        # system memory: the probe's main texture fetch took 40 s)
        CQ = max(1, min(4096, 2 ** 28 // max(1, kq.shape[1])))
        for i in range(0, len(open_) if bk is None else 0, CQ):
            oq = open_[i:i + CQ]
            sco = (q[i:i + CQ][:, qi] @ kq) * D ** -0.5
            if s.roles is not None:                                    # planned: positions are fixed, so is the answer
                mk = s._maskq.get((key, i))                            # (kept from the warm-up: no sync while a GPU
                if mk is None: mk = s._maskq[(key, i)] = (not planned_big or s._causal[key]) and bool(vpos.max() > oq.min())
            else: mk = bool(vpos.max() > oq.min())                     # graph records: E1M2 crashed on it)
            if mk:                                                     # (prefix keys: none after a query)
                sco = sco.masked_fill(vpos[None, :] > oq[:, None], float('-inf'))
            if planned_big:                                            # planned: a fixed size (no sync), and only the
                tv, ti = sco.topk(TOPK, 1)                             # TOPK best keys per query get exp and sum (the
                mm = torch.clamp(tv[:, 0], min=0.0)                    # softmax is sharp: the rest are 0 in fp32)
                p = torch.exp(tv - mm[:, None])
                nums.append((p[:, :, None] * vv[ti]).sum(1)); dens.append(p.sum(1)); ms.append(mm)
                continue
            if s._rec is not None and big and not hard and sco.shape[1] > 4 * PK:
                # probe, many keys: each query's PK best keys. Where the PK-th is >= 104 below the best (or the best is
                # under 0: then below 0 by 104), every other key's weight is exactly 0 in fp32, so the answer from these
                # PK is the dense one (summed in another order: last-bit differences, as planned frames sum them).
                # The rest take the dense path below. The margin record comes from the same top two.
                tv, ti = sco.topk(PK, 1)
                gap = tv[:, 0] - tv[:, 1]
                same = (vv[ti[:, 0]] == vv[ti[:, 1]]).all(1)
                s._rec[key].setdefault('gap', []).append(torch.where(same, torch.full_like(gap, float('inf')), gap))
                mm = torch.clamp(tv[:, 0], min=0.0)
                ok = tv[:, -1] <= mm - 104.0
                p = torch.exp(tv - mm[:, None])
                num_ = (p[:, :, None] * vv[ti]).sum(1); den_ = p.sum(1)
                if not bool(ok.all()):                                 # the few that are not that sharp: densely
                    bad = (~ok).nonzero(as_tuple=True)[0]; sb = sco[bad]
                    if PROBE_PROF is not None: PROBE_PROF[('dense rows', key)] = PROBE_PROF.get(('dense rows', key), 0) + len(bad)
                    pb = torch.exp(sb - mm[bad][:, None]); nz = _nz(pb)
                    num_[bad] = torch.zeros(len(bad), vv.shape[1], device=pb.device, dtype=vv.dtype).index_add_(0, nz[0], pb[nz][:, None] * vv[nz[1]])
                    den_[bad] = pb.sum(1)
                nums.append(num_); dens.append(den_); ms.append(mm)
                continue
            if s._rec is not None:                                     # probe: each query's margin over the runner-up
                if sco.shape[1] >= 2:                                  # (a tie between keys with the same value is no
                    t2 = sco.topk(2, 1)                                # tie for the answer: it counts as clear)
                    gap = t2.values[:, 0] - t2.values[:, 1]
                    same = (vv[t2.indices[:, 0]] == vv[t2.indices[:, 1]]).all(1)
                    gap = torch.where(same, torch.full_like(gap, float('inf')), gap)
                else: gap = torch.full((len(oq),), float('inf'), device=sco.device)
                s._rec[key].setdefault('gap', []).append(gap)
            if hard:                                                   # planned hard pick: the one best key (on an exact
                best = sco.max(1, keepdim=True).values                 # tie the lowest position), no blend
                ar = torch.arange(sco.shape[1], device=sco.device).expand_as(sco)
                kp = torch.where(sco == best, ar, torch.full_like(ar, sco.shape[1])).min(1).values
                nums.append(vv[kp]); dens.append(torch.ones(len(oq), dtype=vv.dtype, device=vv.device)); ms.append(best[:, 0])
                continue
            # (no visible key in this frame: every key scores 0, the zero-score share below is all there is)
            mm = torch.clamp(sco.max(1).values, min=0.0) if sco.shape[1] else torch.zeros(len(oq), dtype=sco.dtype, device=sco.device)
            p = torch.exp(sco - mm[:, None])
            if big:                                                    # sharp softmax: almost every weight is exactly 0
                nz = _nz(p)
                nm_ = torch.zeros(p.shape[0], vv.shape[1], device=p.device, dtype=vv.dtype)
                nums.append(nm_.index_add_(0, nz[0], p[nz][:, None] * vv[nz[1]]))
            else: nums.append(p @ vv)                                  # small: dense is faster, and needs no sync
            dens.append(p.sum(1)); ms.append(mm)
        if bk is None: num, den, m = torch.cat(nums), torch.cat(dens), torch.cat(ms)
        if s._rec is not None and len(vi) > 1024 and not bool(vi.max() > open_.min()):   # a possible lookup: keep
            s._rec[key].update(qq=q[:, qi].clone(), kq=kq.clone(), vv=vv.clone(), num=num.clone(), den=den.clone(), mm=m.clone())
        if inv_ is None:                                               # probe: decide, and remember for the plan
            inv_ = float(m.min()) < 104.0
            if s._rec is not None: s._rec[key]['inv'] = inv_; s._rec[key]['m'] = m
        # Invisible keys (score exactly 0) share e^-m each. Planned frames always add their count to the denominator
        # (cheap, and never 0/0 when a frame's best score drops below the probe's), and their values (a cumsum over
        # every earlier token, the slow part) only where the probe saw it matter.
        if inv_ or s.roles is not None:
            iv = s._invc.get(key) if s.roles is not None else None
            if iv is None:                                             # fixed by the plan: made once (a graph cannot)
                iv = s._invis(key, last, vi, open_)
                if s.roles is not None: s._invc[key] = iv
            invf, cnt, VP = iv
            z = torch.exp(-m); den = den + z * cnt
            if inv_:
                vsum = torch.cumsum(vs(x, sc, slice(0, last), compact=True).to(s.dt) * invf[:, None], 0)[open_]
                num = num + z[:, None] * (vsum if VP is None else vsum + VP)
        out = (num / den[:, None] * torch.sigmoid(g[:, L['ginv'][vs.rows]]))   # compact value dims
        orp, ov_, opos = L['ov']                                       # o's weights on value dims v can write
        d = torch.zeros(len(open_), len(o.rows), device=x.device, dtype=x.dtype)
        d.index_add_(1, orp, out[:, opos] * ov_)
        return open_, o.rows, d

    def _invis(s, key, last, vi, open_):
        """Keys that score exactly 0 (their key is only its constant part): per open query, how many there are before
        it (prefix included), as flags over the frame's tokens before `last`, and the prefix's share of their values."""
        dev = open_.device
        invis = torch.ones(last, dtype=torch.bool, device=dev); invis[vi[vi >= 0]] = False
        cnt = torch.cumsum(invis.to(s.dt), 0)[open_]
        VP = None
        if s.P:
            vp = vi[vi < 0]; cnt = cnt + float(s.P - len(vp))
            b = s.bank[key]; VP = b['vsum'] - b['v'][torch.isin(b['pos'], vp)].sum(0)
        return invis.to(s.dt), cnt, VP

    @torch.no_grad()
    def _structure(s, x):
        """Which channels can ever be non-zero on which tokens, from the weights and what the host may write
        (s.writable: [(flag channels, channels)]: on rows where a flag channel is non-zero the host may write those
        channels, every frame; every other input stays as x has it). Per head: the tokens whose gate can open, whose
        key can be non-zero (candidates), and which of those an open query can ever see. Exact zeros only, so the
        result holds on every frame: a unit is 0 where all its gate's inputs are 0 (silu(0) = 0) or all its up's are,
        a head's output 0 where its gate stays shut (the engine drops those), sums of zeros 0. Tokens with the same
        input pattern (which inputs can be non-zero) behave the same, so it runs on the patterns (a few thousand).
        Conservative elsewhere: two non-zero values that always cancel count as maybe non-zero."""
        N, H, dev = x.shape[0], s.H, x.device; t0 = time.time()
        B_ = 4096
        used = torch.zeros(H, dtype=torch.bool, device=dev)
        for i in range(0, N, B_): used |= (x[i:i + B_] != 0).any(0)
        wr = []
        for fl, ch in s.writable:                                      # the rows each declaration covers
            fl = torch.as_tensor(fl, device=dev, dtype=torch.long); ch = torch.as_tensor(ch, device=dev, dtype=torch.long)
            rows = torch.cat([(x[i:i + B_][:, fl] != 0).any(1).nonzero(as_tuple=True)[0] + i for i in range(0, N, B_)])
            wr.append((rows, ch))
        wch = torch.zeros(H, dtype=torch.bool, device=dev)
        for _, ch in wr: wch[ch] = True
        cin = (used | wch).nonzero(as_tuple=True)[0]
        pos = torch.full((H,), -1, dtype=torch.long, device=dev); pos[cin] = torch.arange(len(cin), device=dev)
        m = torch.cat([x[i:i + B_][:, cin] != 0 for i in range(0, N, B_)])
        for rows, ch in wr:
            if len(rows): m[rows[:, None], pos[ch][None, :]] = True
        for fam in getattr(s, 'families', None) or []:                 # one-hot families: any member set, all may be
            fp = pos[torch.as_tensor(fam, device=dev, dtype=torch.long)]; fp = fp[fp >= 0]   # (a superset: still sound)
            if len(fp):
                rows_ = m[:, fp].any(1).nonzero(as_tuple=True)[0]
                if len(rows_): m[rows_[:, None], fp[None, :]] = True
        U, inv = torch.unique(m, dim=0, return_inverse=True); del m
        Pn = len(U); Z = torch.zeros(Pn, H, dtype=torch.bool, device=dev); Z[:, cin] = U; del U
        # constant channels (the ballast): the same non-zero value on every token, never written; a gate that reads
        # nothing else is that constant exactly
        written = wch.clone()
        for L in s.layers:
            written[L['dn'].rows] = True
            for Hd in L.get('heads', []): written[Hd['o'].rows] = True
        x0 = x[0]; const = (x0 != 0) & ~written
        for i in range(0, N, B_): const &= (x[i:i + B_] == x0).all(0)
        cval = torch.where(const, x0, torch.zeros_like(x0)).double()
        ss = torch.cat([(x[i:i + B_].double() ** 2).sum(1) for i in range(0, N, B_)])
        sc0 = float(torch.rsqrt(ss[0] / H + s.eps)) if float((ss.max() - ss.min()) / ss.max()) < 1e-12 else None

        def anyof(r, c, n_out, src):                                   # (P, n_out): any src[p, c] over entries (r, c)
            out = torch.zeros(src.shape[0], n_out, dtype=torch.bool, device=dev)
            if len(r) == 0: return out
            A = torch.sparse_coo_tensor(torch.stack([r, c]), torch.ones(len(r), device=dev), (n_out, src.shape[1])).coalesce()
            for p0 in range(0, src.shape[0], 1024):
                out[p0:p0 + 1024] = (torch.sparse.mm(A, src[p0:p0 + 1024].T.float()) > 0).T
            return out
        def clears(gp, up, dn):
            """The compiler's channel-reuse clears (compiler._reuse): a unit whose gate reads only constants, whose up
            reads one channel and whose down writes only that channel, with silu(gate) * up * down = -1: it adds the exact
            negative of what the channel holds (powers of two: exact in fp32), so afterwards the channel is 0 on every
            token, whatever it held. (units mask, channels cleared)"""
            M = gp.n_out; one = lambda t: torch.zeros(M, dtype=torch.long, device=dev).index_add_(0, t, torch.ones_like(t))
            nu, nd = one(up.r), one(dn.c)
            gnc = torch.zeros(M, dtype=torch.long, device=dev).index_add_(0, gp.r, (~const[gp.c]).long())
            cand_u = (nu == 1) & (nd == 1) & (gnc == 0)
            if sc0 is None or not bool(cand_u.any()): return torch.zeros(M, dtype=torch.bool, device=dev), torch.zeros(0, dtype=torch.long, device=dev)
            gv = torch.zeros(M, dtype=torch.float64, device=dev).index_add_(0, gp.r, gp.v.double() * cval[gp.c]) * sc0
            uc = torch.full((M,), -1, dtype=torch.long, device=dev); uv = torch.zeros(M, dtype=torch.float64, device=dev)
            uc[up.r] = up.c; uv[up.r] = up.v.double()
            dc = torch.full((M,), -2, dtype=torch.long, device=dev); dv = torch.zeros(M, dtype=torch.float64, device=dev)
            dc[dn.c] = dn.r; dv[dn.c] = dn.v.double()
            f = gv * torch.sigmoid(gv) * uv * sc0 * dv
            u = cand_u & (uc == dc) & ((f + 1.0).abs() < 1e-12)
            ch = torch.unique(dc[u])
            # (another write to a cleared channel in the same layer would be the next value, made after the clear: none)
            other = torch.isin(dn.r, ch) & ~u[dn.c]
            if bool(other.any()): u = u & ~torch.isin(dc, torch.unique(dn.r[other])); ch = torch.unique(dc[u])
            return u, ch
        S = {}
        tr = getattr(s, 'trace_row', None)                             # (debugging: what one token's pattern picks up)
        if tr is not None: tr = int(inv[tr]); s._trace = {}; s._trace_in = Z[tr].nonzero(as_tuple=True)[0]
        for li, L in enumerate(s.layers):
            if L['kind'] == 'attn':
                Z0 = Z.clone()                                         # heads read the residual from before the layer
                for h, Hd in enumerate(L['heads']):
                    g, D = Hd['g'], Hd['D']
                    nc = ~const[g.c]
                    gmay = anyof(g.r[nc], g.c[nc], g.n_out, Z0)
                    if sc0 is None: open_p = torch.ones(Pn, dtype=torch.bool, device=dev)
                    else:
                        gval = torch.zeros(g.n_out, dtype=torch.float64, device=dev).index_add_(
                            0, g.r[~nc], g.v[~nc].double() * cval[g.c[~nc]]) * sc0
                        open_p = (gmay | (gval > GATE_SHUT)[None, :]).any(1)
                    q, k, kv, v, o = Hd['q'], Hd['k'], Hd['kvar'], Hd['v'], Hd['o']
                    cand_p = anyof(kv.r, kv.c, kv.n_out, Z0).any(1)
                    kd, qdim = anyof(k.r, k.c, D, Z0), anyof(q.r, q.c, D, Z0)
                    qi, ki = Hd['qk']; qrow, krow = q.rows[qi], k.rows[ki]
                    qd = qdim[open_p][:, qrow].any(0)
                    vis_p = cand_p & kd[:, krow[qd]].any(1)
                    vmay = anyof(v.r, v.c, D, Z0)                      # (P, D): which value dims can be non-zero
                    vdim = vmay.any(0)                                 # any token's value can be read
                    b = s.bank.get((li, h))
                    if b is not None: vdim[v.rows] |= (b['v'] != 0).any(0) | (b['vsum'] != 0)
                    och = torch.unique(o.r[vdim[o.c]])
                    if len(och) and bool(open_p.any()): Z[open_p.nonzero(as_tuple=True)[0][:, None], och[None, :]] = True
                    S[(li, h)] = dict(open_t=open_p[inv], cand=cand_p[inv].nonzero(as_tuple=True)[0], vis_t=vis_p[inv], qd=qd,
                                      vnz_t=vmay.any(1)[inv])
            dn = L['dn']
            if len(dn.r):
                gp, up = L['gp'], L['up']
                unit = anyof(gp.r, gp.c, gp.n_out, Z) & anyof(up.r, up.c, up.n_out, Z)
                if tr is not None: Zb = Z[tr].clone()
                clr, cch = clears(gp, up, dn)                          # channel reuse: an exact clear empties its channel
                if len(cch): Z[:, cch] = False
                Z |= anyof(dn.r, dn.c, H, unit & ~clr)
                if tr is not None: s._trace[li] = ((Z[tr] & ~Zb).nonzero(as_tuple=True)[0], unit[tr].nonzero(as_tuple=True)[0])
            if tr is not None: s._trace.setdefault('Z', {})[li] = Z[tr].clone()
            if li % 10 == 0: log(f'structure: layer {li} of {len(s.layers)}')
        log(f'structure: {Pn} input patterns over {N} tokens, {len(S)} heads, {time.time() - t0:.1f} s')
        return S

    def _struct_open_extra(s, rec):
        """Heads whose gate the analysis cannot prove shut on tokens the probe frame found shut: (head, tokens)."""
        out = []
        for key, sk in (s._struct or {}).items():
            pm = torch.zeros_like(sk['open_t']); pm[rec[key]['open']] = True
            n = int((sk['open_t'] & ~pm).sum())
            if n: out.append((key, n))
        return out

    @torch.no_grad()
    def set_prefix(s, P, rows, cols, vals, chunk=8192):
        """Cache P prompt tokens given compactly (their non-zero inputs: row < P, channel, value), never as a dense
        matrix: per head, the keys and values of those that can be seen, positioned before the frame's tokens (at
        -P..-1), and the sum of all their values (for the zero-score share). Like an LLM's KV cache for a prompt;
        valid when the prefix tokens are pure data: no prefix token opens a head (checked here) and none needs a
        unit (checked by plan()). Then calls take only the tokens after the prefix. plan() again afterwards."""
        dev = vals.device
        ssP = torch.zeros(P, dtype=torch.float64, device=dev).index_add_(0, rows, vals.double() ** 2)
        if float((ssP.max() - ssP.min()) / ssP.max()) > 1e-12: raise ValueError('prefix: the norm is not a constant')
        s._scP = float(torch.rsqrt(ssP[0] / s.H + s.eps))
        o_ = torch.argsort(rows); rows, cols, vals = rows[o_], cols[o_], vals[o_].to(s.dt)
        acc = {}
        log(f'prefix: {P} tokens')
        for c0 in range(0, P, chunk):
            if c0 % (8 * chunk) == 0: log(f'prefix: token {c0} of {P}')
            n = min(chunk, P - c0)
            lo, hi = int(torch.searchsorted(rows, c0)), int(torch.searchsorted(rows, c0 + n))
            X = torch.zeros(n, s.H, dtype=s.dt, device=dev); X[rows[lo:hi] - c0, cols[lo:hi]] = vals[lo:hi]
            sc = torch.full((n,), s._scP, dtype=s.dt, device=dev)
            for li, L in enumerate(s.layers):
                if L['kind'] != 'attn': continue
                for h, Hd in enumerate(L['heads']):
                    if (Hd['g'](X, sc) > GATE_SHUT).any(): raise ValueError(f'prefix: a token opens head {(li, h)}')
                    D, ks, vs = Hd['D'], Hd['k'], Hd['v']
                    cm = (_gather(X, slice(0, n), Hd['kvar'].cols) != 0).any(1).nonzero(as_tuple=True)[0]
                    k = ks(X, sc, cm, compact=True)
                    k = k * torch.rsqrt(k.pow(2).sum(-1, keepdim=True) / D + s.eps) * (1.0 + Hd['kn'][ks.rows])
                    a_ = acc.setdefault((li, h), dict(k=[], v=[], pos=[], vsum=0.0))
                    a_['k'].append(k); a_['v'].append(vs(X, sc, cm, compact=True)); a_['pos'].append(cm + c0 - P)
                    a_['vsum'] = a_['vsum'] + vs(X, sc, None, compact=True).sum(0)
            del X
        s.bank = {key: dict(k=torch.cat(a_['k']), v=torch.cat(a_['v']), pos=torch.cat(a_['pos']), vsum=a_['vsum'])
                  for key, a_ in acc.items()}
        s.P = P; s._full = False; s.roles = None; s.groups = None; s._graph = None
        return sum(len(b['pos']) for b in s.bank.values())

    # ------------------------------------------------------------------ pruning
    @torch.no_grad()
    def plan(s, x, out_rows, out_chans=None, prefix=0):
        """Probe one frame, group tokens by how they take part in attention, and keep per group only the MLP units
        that can reach out_chans at out_rows. Returns a summary. Or out_rows = [(rows, chans), ...] (out_chans None):
        per pair, those rows need those channels (pixels their colour, a decision token its mover's state): a row is
        never made to compute channels only other rows are read for."""
        outs = out_rows if out_chans is None else [(out_rows, out_chans)]
        s._pre = {}; s.prefix_info = None
        if prefix:                                                     # a dense input whose first rows are the prefix
            r_, c_ = _nz(x[:prefix])
            nb = s.set_prefix(prefix, r_, c_, x[:prefix][r_, c_])
            s._full, s._N = True, x.shape[0]
            outs = [([r - prefix for r in rs], ch) for rs, ch in outs]; x = x[prefix:]
            s.prefix_info = f'{prefix} prefix tokens cached ({nb} key rows)'
        s._struct = s._structure(x) if getattr(s, 'writable', None) is not None and STRUCT else None
        log(f'plan: probe frame ({x.shape[0]} tokens)')
        s.groups = None; s.roles = None; s._sc = None; s._rec = {}
        inpl = INPLACE and s._inplace_ok(x) is None                    # probe in place in x (no second copy), zeroed after
        if inpl: s._buf, s._inplace = x, True
        s(x, [0]); rec = s._rec; s._rec = None
        # The compiler's power-of-two ballast makes every token's sum of squares the same constant (other values
        # vanish in it). If the probe frame shows that, start to finish, planned frames use the constant scale and
        # skip the bookkeeping (the nonzero scan of the input, the float64 update in every write).
        ss = s._ss
        if float((ss.max() - ss.min()) / ss.max()) < 1e-12 and float((s._ss0.max() - ss.min()) / ss.max()) < 1e-12:
            s._sc = torch.full((x.shape[0],), float(torch.rsqrt(ss[0] / s.H + s.eps)), dtype=s.dt, device=x.device)
        if s.P and (s._sc is None or abs(float(s._sc[0]) / s._scP - 1.0) > 1e-9):
            raise ValueError('prefix: its norm differs from the frame tokens\'')
        N, dev = x.shape[0], x.device
        att = [(li, h) for li, L in enumerate(s.layers) if L['kind'] == 'attn' for h in range(len(L['heads']))]
        # one more row: the prefix, as a pseudo-token that supplies keys wherever one of its keys is visible
        K = len(outs)
        sig = torch.zeros(N + 1, 2 * len(att) + K, dtype=torch.bool, device=dev)
        for j, hk in enumerate(att):
            if 'vis' in rec[hk] and bool((rec[hk]['vis'] < 0).any()): sig[N, 2 * j + 1] = True
        for j, hk in enumerate(att):
            sig[rec[hk]['open'], 2 * j] = True
            if 'vis' in rec[hk]: sig[rec[hk]['vis'][rec[hk]['vis'] >= 0], 2 * j + 1] = True
        for k, (rs, _) in enumerate(outs): sig[torch.as_tensor(rs, device=dev), 2 * len(att) + k] = True
        uniq, inv = torch.unique(sig, dim=0, return_inverse=True)
        G = len(uniq)
        members = [torch.nonzero(inv == gi, as_tuple=True)[0] for gi in range(G)]
        live = torch.zeros(G, s.H, dtype=torch.bool, device=dev)
        for k, (_, ch) in enumerate(outs):
            oc = torch.as_tensor(ch, device=dev)
            for gi in range(G):
                if uniq[gi, 2 * len(att) + k]: live[gi, oc] = True
        plans = [dict() for _ in range(G)]
        log(f'plan: {G} token groups, units per group')
        for li in reversed(range(len(s.layers))):
            L = s.layers[li]
            for gi in range(G):                                        # MLP: units writing a live channel
                dn = L['dn']
                if len(dn.r) == 0: continue
                units = torch.zeros(L['gp'].n_out, dtype=torch.bool, device=dev)
                units[dn.c[live[gi, dn.r]]] = True
                if units.any():
                    gp, up = L['gp'].subset(units), L['up'].subset(units)
                    plans[gi][li] = (gp, up, s._subset_cols(dn, units))
                    live[gi, gp.cols] = True; live[gi, up.cols] = True
            if L['kind'] == 'attn':
                live0 = live.clone()                                        # heads run side by side: what an output
                for h, Hd in enumerate(L['heads']):                         # feeds is what was live after the layer
                    j = att.index((li, h)); o = Hd['o']
                    live[:, Hd['g'].cols] = True                            # every token: is my gate open
                    for gi in range(G):                                     # keys only where a query can see one
                        if uniq[gi, 2 * j + 1]: live[gi, Hd['kvar'].cols] = True
                    vdims = torch.zeros(Hd['D'], dtype=torch.bool, device=dev)
                    for gi in range(G):
                        if not uniq[gi, 2 * j]: continue
                        used = live0[gi, o.r]
                        if used.any():
                            vdims[o.c[used]] = True; live[gi, Hd['q'].cols] = True
                    if vdims.any():
                        v = Hd['v']; vcols = torch.unique(v.c[vdims[v.r]])
                        for gi in range(G):
                            if uniq[gi, 2 * j + 1]: live[gi, Hd['k'].cols] = True; live[gi, vcols] = True
        s.roles = {li: (r['open'], r['last'], r['cand'], r.get('vis'), r.get('inv', False)) for li, r in rec.items()}
        s.struct_info = None
        if s._struct is not None:                                      # what the structure added over the probe frame
            add = [(len(r['vis']) - r['vis_probe'], key) for key, r in rec.items() if 'vis_probe' in r]
            ext = sorted((a, k_) for a, k_ in add if a > 0)[::-1]
            s.struct_info = dict(heads=len(add), widened=len(ext), keys_added=sum(a for a, _ in ext), top=ext[:8],
                                 open_extra=s._struct_open_extra(rec))
            log(f'plan: structure widened {len(ext)} of {len(add)} heads, {sum(a for a, _ in ext)} keys added; top {ext[:5]}')
            if s.struct_info['open_extra']: log(f'plan: gates the analysis cannot prove shut (probe-closed): {s.struct_info["open_extra"][:8]}')
            s._vnz = {k_: sk['vnz_t'] for k_, sk in s._struct.items()}   # (for the fused heads' zero-score sums)
            s._struct = None
        gP = int(inv[N])                                               # the prefix's group: it must need no unit
        if plans[gP]: raise ValueError('prefix: its tokens would need units (not pure data)')
        members[gP] = members[gP][members[gP] < N]
        for key, r in rec.items():                                     # planned frames: the visible prefix keys, once
            vi = r.get('vis')
            if vi is None or not s.P: continue
            b = s.bank[key]; m_ = torch.isin(b['pos'], vi[vi < 0])
            s._pre[key] = (b['k'][m_], b['v'][m_], vi[vi >= 0])
        log('plan: lookups'); s._bucket = {}; s.lookups = {}
        # Hard picks: heads where >= 99% of the probe's queries have one winner (beats the runner-up at all, > 1e-3 in the
        # exponent, or ties only with keys of the same value; and beats the zero-score keys) return exactly its value, on an
        # exact tie the lowest position. Same result where the softmax was decisive; where it was not (a query on a
        # boundary: two walls at a corner, two texture periods at a seam) one real answer instead of a blend of two.
        # Heads that average on purpose (tied winners for most queries) stay softmax.
        s._hard = set()
        for key, r in rec.items():
            if 'gap' not in r or r.get('inv', True) or len(r['open']) == 0: continue
            # (heads that average on purpose tie exactly, between different values; a nearest-column lookup's runner-up
            # can be close but is behind: with 128-texel textures a margin of 5 turned the main texture fetch soft)
            gap = torch.cat(r['gap']); clear = (gap > 1e-3) & (r['m'] >= 104.0); f_ = float(clear.float().mean())
            if f_ >= 0.99: s._hard.add(key)
            elif len(r['open']) > 100: log(f'plan: head {key} stays soft: {100 * f_:.1f}% of {len(r["open"])} queries clear')
        log(f'plan: {len(s._hard)} of {sum(len(r["open"]) > 0 for r in rec.values())} heads pick hard')
        for key, r in rec.items():                                     # lookups by id: bucket the keys (see _buckets)
            if 'kq' not in r: continue
            D = s.layers[key[0]]['heads'][key[1]]['D']
            bk, info = _buckets(r['qq'], r['kq'], r['vv'], r['num'], r['den'], r['mm'], D ** -0.5)
            s.lookups[key] = info
            if bk is not None: s._bucket[key] = bk
            for k_ in ('qq', 'kq', 'vv', 'num', 'den', 'mm'): r.pop(k_)
        s._graph = None; s._invc = {}; s._causal = {}; s._maskq = {}
        s.groups = []
        for gi in range(G):
            mem = members[gi]
            if len(mem) == 0: continue
            sel = slice(int(mem[0]), int(mem[-1]) + 1) if int(mem[-1]) - int(mem[0]) + 1 == len(mem) else mem
            s.groups.append((sel, plans[gi]))
        s._fmlp = None                                                 # planned fp32 frames with a constant norm: the
        if FUSE and s._sc is not None and s.dt == torch.float32 and dev.type == 'cuda':   # MLP as fused kernels
            log('plan: fused kernels'); s._fmlp = {}
            for li in range(len(s.layers)):
                parts = [(sel, p[li]) for sel, p in s.groups if li in p]
                if parts: s._fmlp[li] = FusedMLP(s.layers[li], parts, dev)
            s._act = torch.empty(max([f.w1 for f in s._fmlp.values()] + [1]), dtype=s.dt, device=dev)
            s._fhead = {key: FusedHead(s, s.layers[key[0]]['heads'][key[1]], key, dev) for key in s.roles
                        if FUSE != 'mlp' and FusedHead.fits(s, s.layers[key[0]]['heads'][key[1]], key)}
            s._share_kv()
            s._rst = Restore(s, dev); log('plan: done')
        else: s._fhead = {}; s._rst = None
        s._vnz = None
        full = sum(len(L['dn'].c.unique()) for L in s.layers)
        summary = [(len(members[gi]), sum(len(p[0].rows) for p in plans[gi].values()), full) for gi in range(G)]
        if inpl: s._zero_written(x); s._buf, s._inplace = None, False   # x as it came
        return summary

    def _share_kv(s):
        """Fused heads whose frame keys and values are an earlier head's exactly (the wall list's 24 peels all score the
        same walls): the same key tokens and projections (weights, norms), and no layer from that head's on to this
        one's can write a channel they read. Such a head uses the earlier one's key and value buffers and computes
        none of its own: the same numbers, bit for bit."""
        dev = next(iter(s._fhead.values())).K.device
        wr = []
        for L in s.layers:                                             # per layer: channels it may write (any token)
            m = torch.zeros(s.H, dtype=torch.bool, device=dev)
            if len(L['dn'].r): m[L['dn'].rows] = True
            for Hd in L.get('heads', []): m[Hd['o'].rows] = True
            wr.append(m)
        same = lambda a, b: a.shape == b.shape and bool(torch.equal(a, b))
        src, n = {}, 0
        for key in sorted(s._fhead):
            f = s._fhead[key]; Hd = s.layers[key[0]]['heads'][key[1]]
            if f.nP or not len(f.kf) or f.itok is not None: continue
            ks, vs = Hd['k'], Hd['v']
            for sk in src.get((len(f.kf), len(ks.r), len(vs.r)), []):
                g, Hs = s._fhead[sk], s.layers[sk[0]]['heads'][sk[1]]
                if not (same(f.kf, g.kf) and Hd['D'] == Hs['D'] and all(same(getattr(a, t), getattr(b, t))
                        for a, b in ((ks, Hs['k']), (vs, Hs['v'])) for t in ('r', 'c', 'v'))
                        and same(Hd['kn'][ks.rows], Hs['kn'][Hs['k'].rows])): continue
                reads = torch.unique(torch.cat([ks.c, vs.c]))
                if any(bool(wr[li][reads].any()) for li in range(sk[0], key[0])): continue
                f.kv_from = sk; f.K, f.V, f.Vf = g.K, g.V, g.Vf; f.att = (f.att[0], g.V) + f.att[2:]; n += 1
                break
            else: src.setdefault((len(f.kf), len(ks.r), len(vs.r)), []).append(key)
        log(f'plan: {n} fused heads reuse the keys and values of an earlier head')

    def save(s, path):
        """The engine (weights, prefix bank, plan, fused-kernel tables) to a file; not the GPU graphs or work buffers."""
        skip = ('_graph', '_buf', '_ss', '_ss0', '_rec', '_gshape', '_struct')
        torch.save({k: v for k, v in s.__dict__.items() if k not in skip}, path)

    @classmethod
    def load(cls, path):
        """An engine saved by save(); capture() again for graphs."""
        e = cls.__new__(cls); e.__dict__.update(torch.load(path, weights_only=False))
        e._graph, e._buf, e._rec = None, None, None
        if e._fmlp is not None or e._fhead: _kernels()
        return e

    @torch.no_grad()
    def capture(s, x):
        """After plan(): record every layer of a planned frame as one GPU graph; later frames of the same shape replay
        it (no Python, no per-kernel launch cost). The plan's decisions are fixed in it, as they already are."""
        assert s.roles is not None, 'plan() first'
        s._graph = None
        xs, ss = s.start(x[s.P:] if s._dense_prefix(x) else x)
        st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):                                    # warm up (allocator, kernels) off the main stream
            for li in range(len(s.layers)): s.layer(xs, ss, li)
        torch.cuda.current_stream().wait_stream(st)
        xs, ss = s.start(x[s.P:] if s._dense_prefix(x) else x)
        log('capture: GPU graphs'); gs, pool = [], None                                            # one graph per layer: a whole frame (tens of
        for li in range(len(s.layers)):                                # thousands of kernels) overflows HIP's stack
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=pool): s.layer(xs, ss, li)
            pool = g.pool(); gs.append(g)
        s._graph, s._gshape = gs, x.shape

    @torch.no_grad()
    def verify(s, x):
        """Recompute every token's role on input x and check it against the plan (a planned frame skips this)."""
        roles, s.roles = s.roles, None
        s._rec = {}; groups, s.groups = s.groups, None
        try: s(x, [0])
        finally: rec, s._rec, s.roles, s.groups = s._rec, None, roles, groups
        same = lambda a, b: (a is None and b is None) or (a is not None and b is not None and torch.equal(a, b))
        return all(torch.equal(rec[li]['open'], roles[li][0]) and same(rec[li]['cand'], roles[li][2]) for li in rec)

    @staticmethod
    def _subset_cols(dn, units):
        """down_proj restricted to the given units (its columns)."""
        m = units[dn.c]; t = Sparse.__new__(Sparse)
        t.r, t.c, t.v, t.n_out = dn.r[m], dn.c[m], dn.v[m], dn.n_out; t._index(); return t
