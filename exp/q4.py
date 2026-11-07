"""4-bit weights for the commentator's Qwen (NOTES 'Qwen: making it cheap'): a quarter of fp16's bytes, and a
batch-1 matrix-vector kernel of our own (rocBLAS reaches only 180-300 GB/s on these shapes; the card does ~620).
Format: per row, groups of G = 64 weights, asymmetric round-to-nearest: w = q * scale + offset, q in 0..15, two to a
byte (low nibble first), scale and offset fp16 per group. Q4Linear: one row, the kernel; several (a prefill), the
weight dequantized into a scratch buffer and torch's matmul. Q4Embedding: rows of the same packed matrix, for the
tied input embedding. quantize_model(model) swaps every nn.Linear (and the tied embedding) in place."""
import torch, torch.nn as nn
import hipk

G = 64
SRC = r'''
typedef _Float16 h16;
typedef unsigned int u32;
// y[r] = sum_k x[k] * (q[r,k] * s[r,k/G] + m[r,k/G]). A 32-lane wave does RW rows; a lane takes 32 weights a step
// (16 bytes a row), reads their 32 x values once (from cache: x is small) and uses them for all RW rows.
#define RW 4
extern "C" __global__ void q4gemv(const uint4* __restrict__ W, const h16* __restrict__ S, const h16* __restrict__ M,
                                  const h16* __restrict__ X, h16* __restrict__ Y, int n, int k) {
    const int lane = threadIdx.x & 31, row0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * RW;
    if (row0 >= n) return;
    const int nc = k >> 5, ng = k >> 6;                    // 32-weight chunks, 64-weight groups per row
    float acc[RW];
    #pragma unroll
    for (int r = 0; r < RW; ++r) acc[r] = 0.f;
    for (int c = lane; c < nc; c += 32) {
        float x[32]; float sx = 0.f;
        const uint4* xv = (const uint4*)(X + (c << 5));    // 32 halves = 4 x 16 bytes
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            uint4 u = xv[t]; u32 w4[4] = {u.x, u.y, u.z, u.w};
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                h16 lo = __builtin_bit_cast(h16, (unsigned short)(w4[e] & 0xffffu));
                h16 hi = __builtin_bit_cast(h16, (unsigned short)(w4[e] >> 16));
                x[t * 8 + e * 2] = (float)lo; x[t * 8 + e * 2 + 1] = (float)hi;
            }
        }
        #pragma unroll
        for (int j = 0; j < 32; ++j) sx += x[j];
        const int g = c >> 1;
        #pragma unroll
        for (int r = 0; r < RW; ++r) {
            const int row = row0 + r;
            if (row < n) {
                uint4 v = W[(size_t)row * nc + c]; u32 q4[4] = {v.x, v.y, v.z, v.w};
                float dq = 0.f;
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) dq += x[t * 8 + e] * (float)((q4[t] >> (4 * e)) & 15u);
                }
                acc[r] += dq * (float)S[(size_t)row * ng + g] + sx * (float)M[(size_t)row * ng + g];
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < RW; ++r) {
        float a = acc[r];
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor(a, o, 32);
        if (lane == 0 && row0 + r < n) Y[row0 + r] = (h16)a;
    }
}
'''
DQ = r'''
typedef _Float16 h16;
typedef unsigned int u32;
// the fp16 weights back, for a prefill's matmul: a thread unpacks 16 bytes (32 weights, half a group)
extern "C" __global__ void q4deq(const uint4* __restrict__ W, const h16* __restrict__ S, const h16* __restrict__ M,
                                 h16* __restrict__ O, int total) {      // total: 16-byte chunks in the matrix
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    uint4 v = W[i]; u32 q[4] = {v.x, v.y, v.z, v.w};
    int g = i >> 1; float sc = (float)S[g], mn = (float)M[g];      // (32 weights a chunk, 64 a group: rows are whole groups)
    h16* o = O + (size_t)i * 32;
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) o[t * 8 + e] = (h16)((float)((q[t] >> (4 * e)) & 15u) * sc + mn);
    }
}
'''
_K = {}


def kernel(name='q4gemv'):
    if name not in _K: _K[name] = hipk.Kernel(SRC if name == 'q4gemv' else DQ, name)
    return _K[name]


def pack(W, dev='cuda', rows=8192):
    """W (n, k) float (any device) -> on dev: (packed uint8 (n, k / 2), scale (n, k / G) fp16, offset fp16), done
    in blocks of rows (the output matrix is 248k rows: one fp32 copy of it would be 2.5 GB)."""
    if W.shape[0] > rows:
        parts = [pack(W[i:i + rows], dev, rows) for i in range(0, W.shape[0], rows)]
        return tuple(torch.cat([p_[j] for p_ in parts]) for j in range(3))
    W = W.to(dev); n, k = W.shape; assert k % G == 0
    Wg = W.float().view(n, k // G, G); lo, hi = Wg.amin(-1), Wg.amax(-1)
    sc = ((hi - lo) / 15.0).clamp(min=1e-8)
    q = ((Wg - lo[..., None]) / sc[..., None]).round().clamp(0, 15).to(torch.uint8).view(n, k)
    return (q[:, 0::2] | (q[:, 1::2] << 4)).contiguous(), sc.half(), lo.half()


def unpack(P, sc, lo, rows=None):
    """The fp16 weights back (all rows, or the rows given)."""
    if rows is not None: P, sc, lo = P[rows], sc[rows], lo[rows]
    q = torch.stack([P & 15, P >> 4], -1).view(P.shape[0], -1)
    n, k = q.shape
    return (q.view(n, k // G, G).half() * sc[..., None] + lo[..., None]).view(n, k)


class Q4Linear(nn.Module):
    def __init__(s, lin, scratch):
        super().__init__()
        W = lin.weight.data; s.n, s.k = W.shape; s.dt = torch.float16
        P, sc, lo = pack(W)
        s.register_buffer('P', P); s.register_buffer('sc', sc); s.register_buffer('lo', lo)
        s.bias = None if lin.bias is None else nn.Parameter(lin.bias.data.cuda().half())
        s.scratch = scratch                                    # (a shared dict: one buffer for the prefill's weights)

    def weight16(s):
        buf = s.scratch.get('w')
        if buf is None or buf.numel() < s.n * s.k:
            buf = s.scratch['w'] = torch.empty(s.n * s.k, device=s.P.device, dtype=torch.float16)
        w = buf[:s.n * s.k].view(s.n, s.k); tot = s.n * s.k // 32
        kernel('q4deq')(((tot + 255) // 256, 1, 1), (256, 1, 1), s.P, s.sc, s.lo, w, tot); return w

    def forward(s, x):
        sh = x.shape; x2 = x.reshape(-1, s.k)
        if x2.shape[0] == 1:
            xh = x2.half().contiguous(); y = torch.empty(1, s.n, device=x.device, dtype=torch.float16)
            kernel()(((s.n + 31) // 32, 1, 1), (256, 1, 1), s.P, s.sc, s.lo, xh, y, s.n, s.k)   # (8 waves x 4 rows)
        else:
            y = torch.nn.functional.linear(x2.half(), s.weight16())
        if s.bias is not None: y = y + s.bias
        return y.to(x.dtype).view(*sh[:-1], s.n)


class Q4Embedding(nn.Module):
    def __init__(s, q4lin):
        super().__init__(); s.q = q4lin

    def forward(s, ids):
        sh = ids.shape; e = unpack(s.q.P, s.q.sc, s.q.lo, ids.reshape(-1))
        return e.to(s.q.dt).view(*sh, s.q.k)


# ---- 8 bits (owner, 2026-11-07: 4-bit round-to-nearest slipped on arithmetic and recall in plain chats): symmetric
# int8 in groups of G = 64, w = q * scale, q in -127..127, one fp16 scale a group; twice 4-bit's bytes.
SRC8 = r'''
typedef _Float16 h16;
typedef unsigned int u32;
#define RW 4
// y[r] = sum_k x[k] * q[r,k] * s[r,k/G]: a wave per RW rows, a lane 32 weights (two 16-byte loads a row) a step
extern "C" __global__ void q8gemv(const uint4* __restrict__ W, const h16* __restrict__ S, const h16* __restrict__ X,
                                  h16* __restrict__ Y, int n, int k) {
    const int lane = threadIdx.x & 31, row0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * RW;
    if (row0 >= n) return;
    const int nc = k >> 5, ng = k >> 6, nu = k >> 4;       // 32-weight chunks, groups, 16-byte words per row
    float acc[RW];
    #pragma unroll
    for (int r = 0; r < RW; ++r) acc[r] = 0.f;
    for (int c = lane; c < nc; c += 32) {
        float x[32];
        const uint4* xv = (const uint4*)(X + (c << 5));
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            uint4 u = xv[t]; u32 w4[4] = {u.x, u.y, u.z, u.w};
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                x[t * 8 + e * 2] = (float)__builtin_bit_cast(h16, (unsigned short)(w4[e] & 0xffffu));
                x[t * 8 + e * 2 + 1] = (float)__builtin_bit_cast(h16, (unsigned short)(w4[e] >> 16));
            }
        }
        const int g = c >> 1;
        #pragma unroll
        for (int r = 0; r < RW; ++r) {
            const int row = row0 + r;
            if (row < n) {
                const uint4* wr = W + (size_t)row * nu + 2 * c;
                uint4 a = wr[0], b = wr[1]; u32 q8[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
                float dq = 0.f;
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) dq += x[t * 4 + e] * (float)(signed char)((q8[t] >> (8 * e)) & 255u);
                }
                acc[r] += dq * (float)S[(size_t)row * ng + g];
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < RW; ++r) {
        float a = acc[r];
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor(a, o, 32);
        if (lane == 0 && row0 + r < n) Y[row0 + r] = (h16)a;
    }
}
// the fp16 weights back, for a prefill's matmul: a thread a 16-byte word (16 weights; a group is 4 words)
extern "C" __global__ void q8deq(const uint4* __restrict__ W, const h16* __restrict__ S, h16* __restrict__ O, int total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    uint4 v = W[i]; u32 q[4] = {v.x, v.y, v.z, v.w}; float sc = (float)S[i >> 2];
    h16* o = O + (size_t)i * 16;
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        #pragma unroll
        for (int e = 0; e < 4; ++e) o[t * 4 + e] = (h16)((float)(signed char)((q[t] >> (8 * e)) & 255u) * sc);
    }
}
'''


def kernel8(name):
    if name not in _K: _K[name] = hipk.Kernel(SRC8, name)
    return _K[name]


def pack8(W, dev='cuda', rows=8192):
    """W (n, k) -> on dev: (int8 (n, k), scale (n, k / G) fp16), in blocks of rows."""
    if W.shape[0] > rows:
        parts = [pack8(W[i:i + rows], dev, rows) for i in range(0, W.shape[0], rows)]
        return tuple(torch.cat([p_[j] for p_ in parts]) for j in range(2))
    W = W.to(dev); n, k = W.shape; assert k % G == 0
    Wg = W.float().view(n, k // G, G); sc = (Wg.abs().amax(-1) / 127.0).clamp(min=1e-10)
    q = (Wg / sc[..., None]).round().clamp(-127, 127).to(torch.int8).view(n, k)
    return q.contiguous(), sc.half()


def unpack8(P, sc, rows=None):
    if rows is not None: P, sc = P[rows], sc[rows]
    n, k = P.shape
    return (P.view(n, k // G, G).half() * sc[..., None]).view(n, k)


class Q8Linear(Q4Linear):
    def __init__(s, lin, scratch):
        nn.Module.__init__(s)
        W = lin.weight.data; s.n, s.k = W.shape; s.dt = torch.float16
        P, sc = pack8(W)
        s.register_buffer('P', P); s.register_buffer('sc', sc); s.lo = None
        s.bias = None if lin.bias is None else nn.Parameter(lin.bias.data.cuda().half())
        s.scratch = scratch

    def weight16(s):
        buf = s.scratch.get('w')
        if buf is None or buf.numel() < s.n * s.k:
            buf = s.scratch['w'] = torch.empty(s.n * s.k, device=s.P.device, dtype=torch.float16)
        w = buf[:s.n * s.k].view(s.n, s.k); tot = s.n * s.k // 16
        kernel8('q8deq')(((tot + 255) // 256, 1, 1), (256, 1, 1), s.P, s.sc, w, tot); return w

    def forward(s, x):
        sh = x.shape; x2 = x.reshape(-1, s.k)
        if x2.shape[0] == 1:
            xh = x2.half().contiguous(); y = torch.empty(1, s.n, device=x.device, dtype=torch.float16)
            kernel8('q8gemv')(((s.n + 31) // 32, 1, 1), (256, 1, 1), s.P, s.sc, xh, y, s.n, s.k)
        else:
            y = torch.nn.functional.linear(x2.half(), s.weight16())
        if s.bias is not None: y = y + s.bias
        return y.to(x.dtype).view(*sh[:-1], s.n)


class Q8Embedding(nn.Module):
    def __init__(s, q8lin):
        super().__init__(); s.q = q8lin

    def forward(s, ids):
        sh = ids.shape; e = unpack8(s.q.P, s.q.sc, ids.reshape(-1))
        return e.to(s.q.dt).view(*sh, s.q.k)


# (all printable ASCII: a prose-only set, no + = * $, made it add 8 + 10 + 20 + 17 = 45 again: it reasons in symbols)
PROSE = {chr(i) for i in range(32, 127)} | set('\n\t’‘“”—–…')


def prose_tokens(tok):
    """The token ids that decode to plain-ASCII text (and a few typographic marks) and the special tokens (turn
    ends, thinking tags): 128k of Qwen3.5's 248k."""
    keep = [i for i in range(len(tok)) if (lambda s_: s_ and '�' not in s_ and all(ch in PROSE for ch in s_))(tok.decode([i]))]
    spec = set(tok.all_special_ids) | {tok.convert_tokens_to_ids(t) for t in ('<think>', '</think>', '<|im_end|>', '<|endoftext|>')}
    return sorted(set(keep) | {i for i in spec if i is not None and 0 <= i < len(tok)})


class SubsetHead(nn.Module):
    """The output matrix's rows for the kept tokens only (owner, 2026-11-07: English only); the logits come back at
    full vocabulary size, the rest -inf, so token ids mean what they meant."""
    def __init__(s, q, keep, V):
        super().__init__(); s.q = q; s.V = V
        s.register_buffer('keep', torch.as_tensor(keep, dtype=torch.long, device='cuda'))

    def forward(s, x):
        y = s.q(x); out = torch.full((*y.shape[:-1], s.V), float('-inf'), device=y.device, dtype=y.dtype)
        out[..., s.keep] = y
        return out


class SubsetEmbedding(nn.Module):
    """The input side of the same kept rows (tied, as Qwen's are): a token id -> its row among the kept ones; an id
    outside them (not in our ASCII prompts: the owner's typed text is transliterated first) reads the fallback's."""
    def __init__(s, q, keep, V, fallback):
        super().__init__(); s.q = q
        m = torch.full((V,), keep.index(fallback), dtype=torch.long)
        m[torch.as_tensor(keep)] = torch.arange(len(keep)); s.register_buffer('map', m.cuda())

    def forward(s, ids):
        sh = ids.shape; r = s.map[ids.reshape(-1)]
        e = unpack8(s.q.P, s.q.sc, r) if s.q.lo is None else unpack(s.q.P, s.q.sc, s.q.lo, r)
        return e.to(s.q.dt).view(*sh, s.q.k)


@torch.no_grad()
def quantize_model(model, log=print, bits=4, keep=None, fallback=None):
    """Every nn.Linear (but the vision tower's, if any) -> Q4Linear (or Q8Linear) on the GPU; the tied input
    embedding reads the output matrix's rows; the rest moves to the GPU. Load the model on the CPU first: the GPU
    never holds fp16 weights (beside the game, a full fp16 copy would pass the owner's 18 GB)."""
    scratch = {}; n = 0; QL, QE = (Q8Linear, Q8Embedding) if bits == 8 else (Q4Linear, Q4Embedding)
    tied = model.lm_head.weight is model.model.embed_tokens.weight
    V = model.lm_head.weight.shape[0]
    if keep is not None:                                       # (the output head: the kept tokens' rows only; the
        sub = nn.Linear(model.lm_head.in_features, len(keep), bias=False)   # input embedding keeps every row)
        sub.weight.data = model.lm_head.weight.data[torch.as_tensor(keep)]
        qs = QL(sub, scratch); model.lm_head = SubsetHead(qs, keep, V); n += 1
        if tied: model.model.embed_tokens = SubsetEmbedding(qs, keep, V, fallback if fallback in keep else keep[0])
        tied = False                                         # (one matrix of the kept rows, both ways)
    for name, mod in list(model.named_modules()):
        for cn, ch in list(mod.named_children()):
            if isinstance(ch, nn.Linear) and 'visual' not in name:
                setattr(mod, cn, QL(ch, scratch)); n += 1
    if tied: model.model.embed_tokens = QE(model.lm_head)
    model.cuda(); torch.cuda.empty_cache()                       # (the rest: norms, convs, gates; small)
    log(f'q{bits}: {n} matrices at {bits} bits, {torch.cuda.memory_allocated() / 1e9:.2f} GB on the GPU now')
    return model
