"""A tiny compiler: per-position programs -> weights of a stock Qwen3_5 decoder stack.

Values live in residual channels. Channel 0 is ballast: a large constant that pins the
RMSNorm scale and doubles as the source of constants. Every op becomes SwiGLU units:
    unit = silu(gate . x) * (up . x),  output = sum(unit * coef) added to the residual.
No per-pixel Python: the host only supplies inputs_embeds and reads last_hidden_state.
"""
import collections, math, os, sys
import numpy as np, torch
import torch.nn.functional as F

# Ballast: a power of two in channel 0 (and m - 1 more channels, see _hidden). With hidden = m * 4^j the RMSNorm's
# mean square is exactly B^2 / 4^j and its scale an exact power of two, as long as every other value is under ~2^28:
# their squares then vanish in the fp32 sum (half an ulp of B^2 is 2^63). The norm is exactly a constant, so the
# engine needs no per-token bookkeeping (qwenTPU's trick; it was 1e7, which values of ~1e4 still moved).
B = 2.0 ** 44
K = 20.0  # offset for the analog multiplier
CONST = 1 / B
REUSE = __import__('os').environ.get('REUSE', '1') != '0'   # channel reuse in finish() (REUSE=0: one channel per value)


class E(dict):
    """Linear expression over channels."""
    def __add__(s, o):
        o = lit(o); r = E(s)
        for k, v in o.items(): r[k] = r.get(k, 0.0) + v
        return r
    __radd__ = __add__
    def __neg__(s): return E({k: -v for k, v in s.items()})
    def __sub__(s, o): return s + (-lit(o))
    def __rsub__(s, o): return lit(o) - s
    def __mul__(s, c): return E({k: v * c for k, v in s.items()})
    __rmul__ = __mul__
    def __truediv__(s, c): return s * (1.0 / c)


def lit(x): return x if isinstance(x, E) else E({0: float(x) * CONST})


def _origin(depth=3):
    """(op name, the first few call sites outside this file) for the channel being made."""
    f = sys._getframe(2); kind = f.f_code.co_name; here = os.path.abspath(__file__); where = []
    while f is not None and len(where) < depth:
        if os.path.abspath(f.f_code.co_filename) != here:
            where.append(f'{os.path.basename(f.f_code.co_filename)}:{f.f_lineno} {f.f_code.co_name}')
        f = f.f_back
    return kind, ' < '.join(where)


def _hidden(n):
    """The smallest hidden size m * 4^j (m = 1, 2, 3) that holds n channels plus m - 1 extra ballast channels."""
    return min((m * 4 ** j, m) for j in range(1, 16) for m in (1, 2, 3) if m * 4 ** j >= n + m - 1)


class Circuit:
    def __init__(s):
        s.n = 1; s.level = {0: 0}; s.units = {}; s.names = {}; s.inputs = {}; s.outputs = {}
        s.reads = []; s.attns = []; s.cse = {}; s.kinds = {}
        s.op = {0: ('ballast', '')}   # channel -> (the op that made it, where in the caller's code), for precision.py
        # channel -> (args (E), units, decision?), each unit (coef, gate arg, gate slope, gate offset, up arg, up scale):
        # coef * silu(slope * arg + offset) * scale * arg (an arg of None is the constant 1). What ranges.py evaluates
        # to get each value's range and its worst fp32 error before anything runs.
        s.spec = {}; s.declared = {}; s.assumed = []
        # attention heads per layer. A head's output is readable by its layer's MLP but by attention only from the
        # next layer on (every head in a layer reads the residual from before the layer).
        s.MAXH = 16; s.att_at = {}; s.rd = {}           # rd: channel -> last layer whose MLP or attention reads it

    def input(s, name, rng=None, alias=None):
        """rng: what the host may put there, for ranges.py: (lo, hi), or a list of exact values ([0, 1] for a flag).
        Each name once: a second call would make a new channel that the host never fills (it reads zeros).
        alias: another input's name: this one shares its channel (for values on other kinds of tokens than that
        input's, where no head reads both kinds at once: the ray tokens' 'taken' marks on the walls' id channels).
        The host's values for the two add up (embed)."""
        if name in s.inputs: raise ValueError(f'input {name!r} declared twice: keep the first one\'s expression')
        if alias is not None:
            s.inputs[name] = s.inputs[alias]
            if rng is not None: s.declared[name] = rng
            return E({s.inputs[alias]: 1.0})
        c = s.n; s.n += 1; s.level[c] = 0; s.inputs[name] = c; s.op[c] = ('input ' + name, '')
        if rng is not None: s.declared[name] = rng
        return E({c: 1.0})

    def lvl(s, *es):
        return max((s.level[k] for e in es for k in e), default=0)

    def _unit(s, gate, up, out, layer):
        s.units.setdefault(layer, []).append((gate, up, out))
        for e in (gate, up):
            for k in e: s.rd[k] = max(s.rd.get(k, 0), layer)

    def new(s, layer):
        c = s.n; s.n += 1; s.level[c] = layer; s.op[c] = _origin()
        if getattr(s, 'cur_pool', None): s.pool_of[c] = s.cur_pool
        return c

    def pool(s, name=None):
        """Channels made from here on belong to reuse pool `name` (None: no pool). finish() hands a dead channel only to a
        later value of the same pool: a pool is a stage that runs on one kind of token, few of them (the wall program,
        the columns), so the clear runs there and pulls in nothing new (pixels: 64000 clears per channel, too dear)."""
        if not hasattr(s, 'pool_of'): s.pool_of = {}
        s.cur_pool = name

    def mul(s, a, b):
        a, b = lit(a), lit(b)
        layer = s.lvl(a, b) + 1; c = s.new(layer)
        s.kinds[(layer, len(s.units.get(layer, [])))] = 1
        s._unit(lit(K) + a, b, {c: 1.0}, layer)
        s._unit(lit(K), b, {c: -1.0}, layer)
        s.spec[c] = ((a, b), [(1.0, 0, 1.0, K, 1, 1.0), (-1.0, None, 0.0, K, 1, 1.0)], False)
        return E({c: 1.0})

    def relu(s, a, S=2e4):
        """silu(S a)/S : a soft max(a, 0)."""
        a = lit(a); layer = s.lvl(a) + 1; c = s.new(layer)
        s._unit(a * S, lit(1.0), {c: 1.0 / S}, layer)
        s.spec[c] = ((a,), [(1.0 / S, 0, S, 0.0, None, 1.0)], False)
        return E({c: 1.0})

    def step(s, a, S=1e5, dedup=True):
        """Ramp from 0 to 1 across a width of 1/S; a two-unit clamp."""
        a = lit(a)
        key = None
        if dedup:
            key = tuple(sorted((k, round(v, 9)) for k, v in a.items() if abs(v) > 1e-12))
            if key in s.cse: return s.cse[key]
        layer = s.lvl(a) + 1; c = s.new(layer)
        # +6 makes both ramps saturated at a=0: tests are inclusive by about 6/S, so
        # neighbouring surfaces overlap by a hair instead of leaving cracks.
        s.kinds[(layer, len(s.units.get(layer, [])))] = 2
        s._unit(a * S + 7.0, lit(1.0), {c: 1.0}, layer)
        s._unit(a * S + 6.0, lit(1.0), {c: -1.0}, layer)
        s.spec[c] = ((a,), [(1.0, 0, S, 7.0, None, 1.0), (-1.0, 0, S, 6.0, None, 1.0)], True)
        r = E({c: 1.0})
        if dedup: s.cse[key] = r
        return r

    def cstep(s, a, S=1e4):
        """Step centred on 0: silu(S a + .5) - silu(S a - .5) is exactly 0.5 at a = 0, so ties fall either way."""
        a = lit(a); layer = s.lvl(a) + 1; c = s.new(layer)
        s._unit(a * S + 0.5, lit(1.0), {c: 1.0}, layer)
        s._unit(a * S - 0.5, lit(1.0), {c: -1.0}, layer)
        s.spec[c] = ((a,), [(1.0, 0, S, 0.5, None, 1.0), (-1.0, 0, S, -0.5, None, 1.0)], True)
        return E({c: 1.0})

    def sel(s, flag, a, G=50.0):
        """flag * a for a clean 0/1 flag, without the multiplier: silu(G (flag - .5)) is G/2 or ~0."""
        flag, a = lit(flag), lit(a); layer = s.lvl(flag, a) + 1; c = s.new(layer)
        s._unit((flag - 0.5) * G, a * (2.0 / G), {c: 1.0}, layer)
        s.spec[c] = ((flag, a), [(1.0, 0, G, -0.5 * G, 1, 2.0 / G)], False)
        return E({c: 1.0})

    def on(s, flag, a, G=30.0):
        """flag * a for an input flag that is exactly 0 or 1: silu(G flag) a / (G sigma(G)). Exactly 0 where the flag
        is 0, whatever a is, so tokens of other kinds leave an attention key exactly zero (and are never key candidates)."""
        flag, a = lit(flag), lit(a); layer = s.lvl(flag, a) + 1; c = s.new(layer)
        s._unit(flag * G, a, {c: 1.0 / (G / (1.0 + math.exp(-G)))}, layer)
        s.spec[c] = ((flag, a), [(1.0 / (G / (1.0 + math.exp(-G))), 0, G, 0.0, 1, 1.0)], False)
        return E({c: 1.0})

    def buf(s, a):
        """Copy an expression into one fresh channel, ending any large cancellation inside it."""
        a = lit(a); layer = s.lvl(a) + 1; c = s.new(layer)
        s._unit(lit(K), a, {c: 1.0 / (K * 0.99999999794)}, layer)
        s.spec[c] = ((a,), [(1.0 / (K * 0.99999999794), None, 0.0, K, 0, 1.0)], False)
        return E({c: 1.0})

    def clamp1(s, a, S0=64.0):
        """a limited to [-1, 1], so a later sharp step never sees a huge gate.
        (fp32: silu(g+7) - silu(g+6) rounds to 0, 0.5 or 1 once |g| is in the millions.)"""
        a = lit(a); layer = s.lvl(a) + 1; c = s.new(layer)
        s.kinds[(layer, len(s.units.get(layer, [])))] = 3
        s._unit((a + 1.0) * S0, lit(1.0), {c: 1.0 / S0}, layer)
        s._unit((a - 1.0) * S0, lit(1.0), {c: -1.0 / S0}, layer)
        s.spec[c] = ((a,), [(1.0 / S0, 0, S0, S0, None, 1.0), (-1.0 / S0, 0, S0, -S0, None, 1.0)], False)
        return E({c: 1.0}) - 1.0

    def pwl(s, a, knots, vals, S=2e4):
        """Piecewise-linear f(a) from knots, clamped at both ends, as a sum of soft ReLUs."""
        a = lit(a); layer = s.lvl(a) + 1; c = s.new(layer)
        slopes = np.diff(vals) / np.diff(knots)
        s._unit(lit(1.0) * 1.0, lit(vals[0]), {c: 1.0 / (1.0 * math.tanh(0) + 0.7310585786)}, layer)
        prev = 0.0
        for k, m in zip(knots[:-1], slopes):
            s._unit((a - k) * S, lit(1.0), {c: float(m - prev) / S}, layer); prev = m
        s._unit((a - knots[-1]) * S, lit(1.0), {c: float(-prev) / S}, layer)
        cf = [float(m - p) / S for m, p in zip(slopes, [0.0] + list(slopes[:-1]))] + [float(-slopes[-1]) / S]
        s.spec[c] = ((a,), [(1.0 / 0.7310585786, None, 0.0, 1.0, None, float(vals[0]))] +
                     [(w_, 0, S, -S * float(k_), None, 1.0) for w_, k_ in zip(cf, knots)], False)
        return E({c: 1.0})

    def read(s, layer_min, query, gate_z, out_dim, name):
        """Reserve a DeltaNet read. query: list of (E) per row; gate_z: E opening the head."""
        layer = max(layer_min, s.lvl(*query, gate_z) + 1)
        while layer in [r['layer'] for r in s.reads] + [a['layer'] for a in s.attns]: layer += 1  # one DeltaNet head per layer, no full attention there
        chans = [s.new(layer - 1) for _ in range(out_dim)]  # readable by that layer's MLP
        s.reads.append(dict(layer=layer, query=query, gate=gate_z, chans=chans, name=name))
        return [E({c: 1.0}) for c in chans]

    def attend(s, query, key, value, gate, beta, into=None, share=1.0, keyon=None):
        """Full (softmax) attention: every position compares its query with all earlier keys and takes the value
        of the best match. beta sets the sharpness; gate (an expression, ~+25 or ~-25) opens the output per
        position. into: per value, an existing channel to add the result to (a running total), or None for a
        fresh channel. share: for ranges.py only: the read averages this many equal keys, and one holds the value.
        keyon: input flags (expressions of inputs) marking the only tokens whose key can be non-zero. The engine then
        takes its key candidates from them instead of from the probe frame's values: a key that is 0 on the probe frame
        (no fireball touching the player yet, no line blocking an imp yet) but turns on later is not dropped."""
        query, key, value = [lit(e) for e in query], [lit(e) for e in key], [lit(e) for e in value]
        reads = {r['layer'] for r in s.reads}
        heads = collections.Counter(a['layer'] for a in s.attns)
        kon = sorted({k for e in (keyon or []) for k in lit(e)})
        assert all(s.level.get(k, 1) == 0 for k in kon), 'keyon: input flags only'
        ins = [k for e in query + key + value + [lit(gate)] for k in e] + kon
        layer = max([s.lvl(*query, *key, *value, gate) + 1] + [s.att_at[k] + 1 for k in ins if k in s.att_at])
        into = into or [None] * len(value)
        for e in into:                                   # a running total: after everything that reads it so far
            if e is not None: layer = max(layer, s.rd.get(next(iter(e)), 0) + 1)
        while layer in reads or heads[layer] >= s.MAXH: layer += 1   # DeltaNet layers hold no full attention
        for k in ins: s.rd[k] = max(s.rd.get(k, 0), layer)
        chans = []
        for e in into:
            if e is None:
                chans.append(s.new(layer - 1))            # readable by that layer's MLP
            else:
                ch = next(iter(e)); s.level[ch] = max(s.level[ch], layer - 1); chans.append(ch)
        for ch in chans: s.att_at[ch] = layer
        s.attns.append(dict(layer=layer, query=query, key=key, value=value, gate=lit(gate), beta=beta, chans=chans, share=share,
                            keyon=kon or None))
        return [E({c: 1.0}) for c in chans]

    def assume(s, a, lo, hi, err=None):
        """Tell ranges.py that a stays in [lo, hi] (so is off by at most hi - lo), or by at most err: what interval
        arithmetic cannot see, such as a minimum of correlated values or a converging Newton step. Costs nothing in
        the network; any expression containing a (times a factor) benefits. ranges.report lists them all."""
        a = lit(a); s.assumed.append((E(a), float(lo), float(hi), hi - lo if err is None else float(err), _origin()[1]))
        return a

    def output(s, name, a):
        s.outputs[name] = lit(a)

    # ------------------------------------------------------------------ assemble
    def finish(s):
        s.outputs_raw = {k: dict((a, b * 1.0) for a, b in v.items()) for k, v in s.outputs.items()}
        s.L = max(list(s.units) + [r['layer'] for r in s.reads] + [a['layer'] for a in s.attns] + [1])
        # Outputs must be plain channels so they survive the final norm unmixed.
        for nm in list(s.outputs):
            e = s.outputs[nm]
            if not (len(e) == 1 and abs(list(e.values())[0] - 1) < 1e-12):
                layer = s.lvl(e) + 1; c = s.new(layer)
                s._unit(lit(K), e, {c: 1.0 / (K * 0.99999999794)}, layer)
                s.outputs[nm] = E({c: 1.0})
        s.L = max(list(s.units) + [r['layer'] for r in s.reads] + [a['layer'] for a in s.attns] + [1])
        if REUSE: s._reuse()
        s.H, s.NBAL = _hidden(s.n)
        s.M = max(len(u) for u in s.units.values())
        s.rms_ref = B * math.sqrt(s.NBAL / s.H)                # the norm's scale, exactly B / 2^j: normed x = x
        s.mats = {}
        for L, us in s.units.items():
            g, u, d = ([], [], []), ([], [], []), ([], [], [])
            for i, (gate, up, out) in enumerate(us):
                for k, v in gate.items(): g[0].append(i); g[1].append(k); g[2].append(v)
                for k, v in up.items(): u[0].append(i); u[1].append(k); u[2].append(v)
                for k, v in out.items(): d[0].append(k); d[1].append(i); d[2].append(v)
            mk = lambda t, sh: torch.sparse_coo_tensor([t[0], t[1]], t[2], sh, dtype=torch.float32).coalesce().to_sparse_csr()
            s.mats[L] = (mk(g, (len(us), s.H)), mk(u, (len(us), s.H)), mk(d, (s.H, len(us))))
        return s

    def _reuse(s):
        """Channel reuse: a temporary's channel is handed to a later value once nothing reads it any more. The residual
        stream keeps whatever a channel holds, so the old value is first cleared by one unit that adds its exact
        negative: gate 64, up the value, down -1/64; with the power-of-two ballast every product is exact in fp32
        (sigmoid(64) is 1, the norm scale and all weights are powers of two), so x + (-x) is exactly 0. Inputs,
        outputs and the ballast keep their own channels. Afterwards channel ids are physical: c.op / c.level / c.spec
        describe the last value in a channel (ranges.py and other per-value tools: REUSE=0)."""
        fixed = {0} | set(s.inputs.values()) | {k for e in s.outputs.values() for k in e}
        for r in s.reads: fixed |= set(r['chans'])
        mw, aw = {}, {}                                    # last MLP write, last attention write
        for L, us in s.units.items():
            for _, _, out in us:
                for k in out: mw[k] = max(mw.get(k, 0), L)
        for a in s.attns:
            for k in a['chans']: aw[k] = max(aw.get(k, 0), a['layer'])
        first = {}                                         # first write (a running total is written more than once)
        for L, us in s.units.items():
            for _, _, out in us:
                for k in out: first[k] = min(first.get(k, L), L)
        for a in s.attns:
            for k in a['chans']: first[k] = min(first.get(k, a['layer']), a['layer'])
        pools = getattr(s, 'pool_of', {})
        temps = sorted((k for k in range(s.n) if k not in fixed and k in first and k in pools), key=lambda k: (first[k], k))
        # a channel is clear for the next value after the MLP of layer `clear` (attention writes and every read are done
        # by then); the next value's first write must come after it
        clear = {k: max(s.rd.get(k, 0), aw.get(k, 0), mw.get(k, 0) + 1) for k in temps}
        import heapq
        phys = {k: i for i, k in enumerate(sorted(fixed))}         # fixed channels first, packed (0 stays the ballast)
        nxt = 0; free = {}                                         # per pool: (clear layer, physical channel, occupant)
        used = set(phys.values())
        def fresh():
            nonlocal nxt
            while nxt in used: nxt += 1
            used.add(nxt); return nxt
        clears = []
        for k in temps:
            f_ = free.setdefault(pools[k], [])
            if f_ and f_[0][0] < first[k]:
                cl, p, old = heapq.heappop(f_); clears.append((cl, old)); phys[k] = p
            else: phys[k] = fresh()
            heapq.heappush(f_, (clear[k], phys[k], k))
        for k in range(s.n):                               # never written (unused allocations): their own channel
            if k not in phys: phys[k] = fresh()
        for cl, old in clears:                             # the exact clear, in the old value's ids (remapped below)
            s._unit(E({0: 64.0 * CONST}), E({old: 1.0}), {old: -1.0 / 64.0}, cl)
        m = lambda e: E({phys[k]: v for k, v in e.items()})
        md = lambda d: {phys[k]: v for k, v in d.items()}
        s.units = {L: [(m(g), m(u), md(o)) for g, u, o in us] for L, us in s.units.items()}
        for a in s.attns:
            a.update(query=[m(e) for e in a['query']], key=[m(e) for e in a['key']], value=[m(e) for e in a['value']],
                     gate=m(a['gate']), chans=[phys[k] for k in a['chans']],
                     keyon=[phys[k] for k in a['keyon']] if a.get('keyon') else None)
        for r in s.reads: r.update(query=[m(e) for e in r['query']], gate=m(r['gate']), chans=[phys[k] for k in r['chans']])
        s.inputs = {nm: phys[k] for nm, k in s.inputs.items()}
        s.outputs = {nm: m(e) for nm, e in s.outputs.items()}
        for tap in ('dbg_post', 'dbg_col', 'dbg_pix'):                # (debugging taps: in physical ids, with their own level)
            if hasattr(s, tap): setattr(s, tap, {nm: (m(e), max([s.level.get(k, 0) for k in e if k] or [0])) for nm, e in getattr(s, tap).items()})
        s.level = {phys[k]: v for k, v in s.level.items()}; s.op = {phys[k]: v for k, v in s.op.items()}
        s.rd = {phys[k]: v for k, v in s.rd.items()}
        s.reuse_info = (s.n, max(phys.values()) + 1, len(clears))
        s.n = max(phys.values()) + 1

    def nnz(s):
        return sum(sum(m.values().numel() for m in t) for t in s.mats.values())

    def stats(s):
        return dict(layers=s.L, hidden=s.H, mlp=s.M, units=sum(len(u) for u in s.units.values()), nonzero=s.nnz())

    def embed(s, **vals):
        n = next(np.size(v) for v in vals.values() if np.size(v) > 1) if any(np.size(v) > 1 for v in vals.values()) else 1
        x = torch.zeros(n, s.H)
        x[:, 0] = B; x[:, s.n:s.n + s.NBAL - 1] = B               # the ballast (and its extra channels)
        done = set()
        for k, v in vals.items():
            ch = s.inputs[k]; v = torch.as_tensor(v, dtype=torch.float32)
            if ch in done: x[:, ch] += v                         # (an alias: the two names' values add up)
            else: x[:, ch] = v; done.add(ch)
        return x

    # ------------------------------------------------------------------ zero-skipping forward
    def run_sparse(s, x, states=None, batch=4000):
        """Same arithmetic as the stock module, skipping every zero weight."""
        if len(x) > batch:
            return torch.cat([s.run_sparse(x[i:i + batch], states, batch) for i in range(0, len(x), batch)])
        gain = s.rms_ref
        def norm(v):  # Qwen3_5RMSNorm with (1 + w) = rms_ref
            return v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + 1e-6) * gain
        for L in range(1, s.L + 1):
            for r in [r for r in s.reads if r['layer'] == L]:
                x = s._read_sparse(x, norm(x), r, states[r['name']])
            if L in s.mats:
                G, U, D = s.mats[L]
                xn = norm(x).T
                a = F.silu((G @ xn).T); b = (U @ xn).T
                x = x + (D @ (a * b).T).T
        return norm(x)

    def _read_sparse(s, x, xn, r, state):
        """The stock read, skipping zeros: a one-hot query returns one row of the state."""
        qch = [next(iter(q)) for q in r['query']]
        scale = r.get('qscale', 1e3)
        q = F.silu(xn[:, qch] * scale)
        mag, idx = q.max(1)
        row = state[idx] * (mag > 0).float()[:, None]
        var = row.pow(2).mean(-1, keepdim=True)
        out = row * torch.rsqrt(var / state.shape[0] + 1e-6) / state.shape[0] ** 0.5
        z = F.silu(xn[:, 0] * r['gate'][0])
        gain = r['ball'] / state.shape[1] ** 0.5 / F.silu(torch.tensor(20.0))
        out = out[:, :len(r['chans']) + 1]
        x = x.clone()
        x[:, r['chans']] += out[:, 1:] * z[:, None] * gain
        return x
