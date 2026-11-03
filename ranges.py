"""Compile-time ranges and fp32 error bounds: what every channel can hold, and how far fp32 can be off, before running.

Each channel gets a value set: a few pieces (lo, hi, err, tie), so a flag stays {0, 1} instead of [0, 1], and a clamp
that is only inexact where it saturates does not charge the step after it with that error.
  * propagated: the op's units (Circuit.spec) evaluated on samples of its inputs' pieces, each input moved by its
    error.
  * ties: a decision (step, cstep) whose input is within its error of the threshold can fall either way. That is
    reported as the decision's blur (in input units), and every piece computed from a tie is marked a tie; tie pieces
    carry no error in the report (any answer is right for a tie, as long as what follows does not depend on it).
  * rounding: per SwiGLU unit, fp32 rounding of the gate and up dot products (~eps times the sum of |weight * value|,
    so a small difference of large terms counts at the size of the terms), of the product, and of the output sum.
    Units sharing one up (mul's pair) share its rounding, so it counts only at the size of their difference.
Attention: the value set is the union of the value expressions' (a sharp read picks one of them); the key blur (keys'
error, in key units) is reported per attend. Circuit.assume(e, lo, hi) narrows any expression containing e.
Bounds come from intervals, so they over-estimate; precision.py (fp32 against fp64) stays the ground truth.

    import ranges;  r = ranges.analyse(c);  ranges.report(r)
"""
import collections, numpy as np
from compiler import B

EPS = 2.0 ** -24          # fp32 unit roundoff
NSEG = 16                 # pieces kept per value set
WIDE = (-1e4, 1e4)        # undeclared inputs and reads


def silu(x): x = np.asarray(x, np.float64); return x * 0.5 * (1.0 + np.tanh(0.5 * x))


def _merge(segs, n=NSEG):
    """Pieces (lo, hi, err, tie), sorted; overlapping ones of like error joined, then at most n, the most alike
    neighbours joined first (keeping the worse error). Ties and clean pieces are kept apart, at most n each."""
    segs = [(float(a), float(b), float(e), bool(t)) for a, b, e, t in segs]
    tied = [p for p in segs if p[3]]; clean = [p for p in segs if not p[3]]
    if tied and clean: return sorted(_merge(clean, n) + _merge(tied, n))
    segs = sorted(segs)
    def like(p, q): return max(p[2], q[2]) <= 4 * min(p[2], q[2]) + 1e-12
    out = [list(segs[0])]
    for p in segs[1:]:
        if p[0] <= out[-1][1] + 1e-12 * max(1.0, abs(p[0])) and like(out[-1], p):
            out[-1][1] = max(out[-1][1], p[1]); out[-1][2] = max(out[-1][2], p[2])
        else: out.append(list(p))
    if len(out) > n:
        span = out[-1][1] - out[0][0] + 1e-30
        while len(out) > n:
            cost = [max(out[j + 1][0] - out[j][1], 0.0) / span
                    + 0.3 * abs(np.log10((out[j][2] + 1e-15) / (out[j + 1][2] + 1e-15))) for j in range(len(out) - 1)]
            i = int(np.argmin(cost)); a, b = out[i], out[i + 1]
            out[i] = [min(a[0], b[0]), max(a[1], b[1]), max(a[2], b[2]), a[3]]; del out[i + 1]
    return [tuple(p) for p in out]


def _amax(segs): return max(max(abs(p[0]), abs(p[1])) for p in segs)
def _emax(segs, ties=False): return max([p[2] for p in segs if ties or not p[3]], default=0.0)


def _product(lists):
    if not lists: yield (); return
    for x in lists[0]:
        for r in _product(lists[1:]): yield (x,) + r


class Ranges:
    def __init__(s, c):
        s.c = c; s.set = {0: [(B, B, 0.0, False)]}; s.rnd = {0: 0.0}; s.blur = {}; s.kblur = []; s.wide = []

    # ---------------------------------------------------------------- linear expressions
    def eset(s, e, skip=()):
        for ai, (A, lo, hi, cap, _) in enumerate(s.c.assumed):   # e = lam * A + rest: A's range, its error capped
            if ai in skip: continue
            ks = [k for k in A if k != 0]
            if not ks or ks[0] not in e: continue
            lam = e[ks[0]] / A[ks[0]]
            if all(abs(e.get(k, 0.0) - lam * A[k]) <= 1e-9 * abs(lam * A[k]) for k in ks):
                full = s.eset(A, tuple(skip) + (ai,))
                a_set = [(max(a, lo), min(b, hi), min(er, cap), t) for a, b, er, t in full if a <= hi and b >= lo]
                a_set = a_set or [(lo, hi, cap, any(p[3] for p in full))]
                rest = {k: v - lam * A.get(k, 0.0) for k, v in e.items()}
                rest = {k: v for k, v in rest.items() if k == 0 or abs(v) > 1e-15}
                t = [(min(lam * a, lam * b), max(lam * a, lam * b), abs(lam) * er, ti) for a, b, er, ti in a_set]
                r_set = s.eset(rest, tuple(skip) + (ai,)) if rest else [(0.0, 0.0, 0.0, False)]
                return _merge([(a + c_, b + d, er + f, t1 or t2) for a, b, er, t1 in t for c_, d, f, t2 in r_set])
        acc = [(0.0, 0.0, 0.0, False)]
        for k, w in e.items():
            t = [(min(w * a, w * b), max(w * a, w * b), abs(w) * er, ti) for a, b, er, ti in s.set[k]]
            acc = _merge([(a + c_, b + d, er + f, t1 or t2) for a, b, er, t1 in acc for c_, d, f, t2 in t])
        return acc

    def emag(s, e):
        """sum |w * value|: the size fp32 rounds a dot product at (a small difference of large terms keeps their size)."""
        return sum(abs(w) * _amax(s.set[k]) for k, w in e.items())

    # ---------------------------------------------------------------- ops
    def op(s, ch, args, units, decide):
        n = len(args); sets = [s.eset(a) for a in args]; mags = [s.emag(a) for a in args]
        # one channel (plus a constant): its terms are as large as the value at hand, not as its whole range
        single = [abs(a.get(0, 0.0)) * B if len([k for k in a if k != 0]) <= 1 else None for a in args]
        if n > 1: sets = [x if len(x) <= 6 else _merge(x, 6) for x in sets]

        def f(v):
            out = 0.0
            for co, gi, gs, go, ui, us in units:
                g = go if gi is None else gs * v[gi] + go
                out = out + co * silu(g) * (us if ui is None else us * v[ui])
            return out
        zeros = [[-go / gs for co, gi, gs, go, ui, us in units if gi == i] for i in range(n)]
        band = [max([8.0 / abs(gs) for co, gi, gs, go, ui, us in units if gi == i], default=0.0) for i in range(n)]
        out, blur = [], 0.0
        for seg in _product(sets):
            errs = [g[2] for g in seg]

            def samples(i):
                lo, hi = seg[i][:2]; pts = list(np.linspace(lo, hi, 17 if hi > lo else 1))
                for z in zeros[i]:
                    for d in (0.0, 0.5, 1, 2, 4, 8, 16, 64):
                        for p in (z + d * band[i] / 8, z - d * band[i] / 8):
                            pts += [q for q in (p, p + errs[i], p - errs[i]) if lo <= q <= hi]
                return np.unique(pts)
            grid = np.meshgrid(*[samples(i) for i in range(n)], indexing='ij'); shape = grid[0].shape
            v = [m.ravel() for m in grid]
            y = f(v); prop = np.zeros(len(y)); near = np.zeros(len(y), bool)
            for i in range(n):
                if decide:                                    # a tie: a blur, and whatever follows from it is a tie
                    for z in zeros[i]: near |= np.abs(v[i] - z) <= errs[i] + band[i]
                    if near.any() and errs[i] > 0 and not seg[i][3]: blur = max(blur, errs[i])
                if errs[i] == 0: continue
                for sg in (1.0, -1.0):
                    mv = list(v); mv[i] = v[i] + sg * errs[i]; prop = np.maximum(prop, np.abs(f(mv) - y))
            # rounding, at the same samples: gate rows round on their own, units sharing an up row share its rounding
            mg = [mags[i] if single[i] is None else np.abs(v[i]) + 2 * single[i] for i in range(n)]
            rnd = 0.0; shared = collections.defaultdict(lambda: 0.0)
            for co, gi, gs, go, ui, us in units:
                g = np.full(len(y), go) if gi is None else gs * v[gi] + go
                dg = 2 * EPS * (abs(go) if gi is None else abs(gs) * mg[gi] + abs(go))
                u = abs(us) * (1.0 if ui is None else np.abs(v[ui]))
                sg = silu(g)
                rnd = rnd + abs(co) * (np.maximum(np.abs(silu(g + dg) - sg), np.abs(silu(g - dg) - sg)) + 2 * EPS * np.abs(sg)) * u
                shared[(ui, us)] = shared[(ui, us)] + co * sg
            for (ui, us), tot in shared.items():
                rnd = rnd + np.abs(tot) * 2 * EPS * abs(us) * (1.0 if ui is None else mg[ui])
            rnd = rnd + EPS * np.abs(y)
            tie = near | any(g[3] for g in seg)
            s.rnd[ch] = max(s.rnd.get(ch, 0.0), float(np.max(np.where(tie, 0.0, rnd), initial=0.0)))
            # cells between neighbouring samples; runs of cells alike in tie and error (half decades) become pieces
            Y, Er, T = y.reshape(shape), (prop + rnd).reshape(shape), tie.reshape(shape)
            lo_, hi_, er_, ti_ = Y, Y, Er, T
            for ax in range(n):
                if shape[ax] < 2: continue
                a_, b_ = [slice(None)] * n, [slice(None)] * n; a_[ax] = slice(None, -1); b_[ax] = slice(1, None)
                a_, b_ = tuple(a_), tuple(b_)
                lo_ = np.minimum(lo_[a_], lo_[b_]); hi_ = np.maximum(hi_[a_], hi_[b_])
                er_ = np.maximum(er_[a_], er_[b_]); ti_ = ti_[a_] | ti_[b_]
            lo_, hi_, er_, ti_ = lo_.ravel(), hi_.ravel(), er_.ravel(), ti_.ravel()
            dec = np.floor(np.log10(er_ + 1e-30) * 2) * 2 + ti_          # runs of neighbouring cells alike in both
            cut = np.flatnonzero(np.diff(dec) != 0) + 1
            for a0, a1 in zip(np.r_[0, cut], np.r_[cut, len(dec)]):
                out.append((lo_[a0:a1].min(), hi_[a0:a1].max(), er_[a0:a1].max(), bool(ti_[a0])))
        s.set[ch] = _merge(out)
        if blur: s.blur[ch] = blur

    def attend(s, at):
        sh = at.get('share', 1.0)                         # an equal-weight read over this many keys, one holding the value
        for k in at['key']:
            kb = _emax(s.eset(k), True) + 4 * EPS * s.emag(k); s.kblur.append((kb, s.emag(k), at))
        for ch, v in zip(at['chans'], at['value']):
            r = 4 * EPS * s.emag(v)
            vs = [(a / sh, b / sh, e / sh + r, t) for a, b, e, t in s.eset(v)]
            s.set[ch] = _merge(vs + [(0.0, 0.0, 0.0, False)]); s.rnd[ch] = r


def analyse(c):
    r = Ranges(c)
    units_of = collections.defaultdict(list)
    for L, us in c.units.items():
        for u in us:
            for ch in u[2]: units_of[ch].append(u)
    by_name = {ch: nm for nm, ch in c.inputs.items()}
    attn_of = {ch: a for a in c.attns for ch in a['chans']}
    read_of = {ch for rd in c.reads for ch in rd['chans']}
    # who reads each channel: a value only decisions read shows up as their blur, not in the rounding table
    r.readers = collections.defaultdict(set)
    for ch, (args, units, decide) in c.spec.items():
        for a in args:
            for k in a: r.readers[k].add('decision' if decide else 'value')
    for a in c.attns:
        for e in a['query'] + a['key'] + a['value'] + [a['gate']]:
            for k in e: r.readers[k].add('value')
    for e in c.outputs.values():
        for k in e: r.readers[k].add('value')
    for ch, us in units_of.items():
        if ch not in c.spec:
            for gate, up, o in us:
                for k in list(gate) + list(up): r.readers[k].add('value')
    done = set()
    for ch in range(1, c.n):
        if ch in by_name:
            d = c.declared.get(by_name[ch])
            if d is None: r.wide.append(by_name[ch]); d = WIDE
            r.set[ch] = ([(float(v), float(v), 0.0, False) for v in d] if isinstance(d, list)
                         else [(float(d[0]), float(d[1]), 0.0, False)])
            r.rnd[ch] = 0.0
        elif ch in attn_of:
            if id(attn_of[ch]) not in done: done.add(id(attn_of[ch])); r.attend(attn_of[ch])
        elif ch in read_of:
            r.set[ch] = [WIDE + (0.0, False)]; r.rnd[ch] = 0.0
        elif ch in c.spec:
            r.op(ch, *c.spec[ch])
        else:                                            # finish()'s output copies (a buf)
            (gate, up, o), = units_of[ch]
            rn = 2 * EPS * r.emag(up); r.set[ch] = [(a, b, e + rn, t) for a, b, e, t in r.eset(up)]; r.rnd[ch] = rn
    return r


def _site(where, depth=2): return ' < '.join(where.split(' < ')[:depth])


def report(r, tol=1e-4, show=20):
    """Outputs (absolute), then call sites by own rounding relative to the value's size, decisions by blur, keys."""
    c = r.c
    if r.wide: print('undeclared inputs (taken as +-1e4):', ', '.join(r.wide))
    print('assumed (taken on trust; precision.py can check them), against what intervals alone give:')
    seen = {}
    for ai, (A, lo, hi, cap, where) in enumerate(c.assumed):
        full = r.eset(A, (ai,)); lo0, hi0, e0 = min(p[0] for p in full), max(p[1] for p in full), _emax(full)
        k = _site(where); o = seen.get(k)
        seen[k] = (lo, hi, cap, min(lo0, o[3]) if o else lo0, max(hi0, o[4]) if o else hi0, max(e0, o[5]) if o else e0, (o[6] if o else 0) + 1)
    for k, (lo, hi, cap, lo0, hi0, e0, n) in seen.items():
        print(f'  [{lo:.3g}, {hi:.3g}] err {cap:.3g}   intervals [{lo0:.3g}, {hi0:.3g}] err {e0:.3g}   x{n}  {k}')
    outs = sorted(((_emax(r.set[next(iter(e))]), k) for k, e in c.outputs.items()), reverse=True)
    print('outputs, worst-case error (ties aside):', ', '.join(f'{k} {v:.2g}' for v, k in outs[:show]))
    by = collections.defaultdict(lambda: [0.0, 0.0, 0.0, 0])
    for ch, (kind, where) in c.op.items():
        if ch not in r.rnd or kind.startswith('input') or kind == 'ballast' or r.readers[ch] == {'decision'}: continue
        sz = max(_amax(r.set[ch]), 1.0); k = (kind, _site(where)); b = by[k]
        b[0] = max(b[0], r.rnd[ch] / sz); b[1] = max(b[1], _emax(r.set[ch]) / sz); b[2] = max(b[2], _amax(r.set[ch])); b[3] += 1
    print('where fp32 rounding adds error (own, with inputs, both relative to max(|value|, 1); size; channels;'
          ' values only steps read are left to the decisions list):')
    for (kind, where), (own, tot, mag, n) in sorted(by.items(), key=lambda kv: -kv[1][0])[:show]:
        if own < tol: break
        print(f'  {own:9.3g} {tot:9.3g} {mag:9.3g} {n:5d}  {kind:<7} {where}')
    print('largest values (interval blow-up shows here first):')
    for (kind, where), (own, tot, mag, n) in sorted(by.items(), key=lambda kv: -kv[1][2])[:8]:
        print(f'  {mag:9.3g}  {kind:<7} {where}')
    bl = collections.defaultdict(float)
    for ch, b in r.blur.items(): k = (c.op[ch][0], _site(c.op[ch][1], 3)); bl[k] = max(bl[k], b)
    print("decisions, inputs known to (in the step's own input units, so x100 for gt/ge; a tie closer than this can"
          ' fall either way):')
    for (kind, where), b in sorted(bl.items(), key=lambda kv: -kv[1])[:show]: print(f'  {b:9.3g}  {kind:<7} {where}')
    print('attention keys known to:')
    seen = set()
    for kb, km, at in sorted(r.kblur, key=lambda t: -t[0]):
        if at['layer'] in seen: continue
        seen.add(at['layer']); print(f'  {kb:9.3g} (keys up to {km:.3g})  layer {at["layer"]}')
