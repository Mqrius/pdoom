"""Precision checker: run a stock model built from a circuit in float32 and in float64, and say which op makes them part.

Two errors per channel (every channel is written once, or added to by its own attention reads, so the final residual
holds every value the circuit computed):
  * global: fp32 run against fp64 run, end to end. What the frame or the move actually gets wrong.
  * local: each decoder layer run in fp32 on the fp64 layer's exact input, against the fp64 layer. The error that
    layer's own ops add. A channel with a large local error is a culprit; one with only a large global error inherited
    it from upstream.
Errors are scaled by the channel's size, max(|value|, 1) over the checked tokens, and listed in layer order, so the
first line is where fp32 starts to drift.

    from precision import check;  check(c, model, x, rows)            # the stock module (small circuits only)
    from precision import check_engine;  check_engine(c, model, x, rows)   # the engine: fast, and what is played
"""
import copy, collections, numpy as np, torch


def _cast(v, dt, dev):
    if torch.is_tensor(v): return v.to(dev, dt) if v.is_floating_point() else v.to(dev)
    if isinstance(v, (tuple, list)): return type(v)(_cast(u, dt, dev) for u in v)
    if isinstance(v, dict): return {k: _cast(u, dt, dev) for k, u in v.items()}
    return v


def run(model, x, rows=None, layer_check=None):
    """The residual before the final norm (rows only). layer_check(i, args, kwargs, out): a hook on every layer."""
    got = {}
    hs = [model.norm.register_forward_pre_hook(lambda m, a: got.__setitem__('h', a[0][0] if rows is None else a[0][0, rows]))]
    if layer_check:
        for i, lay in enumerate(model.layers):
            hs.append(lay.register_forward_hook(lambda m, a, k, o, i=i: layer_check(i, a, k, o), with_kwargs=True))
    try:
        with torch.no_grad(): model(inputs_embeds=x[None], use_cache=False)
    finally:
        for h in hs: h.remove()
    return got['h']


def check(c, model, x, rows=None, tol=1e-5, show=25, quiet=False, dev64=None):
    """model: the fp32 stock model of circuit c (left as it is); x: inputs_embeds (fp32, on the model's device).
    rows: tokens to check (default all). dev64: where the fp64 run goes; 'cpu' for big inputs, since Windows resets the
    GPU when one kernel runs over ~2 s, and fp64 kernels over 18k tokens do. Returns per-channel (global, local, scale)
    as numpy arrays."""
    dev = x.device; dev64 = torch.device(dev64 or dev)
    rows = None if rows is None else torch.as_tensor(rows, device=dev64)
    h32 = run(model, x, None if rows is None else rows.to(dev)).to(dev64, torch.float64)
    if dev64 == dev: m64 = copy.deepcopy(model).double()
    else:                                           # copy via the host, never a second model on the GPU
        m64 = copy.deepcopy(model.to('cpu')).to(dev64, torch.float64); model.to(dev)
    loc = torch.zeros(c.H, dtype=torch.float64, device=dev64)

    def layer_check(i, a, k, o64):
        lay = model.layers[i]
        in64 = a[0][0] if rows is None else a[0][0, rows]
        with torch.no_grad(): o32 = lay(a[0].to(dev, torch.float32), **_cast(k, torch.float32, dev))
        o32 = o32[0].to(dev64) if rows is None else o32[0, rows.to(dev)].to(dev64)
        i32 = (a[0][0] if rows is None else a[0][0, rows]).float()
        o64 = o64[0] if rows is None else o64[0, rows]
        d = (o32.double() - i32.double()) - (o64 - in64)       # the increment this layer adds, fp32 against fp64
        loc.copy_(torch.maximum(loc, d.abs().amax(0)))

    h64 = run(m64, x.to(dev64, torch.float64), rows, layer_check)
    del m64
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    scale = h64.abs().amax(0).clamp(min=1.0)
    glob = ((h32 - h64).abs().amax(0) / scale).cpu().numpy(); loc = (loc / scale).cpu().numpy(); scale = scale.cpu().numpy()
    if not quiet: report(c, glob, loc, scale, tol, show)
    return glob, loc, scale


def check_engine(c, model, x, rows=None, tol=1e-5, show=25, quiet=False, plan=None, keep=False, prefix=None):
    """As check, through engine.Engine in float32 and float64 (sparse and chunked: no long GPU kernels, no dense
    weights). model: the stock module (only read for its weights).
    plan: (out_rows, out_chans): run only the units that can reach those outputs (Engine.plan), so values no output
    reads (a movement test on a pixel token) are not computed, and not reported.
    prefix: (P, rows, cols, vals), the cached prompt (attn_full.prefix_inputs); x is then the frame tokens only, and
    the prefix (pure data, never run) is not checked."""
    from engine import Engine
    e32, e64 = Engine(model), Engine(model, torch.float64)
    if prefix is not None: e32.set_prefix(*prefix); e64.set_prefix(*prefix)
    if plan is not None:
        e64.plan(x, *plan); e32.plan(x, *plan)
    rows = torch.arange(len(x), device=x.device) if rows is None else torch.as_tensor(rows, device=x.device)
    h32 = e32(x, raw=True)[rows].double()
    x64, ss64 = e64.start(x); loc = torch.zeros(c.H, dtype=torch.float64, device=x.device)
    for li in range(len(e64.layers)):
        x32, ss32 = e32.start(x64)                      # this layer in fp32 from the exact state (ss kept exact too)
        ss32.copy_(ss64)
        before = x64[rows].clone()
        e32.layer(x32, ss32, li); e64.layer(x64, ss64, li)
        d = (x32[rows].double() - before.float().double()) - (x64[rows] - before)
        loc = torch.maximum(loc, d.abs().amax(0)); del x32
    h64 = x64[rows]
    scale = h64.abs().amax(0).clamp(min=1.0)
    bad = torch.isnan(h32).any(0) | torch.isnan(h64).any(0)
    if bad.any(): print('NaN in channels', bad.nonzero()[:10, 0].tolist(), [c.op.get(int(ch)) for ch in bad.nonzero()[:3, 0]])
    glob = ((h32 - h64).abs().amax(0) / scale).cpu().numpy(); loc = (loc / scale).cpu().numpy(); scale = scale.cpu().numpy()
    if not quiet: report(c, glob, loc, scale, tol, show)
    return (glob, loc, scale, h32, h64) if keep else (glob, loc, scale)


def report(c, glob, loc, scale, tol=1e-5, show=25):
    glob, loc = np.nan_to_num(glob, nan=np.inf), np.nan_to_num(loc, nan=np.inf)
    outs = sorted(((glob[next(iter(e))] * scale[next(iter(e))], k) for k, e in c.outputs.items()), reverse=True)
    print('outputs, worst absolute error:', ', '.join(f'{k} {v:.2g}' for v, k in outs[:show]))
    lvl = np.array([c.level.get(ch, 0) for ch in range(c.H)])
    op = [c.op.get(ch, ('?', '')) for ch in range(c.H)]
    bad = [ch for ch in np.argsort(lvl, kind='stable') if glob[ch] > tol and ch != 0]
    print(f'precision: {len(bad)} of {c.H} channels off by more than {tol:g} (relative to max(|value|, 1)); '
          f'worst {glob.max():.3g} global, {loc.max():.3g} local')
    if bad:
        print('  first in layer order (layer, channel, global, local, size, op, where):')
        for ch in bad[:show]:
            print(f'  L{lvl[ch]:<3} ch{ch:<6} {glob[ch]:9.3g} {loc[ch]:9.3g} {scale[ch]:9.3g}  {op[ch][0]:<7} {op[ch][1]}')
    # culprits: local error by call site (one line can make many channels)
    by = collections.defaultdict(lambda: [0.0, 0.0, 0, 99999])
    for ch in range(1, c.H):
        if loc[ch] > tol:
            k = (op[ch][0], op[ch][1].split(' < ')[0]); b = by[k]
            b[0] = max(b[0], loc[ch]); b[1] = max(b[1], glob[ch]); b[2] += 1; b[3] = min(b[3], lvl[ch])
    if by:
        print('  where fp32 adds error itself (worst local, worst global, channels, first layer, op, call site):')
        for (kind, where), (l, g, n, L) in sorted(by.items(), key=lambda kv: -kv[1][0])[:show]:
            print(f'  {l:9.3g} {g:9.3g} {n:5d}  L{L:<3} {kind:<7} {where}')
