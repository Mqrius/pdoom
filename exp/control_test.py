"""The compiled movement stage alone (lines, queries, copies, final token) against move_ref, on random button sequences.
control_test.py [tics] [seed] [engine|stock]"""
import os, sys, time; sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import numpy as np, torch
from wad import Wad
from world import Level
from truth25 import MapLines
from compiler import Circuit, B as BALL
from stock import build_attn
import move_ref as mr, control as ct
from move_cmp import buttons

WAD = 'wad_in/freedoom-0.13.0/freedoom1.wad'
w = Wad(WAD); mp = w.map('E1M1'); lv = Level(WAD); ml = MapLines(mp)
m = mr.Map(mp, ml).blockmap(w); m.cellbox = True; mr.ITERS = 1


def build():
    c = Circuit(); ct.control_stage(c); c.finish()
    return c


def layout(NL):
    """NL: lines and solid things (the things follow the lines)."""
    o = dict(lines=0, qa=NL, copies=NL + ct.NA, qb=2 * NL + ct.NA, final=2 * NL + ct.NA + ct.NB)
    o['n'] = o['final'] + 1
    return o


def embed(c, s, b, lines):
    NL = len(lines['lax']); lay = layout(NL); n = lay['n']
    vals = {k: np.zeros(n, np.float32) for k in c.inputs}
    for k, v in list(ct.state_inputs(s).items()) + list(ct.button_inputs(*b).items()):
        if k in vals: vals[k][:] = v
    for k, v in lines.items():
        if k not in vals: continue                             # (line fields only other stages read)
        vals[k][0:NL] = v; vals[k][lay['copies']:lay['copies'] + NL] = v
    vals['lcopy'][lay['copies']:lay['copies'] + NL] = 1.0; vals['rdhit'][lay['copies']:lay['copies'] + NL] = 1.0
    for i in range(ct.NA): vals['qa%d' % i][lay['qa'] + i] = 1.0
    for i in range(ct.NB): vals['qb%d' % i][lay['qb'] + i] = 1.0
    vals['qcs'][lay['final']] = 1.0; vals['rdhit'][lay['final']] = 1.0
    return c.embed(**vals)


def with_sector(s):
    sec = lv.sector_at(s['x'], s['y']); return dict(s, sf=float(sec['f']), sc=float(sec['c']))


def vs_vizdoom(step, n, seed, warp=None, bts=None):
    """One tic of the compiled stage from each real ViZDoom state, against the real next state."""
    from move_probe import run
    from move_cmp import vz_seq
    bts = bts or buttons(n, seed); n = len(bts)
    real = run([(0,) * 7] * 7 + [vz_seq(b) for b in bts], warp=warp)[7:]
    th = 0; fe = []
    for t, b in enumerate(bts):
        th = th + 1 if b[2] else 0
        s0 = dict(x=real[t, 0], y=real[t, 1], z=real[t, 2], ang=np.deg2rad(real[t, 3]), mx=real[t, 4], my=real[t, 5],
                  mz=real[t, 6], th=th - 1 if b[2] else 0)
        _, s0['floorz'], _ = mr.check(m, lv, s0['x'], s0['y'], 1e9)
        f = step(with_sector(s0), b); r_ = mr.tic(m, lv, s0, *b)
        if np.hypot(f['x'] - r_['x'], f['y'] - r_['y']) > 0.05:
            print('  net differs from ref at tic', t, b, 'from', np.round(real[t, :6], 4), 'ref', round(r_['x'], 4), round(r_['y'], 4),
                  'net', round(f['x'], 4), round(f['y'], 4), {k[4:]: round(float(v), 4) for k, v in f['dbg'].items()})
        fe.append(np.hypot(f['x'] - real[t + 1, 0], f['y'] - real[t + 1, 1]) + abs(f['z'] - real[t + 1, 2]))
    fe = np.array(fe)
    print(f'vs ViZDoom, {n} tics seed {seed}: median {np.median(fe):.5f}, 99% {np.percentile(fe, 99):.4f}, max {fe.max():.4f}, '
          f'over 0.05 on {(fe > 0.05).sum()} tics', flush=True)


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200; seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    use = sys.argv[3] if len(sys.argv) > 3 else 'engine'
    t0 = time.time(); c = build(); print('compiled', round(time.time() - t0, 1), 's', c.stats(), 'attention layers', [a['layer'] for a in c.attns], flush=True)
    model = build_attn(c).cuda()
    lines = ct.line_data(mp, ml, w); td = ct.thing_data(m.things)
    lines = {k: np.concatenate([lines.get(k, np.zeros(ml.NL)), td.get(k, np.zeros(len(m.things)))]) for k in set(lines) | set(td)}
    OUT = ['npx', 'npy', 'ne', 'nca', 'nsa', 'nmvx', 'nmvy', 'npz', 'npvz', 'npfz', 'npsf', 'npsc', 'npth']
    DBG = [k for k in c.outputs if k.startswith('dbg_')]; OUT += DBG
    OC = [0] + [next(iter(c.outputs[k])) for k in OUT]
    lay = layout(len(lines['lax']))
    if use == 'engine':
        from engine import Engine
        eng = Engine(model); del model; torch.cuda.empty_cache()
        x0 = embed(c, with_sector(mr.start(m, lv, -416, 256)), (0, 0, 0), lines).cuda()
        print('plan', eng.plan(x0, [lay['final']], OC))
        run = lambda x: eng(x, OC)[lay['final']].cpu().numpy()
    else:
        def run(x):
            with torch.no_grad():
                o = model(inputs_embeds=x[None], use_cache=False).last_hidden_state[0][lay['final']].cpu().numpy()
            return o[OC]

    def step(s, b):
        o = run(embed(c, s, b, lines).cuda()); sc = BALL / o[0]; r = dict(zip(OUT, o[1:] * sc))
        return dict(x=r['npx'] * ct.SC, y=r['npy'] * ct.SC, z=r['npz'], ang=np.arctan2(r['nsa'], r['nca']), mx=r['nmvx'],
                    my=r['nmvy'], mz=r['npvz'], floorz=r['npfz'], sf=r['npsf'], sc=r['npsc'], th=int(round(r['npth'])),
                    e=r['ne'] * ct.SC, dbg={k: r[k] for k in DBG})

    if len(sys.argv) > 4 and sys.argv[4] == 'things':          # walk into solid things (barrels, lamps, trees)
        rng = np.random.default_rng(1)
        for k, (tx, ty, r) in enumerate(m.things[::6][:8]):
            sx, sy = tx - 50 + rng.uniform(-8, 8), ty + rng.uniform(-20, 20)
            vs_vizdoom(step, 0, k, warp=(int(sx), int(sy)), bts=[(1, 0, 0)] * 14 + [(1, 1, 0)] * 8 + [(1, -1, 1)] * 10)
        sys.exit()
    if len(sys.argv) > 4 and sys.argv[4] == 'prec':            # fp32 against fp64 along the network's own walk
        from precision import check, check_engine, report
        assert use == 'stock'
        if 'engine' in sys.argv: check = check_engine          # the engine in fp32 and fp64 instead of the stock module
        net = with_sector(mr.start(m, lv, -416, 256)); worst = None; outs = [next(iter(c.outputs[k])) for k in OUT]
        for t, b in enumerate(buttons(n, seed)):
            x = embed(c, net, b, lines).cuda()
            g, l, s = check(c, model, x, rows=[lay['final']], quiet=True)
            e = max(g[ch] * s[ch] for ch in outs[:13])
            if worst is None or e > worst[0]: worst = (e, t, g, l, s)
            net = step(net, b)
        print(f'{n} tics of its own walk; worst at tic {worst[1]}, output error {worst[0]:.3g}:'); report(c, *worst[2:])
        sys.exit()
    if len(sys.argv) > 4 and sys.argv[4] == 'vz':
        for sd in range(seed, seed + int(os.environ.get('SEEDS', 6))): vs_vizdoom(step, n, sd)
        sys.exit()
    bts = buttons(n, seed)
    ref = with_sector(mr.start(m, lv, -416, 256)); net = dict(ref); errs = []; ferr = []; oerr = []; t1 = time.time()
    for t, b in enumerate(bts):
        f = step(ref, b)                                   # one tic from the reference state
        ref = with_sector(mr.tic(m, lv, ref, *b))
        ferr.append(max(np.hypot(f['x'] - ref['x'], f['y'] - ref['y']), abs(f['z'] - ref['z'])))
        if ferr[-1] > 0.01 and len([e for e in ferr if e > 0.01]) <= 5:
            print('   net', {k[4:]: round(float(v), 4) for k, v in f['dbg'].items()})
            print(f'  tic {t} {b}: ref {ref["x"]:.4f} {ref["y"]:.4f} z {ref["z"]:.1f} m ({ref["mx"]:.4f} {ref["my"]:.4f}) | '
                  f'net {f["x"]:.4f} {f["y"]:.4f} z {f["z"]:.1f} m ({f["mx"]:.4f} {f["my"]:.4f}) floor {f["floorz"]:.1f} sector {f["sf"]:.0f}/{f["sc"]:.0f}', flush=True)
        own = mr.tic(m, lv, {k: (round(v) if k in ('z', 'mz', 'floorz', 'sf', 'sc') else v) for k, v in net.items()}, *b)                # the reference, one tic from the network's own state
        net = step(net, b)
        errs.append(np.hypot(net['x'] - ref['x'], net['y'] - ref['y']))
        oerr.append(max(np.hypot(net['x'] - own['x'], net['y'] - own['y']), abs(net['z'] - own['z'])))
        if oerr[-1] > 0.05 and sum(e > 0.05 for e in oerr) <= 3:
            print('  own-state tic', t, b, 'ref', round(own['x'], 4), round(own['y'], 4), own['z'], 'net', round(net['x'], 4), round(net['y'], 4), net['z'], net['floorz'], own['floorz'])
    dt = (time.time() - t1) / (2 * n)
    ferr = np.array(ferr)
    print(f'{n} tics, {dt * 1000:.1f} ms per tic: one tic from the reference state: median {np.median(ferr):.5f}, '
          f'max {ferr.max():.4f}, over 0.01 on {(ferr > 0.01).sum()} tics; closed loop: max drift {max(errs):.4f}, '
          f'end {errs[-1]:.4f}; each closed-loop tic against the reference from the same state: max {max(oerr):.4f}')

