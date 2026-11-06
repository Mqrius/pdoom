"""All gameplay tests in one process, sharing one planned engine (instead of each re-planning after every code change:
~25 minutes -> one plan). The shared plan is made from the start frame for the pixels' colour, the state the host feeds
back, and every output on the game's few tokens; a test whose circuit differs (it moved sprites before compiling) or
that asks for outputs outside it plans its own (attn_full.planned says which). Each test runs as its own script
(runpy), its output prefixed; a summary of verdict lines at the end.
suite.py W H K [test ...]   -> DONE"""
import sys, os, io, time, runpy, contextlib, traceback
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import numpy as np, torch
import attn_full as af
from progress import log

TESTS = ['pickup_test', 'exit_test', 'hazard_test', 'door_test', 'lift_test', 'ride_test', 'switch_test', 'drop_test',
         'hitscan_test', 'sight_test', 'fx_test', 'sector_test', 'sound_test', 'imp_phase', 'death_test', 'monster_test', 'weapon_test', 'shoot_test', 'armour_test', 'imp_test',
         'monster_lift_test']   # (last: it moves an imp in the shared map data)
W, H, K = sys.argv[1:4]; todo = sys.argv[4:] or TESTS
c = af.compile_vis(tex=True, control=True); lay = af.layout(c); npix = af.HT * af.W
P = np.array([-416., 256.]); x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + 41, 0.0); x = x.cuda()
fb = af.Feedback(c, x, 4)
outs = sorted({ch for e in c.outputs.values() for ch in e} | {0})
game = sorted(set(int(r) for r in fb.rows) | {lay[k] for k in ('player', 'shot', 'pend', 'final') if k in lay} |
              set(range(lay['mdec'], lay['mdec'] + af.nmovers())) | set(range(lay['sdec'], lay['sdec'] + len(af.mp['S']))) |
              set(torch.nonzero(x[:, c.inputs['ismon']] > 0.5).flatten().tolist()))
RGB = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')]
rows = [(list(range(lay['pix'], lay['pix'] + npix)), RGB)] + fb.plan_outs() + [(game, outs)]
t0 = time.time(); eng = af.planned(c, x, rows); log(f'suite: shared plan ready ({time.time() - t0:.0f} s)')
spec = {}
for rs, cs in rows:
    for r in rs: spec.setdefault(int(r), set()).update(int(v) for v in cs)
af._suite.update(eng=eng, spec=spec, sig=af.circuit_sig(c), shape=x.shape)
del x; torch.cuda.empty_cache()
verdicts = []
_real_exit = os._exit
def _test_exit(code=0):                                                # in a test, os._exit (its workaround for GPU
    raise SystemExit(code)                                             # teardown hanging on exit) hung the suite)
for t in todo:
    print(f'=== {t}', flush=True); t1 = time.time()
    os._exit = _test_exit                                          # (a test's os._exit ends the test, not the suite:
    sys.argv = [f'exp/{t}.py', W, H, K]; buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf): runpy.run_path(f'exp/{t}.py', run_name='__main__')
    except SystemExit: pass
    except Exception: buf.write(traceback.format_exc())
    out = buf.getvalue().splitlines()
    for line in out[-6:]: print('   ', line[:200], flush=True)
    v = [l for l in out if any(w in l for w in (' vs ', 'Traceback', 'Error', 'wrong', 'differ'))]
    verdicts.append((t, v[-1] if v else (out[-2] if len(out) > 1 else '(no output)'), time.time() - t1))
    import gc; gc.collect(); torch.cuda.empty_cache()               # (a test's own engine: freed before the next)
    print(f'    (GPU memory after: {torch.cuda.memory_allocated() / 2 ** 30:.1f} GB)', flush=True)
print('\n=== summary')
for t, v, dt in verdicts: print(f'{t:14s} {dt:5.0f} s  {v[:150]}')
os._exit = _real_exit
print('DONE')
