"""Does a script exit after using the engine? Loads play_live's planned engine (cached), runs one frame and returns;
prints 'ran' then ends normally. CAPTURE=1 records GPU graphs first (as play_live does); N: frames.
exit_test.py W H K"""
import os, sys, time, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af
c = af.compile_vis(tex=True, control=True); lay = af.layout(c); npix = af.HT * af.W
P = np.array([-416., 256.]); x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + 41, 0.0); x = x.cuda()
mrows = torch.nonzero(x[:, c.inputs['ismon']] > 0.5).flatten()
fb = af.Feedback(c, x, 4)
OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')] + fb.OC
eng = af.planned(c, x, list(range(lay['pix'], lay['pix'] + npix)) + fb.rows + mrows.tolist(), OC)
if os.environ.get('CAPTURE'): eng.capture(x)
for _ in range(int(os.environ.get('N', 1))): o = eng(x, OC)
torch.cuda.synchronize()
print('ran', float(o[lay['pix'], 1]), flush=True)
t0 = time.time()
import atexit; atexit.register(lambda: print(f'atexit after {time.time() - t0:.1f} s', flush=True))
