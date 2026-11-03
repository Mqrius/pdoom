"""End-to-end frame rate with the camera turning: inputs built once, only the 5 camera channels change per frame.
fps.py W H K frames"""
import sys, time, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af
from engine import Engine
from compiler import B as BALL
from PIL import Image
t0 = time.time(); c = af.compile_vis(); model = af.build_attn(c).cuda(); eng = Engine(model)
del model; torch.cuda.empty_cache(); print(f'compile + build {time.time() - t0:.1f}s', flush=True)
P = np.array([-416., 256.]); eye = af.lv.floor_under(*P) + 41
t0 = time.time(); x, u, v = af.embed(c, P, eye, 0.0); x = x.cuda(); print(f'inputs built once in {time.time() - t0:.1f}s', flush=True)
cam = [c.inputs[k] for k in ('px', 'py', 'e', 'ca', 'sa')]
OC = [0] + [next(iter(c.outputs[k])) for k in 'rgb']
if 'plan' in sys.argv: print('groups (tokens, units kept, units total):', eng.plan(x, list(range(af.NL + af.W, len(x))), OC))
px0 = slice(af.NL + af.W, None)
frames = []; n = int(sys.argv[4]); times = []
for i in range(n):
    ang = 2 * np.pi * i / n
    torch.cuda.synchronize(); t = time.time()
    x[:, cam] = torch.tensor([P[0] / af.SC, P[1] / af.SC, eye / af.SC, np.cos(ang), np.sin(ang)], device='cuda', dtype=x.dtype)
    o = eng(x, OC)[px0]
    rgb = (o[:, 1:] / o[:, :1] * BALL).clamp(0, 1).reshape(af.HT, af.W, 3).mul(255).byte().cpu().numpy()
    times.append(time.time() - t)
    frames.append(Image.fromarray(rgb).resize((af.W * 2, int(af.HT * 2 * 1.2)), 0))
ts = np.array(times[2:])
if 'plan' in sys.argv: print('roles still match the plan after turning:', eng.verify(x))
print(f'{af.W}x{af.HT}: {ts.mean() * 1000:.0f} ms per frame ({1 / ts.mean():.1f} fps), slowest {ts.max() * 1000:.0f} ms')
frames[0].save('exp/spin_%dx%d.gif' % (af.W, af.HT), save_all=True, append_images=frames[1:], duration=60, loop=0)
