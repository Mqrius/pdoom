"""Engine in float32 vs bfloat16: accuracy against the brute-force reference, speed, memory.  bf16_test.py W H K"""
import sys, time, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af
from engine import Engine
from compiler import B as BALL
c = af.compile_vis(); model = af.build_attn(c).cuda()
engs = {'float32': Engine(model, torch.float32), 'bfloat16': Engine(model, torch.bfloat16)}
del model; torch.cuda.empty_cache()
OC = [0] + [next(iter(c.outputs[k])) for k in ('d0', 'd1', 'd2', 'floor', 'ceil', 'r', 'g', 'b')]
pts = [(x, y) for (x, y, a, t, f) in af.mp['T'] if af.lv.leaf_at(x, y) is not None]
rng = np.random.default_rng(0); views = [((-416., 256.), 0.0)] + [(pts[i], rng.uniform(0, 2 * np.pi)) for i in rng.choice(len(pts), 3, replace=False)]
for name, eng in engs.items():
    wd = pd = 0.0; ts = []; torch.cuda.reset_peak_memory_stats()
    for P, ang in views:
        P = np.array(P, float); eye = af.lv.floor_under(*P) + 41
        x, u, v = af.embed(c, P, eye, ang); x = x.cuda()
        eng(x, OC); torch.cuda.synchronize(); t = time.time(); o = eng(x, OC); torch.cuda.synchronize(); ts.append(time.time() - t)
        o = o[af.NL + af.W:].cpu().numpy(); sc = BALL / o[:, 0]
        pid = (np.rint(o[:, 1:4] * sc[:, None]) @ np.array([256, 16, 1])).astype(int) - 1
        pp = np.where(o[:, 4] * sc > .5, 1, np.where(o[:, 5] * sc > .5, 2, 0))
        tid, tpart, _ = af.ml.truth(P, eye, ang, u, v)
        wd += (pid != tid.ravel()).mean() / len(views); pd += (pp != tpart.ravel()).mean() / len(views)
        if P[0] == -416:
            from PIL import Image
            img = (o[:, 6:9] * sc[:, None]).reshape(af.HT, af.W, 3)
            Image.fromarray((np.nan_to_num(img).clip(0, 1) * 255).astype('uint8')).resize((af.W * 3, int(af.HT * 3 * 1.2)), 0).save(f'exp/{name}_{af.W}x{af.HT}.png')
    print(f'{name:9s}: wall differs {100 * wd:.2f}%, part differs {100 * pd:.2f}%, {1000 * np.mean(ts):.0f} ms/frame, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB')
