"""Engine vs stock module on the map-as-tokens renderer: same outputs? how fast?  engine_test.py W H K [stock]"""
import sys, time, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af
from engine import Engine
from compiler import B as BALL

c = af.compile_vis(tex='tex' in sys.argv); model = af.build_attn(c).cuda()
eng = Engine(model)
OC = [0] + [next(iter(c.outputs[k])) for k in ('d0', 'd1', 'd2', 'floor', 'ceil', 'r', 'g', 'b')]
check_stock = len(sys.argv) > 4 and sys.argv[4] == 'stock'
oc = {k: next(iter(c.outputs[k])) for k in c.outputs}
P = np.array([-416., 256.]); eye = af.lv.floor_under(*P) + 41
x, u, v = af.embed(c, P, eye, 0.0); x = x.cuda()
if 'plan' in sys.argv:
    summ = eng.plan(x, list(range(af.layout(c)['pix'], len(x))), OC)
    print('groups (tokens, units kept, units total):', summ)
for i in range(3):
    torch.cuda.synchronize(); t = time.time(); oe = eng(x, OC); torch.cuda.synchronize()
    print(f'engine {af.W}x{af.HT}: {time.time() - t:.3f}s', flush=True)
if check_stock:
    torch.cuda.synchronize(); t = time.time()
    with torch.no_grad():
        os_ = model(inputs_embeds=x[None], position_ids=torch.arange(len(x), device='cuda')[None], use_cache=False).last_hidden_state[0]
    torch.cuda.synchronize(); print(f'stock: {time.time() - t:.2f}s')
    px = slice(af.layout(c)['pix'], None)
    for k in ('d0', 'd1', 'd2', 'floor', 'ceil', 'r', 'g', 'b'):
        a = (os_[px, oc[k]] / os_[px, 0] * BALL); b = (oe[px, OC.index(oc[k])] / oe[px, 0] * BALL)
        print(f'  {k:5s} max |stock - engine| = {float((a - b).abs().max()):.2e}, mean {float((a - b).abs().mean()):.1e}, pixels off by >8/255: {100 * float(((a - b).abs() > 8 / 255).float().mean()):.2f}%')
o = oe[af.layout(c)['pix']:].cpu().numpy(); sc = BALL / o[:, 0]
img = np.stack([o[:, OC.index(oc[k])] * sc for k in 'rgb'], 1).reshape(af.HT, af.W, 3)
from PIL import Image
Image.fromarray((img.clip(0, 1) * 255).astype('uint8')).resize((af.W * 3, int(af.HT * 3 * 1.2)), 0).save('exp/engine_%dx%d.png' % (af.W, af.HT))
