"""Time per layer (attention and MLP) of the textured renderer.  layer_prof.py W H K"""
import sys, time, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af
import engine as en
c = af.compile_vis(tex=True); model = af.build_attn(c).cuda(); eng = en.Engine(model); del model; torch.cuda.empty_cache()
lay = af.layout(c)
P = np.array([-416., 256.]); x, u, v = af.embed(c, P, 41.0, 0.0); x = x.cuda()
OC = [0] + [next(iter(c.outputs[k])) for k in 'rgb']
eng.plan(x, list(range(lay['pix'], lay['n'])), OC); eng(x, OC)
T = {}
def tm(name, f):
    def g(*a, **k):
        li = cur[0]; torch.cuda.synchronize(); t = time.time(); r = f(*a, **k); torch.cuda.synchronize()
        T[(li, name)] = T.get((li, name), 0) + time.time() - t; return r
    return g
cur = [0]
eng._attn = tm('attn', eng._attn); eng._mlp = tm('mlp', eng._mlp)
orig_scale = eng._scale
layers = eng.layers
class L(list):
    def __iter__(self):
        for i, l in enumerate(list.__iter__(self)): cur[0] = i; yield l
eng.layers = L(layers)
torch.cuda.synchronize(); t = time.time(); eng(x, OC); torch.cuda.synchronize(); print('total %.3f' % (time.time() - t))
for (li, nm), dt in sorted(T.items(), key=lambda kv: -kv[1])[:20]: print(li, nm, '%.1f ms' % (dt * 1000))

tot={}
for (li,nm),dt in T.items(): tot[nm]=tot.get(nm,0)+dt
print({k:round(v*1000) for k,v in tot.items()}, 'n', len(T))
mlps=sorted(((li,dt) for (li,nm),dt in T.items() if nm=='mlp'), key=lambda a:-a[1]); print([(l,round(d*1000,1)) for l,d in mlps[:30]])


torch.cuda.synchronize(); t=time.time(); y = x.to(eng.dt).clone(); ss = (y.double() ** 2).sum(1); torch.cuda.synchronize(); print('setup %.1f ms' % ((time.time()-t)*1000), x.shape)
sc = eng._scale(ss); torch.cuda.synchronize(); t=time.time()
for li in range(len(layers)): sc = eng._scale(ss)
torch.cuda.synchronize(); print('scales %.1f ms' % ((time.time()-t)*1000))

# by stage. Engine layer li holds the compiler's layer li + 1 (the compiler counts the embedding as layer 0).
def role(a):
    nv = len(a['value'])
    return {1: 'texture wraps', 192: 'texture fetch (solid)', 256: 'texture fetch (see-through)'}.get(nv, 'pixel read' if a['beta'] == 1000.0 else 'peel')
roles = {a['layer'] - 1: role(a) for a in c.attns}
first_peel = min(li for li, r in roles.items() if r == 'peel'); last_peel = max(li for li, r in roles.items() if r == 'peel')
stage = {}
for (li, kind), dt in T.items():
    if kind == 'attn': nm = roles.get(li, '?')
    elif li < first_peel: nm = 'wall tokens (MLP)'
    elif li <= last_peel: nm = 'column MLP (between peels)'
    else: nm = 'pixel MLP (tests, coords, row picks)'
    stage[nm] = stage.get(nm, 0) + dt
print({k: round(v * 1000, 1) for k, v in sorted(stage.items(), key=lambda kv: -kv[1])})
