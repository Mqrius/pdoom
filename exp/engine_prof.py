"""Where does the engine spend its time?  engine_prof.py W H K"""
import sys, time, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af
import engine as en
c = af.compile_vis(); model = af.build_attn(c).cuda(); eng = en.Engine(model)
del model; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('hidden', c.H, 'layers', c.L, 'tokens', af.NL + af.W + af.W * af.HT)
P = np.array([-416., 256.]); eye = af.lv.leaf_at(*P)['sec']['f'] + 41
x, u, v = af.embed(c, P, eye, 0.0); x = x.cuda()
OC = [0] + [next(iter(c.outputs[k])) for k in 'rgb']
eng.plan(x, list(range(af.NL + af.W, len(x))), OC); eng(x, OC)
T = {}
def tm(name, f):
    def g(*a, **k):
        torch.cuda.synchronize(); t = time.time(); r = f(*a, **k); torch.cuda.synchronize()
        T[name] = T.get(name, 0) + time.time() - t; return r
    return g
en.Sparse.__call__ = tm('sparse products', en.Sparse.__call__); eng._write = tm('writes', eng._write); eng._mlp = tm('mlp (total)', eng._mlp)
eng._attn = tm('attention (total)', eng._attn)
import types
orig_call = en.Engine.__call__
def layer_timer(self, x, out_chans=None):
    return orig_call(self, x, out_chans)

torch.cuda.synchronize(); t = time.time(); eng(x, OC); torch.cuda.synchronize(); tot = time.time() - t
print(f'total {tot:.3f}s'); [print(f'  {k:20s} {v:.3f}s') for k, v in sorted(T.items(), key=lambda kv: -kv[1])]

print('peak GPU memory %.1f GB' % (torch.cuda.max_memory_allocated() / 1e9))
