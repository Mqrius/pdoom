"""Where the GPU time goes once frames replay as graphs: each layer's graph timed on its own, with what the layer
holds (heads: open queries x visible keys [the query tokens' kinds], MLP units). Planned as play_live plans it.
graph_prof.py W H K [top]"""
import sys, time, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af
from engine import Engine
IMP = 'imp' in sys.argv[1:]; sys.argv = [a for a in sys.argv if a != 'imp']   # imp: as play_live's (its cached engine)
top = int(sys.argv[4]) if len(sys.argv) > 4 else 20
if IMP:
    spr = af.tex_data()[3]; i_ = next(j for j, o in enumerate(spr) if 'mon' in o); S_ = af.lv.m['S']
    spr[i_]['x'], spr[i_]['y'] = -300.0, 256.0; sec_ = af.lv.sector_at(-300.0, 256.0)
    spr[i_]['sec'] = next(j for j, s_ in enumerate(S_) if s_ is sec_)
c = af.compile_vis(tex=True, control=True); lay = af.layout(c)
npix = af.HT * af.W
st1 = next(t for t in af.mp['T'] if int(t[3]) == 1)          # player 1's start (MAP=E1Mn: any level)
P = np.array([float(st1[0]), float(st1[1])]); x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + 41, np.radians(float(st1[2]))); x = x.cuda()
# planned as play_live plans it (the game's outputs too: shot, movers' decisions, the player's last token)
mrows = torch.nonzero(x[:, c.inputs['ismon']] > 0.5).flatten(); fb = af.Feedback(c, x, 4)
OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')] + fb.OC
eng = af.planned(c, x, [(list(range(lay['pix'], lay['pix'] + npix)), OC[:4])] + fb.plan_outs()); eng.capture(x)
# token ranges, to name what a layer works on
groups = sorted((v, k) for k, v in lay.items() if isinstance(v, int) and k not in ('n', 'N', 'P'))
def what(rows):
    import bisect
    names = [groups[max(0, bisect.bisect_right([g[0] for g in groups], int(r)) - 1)][1] for r in rows[:2000]]
    return ','.join(sorted(set(names)))
for k_, v_ in sorted(eng.lookups.items()): print('lookup', k_, v_)
for _ in range(2): eng(x, OC)
T = np.zeros(len(eng._graph))
for _ in range(5):
    eng.start(x)                                           # each round from the frame's input (no runaway values)
    for li, g in enumerate(eng._graph):
        torch.cuda.synchronize(); t = time.perf_counter(); g.replay(); torch.cuda.synchronize(); T[li] += time.perf_counter() - t
T /= 5
print(f'sum {1000 * T.sum():.0f} ms over {len(T)} layers')
for li in np.argsort(-T)[:top]:
    L = eng.layers[li]; hs = []
    if L['kind'] == 'attn':
        for h in range(len(L['heads'])):
            op, last, cand, vi, inv_ = eng.roles[(li, h)][:5]
            hs.append(f"{len(op)}x{0 if vi is None else len(vi)}{'+inv' if inv_ else ''}[{what(op.tolist()) if len(op) else ''}]")
    units = sum(len(p[li][0].rows) * (len(sel) if not isinstance(sel, slice) else sel.stop - sel.start)
                for sel, p in eng.groups if li in p)
    print(f'  layer {li:2d} {1000 * T[li]:6.1f} ms  heads {hs}  mlp token-units {units / 1e6:.1f}M')
# the rest of a frame: the start copy, a whole replay, the read-back
pl = []
for _ in range(5):
    torch.cuda.synchronize(); t = time.perf_counter(); eng.start(x); torch.cuda.synchronize(); t1 = time.perf_counter()
    o = eng(x, OC); torch.cuda.synchronize(); t2 = time.perf_counter(); o[lay['pix']:lay['pix'] + npix].cpu(); t3 = time.perf_counter()
    pl.append((t1 - t, t2 - t1, t3 - t2))
pl = 1000 * np.array(pl).mean(0)
print(f"GPU memory: allocated {torch.cuda.memory_allocated() / 2**30:.1f} GB, reserved {torch.cuda.memory_reserved() / 2**30:.1f} GB, peak {torch.cuda.max_memory_reserved() / 2**30:.1f} GB of {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f}")
print(f'start copy {pl[0]:.1f} ms, whole frame {pl[1]:.1f} ms (start + layers + output), read-back {pl[2]:.1f} ms; '
      f'x is {tuple(x.shape)} = {x.numel() * 4 / 1e6:.0f} MB; fused heads {len(eng._fhead)}')
