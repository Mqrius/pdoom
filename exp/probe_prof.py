"""Where the probe frame's time goes (Engine.plan's dense first frame): every head and MLP timed, the costliest
listed, for the game circuit planned as play_live plans it. probe_prof.py W H K [imp]   (PROBE_PROF is set here)"""
import os, sys, numpy as np, torch
os.environ['PROBE_PROF'] = '1'
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
IMP = 'imp' in sys.argv[1:]; sys.argv = [a for a in sys.argv if a != 'imp']
import attn_full as af, engine as en
if IMP:
    spr = af.tex_data()[3]; i_ = next(j for j, o in enumerate(spr) if 'mon' in o); S_ = af.lv.m['S']
    spr[i_]['x'], spr[i_]['y'] = -300.0, 256.0; sec_ = af.lv.sector_at(-300.0, 256.0)
    spr[i_]['sec'] = next(j for j, s_ in enumerate(S_) if s_ is sec_)
c = af.compile_vis(tex=True, control=True); lay = af.layout(c); npix = af.HT * af.W
P = np.array([-416., 256.]); x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + 41, 0.0); x = x.cuda()
fb = af.Feedback(c, x, 4); OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')] + fb.OC
eng = af.engine(c)
en.log('probe_prof: planning (not cached, not saved)')
eng.plan(x, [(list(range(lay['pix'], lay['pix'] + npix)), OC[:4])] + fb.plan_outs())
en.probe_report(30)
# what the costliest heads are: open queries, visible keys, values
for k, v in sorted(en.PROBE_PROF.items(), key=lambda kv: -kv[1])[:12]:
    if k[0] == 'head':
        r = eng.roles[k[1:]]; op, vi = r[0], r[3]
        hd = eng.layers[k[1]]['heads'][k[2]]
        print(f'{k}: {v:.1f} s  queries {len(op)}  visible keys {0 if vi is None else len(vi)}  inv {r[4]}  '
              f'value dims {len(hd["v"].rows) if hasattr(hd["v"], "rows") else "?"}')
print('dense fallback rows:', {k[1]: v for k, v in en.PROBE_PROF.items() if k[0] == 'dense rows'})
print('DONE')
