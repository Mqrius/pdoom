"""Where the structural analysis misses a non-zero: struct_sound.py W H K row. Runs the unplanned engine layer by layer
and reports the first layer after which the token holds a non-zero the analysis calls 0, and what wrote it."""
import sys, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
row = int(sys.argv[4])
import attn_full as af, numpy as np
c = af.compile_vis(tex=True, control=True); eng = af.engine(c)
P = np.array([-416., 256.]); x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + 41, 0.0); x = x.cuda()
eng.trace_row = row; S = eng._structure(x); Zs = eng._trace['Z']
names = {v: k for k, v in c.inputs.items()}
xx, ss = eng.start(x)
for li in range(len(eng.layers)):
    before = xx[row].clone()
    eng.layer(xx, ss, li)
    bad = ((xx[row] != 0) & ~Zs[li]).nonzero(as_tuple=True)[0]
    if len(bad):
        ch = int(bad[0]); L = eng.layers[li]
        print(f'layer {li}: {len(bad)} channels non-zero but called 0, first {ch} ({c.op.get(ch)}) value {float(xx[row, ch])}, before {float(before[ch])}')
        dn = L['dn']; us = dn.c[dn.r == ch].tolist()
        for u in us[:4]:
            gp, up = L['gp'], L['up']
            gi = gp.c[gp.r == u].tolist(); ui = up.c[up.r == u].tolist()
            print(f'  unit {u}: gate {[(g, names.get(g, ""), bool(Zs[li - 1][g]) if li else None, float(before[g])) for g in gi][:6]}')
            print(f'           up {[(g, names.get(g, ""), bool(Zs[li - 1][g]) if li else None, float(before[g])) for g in ui][:6]}')
        if L['kind'] == 'attn':
            for h, Hd in enumerate(L['heads']):
                if bool((Hd['o'].r == ch).any()): print(f'  written by head {h}')
        break
print('DONE')
