"""Why the structural analysis thinks a token's channel can be non-zero: struct_trace.py W H K row head_layer head
(row: a frame token). Prints, for that head's key channels the token may fill, the layer and the units that made them."""
import sys, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
row, hl, hh = (int(a) for a in sys.argv[4:7])
import attn_full as af, numpy as np
c = af.compile_vis(tex=True, control=True); eng = af.engine(c)
P = np.array([-416., 256.]); x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + 41, 0.0); x = x.cuda()
eng.trace_row = row; S = eng._structure(x)
Hd = eng.layers[hl]['heads'][hh]; kv = Hd['kvar']
print('candidate:', bool((S[(hl, hh)]['cand'] == row).any()))
names = {v: k for k, v in c.inputs.items()}
print('inputs maybe on this token:', [names.get(int(ch), ch) for ch in eng._trace_in.tolist()][:60])
when = {}
for li in sorted(eng._trace):
    for ch in eng._trace[li][0].tolist(): when.setdefault(ch, li)
todo = [int(ch) for ch in kv.cols.tolist() if int(ch) in when]
print('key channels maybe here:', [(ch, when[ch], c.op.get(ch)) for ch in todo][:10])
seen = set()
def why(ch, depth=0):
    if ch in seen or depth > 12 or ch not in when: return
    seen.add(ch); li = when[ch]; L = eng.layers[li]; dn = L['dn']
    units_on = set(eng._trace[li][1].tolist())
    us = [int(u) for u in dn.c[dn.r == ch].tolist() if int(u) in units_on]
    print('  ' * depth + f'ch {ch} made maybe at layer {li} ({c.op.get(ch)}) by units {us[:4]}')
    for u in us[:2]:
        gp, up = L['gp'], L['up']
        gin = gp.c[gp.r == u].tolist(); uin = up.c[up.r == u].tolist()
        print('  ' * depth + f'   unit {u}: gate reads {[(g, names.get(g, "")) for g in gin][:6]}, up reads {[(g, names.get(g, "")) for g in uin][:6]}')
        for g in (gin + uin)[:6]:
            if g != 0: why(int(g), depth + 1)
for ch in todo[:1]: why(ch)
print('DONE')
