"""Which attend (source line) is engine head (layer, h): head_of.py W H K layer h [layer h ...]"""
import sys
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af
c = af.compile_vis(tex=True, control=True); per = {}; want = list(zip(sys.argv[4::2], sys.argv[5::2]))
for a in c.attns:
    h = per.get(a['layer'], 0); per[a['layer']] = h + 1
    if (str(a['layer'] - 1), str(h)) in want:
        print((a['layer'] - 1, h), c.op.get(a['chans'][0]), 'keyon' if a.get('keyon') else '')
print('DONE')
