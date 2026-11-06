"""Does a level compile? MAP=E1Mn map_probe.py W H K: builds the level's data, compiles the network, lays out and
embeds a frame at player 1's start (CPU only), and prints sizes: lines, sprites, movers, channels (of the 16,384 the
residual allows), frame tokens. A failure prints its traceback's last lines.   -> DONE"""
import sys, time, traceback, numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
t0 = time.time()
try:
    import attn_full as af
    st = next((t for t in af.mp['T'] if int(t[3]) == 1), None)
    print(f'{af.MAP}: {af.NL} lines, player start {None if st is None else st[:3]}', flush=True)
    spr = af.tex_data()[3]
    print(f'   sprites {len(spr)}, movers {sum("mon" in o for o in spr)}, textures {len(af.tex_data()[0])}', flush=True)
    c = af.compile_vis(tex=True, control=True); lay = af.layout(c)
    nch = max(max(v) if isinstance(v, (list, tuple, set)) else v for v in list(c.inputs.values()) + [max(iter(o)) for o in c.outputs.values()]) + 1
    print(f'   compiled: {c.stats() if hasattr(c, "stats") else ""}; channels used up to {nch}; frame tokens {lay["N"] - lay["P"]}, prefix {lay["P"]}', flush=True)
    P = np.array([float(st[0]), float(st[1])]); x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + 41, np.radians(float(st[2])))
    print(f'   embedded: x {tuple(x.shape)} ({x.numel() * 4 / 1e9:.1f} GB)', flush=True)
except Exception:
    print('   FAILED:\n' + ''.join(traceback.format_exc().splitlines(True)[-6:]), flush=True)
print(f'   ({time.time() - t0:.0f} s)')
print('DONE')
