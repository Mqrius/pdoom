"""Where the engine's setup time goes (Engine.__init__: the stock model's layers read into sparse form).
setup_prof.py W H K"""
import os, sys, time
os.environ['PROBE_PROF'] = '1'
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af, engine as en
c = af.compile_vis(tex=True, control=True)
t = time.time(); eng = af.engine(c); print(f'engine(c): {time.time() - t:.1f} s')
for k, v in sorted(en.PROBE_PROF.items(), key=lambda kv: -kv[1]): print(f'  {v:6.2f} s  {k}')
print('DONE')
