"""The engine against the stock model on identical inputs, along the engine's own closed-loop walk (control stage).
engine_vs_stock.py [tics] [seed]"""
import sys; sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import numpy as np, torch
import control_test as T, control as ct, move_ref as mr
from stock import build_attn
from engine import Engine
from compiler import B as BALL
from move_cmp import buttons

n = int(sys.argv[1]) if len(sys.argv) > 1 else 230; seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
c = T.build(); model = build_attn(c).cuda(); eng = Engine(model)
lines = ct.line_data(T.mp, T.ml, T.w); td = ct.thing_data(T.m.things)
lines = {k: np.concatenate([lines.get(k, np.zeros(T.ml.NL)), td.get(k, np.zeros(len(T.m.things)))]) for k in set(lines) | set(td)}
OUT = ['npx', 'npy', 'ne', 'nca', 'nsa', 'nmvx', 'nmvy', 'npz', 'npvz', 'npfz', 'npsf', 'npsc', 'npth']
OC = [0] + [next(iter(c.outputs[k])) for k in OUT]
lay = T.layout(len(lines['lax'])); F = lay['final']
s = T.with_sector(mr.start(T.m, T.lv, -416, 256)); eng.plan(T.embed(c, s, (0, 0, 0), lines).cuda(), [F], OC)
for t, b in enumerate(buttons(n, seed)):
    x = T.embed(c, s, b, lines).cuda()
    oe = eng(x, OC)[F].cpu().numpy()
    with torch.no_grad(): h = model(inputs_embeds=x[None], use_cache=False).last_hidden_state[0][F].cpu().numpy()
    os_ = h[OC]
    re, rs = dict(zip(OUT, oe[1:] * BALL / oe[0])), dict(zip(OUT, os_[1:] * BALL / os_[0]))
    d = {k: abs(re[k] - rs[k]) for k in OUT}
    if max(d.values()) > 1e-3: print('tic', t, b, {k: (round(float(re[k]), 5), round(float(rs[k]), 5)) for k in OUT if d[k] > 1e-3})
    s = dict(x=re['npx'] * ct.SC, y=re['npy'] * ct.SC, z=re['npz'], ang=np.arctan2(re['nsa'], re['nca']), mx=re['nmvx'], my=re['nmvy'],
             mz=re['npvz'], floorz=re['npfz'], sf=re['npsf'], sc=re['npsc'], th=int(round(re['npth'])))
