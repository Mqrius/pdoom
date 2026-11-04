"""Play through the one network: each forward pass renders the frame and computes the next player state, which the
host copies into the next frame's inputs. Beside it, ViZDoom fed the same buttons.
play_net.py W H K tics [seed]   (writes exp/play_net.gif and exp/play_net_side.gif)"""
import sys, time, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af
import control as ct, move_ref as mr
from engine import Engine
from compiler import B as BALL
from move_cmp import buttons, vz_seq
from PIL import Image

n = int(sys.argv[4]) if len(sys.argv) > 4 else 60; seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
t0 = time.time(); c = af.compile_vis(tex=True, control=True)
print('compiled', round(time.time() - t0, 1), 's', c.stats(), 'attention layers', [a['layer'] for a in c.attns], flush=True)
model = af.build_attn(c, lazy='cuda'); eng = Engine(model); del model; torch.cuda.empty_cache()
lay = af.layout(c); npix = af.HT * af.W
SOUT = ['npx', 'npy', 'ne', 'nca', 'nsa', 'nmvx', 'nmvy', 'npz', 'npvz', 'npfz', 'npsf', 'npsc', 'npth']
OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')] + [next(iter(c.outputs[k])) for k in SOUT]
rows = list(range(lay['pix'], lay['pix'] + npix)) + [lay['final']]

m = mr.Map(af.mp, af.ml).blockmap(af.Wad(af.wad)); m.cellbox = True; mr.ITERS = 1
import os
P, ang = np.array([float(v) for v in os.environ.get('START', '-416,256').split(',')]), 0.0
P0 = P.copy()
eye = af.lv.floor_under(*P) + ct.VIEW; st = None
bts = buttons(n, seed) if 'BARREL' not in os.environ else ([(1, 0, 0)] * 14 + [(1, 1, 0)] * 8 + [(1, -1, 1)] * 10)[:n]
frames, track, legal = [], [], []
for t, b in enumerate(bts):
    x, _, _ = af.embed(c, P, eye, ang, st, b); x = x.cuda()
    if t == 0: print('plan groups', len(eng.plan(x, rows, OC)), flush=True)
    torch.cuda.synchronize(); t1 = time.time()
    o = eng(x, OC); torch.cuda.synchronize(); dt = time.time() - t1
    o = o.cpu().numpy(); sc = BALL / o[:, 0]
    img = (o[lay['pix']:lay['pix'] + npix, 1:4] * sc[lay['pix']:lay['pix'] + npix, None]).reshape(af.HT, af.W, 3)
    frames.append(Image.fromarray((np.nan_to_num(img).clip(0, 1) * 255).astype('uint8')))
    r = dict(zip(SOUT, o[lay['final'], 4:] * sc[lay['final']]))
    # the reference, one tic from the same state, to check the network's move
    s0 = dict(x=P[0], y=P[1], z=round(eye - ct.VIEW), ang=ang, mx=st['mvx'] if st else 0.0, my=st['mvy'] if st else 0.0,
              mz=round(st['pvz']) if st else 0.0, floorz=round(st['pfz']) if st else round(eye - ct.VIEW), th=st['pth'] if st else 0)
    ref = mr.tic(m, af.lv, s0, *b)
    P = np.array([r['npx'], r['npy']]) * ct.SC; ang = float(np.arctan2(r['nsa'], r['nca'])); eye = r['ne'] * ct.SC
    st = dict(mvx=r['nmvx'], mvy=r['nmvy'], pz=r['npz'], pvz=r['npvz'], pfz=r['npfz'], psf=r['npsf'], psc=r['npsc'],
              pth=int(round(r['npth'])))
    legal.append(np.hypot(P[0] - ref['x'], P[1] - ref['y']))
    track.append((P[0], P[1], eye - ct.VIEW, np.rad2deg(ang) % 360))
    if t % 10 == 0: print(f'tic {t} {b}: at {P.round(2)} z {eye - ct.VIEW:.1f} facing {np.rad2deg(ang) % 360:.1f}, {1000 * dt:.0f} ms', flush=True)
print(f'{n} frames; each move against the reference from the same state: max {max(legal):.4f}')
S = 3
big = [f.resize((af.W * S, int(af.HT * S * 1.2)), 0) for f in frames]
big[0].save('exp/play_net.gif', save_all=True, append_images=big[1:], duration=1000 // 35, loop=0)

# ViZDoom with the same buttons, side by side
import vizdoom as vzd
g = vzd.DoomGame(); g.set_doom_game_path(af.wad); g.set_doom_map('E1M1')
g.set_screen_resolution(vzd.ScreenResolution.RES_320X200); g.set_screen_format(vzd.ScreenFormat.RGB24)
g.set_render_hud(False); g.set_render_crosshair(False); g.set_render_weapon(False); g.set_window_visible(False)
g.set_doom_skill(3); g.add_game_args('-nomonsters +freelook 0 +movebob 0')
g.set_available_buttons([vzd.Button.MOVE_FORWARD, vzd.Button.MOVE_BACKWARD, vzd.Button.MOVE_RIGHT, vzd.Button.MOVE_LEFT,
                         vzd.Button.TURN_RIGHT, vzd.Button.TURN_LEFT, vzd.Button.SPEED])
g.set_available_game_variables([vzd.GameVariable.POSITION_X, vzd.GameVariable.POSITION_Y])
g.init(); g.new_episode()
for _ in range(7): g.make_action([0] * 7)
if 'START' in os.environ: g.send_game_command('warp %d %d' % tuple(P0)); g.make_action([0] * 7)
side, gap = [], []
for t, b in enumerate(bts):
    real = Image.fromarray(g.get_state().screen_buffer).resize(big[t].size, 0)   # before this tic, like ours
    g.make_action(list(vz_seq(b)))
    gx, gy = g.get_game_variable(vzd.GameVariable.POSITION_X), g.get_game_variable(vzd.GameVariable.POSITION_Y)
    gap.append(np.hypot(gx - track[t][0], gy - track[t][1]))
    if gap[-1] > 0.1 and sum(e > 0.1 for e in gap) <= 3: print(f'  tic {t} {b}: ours {np.round(track[t][:2], 3)}, ViZDoom {gx:.3f} {gy:.3f}')
    im = Image.new('RGB', (big[t].size[0] * 2 + 8, big[t].size[1]), 'white'); im.paste(big[t], (0, 0)); im.paste(real, (big[t].size[0] + 8, 0))
    side.append(im)
g.close()
side[0].save('exp/play_net_side.gif', save_all=True, append_images=side[1:], duration=1000 // 35, loop=0)
print(f'position against ViZDoom (closed loop, same buttons): max {max(gap):.3f}, end {gap[-1]:.3f}')
