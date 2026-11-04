"""Ours vs the real game (ViZDoom running freedoom1.wad) from the same cameras, plus where our geometry differs from
the brute-force reference.  real.py K [view indices...]"""
import sys, numpy as np, torch
sys.argv = [sys.argv[0], '320', '200'] + sys.argv[1:]
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af
from engine import Engine
from compiler import B as BALL
from PIL import Image
import vizdoom as vzd

pts = [(x, y) for (x, y, a, t, f) in af.mp['T'] if af.lv.leaf_at(x, y) is not None]
rng = np.random.default_rng(0)
views = [((-416., 256.), 0.0)] + [(pts[i], rng.uniform(0, 2 * np.pi)) for i in rng.choice(len(pts), 3, replace=False)]
views += [((1600., -2600.), 0.0), ((2900., -3100.), 0.0), ((300., 200.), 0.0)]
pick = [int(a) for a in sys.argv[4:]] or list(range(len(views)))


def real_frame(P, ang):
    g = vzd.DoomGame()
    g.set_doom_game_path(af.wad); g.set_doom_map('E1M1')
    g.set_screen_resolution(vzd.ScreenResolution.RES_320X200); g.set_screen_format(vzd.ScreenFormat.RGB24)
    g.set_render_hud(False); g.set_render_crosshair(False); g.set_render_weapon(False)
    g.set_render_particles(False); g.set_render_effects_sprites(False); g.set_render_messages(False)
    g.set_window_visible(False); g.set_mode(vzd.Mode.PLAYER); g.set_doom_skill(3)   # things: texdata.SKILL
    g.add_game_args('-nomonsters +sv_cheats 1 +freelook 0 +movebob 0')
    g.set_available_buttons([vzd.Button.TURN_LEFT_RIGHT_DELTA])
    g.set_available_game_variables([vzd.GameVariable.POSITION_X, vzd.GameVariable.POSITION_Y, vzd.GameVariable.ANGLE, vzd.GameVariable.POSITION_Z])
    g.init(); g.new_episode()
    g.send_game_command('warp %d %d' % (P[0], P[1])); g.make_action([0.0])
    ang0 = g.get_game_variable(vzd.GameVariable.ANGLE)
    turn = (np.rad2deg(ang) - ang0 + 180) % 360 - 180
    g.make_action([-turn])                                     # the delta button turns right for positive values
    for _ in range(3): g.make_action([0.0])
    st = g.get_state(); img = st.screen_buffer.copy()
    got = [g.get_game_variable(v) for v in (vzd.GameVariable.POSITION_X, vzd.GameVariable.POSITION_Y, vzd.GameVariable.ANGLE, vzd.GameVariable.POSITION_Z)]
    g.close()
    return img, got


c = af.compile_vis(tex=True); model = af.build_attn(c, lazy='cuda'); eng = Engine(model); del model; torch.cuda.empty_cache()
lay = af.layout(c)
OC = [0] + [next(iter(c.outputs[k])) for k in ('d0', 'd1', 'd2', 'floor', 'ceil', 'r', 'g', 'b')]
for vi in pick:
    P, _ = views[vi]; P = np.array(P, float); eye = af.lv.floor_under(*P) + 41
    real, got = real_frame(P, 0.0)
    ang = np.deg2rad(got[2])                                   # ViZDoom ignores turns here: match its facing instead
    ours_floor = eye - 41; eye = got[3] + 41                   # and render from the height it actually stands at
    x, u, v = af.embed(c, P, eye, ang); x = x.cuda()
    if eng.groups is None: eng.plan(x, list(range(lay['pix'], lay['n'])), OC)
    o = eng(x, OC)[lay['pix']:].cpu().numpy(); sc = BALL / o[:, 0]
    pid = (np.rint(o[:, 1:4] * sc[:, None]) @ np.array([256, 16, 1])).astype(int) - 1
    pp = np.where(o[:, 4] * sc > .5, 1, np.where(o[:, 5] * sc > .5, 2, 0))
    ours = (np.nan_to_num(o[:, 6:9] * sc[:, None]).clip(0, 1) * 255).astype('uint8').reshape(af.HT, af.W, 3)
    tid, tpart, _ = af.ml.truth(P, eye, ang, u, v)
    bad = ((pid != tid.ravel()) | (pp != tpart.ravel())).reshape(af.HT, af.W)
    diff = (ours * 0.35).astype('uint8'); diff[bad] = [255, 40, 40]
    print(f'view {vi}: our floor {ours_floor:.0f}, real feet z {got[3]:.0f}; camera {P.tolist()} at {np.rad2deg(ang) % 360:.1f} deg; real game reports {np.round(got, 1).tolist()}; '
          f'{100 * bad.mean():.2f}% of pixels differ from the reference', flush=True)
    panels = [Image.fromarray(a).resize((640, 480), 0) for a in (ours, real, diff)]
    out = Image.new('RGB', (640 * 3 + 16, 480), 'white')
    for i, p in enumerate(panels): out.paste(p, (i * 648, 0))
    out.save('exp/real_vs_ours_%d.png' % vi)
