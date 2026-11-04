"""Play the network live: WASD to move and strafe, the mouse (or the arrow keys) to turn, Esc to quit.
play_live.py [W H K] [imp]   (default 160 100 16; imp: an imp stands in front of the start, awake)
Left mouse button or Ctrl: fire (the pistol; the bullet hits what the centre pixel shows).
Tab: inspect. The game freezes and the mouse is free: left-click marks pixels (right-click: undo), typing adds a
note, Enter saves a snapshot (exp/snaps/: the picture with the marks, the note, and the input rows that rebuild this
exact frame; exp/snap_trace.py reads it), Tab or Esc goes back to the game.
Each frame is one Doom tic: the host writes the keys and the mouse's turn into the player token, runs the network,
shows its pixels, and copies the final token's next-state outputs back into the player token (it computes nothing).
At ~3 frames a second the game runs at about a tenth of Doom's 35 tics a second: slow motion, every tic exact."""
import os, sys, time, numpy as np, torch, pygame
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
IMP = 'imp' in sys.argv[1:]; nums = [a for a in sys.argv[1:] if a != 'imp']
W_, H_, K_ = (nums[:3] if len(nums) > 2 else ['160', '100', '16'])
sys.argv = [sys.argv[0], W_, H_, K_]
import attn_full as af, control as ct
from engine import Engine
from compiler import B as BALL
from progress import log

SENS = 0.004                                                # radians of turn per pixel of mouse movement
if IMP:                                                     # an imp stands in front of the start
    spr = af.tex_data()[3]; i_ = next(j for j, o in enumerate(spr) if 'mon' in o); S_ = af.lv.m['S']
    spr[i_]['x'], spr[i_]['y'] = -300.0, 256.0; sec_ = af.lv.sector_at(-300.0, 256.0)
    spr[i_]['sec'] = next(j for j, s_ in enumerate(S_) if s_ is sec_)
log(f'play_live {af.W}x{af.HT}: compiling, building, planning (about a minute; seconds when cached in .cache/)')
c = af.compile_vis(tex=True, control=True)
lay = af.layout(c); npix = af.HT * af.W; pl = lay['player']
NEXT = dict(px='npx', py='npy', e='ne', ca='nca', sa='nsa', mvx='nmvx', mvy='nmvy', pz='npz', pvz='npvz', pfz='npfz',
            psf='npsf', psc='npsc', pth='npth')              # player input <- the final token's output
GUN = dict(wst='nwst', wtics='nwtics', am='nam', prnd='nprnd', fst='nfst', ftics='nftics', wtid='nwtid',
           xlight='nxlight', flook='nflook', fcnt='nfcnt', frage='nfrage', ftid='nftid', fu0='nfu0', fv0='nfv0')
                                                            # player input <- the shot token's output
MON = dict(mst='nmst', mtics='nmtics', mhp='nmhp')          # each imp's thinker and health <- its decision token
MPOS = ['nmx', 'nmy', 'nmca', 'nmsa']                       # (and its position and facing)
ONAMES = ['r', 'g', 'b'] + list(NEXT.values()) + list(GUN.values()) + list(MON.values()) + MPOS
OC = [0] + [next(iter(c.outputs[k])) for k in ONAMES]
col = {k: j + 1 for j, k in enumerate(ONAMES)}              # output name -> column of eng(x, OC)
cols = lambda names: [col[k] for k in names]
P = np.array([-416., 256.]); eye = af.lv.floor_under(*P) + ct.VIEW
log('embedding the start frame'); x, _, _ = af.embed(c, P, eye, 0.0); x = x.cuda()
mrows = torch.nonzero(x[:, c.inputs['ismon']] > 0.5).flatten(); mst, mtics = c.inputs['mst'], c.inputs['mtics']
sh = lay['shot']
drows = torch.arange(lay['mdec'], lay['mdec'] + len(mrows), device='cuda')   # (their decision tokens)
eng = af.planned(c, x, list(range(lay['pix'], lay['pix'] + npix)) + [lay['final'], sh] + mrows.tolist() + drows.tolist(), OC)
mch = {k: c.inputs[k] for k in ('ax', 'bx', 'ay', 'by', 'cwx', 'cwy', 'mca', 'msa')}
import thinker as th
if IMP: x[mrows[0], mst], x[mrows[0], mtics] = th.SID['TROO_RUN1'], 0.0   # the demo imp starts awake (enters its walk)
eng.capture(x)                                              # replay each frame as GPU graphs (one per layer)
dirty = torch.cat([torch.tensor([pl], device='cuda'), mrows])
sidx = torch.tensor([c.inputs[k] for k in NEXT], device='cuda')
gidx = torch.tensor([c.inputs[k] for k in GUN], device='cuda'); midx = torch.tensor([c.inputs[k] for k in MON], device='cuda')
bfire = c.inputs['bfire']
bnames = list(ct.button_inputs(0, 0, 0).keys()); bidx = torch.tensor([c.inputs[k] for k in bnames], device='cuda')

log('opening the window'); S = 4 if af.W <= 160 else 2; size = (af.W * S, int(af.HT * S * 1.2))   # window scale
pygame.init(); screen = pygame.display.set_mode(size); pygame.display.set_caption('p(Doom)')
pygame.event.set_grab(True); pygame.mouse.set_visible(False)
centre = (size[0] // 2, size[1] // 2); pygame.mouse.set_pos(centre)
SNAPS = os.path.join('exp', 'snaps')


def inspect(a):
    """The frozen frame a (H, W, 3 bytes): mark pixels, write a note; saves on Enter. Returns when back to the game."""
    pygame.event.set_grab(False); pygame.mouse.set_visible(True)
    marks, note, base = [], '', pygame.transform.scale(pygame.surfarray.make_surface(a.transpose(1, 0, 2)), size)
    font = pygame.font.SysFont('consolas', 16)
    while True:
        scr = base.copy()
        for i, (mx, my) in enumerate(marks):                       # a ring around each marked pixel, and its number
            cx, cy = int((mx + 0.5) * S), int((my + 0.5) * S * 1.2)
            pygame.draw.circle(scr, (255, 0, 255), (cx, cy), max(6, 2 * S), 2)
            scr.blit(font.render(str(i + 1), True, (255, 0, 255)), (cx + 2 * S, cy - 2 * S))
        scr.blit(font.render('INSPECT  click: mark  right: undo  Enter: save  Tab/Esc: back', True, (255, 255, 0), (0, 0, 0)), (4, 4))
        lines, cur = [], 'note: '                                  # the note, wrapped to the window, at the bottom
        for w_ in (note + '_').split(' '):
            if cur.strip() and font.size(cur + w_)[0] > size[0] - 8: lines.append(cur); cur = ''
            cur += w_ + ' '
        lines.append(cur)
        for j, ln in enumerate(lines):
            scr.blit(font.render(ln, True, (255, 255, 0), (0, 0, 0)), (4, size[1] - 20 * (len(lines) - j) - 4))
        screen.blit(scr, (0, 0)); pygame.display.flip()
        ev = pygame.event.wait()
        if ev.type == pygame.QUIT: return False
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
            marks.append((min(af.W - 1, int(ev.pos[0] / S)), min(af.HT - 1, int(ev.pos[1] / (S * 1.2)))))
        elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 3 and marks: marks.pop()
        elif ev.type == pygame.KEYDOWN:
            if ev.key in (pygame.K_TAB, pygame.K_ESCAPE): break
            if ev.key == pygame.K_RETURN:
                os.makedirs(SNAPS, exist_ok=True); name = os.path.join(SNAPS, time.strftime('snap_%Y%m%d_%H%M%S'))
                ch = {k: float(shown[0][c.inputs[k]]) for k in ('px', 'py', 'ca', 'sa', 'e')}
                np.savez(name + '.npz', img=a, marks=np.array(marks, int).reshape(-1, 2), note=note, W=af.W, H=af.HT,
                         K=af.K, imp=IMP, pl=pl, prow=shown[0].cpu().numpy(),
                         mrows=mrows.cpu().numpy(), mvals=shown[1].cpu().numpy(), frame=nf)
                pygame.image.save(scr, name + '.png')
                print(f'saved {name}: {len(marks)} marks, note "{note}", at ({ch["px"] * af.SC:.1f}, {ch["py"] * af.SC:.1f}) '
                      f'facing {np.degrees(np.arctan2(ch["sa"], ch["ca"])):.1f} deg', flush=True)
                break
            if ev.key == pygame.K_BACKSPACE: note = note[:-1]
            elif ev.unicode and ev.unicode.isprintable(): note += ev.unicode
    pygame.event.set_grab(True); pygame.mouse.set_visible(False); pygame.mouse.set_pos(centre); pygame.event.clear()
    return True


a = None
running, t_last, nf, MAXF = True, time.time(), 0, int(os.environ.get('FRAMES', 0))   # FRAMES=n: quit after n (tests)
paused = False
while running:
    nf += 1; running = not MAXF or nf < MAXF
    for ev in pygame.event.get():
        if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE): running = False
        if ev.type == pygame.KEYDOWN and ev.key == pygame.K_TAB and a is not None:
            running = inspect(a) and running; t_last = time.time()
    if not pygame.key.get_focused() and not MAXF:              # no focus: the game pauses (no tics)
        paused = True; pygame.time.wait(50); t_last = time.time(); continue
    if paused:                                                 # back: from the centre, so the mouse does not jump the view
        paused = False; pygame.mouse.set_pos(centre); pygame.event.clear(); t_last = time.time(); continue
    k = pygame.key.get_pressed()
    fwd = int(k[pygame.K_w] or k[pygame.K_UP]) - int(k[pygame.K_s] or k[pygame.K_DOWN])
    side = int(k[pygame.K_d]) - int(k[pygame.K_a])
    turn = int(k[pygame.K_LEFT]) - int(k[pygame.K_RIGHT])
    # how far the mouse moved from the centre, then back to the centre (so turning never runs into the window edge)
    mouse = -(pygame.mouse.get_pos()[0] - centre[0]) * SENS  # right turns right (the angle goes down)
    if pygame.mouse.get_focused(): pygame.mouse.set_pos(centre)
    b = ct.button_inputs(fwd, side, turn, mouse)
    x[pl, bidx] = torch.tensor([b[n] for n in bnames], device='cuda', dtype=x.dtype)
    x[pl, bfire] = float(pygame.mouse.get_pressed()[0] or k[pygame.K_LCTRL] or k[pygame.K_RCTRL])   # fire
    shown = (x[pl].clone(), x[mrows].clone())                  # this frame's inputs (for a snapshot of it)
    o = eng(x, OC, dirty=dirty)                               # only the player and monster rows change
    sc = BALL / o[:, 0]
    img = (o[lay['pix']:lay['pix'] + npix, 1:4] * sc[lay['pix']:lay['pix'] + npix, None]).reshape(af.HT, af.W, 3)
    nxt = o[lay['final'], cols(NEXT.values())] * sc[lay['final']]
    nxt[-1] = torch.round(nxt[-1])                             # pth: a whole number of tics (as play_net)
    x[pl, sidx] = nxt.to(x.dtype)                              # the next state, copied back
    x[pl, gidx] = torch.round(o[sh, cols(GUN.values())] * sc[sh]).to(x.dtype)   # the gun, ammo, random index
    x[mrows[:, None], midx[None, :]] = torch.round(o[drows][:, cols(MON.values())] * sc[drows, None]).to(x.dtype)   # thinkers, health
    d = o[drows][:, cols(MPOS)] * sc[drows, None]              # each imp's next position and facing
    for k, v in (('ax', d[:, 0]), ('bx', d[:, 0]), ('ay', d[:, 1]), ('by', d[:, 1]), ('cwx', -d[:, 0]), ('cwy', -d[:, 1]),
                 ('mca', d[:, 2]), ('msa', d[:, 3])): x[mrows, mch[k]] = v.to(x.dtype)
    a = (torch.nan_to_num(img).clamp(0, 1) * 255).byte().cpu().numpy()
    surf = pygame.surfarray.make_surface(a.transpose(1, 0, 2))
    screen.blit(pygame.transform.scale(surf, size), (0, 0)); pygame.display.flip()
    t = time.time(); pygame.display.set_caption(f'p(Doom)  {1 / (t - t_last):.1f} fps'); t_last = t
pygame.quit()
if MAXF: print('imps at', [(round(float(a) * af.SC), round(float(b) * af.SC)) for a, b in zip(x[mrows, mch['ax']], x[mrows, mch['ay']])])
