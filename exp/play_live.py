"""Play the network live: WASD to move and strafe, the mouse (or the arrow keys) to turn, Esc to quit.
play_live.py [W H K]   (default 160 100 16; IMP=1: an imp in front of the start)
Each frame is one Doom tic: the host writes the keys and the mouse's turn into the player token, runs the network,
shows its pixels, and copies the final token's next-state outputs back into the player token (it computes nothing).
At ~3 frames a second the game runs at about a tenth of Doom's 35 tics a second: slow motion, every tic exact."""
import os, sys, time, numpy as np, torch, pygame
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
W_, H_, K_ = (sys.argv[1:4] if len(sys.argv) > 3 else ['160', '100', '16'])
sys.argv = [sys.argv[0], W_, H_, K_]
import attn_full as af, control as ct
from engine import Engine
from compiler import B as BALL

SENS = 0.004                                                # radians of turn per pixel of mouse movement
if os.environ.get('IMP'):                                   # IMP=1: an imp stands in front of the start
    spr = af.tex_data()[3]; i_ = next(j for j, o in enumerate(spr) if 'mon' in o); S_ = af.lv.m['S']
    spr[i_]['x'], spr[i_]['y'] = -300.0, 256.0; sec_ = af.lv.sector_at(-300.0, 256.0)
    spr[i_]['sec'] = next(j for j, s_ in enumerate(S_) if s_ is sec_)
print('compiling (about a minute)...', flush=True)
c = af.compile_vis(tex=True, control=True)
eng = af.engine(c)
lay = af.layout(c); npix = af.HT * af.W; pl = lay['player']
NEXT = dict(px='npx', py='npy', e='ne', ca='nca', sa='nsa', mvx='nmvx', mvy='nmvy', pz='npz', pvz='npvz', pfz='npfz',
            psf='npsf', psc='npsc', pth='npth')              # player input <- the final token's output
MOUT = ['nmawake', 'nmtic', 'nmx', 'nmy', 'nmca', 'nmsa']   # monsters: awake, walk cycle (their tokens), position, facing
OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')] + [next(iter(c.outputs[v])) for v in NEXT.values()] + \
     [next(iter(c.outputs[k])) for k in MOUT]
P = np.array([-416., 256.]); eye = af.lv.floor_under(*P) + ct.VIEW
x, _, _ = af.embed(c, P, eye, 0.0); x = x.cuda()
mrows = torch.nonzero(x[:, c.inputs['ismon']] > 0.5).flatten(); mtic = c.inputs['mtic']
drows = torch.arange(lay['mdec'], lay['mdec'] + len(mrows), device='cuda')   # (their decision tokens)
eng.plan(x, list(range(lay['pix'], lay['pix'] + npix)) + [lay['final']] + mrows.tolist() + drows.tolist(), OC)
mch = {k: c.inputs[k] for k in ('ax', 'bx', 'ay', 'by', 'cwx', 'cwy', 'mca', 'msa')}; mwk = c.inputs['mawake']
if os.environ.get('IMP'): x[mrows[0], mwk] = 1.0                 # the demo imp starts awake
eng.capture(x)                                              # replay each frame as GPU graphs (one per layer)
dirty = torch.cat([torch.tensor([pl], device='cuda'), mrows])
sidx = torch.tensor([c.inputs[k] for k in NEXT], device='cuda')
bnames = list(ct.button_inputs(0, 0, 0).keys()); bidx = torch.tensor([c.inputs[k] for k in bnames], device='cuda')

S = 4 if af.W <= 160 else 2; size = (af.W * S, int(af.HT * S * 1.2))   # window scale
pygame.init(); screen = pygame.display.set_mode(size); pygame.display.set_caption('p(Doom)')
pygame.event.set_grab(True); pygame.mouse.set_visible(False)
centre = (size[0] // 2, size[1] // 2); pygame.mouse.set_pos(centre)
running, t_last, nf, MAXF = True, time.time(), 0, int(os.environ.get('FRAMES', 0))   # FRAMES=n: quit after n (tests)
while running:
    nf += 1; running = not MAXF or nf < MAXF
    for ev in pygame.event.get():
        if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE): running = False
    k = pygame.key.get_pressed()
    fwd = int(k[pygame.K_w] or k[pygame.K_UP]) - int(k[pygame.K_s] or k[pygame.K_DOWN])
    side = int(k[pygame.K_d]) - int(k[pygame.K_a])
    turn = int(k[pygame.K_LEFT]) - int(k[pygame.K_RIGHT])
    # how far the mouse moved from the centre, then back to the centre (so turning never runs into the window edge)
    mouse = -(pygame.mouse.get_pos()[0] - centre[0]) * SENS  # right turns right (the angle goes down)
    if pygame.mouse.get_focused(): pygame.mouse.set_pos(centre)
    b = ct.button_inputs(fwd, side, turn, mouse)
    x[pl, bidx] = torch.tensor([b[n] for n in bnames], device='cuda', dtype=x.dtype)
    o = eng(x, OC, dirty=dirty)                               # only the player and monster rows change
    sc = BALL / o[:, 0]
    img = (o[lay['pix']:lay['pix'] + npix, 1:4] * sc[lay['pix']:lay['pix'] + npix, None]).reshape(af.HT, af.W, 3)
    nxt = o[lay['final'], 4:-6] * sc[lay['final']]
    nxt[-1] = torch.round(nxt[-1])                             # pth: a whole number of tics (as play_net)
    x[pl, sidx] = nxt.to(x.dtype)                              # the next state, copied back
    x[mrows, mtic] = torch.round(o[mrows, -5] * sc[mrows]).to(x.dtype)
    x[mrows, mwk] = torch.round(o[mrows, -6] * sc[mrows]).to(x.dtype)
    d = o[drows, -4:] * sc[drows, None]                        # each imp's next position and facing
    for k, v in (('ax', d[:, 0]), ('bx', d[:, 0]), ('ay', d[:, 1]), ('by', d[:, 1]), ('cwx', -d[:, 0]), ('cwy', -d[:, 1]),
                 ('mca', d[:, 2]), ('msa', d[:, 3])): x[mrows, mch[k]] = v.to(x.dtype)
    a = (torch.nan_to_num(img).clamp(0, 1) * 255).byte().cpu().numpy()
    surf = pygame.surfarray.make_surface(a.transpose(1, 0, 2))
    screen.blit(pygame.transform.scale(surf, size), (0, 0)); pygame.display.flip()
    t = time.time(); pygame.display.set_caption(f'p(Doom)  {1 / (t - t_last):.1f} fps'); t_last = t
pygame.quit()
if MAXF: print('imps at', [(round(float(a) * af.SC), round(float(b) * af.SC)) for a, b in zip(x[mrows, mch['ax']], x[mrows, mch['ay']])])
