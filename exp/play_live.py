"""Play the network live: WASD to move and strafe, the mouse (or the arrow keys) to turn, Esc to quit.
play_live.py [W H K] [imp] [mute] [qwen]   (default 160 100 24; imp: an imp stands in front of the start, awake; mute: no
sound; qwen: Qwen comments beside the game, exp/commentator.py; MAP=E1Mn: another level, see NOTES)
With qwen: Enter: say something to it (Enter sends, Esc cancels; or type a line in the terminal), [ quieter, ] chattier,
its knobs and prompt in exp/qwen.toml (edit it while playing).
Space or E: use (doors, lift switches). Left mouse button or Ctrl: fire (the pistol; the bullet hits what the centre pixel shows).
F2: mark this moment in the play log (no freezing). Every tic is recorded (exp/playrec.py: exp/recs/, logs/play_*.log;
exp/replay.py rebuilds any frame). Tab: inspect. The game freezes and the mouse is free: left-click marks pixels (right-click: undo), typing adds a
note, Enter saves a snapshot (exp/snaps/: the picture with the marks, the note, and the input rows that rebuild this
exact frame; exp/snap_trace.py reads it), Tab or Esc goes back to the game.
Each frame is one Doom tic: the host writes the keys and the mouse's turn into the player token, runs the network,
shows its pixels, and copies the final token's next-state outputs back into the player token (it computes no game
logic; it plays the sound ids the network outputs: exp/sound.py).
At ~3 frames a second the game runs at about a tenth of Doom's 35 tics a second: slow motion, every tic exact."""
import os, sys, time, threading, traceback


def hard_exit(code=0):
    """End this process now, with TerminateProcess: os._exit runs the DLLs' detach code, where the process can hang (a
    level change left the old game stuck exiting, 19 GB of GPU allocations still held, and the next level crawled at
    1 fps beside it: 2026-11-08). The OS and the driver reclaim everything anyway."""
    import ctypes
    from ctypes import wintypes
    try: sys.stdout.flush(); sys.stderr.flush()
    except (OSError, ValueError): pass
    ctypes.windll.kernel32.TerminateProcess(wintypes.HANDLE(-1), code)   # (-1: this process)
    os._exit(code)                                                       # (not reached)


def _die(tp, v, tb):                                            # (a crash, even while compiling: report it and go)
    traceback.print_exception(tp, v, tb); hard_exit(1)


sys.excepthook = _die


def exit_deadline(secs=30.0):                                   # (whatever hangs while leaving: out after this long)
    t_ = threading.Timer(secs, hard_exit); t_.daemon = True; t_.start()


import numpy as np, torch, pygame
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
IMP = 'imp' in sys.argv[1:]; MUTE = 'mute' in sys.argv[1:]; QWEN = 'qwen' in sys.argv[1:]
ARGV = list(sys.argv); nums = [a for a in sys.argv[1:] if a not in ('imp', 'mute', 'qwen')]
W_, H_, K_ = (nums[:3] if len(nums) > 2 else ['160', '100', '24'])
sys.argv = [sys.argv[0], W_, H_, K_]
import attn_full as af, control as ct
from engine import Engine
from compiler import B as BALL
from progress import log

SENS = 0.004                                                # radians of turn per pixel of mouse movement
import playrec
if IMP: playrec.demo_imp()                                  # an imp stands in front of the start
log(f'play_live {af.W}x{af.HT}: compiling, building, planning (about a minute; seconds when cached in .cache/)')
c = af.compile_vis(tex=True, control=True)
lay = af.layout(c); npix = af.HT * af.W; pl = lay['player']
st1 = next(t for t in af.mp['T'] if int(t[3]) == 1)          # player 1's start (MAP=E1Mn picks the level)
P = np.array([float(st1[0]), float(st1[1])]); eye = af.lv.floor_under(*P) + ct.VIEW
log('embedding the start frame'); x, _, _ = af.embed(c, P, eye, np.radians(float(st1[2]))); x = x.cuda()
# ---- levels: the tally's end goes to the next map (G_WorldDone); the player keeps health, armour, ammo, weapons and
# the ready weapon (G_PlayerFinishLevel drops keys and power-ups), which comes up from the bottom (P_SetupPsprites).
# A new map is a new network: this process ends and starts again with MAP set (the old one's GPU memory goes with it)
NEXT = dict(E1M1='E1M2', E1M2='E1M3', E1M3='E1M4', E1M9='E1M4', E1M4='E1M5', E1M5='E1M6', E1M6='E1M7', E1M7='E1M8', E1M8='E1M1')
TOO_BIG = {'E1M6', 'E1M7'}                                  # (need the visible-wall slots: NOTES, 'Other levels')
CARRY = ['hp', 'ap', 'at', 'am', 'sh', 'rk', 'ce', 'wsg', 'wcs', 'wpn']
CARRY_FILE = os.path.join('.cache', 'carry.json')
FRESH = {k: float(x[pl, c.inputs[k]]) for k in CARRY + ['wst', 'wtics', 'wdy'] if k in c.inputs}   # (a death: a pistol start)
if os.environ.get('PDOOM_CARRY') == '1' and os.path.isfile(CARRY_FILE):
    import json, thinker as th_
    cr = json.load(open(CARRY_FILE))
    for k, v in cr.items():
        if k in c.inputs: x[pl, c.inputs[k]] = float(v)
    w_ = int(round(cr.get('wpn', 1)))                       # the ready weapon, raised from the bottom
    x[pl, c.inputs['wst']], x[pl, c.inputs['wtics']], x[pl, c.inputs['wdy']] = th_.SID[th_.WEAPONS[w_]['up']], 1.0, 96.0
    log(f'{af.MAP}: carried over {cr}')

def next_level(secret):
    import json
    nxt = 'E1M9' if (secret and af.MAP == 'E1M3') else NEXT.get(af.MAP, 'E1M1')
    while nxt in TOO_BIG: log(f'{nxt} does not fit the GPU yet: skipped'); nxt = NEXT[nxt]
    carry = {k: float(x[pl, c.inputs[k]]) for k in CARRY if k in c.inputs}
    fresh = af.MAP == 'E1M8'                                # (the episode's end: a new game)
    os.makedirs('.cache', exist_ok=True); json.dump({} if fresh else carry, open(CARRY_FILE, 'w'))
    log(f'{af.MAP} done: next {nxt} (compiling and planning it the first time takes minutes; then seconds)')
    exit_deadline()
    if com is not None: com.stop()
    if rec is not None: rec.close()
    env = dict(os.environ, MAP=nxt, PDOOM_CARRY='1'); env.pop('NEXT_AT', None)
    import subprocess; subprocess.Popen([sys.executable] + ARGV, env=env); hard_exit()
mrows = torch.nonzero(x[:, c.inputs['ismon']] > 0.5).flatten(); mst, mtics = c.inputs['mst'], c.inputs['mtics']
fb = af.Feedback(c, x, 4)                                   # what the host copies back each tic (af.FEED)
OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')] + fb.OC
import sound
snd = sound.Sound(c, lay, x) if not MUTE else None          # Doom's sounds: the ids the network outputs, played
SC0 = len(OC); OC = OC + (snd.OC if snd else [])
# each planned row computes only what is read from it: pixels their colour, the game's tokens their state
eng = af.planned(c, x, [(list(range(lay['pix'], lay['pix'] + npix)), OC[:4])] + fb.plan_outs() + (snd.plan_outs() if snd else []))
mch = {k: c.inputs[k] for k in ('ax', 'bx', 'ay', 'by', 'cwx', 'cwy', 'mca', 'msa')}
import thinker as th
if IMP: x[mrows[0], mst], x[mrows[0], mtics] = th.SID['TROO_RUN1'], 0.0   # the demo imp starts awake (enters its walk)
eng.capture(x)                                              # replay each frame as GPU graphs (one per layer)
dirty = torch.unique(torch.cat([torch.tensor([pl], device='cuda'), mrows, fb.dirty.cuda()]))   # (+ sectors, pickups: doors, lifts, items taken)
bnames = list(ct.button_inputs(0, 0, 0).keys()); bidx = torch.tensor([c.inputs[k] for k in bnames], device='cuda')
bfire = c.inputs['bfire']; buse = c.inputs.get('buse')

log('opening the window'); S = 4 if af.W <= 160 else 2; size = (af.W * S, int(af.HT * S * 1.2))   # window scale
PANEL = 420 if QWEN else 0                                  # Qwen's words, beside the game
pygame.init(); screen = pygame.display.set_mode((size[0] + PANEL, size[1])); pygame.display.set_caption('p(Doom)')
if not int(os.environ.get('FRAMES', 0)): pygame.event.set_grab(True); pygame.mouse.set_visible(False)   # (FRAMES: a test, no grab)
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


rec = playrec.Recorder(c, x, pl, mrows, dict(imp=IMP)) if os.environ.get('REC', '1') != '0' else None
com = None
if QWEN:                                                    # Qwen, in its own thread (it loads while the game runs)
    import threading, commentator as cm
    QCFG = os.path.join('exp', 'qwen.toml')
    feed = []; feed_lock = threading.Lock()                 # what the panel shows: (kind, text)
    def on_text(kind, t):
        with feed_lock: feed.append((kind, t))
        if kind == 'tok': sys.stdout.write(t); sys.stdout.flush()
        elif kind == 'end': sys.stdout.write('\n'); sys.stdout.flush()
        elif kind == 'retract': sys.stdout.write(' [dropped: a repeat]\n'); sys.stdout.flush()
        elif kind in ('you', 'info'): print(f'[{"you" if kind == "you" else "qwen"}] {t}', flush=True)
    facts = cm.Facts(c, x, pl, mrows, cm.load_cfg(QCFG).get('names', {}))
    qlog = (rec.logpath.replace('play_', 'qwen_') if rec is not None else os.path.join('logs', time.strftime('qwen_%Y%m%d_%H%M%S.log')))
    def story_ready(com_):                                  # (story style, once Qwen is loaded: the level in words)
        import areas as ar, story as sty
        R = ar.areas(af.mp, af.ml, af.lv); names = sty.area_names(com_.brain, R['areas'], af.MAP, log)
        facts.tracker = sty.Tracker(R['sector_area'], names)
        com_.brief = sty.level_brief(R['areas'], names, af.MAP)
        com_.story_src = lambda: (facts.tracker.log, facts.profile())
        com_.scene_src = lambda new, old: facts.scene(new, old)
    com = cm.Commentator(QCFG, on_text, qlog, log=log, on_ready=story_ready)
    if os.environ.get('PROMPTVIEW', '0' if os.environ.get('FRAMES') else '1') == '1':   # (the whole prompt, live: a window)
        import subprocess as _sp
        _sp.Popen([sys.executable, os.path.join('exp', 'prompt_view.py'), com.promptf.name, str(os.getpid())])
    def stdin_lines():                                      # (a line typed in the terminal goes to it too)
        try:
            for ln in sys.stdin:
                if ln.strip(): com.say(ln.strip())
        except (OSError, ValueError): pass
    threading.Thread(target=stdin_lines, daemon=True).start()
    pfont = pygame.font.SysFont('consolas', 15); typing = None
    class _NoKeys:                                          # (any key, by keycode: not pressed)
        def __getitem__(s, i): return False
    NOKEYS = _NoKeys()
    panel_lines = ['']                                      # the panel's text: a pass is a line break (runs: one)

    def panel_feed():
        with feed_lock: items = list(feed); feed.clear()
        for kind, t in items:
            if kind == 'tok': panel_lines[-1] += t
            elif kind == 'end': panel_lines.append('')
            elif kind == 'retract': panel_lines[-1] = ''
            elif kind == 'pass':
                if panel_lines[-1] != '' or (len(panel_lines) > 1 and panel_lines[-2] != ''): panel_lines.append('')
            elif kind == 'you': panel_lines[-1:] = ([panel_lines[-1]] if panel_lines[-1] else []) + ['> ' + t, '']
            elif kind == 'info': panel_lines[-1:] = ([panel_lines[-1]] if panel_lines[-1] else []) + ['(' + t + ')', '']
        del panel_lines[:-200]

    def draw_panel():
        r = pygame.Rect(size[0], 0, PANEL, size[1]); screen.fill((12, 12, 12), r)
        rows = []
        for ln in (r_ for l_ in panel_lines for r_ in l_.split('\n')):   # wrapped to the panel (a newline: a row, not a
            col = (120, 200, 255) if ln.startswith('> ') else (130, 130, 130) if ln.startswith('(') else (255, 190, 90)
            cur = ''
            for w_ in ln.split(' '):
                if cur and pfont.size(cur + ' ' + w_)[0] > PANEL - 16: rows.append((cur, col)); cur = w_   # taller one)
                else: cur = (cur + ' ' + w_) if cur else w_
            rows.append((cur, col))
        foot = [(f'> {typing}_', (120, 200, 255))] if typing is not None else \
               [(f'Enter: talk  [ quieter  ] chattier  bias {com.cfg.get("pass_bias", 0) + com.bias_adj:+.1f}', (90, 90, 90))]
        if not com.ready: foot = [(f"({com.cfg.get('name', 'Qwen')} is loading...)", (90, 90, 90))] + foot
        nrow = (size[1] - 8) // 18 - len(foot) - 1
        for i, (t, col) in enumerate(rows[-nrow:] + [('', (0, 0, 0))] + foot):
            screen.blit(pfont.render(t, True, col), (size[0] + 8, 4 + 18 * i))
a = None
running, t_last, nf, MAXF = True, time.time(), 0, int(os.environ.get('FRAMES', 0))   # FRAMES=n: quit after n (tests)
paused = False; prof = []; nreal = 0
# a watchdog: no frame for 10 s while not paused -> every thread's Python stack to logs/hang_<time>.txt (once). A run
# with Qwen beside the game stalled mid-game once (2026-11-07) and did not repeat: this catches the next one.
import threading as _th, faulthandler as _fh
_wd = dict(t=time.time(), done=False)
def _watch():
    while True:
        time.sleep(1.0)
        if not _wd['done'] and not paused and time.time() - _wd['t'] > 10.0:
            path = os.path.join('logs', time.strftime('hang_%Y%m%d_%H%M%S.txt'))
            with open(path, 'w') as f_: _fh.dump_traceback(file=f_, all_threads=True)
            log(f'watchdog: no frame for 10 s, the threads\' stacks -> {path}'); _wd['done'] = True
_th.Thread(target=_watch, daemon=True).start()
def qwen_load():
    """Qwen loads with the game paused: its loading (transformers' reader threads, 19 GB from disk) starved the
    game's thread for 10+ s mid-game. At frame 10 of real play (10 bare frames left the game at 6.8 GB of its 10.2:
    the loop's own buffers come later), so its size is chosen by what the game really holds; the window stays live."""
    global running, t_last
    log('pausing the game while Qwen loads'); torch.cuda.synchronize(); com.start(); t_w = time.time()
    pygame.display.set_caption('p(Doom)  (Qvetch is loading...)')
    while not com.ready and com.thread.is_alive() and time.time() - t_w < 300:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT: running = False
        panel_feed(); draw_panel(); pygame.display.flip(); time.sleep(0.05); _wd['t'] = time.time()
    log(f'Qwen ready after {time.time() - t_w:.0f} s'); t_last = time.time(); _wd['t'] = time.time()
    pygame.event.clear(); pygame.mouse.set_pos(centre)
while running:
    nf += 1; running = not MAXF or nf < MAXF
    for ev in pygame.event.get():
        if com is not None and typing is not None:             # talking to Qwen: the keys are text, the game goes on
            if ev.type == pygame.TEXTINPUT: typing += ev.text
            elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_BACKSPACE: typing = typing[:-1]
            elif ev.type == pygame.KEYDOWN and ev.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                if typing.strip(): com.say(typing.strip())
                typing = None
            elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE: typing = None
            elif ev.type == pygame.QUIT: running = False
            continue
        if com is not None and ev.type == pygame.KEYDOWN:
            if ev.key in (pygame.K_RETURN, pygame.K_KP_ENTER): typing = ''; continue
            if ev.key == pygame.K_LEFTBRACKET: com.nudge(+0.5)
            if ev.key == pygame.K_RIGHTBRACKET: com.nudge(-0.5)
        if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE): running = False
        if ev.type == pygame.KEYDOWN and ev.key == pygame.K_F2 and rec is not None:
            rec.mark(); log(f'mark at tic {len(rec.P) - 1}')
        if ev.type == pygame.KEYDOWN and ev.key == pygame.K_TAB and a is not None:
            running = inspect(a) and running; t_last = time.time()
    if not pygame.key.get_focused() and not MAXF:              # no focus: the game pauses (no tics)
        paused = True; pygame.time.wait(50); t_last = time.time(); continue
    if paused:                                                 # back: from the centre, so the mouse does not jump the view
        paused = False; pygame.mouse.set_pos(centre); pygame.event.clear(); t_last = time.time(); continue
    k = pygame.key.get_pressed()
    if com is not None and typing is not None: k = NOKEYS               # (typing: no keys for the game)
    fwd = int(k[pygame.K_w] or k[pygame.K_UP]) - int(k[pygame.K_s] or k[pygame.K_DOWN])
    side = int(k[pygame.K_d]) - int(k[pygame.K_a])
    turn = int(k[pygame.K_LEFT]) - int(k[pygame.K_RIGHT])
    # how far the mouse moved from the centre, then back to the centre (so turning never runs into the window edge)
    mouse = -(pygame.mouse.get_pos()[0] - centre[0]) * SENS  # right turns right (the angle goes down)
    if pygame.mouse.get_focused(): pygame.mouse.set_pos(centre)
    b = ct.button_inputs(fwd, side, turn, mouse)
    x[pl, bidx] = torch.tensor([b[n] for n in bnames], device='cuda', dtype=x.dtype)
    x[pl, bfire] = float((pygame.mouse.get_pressed()[0] and not (com and typing is not None)) or k[pygame.K_LCTRL] or k[pygame.K_RCTRL])   # fire
    if buse is not None: x[pl, buse] = float(k[pygame.K_SPACE] or k[pygame.K_e])               # use: doors, switches
    for n_, key_ in (('bw1', pygame.K_1), ('bw2', pygame.K_2), ('bw3', pygame.K_3)):        # weapons: 1 fist / chainsaw,
        if n_ in c.inputs: x[pl, c.inputs[n_]] = float(k[key_])                              # 2 pistol, 3 shotgun
    shown = (x[pl].clone(), x[mrows].clone())                  # this frame's inputs (for a snapshot of it)
    if rec is not None: rec.tic(x)
    sync = torch.cuda.current_stream().synchronize; sync(); tp = [time.perf_counter()]   # (this stream only: Qwen has its own)
    o = eng(x, OC, dirty=dirty)                               # only the rows the host writes change
    sync(); tp.append(time.perf_counter())
    sc = BALL / o[:, 0]
    img = (o[lay['pix']:lay['pix'] + npix, 1:4] * sc[lay['pix']:lay['pix'] + npix, None]).reshape(af.HT, af.W, 3)
    oc = o * sc[:, None]
    if fb.rb is not None and float(oc[fb.rb, fb.col['nreborn']]) > 0.5 and float(x[pl, c.inputs['wis']]) > 0.5:
        next_level(float(x[pl, c.inputs['xsec']]) > 0.5)     # (the tally's end: the next level)
    n_snd = len(snd.log) if snd else 0
    if snd: snd.tic(oc, SC0, x)
    if fb.apply(x, oc):                                       # the next state (player, gun, face, movers), copied back
        for k, v in FRESH.items(): x[pl, c.inputs[k]] = v      # (died: the level again from a pistol start, as Doom)
    sync(); tp.append(time.perf_counter())
    if com is not None:                                       # the game as words for Qwen (phase 0: the host writes them)
        facts.update(x, [n_ for _, n_ in snd.log[n_snd:]] if snd else ()); com.look_at(*facts.dashboard(), facts.ver)
    a = (torch.nan_to_num(img).clamp(0, 1) * 255).byte().cpu().numpy()
    tp.append(time.perf_counter())
    surf = pygame.surfarray.make_surface(a.transpose(1, 0, 2))
    screen.blit(pygame.transform.scale(surf, size), (0, 0))
    if com is not None: panel_feed(); draw_panel()
    pygame.display.flip()
    tp.append(time.perf_counter()); prof.append(np.diff(tp)); _wd['t'] = time.time()
    nreal += 1                                                # (real frames: loop steps also pass while unfocused,
    if com is not None and nreal == 10: qwen_load()           # paused, and E1M2 measured 9.6 GB of its 14 that way)
    if nreal == int(os.environ.get('NEXT_AT', 0)): next_level(False)   # (a test: leave for the next level at this frame)
    if len(prof) == 30:                                        # where a frame's time goes (ms), every 30 frames
        pm = 1000 * np.mean(prof, 0); prof = []
        log(f'frame: network {pm[0]:.1f} ms, copy-back {pm[1]:.1f}, picture to CPU {pm[2]:.1f}, window {pm[3]:.1f}')
    t = time.time(); pygame.display.set_caption(f'p(Doom)  {1 / max(t - t_last, 1e-3):.1f} fps'); t_last = t
exit_deadline()                                                 # (no pygame.quit: ending the process closes the window)
if com is not None: com.stop()
if rec is not None: rec.close()
if MAXF: print('DONE'); print('imps at', [(round(float(a) * af.SC), round(float(b) * af.SC)) for a, b in zip(x[mrows, mch['ax']], x[mrows, mch['ay']])])

hard_exit()
