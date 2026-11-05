"""Rebuild frames from a play_live recording (exp/playrec.py): replay.py REC [t0 [t1 [step]]]
REC: exp/recs/rec_*.npz (or 'last': the newest). Runs tics t0..t1 (default: t0 alone) from the recorded inputs, saves
the pictures (exp/replay_<t0>.png for one tic; else a contact sheet of every step-th tic, numbered), and checks the
recording against the network: after each tic the host's copy-back must give the next tic's recorded state (the
buttons come from the recording). A mismatch means the run was not what this code computes now (an older recording, or
non-determinism)."""
import os, sys, glob, ast, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
path = sys.argv[1]
if path == 'last': path = max(glob.glob(os.path.join('exp', 'recs', 'rec_*.npz')), key=os.path.getmtime)
rec = dict(np.load(path)); meta = ast.literal_eval(str(rec['meta']))
t0 = int(sys.argv[2]) if len(sys.argv) > 2 else 0; t1 = int(sys.argv[3]) if len(sys.argv) > 3 else t0
step = int(sys.argv[4]) if len(sys.argv) > 4 else max(1, (t1 - t0 + 1) // 12)
NT = len(rec['P']); t1 = min(t1, NT - 1)
sys.argv = [sys.argv[0], str(meta['W']), str(meta['H']), str(meta['K'])]
import attn_full as af, control as ct, playrec
from compiler import B as BALL
from PIL import Image, ImageDraw
if meta.get('imp'): playrec.demo_imp()
c = af.compile_vis(tex=True, control=True)
lay = af.layout(c); npix = af.HT * af.W; pl = lay['player']
P = np.array([-416., 256.]); x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + ct.VIEW, 0.0); x = x.cuda()
mrows = torch.nonzero(x[:, c.inputs['ismon']] > 0.5).flatten()
fb = af.Feedback(c, x, 4)
OC = [0] + [next(iter(c.outputs[k])) for k in ('r', 'g', 'b')] + fb.OC
eng = af.planned(c, x, [(list(range(lay['pix'], lay['pix'] + npix)), OC[:4])] + fb.plan_outs())   # as play_live plans
print(f'{path}: {NT} tics, marks {rec["marks"].tolist()}; replaying {t0}..{t1}', flush=True)
names = (list(map(str, rec['pnames'])), list(map(str, rec['mnames'])))
skip = {'bfw', 'bbk', 'bsr', 'bsl', 'btl', 'btr', 'bmc', 'bms', 'bfire'}   # the player's buttons: inputs, not state
imgs, worst = [], (0.0, None)
for t in range(t0, t1 + 1):
    playrec.restore(c, x, rec, t, pl, mrows)
    o = eng(x, OC); o = o * (BALL / o[:, :1])
    a = (torch.nan_to_num(o[lay['pix']:lay['pix'] + npix, 1:4]).clamp(0, 1) * 255).byte().cpu().numpy().reshape(af.HT, af.W, 3)
    if (t - t0) % step == 0 or t0 == t1: imgs.append((t, a))
    if t + 1 < NT:                                             # the copy-back against the next recorded tic
        fb.apply(x, o)
        for j, n_ in enumerate(names[0]):
            if n_ in skip: continue
            d = abs(float(x[pl, c.inputs[n_]]) - float(rec['P'][t + 1][j]))
            if d > worst[0]: worst = (d, (t, 'player', n_))
        for j, n_ in enumerate(names[1]):
            d = float((x[mrows, c.inputs[n_]].float().cpu() - torch.as_tensor(rec['M'][t + 1][:, j])).abs().max())
            if d > worst[0]: worst = (d, (t, 'movers', n_))
lines = open(path.replace(os.path.join('exp', 'recs', 'rec_'), os.path.join('logs', 'play_')).replace('.npz', '.log')).read().splitlines() \
    if os.path.exists(path.replace(os.path.join('exp', 'recs', 'rec_'), os.path.join('logs', 'play_')).replace('.npz', '.log')) else []
for ln in lines:
    if ln.startswith('tic') and t0 <= int(ln.split()[1]) <= t1 and (t0 == t1 or (int(ln.split()[1]) - t0) % step == 0): print(ln)
print('recording vs this code:', 'matches' if worst[0] < 1e-3 else f'differs, worst {worst[0]:.4g} at {worst[1]}')
sc = 2 if af.W <= 160 else 1
if len(imgs) == 1:
    out = f'exp/replay_{t0}.png'
    Image.fromarray(imgs[0][1]).resize((af.W * 2 * sc, int(af.HT * 2 * sc * 1.2)), 0).save(out)
else:
    cols = min(4, len(imgs)); rows_ = (len(imgs) + cols - 1) // cols; w, h = af.W * sc, int(af.HT * sc * 1.2)
    sheet = Image.new('RGB', (cols * (w + 4), rows_ * (h + 4)), 'white'); dr = ImageDraw.Draw(sheet)
    for j, (t, a) in enumerate(imgs):
        X, Y = (j % cols) * (w + 4), (j // cols) * (h + 4)
        sheet.paste(Image.fromarray(a).resize((w, h), 0), (X, Y)); dr.text((X + 3, Y + 2), str(t), fill=(255, 255, 0))
    out = f'exp/replay_{t0}_{t1}.png'; sheet.save(out)
print('->', out)
