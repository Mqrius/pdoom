"""Read play_live snapshots (Tab in the game): rebuild each exact frame and trace the marked pixels.
snap_trace.py [snapshot.npz ... | last | all] [+name ...]
For each mark: the colour shown, the fp32 engine's and the float64 engine's (the network's exact answer), and the
pixel's debug outputs (texture id, texture coordinates, ...; +name adds an output). Per snapshot: <snap>_trace.txt
(every debug output), <snap>_trace.png (a zoomed crop per mark: shown | fp32 | float64 | where they differ, then the
frame's fp32-vs-float64 difference map); a short summary is printed. All snapshots must share W, H, K and IMP.
F64=0: fp32 only (much faster at full res); the reference is then the frame as shown when the snapshot was taken
(after a fix: what changed). REAL=1: also real Doom (ViZDoom, exp/real_at.py) at the snapshot's pose rounded to
whole units and degrees (where Doom can put the player), and ours at exactly that pose: <snap>_real.png."""
import sys, os, glob, numpy as np, torch
args = [a for a in sys.argv[1:] if not a.startswith('+')]; extra = [a[1:] for a in sys.argv[1:] if a.startswith('+')]
snaps = sorted(glob.glob('exp/snaps/snap_2*.npz'))
paths = snaps[-1:] if not args or args == ['last'] else snaps if args == ['all'] else args
D = [dict(np.load(p, allow_pickle=False)) for p in paths]
d0 = D[0]
assert all(int(d['W']) == int(d0['W']) and int(d['H']) == int(d0['H']) and bool(d['imp']) == bool(d0['imp']) for d in D)
sys.argv = [sys.argv[0], str(int(d0['W'])), str(int(d0['H'])), os.environ.get('K', str(int(d0['K'])))]   # K=n: another list depth
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af
from compiler import B as BALL
from PIL import Image, ImageDraw
from progress import log
log(f'snap_trace: {len(paths)} snapshots at {int(d0["W"])}x{int(d0["H"])}')

QW, CM = "ertyuiopsdfgjkl;nERTYUIOPSDFGJKL:N", "fpgjluy;rstdneiokFPGJLUY:RSTDNEIOK"
colemak = lambda s: s.translate(str.maketrans(QW, CM))       # notes typed on Colemak arrive as QWERTY key positions
if bool(d0['imp']):                                         # as play_live: the demo imp moved to the start
    spr = af.tex_data()[3]; i_ = next(j for j, o in enumerate(spr) if 'mon' in o); S_ = af.lv.m['S']
    spr[i_]['x'], spr[i_]['y'] = -300.0, 256.0; sec_ = af.lv.sector_at(-300.0, 256.0)
    spr[i_]['sec'] = next(j for j, s_ in enumerate(S_) if s_ is sec_)
c = af.compile_vis(tex=True, control=True); lay = af.layout(c); npix = af.HT * af.W
P = np.array([-416., 256.]); x0, _, _ = af.embed(c, P, af.lv.floor_under(*P) + 41, 0.0)
def frame(d):
    x = x0.clone(); x[int(d['pl'])] = torch.as_tensor(d['prow']); x[torch.as_tensor(d['mrows'])] = torch.as_tensor(d['mvals'])
    return x
names = ['r', 'g', 'b'] + sorted(k for k in c.outputs if k.startswith('dbg_') and not k.startswith('dbg_m')) + extra
OC = [0] + [next(iter(c.outputs[k])) for k in names]
rows = list(range(lay['pix'], lay['pix'] + npix))
out = {}
CACHE = 'exp/snaps/_trace_cache.pt'                        # the frames, kept (the reporting can be rerun cheaply)
if os.path.exists(CACHE) and torch.load(CACHE)['paths'] == paths + extra: out = torch.load(CACHE)['out']
F64 = os.environ.get('F64', '1') != '0'
for dt in ((torch.float32, torch.float64) if F64 else (torch.float32,)) if not out else ():                   # what the game runs, and the exact reference (one at a time)
    xx = frame(D[0]).to('cuda', dt); out[dt] = []
    if dt == torch.float32: eng = af.planned(c, xx, rows, OC)    # (cached on disk)
    else: eng = af.engine(c, dt); eng.plan(xx, rows, OC)
    for i, d in enumerate(D):
        log(f'{dt}: frame {i + 1} of {len(D)}')
        xx.copy_(frame(d).to(dt)); o = eng(xx, OC)[lay['pix']:lay['pix'] + npix]
        out[dt].append((o[:, 1:] * (BALL / o[:, :1])).double().cpu().numpy().reshape(af.HT, af.W, -1))
    if dt == torch.float32 and os.environ.get('REAL'): eng32, x32 = eng, xx
    else: del eng, xx; torch.cuda.empty_cache()
if F64: torch.save(dict(paths=paths + extra, out=out), CACHE)
else:                                                       # the reference: the frame as shown (no debug values)
    out[torch.float64] = [np.concatenate([d['img'] / 255.0, np.full(o.shape[:2] + (o.shape[2] - 3,), np.nan)], -1)
                          for d, o in zip(D, out[torch.float32])]
img = lambda o: (np.nan_to_num(o[..., :3]).clip(0, 1) * 255).astype(np.uint8)
SHORT = ['dbg_tid', 'dbg_ut', 'dbg_vt', 'dbg_u']
log('writing reports')
for p, d, f32, f64 in zip(paths, D, out[torch.float32], out[torch.float64]):
    shown, marks, x = d['img'], [tuple(m) for m in d['marks']], frame(d)
    ch = {k: float(x[int(d['pl']), c.inputs[k]]) for k in ('px', 'py', 'ca', 'sa', 'e')}
    diff = np.abs(img(f32).astype(int) - img(f64).astype(int)).max(-1) > 1
    L = [f'{os.path.basename(p)}: note "{colemak(str(d["note"]))}" (typed "{d["note"]}")',
         f'at ({ch["px"] * af.SC:.2f}, {ch["py"] * af.SC:.2f}), eye {ch["e"] * af.SC:.2f}, facing '
         f'{np.degrees(np.arctan2(ch["sa"], ch["ca"])):.2f} deg; rebuilt vs shown: max diff '
         f'{np.abs(img(f32).astype(int) - shown.astype(int)).max()}/255; fp32 vs float64: {100 * diff.mean():.2f}% of pixels']
    full_txt = list(L)
    for i, (mx, my) in enumerate(marks):
        L.append(f'  mark {i + 1} ({mx},{my}): shown {shown[my, mx].tolist()} fp32 {img(f32)[my, mx].tolist()} float64 '
                 f'{img(f64)[my, mx].tolist()}  ' + '  '.join(f'{n[4:]} {f32[my, mx, names.index(n)]:.3f}/{f64[my, mx, names.index(n)]:.3f}'
                                                           for n in SHORT if n in names))
        full_txt.append(L[-1])
        for j, nm in enumerate(names[3:], 3):
            full_txt.append(f'     {nm:10s} fp32 {f32[my, mx, j]:14.6f}   float64 {f64[my, mx, j]:14.6f}'
                            + ('   <-- differs' if abs(f32[my, mx, j] - f64[my, mx, j]) > 1e-3 * max(1.0, abs(f64[my, mx, j])) else ''))
    print('\n'.join(L), flush=True)
    open(p[:-4] + '_trace.txt', 'w').write('\n'.join(full_txt) + '\n')
    # the sheet: per mark a zoomed crop (shown | fp32 | float64 | differs), then the whole frame's difference map
    Z, R = 12, 6; tiles = []; dm = np.repeat(diff[..., None], 3, -1).astype(np.uint8) * 255
    for i, (mx, my) in enumerate(marks):
        ys, xs = slice(max(0, my - R), my + R + 1), slice(max(0, mx - R), mx + R + 1)
        row = [np.kron(a_[ys, xs], np.ones((Z, Z, 1), np.uint8)) for a_ in (shown, img(f32), img(f64), dm)]
        tiles.append((np.concatenate([np.pad(r_, ((0, 0), (0, 4), (0, 0))) for r_ in row], 1), (mx - xs.start, my - ys.start)))
    zf = 3 if af.W <= 160 else 2
    full = np.kron(np.concatenate([shown, img(f32), dm], 1), np.ones((zf, zf, 1), np.uint8))   # shown | now | differs
    Wd = max([full.shape[1]] + [t[0].shape[1] for t in tiles])
    pad = lambda a_: np.pad(a_, ((0, 6), (0, Wd - a_.shape[1]), (0, 0)))
    im = Image.fromarray(np.concatenate([pad(t[0]) for t in tiles] + [pad(full)], 0)); dr = ImageDraw.Draw(im); y0 = 0
    for i, (t, (cx, cy)) in enumerate(tiles):
        for k in range(4):                                      # outline the marked pixel in each panel
            xa = k * (t.shape[1] // 4) + cx * Z; dr.rectangle([xa, y0 + cy * Z, xa + Z - 1, y0 + cy * Z + Z - 1], outline=(255, 0, 255))
        dr.text((2, y0 + 2), str(i + 1), fill=(255, 0, 255)); y0 += t.shape[0] + 6
    for i, (mx, my) in enumerate(marks):
        dr.rectangle([mx * zf - 3, y0 + my * zf - 3, mx * zf + zf + 2, y0 + my * zf + zf + 2], outline=(255, 0, 255))
    im.save(p[:-4] + '_trace.png')
if os.environ.get('REAL'):                                  # real Doom at the (rounded) pose, and ours at the same pose
    from real_at import real_frame
    for p, d in zip(paths, D):
        x = frame(d); pl = int(d['pl']); I_ = lambda k: c.inputs[k]
        a0 = np.degrees(np.arctan2(float(x[pl, I_('sa')]), float(x[pl, I_('ca')])))
        log(f'real Doom for {os.path.basename(p)}')
        real, (rx, ry, rz, ra) = real_frame(float(x[pl, I_('px')]) * af.SC, float(x[pl, I_('py')]) * af.SC, a0)
        for k, val in (('px', rx / af.SC), ('py', ry / af.SC), ('e', rz / af.SC), ('ca', np.cos(np.radians(ra))), ('sa', np.sin(np.radians(ra)))):
            x[pl, I_(k)] = val
        x32.copy_(x.to(torch.float32)); o = eng32(x32, OC)[lay['pix']:lay['pix'] + npix]
        ours = img((o[:, 1:] * (BALL / o[:, :1])).double().cpu().numpy().reshape(af.HT, af.W, -1))
        full = np.kron(np.concatenate([ours, np.zeros((af.HT, 4, 3), np.uint8), real], 1), np.ones((2, 2, 1), np.uint8))
        Z, R = 8, 12; crops = []
        for mx, my in [tuple(m) for m in d['marks']]:
            ys, xs = slice(max(0, my - R), my + R + 1), slice(max(0, mx - R), mx + R + 1)
            crops.append(np.concatenate([np.kron(ours[ys, xs], np.ones((Z, Z, 1), np.uint8)), np.zeros((Z * (ys.stop - ys.start), 8, 3), np.uint8),
                                         np.kron(real[ys, xs], np.ones((Z, Z, 1), np.uint8))], 1))
        rows_ = [full] + crops; Wd = max(r_.shape[1] for r_ in rows_)
        Image.fromarray(np.concatenate([np.pad(r_, ((0, 6), (0, Wd - r_.shape[1]), (0, 0))) for r_ in rows_], 0)).save(p[:-4] + '_real.png')
        print(f'{os.path.basename(p)}: real Doom at ({rx:.0f}, {ry:.0f}), eye {rz:.0f}, facing {ra:.1f} (snapshot {a0:.2f}) -> {p[:-4]}_real.png', flush=True)
print('-> exp/snaps/*_trace.png, *_trace.txt')
