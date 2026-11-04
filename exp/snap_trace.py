"""Read a play_live snapshot (Tab in the game): rebuild that exact frame and trace the marked pixels.
snap_trace.py [snapshot.npz | last] [names...]
For each mark: the colour shown, the fp32 engine's and the float64 engine's (the network's exact answer), and the
pixel's debug outputs (texture id, texture coordinates, ...; extra output names can be given). Writes <snap>_trace.png:
a zoomed crop around each mark (shown | fp32 | float64 | where they differ), and the whole frame's fp32-vs-float64
difference map."""
import sys, os, glob, numpy as np, torch
path = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] != 'last' else sorted(glob.glob('exp/snaps/*.npz'))[-1]
extra = sys.argv[2:]
d = np.load(path, allow_pickle=False)
sys.argv = [sys.argv[0], str(int(d['W'])), str(int(d['H'])), str(int(d['K']))]
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import attn_full as af
from compiler import B as BALL
from PIL import Image, ImageDraw

if bool(d['imp']):                                          # as play_live: the demo imp moved to the start
    spr = af.tex_data()[3]; i_ = next(j for j, o in enumerate(spr) if 'mon' in o); S_ = af.lv.m['S']
    spr[i_]['x'], spr[i_]['y'] = -300.0, 256.0; sec_ = af.lv.sector_at(-300.0, 256.0)
    spr[i_]['sec'] = next(j for j, s_ in enumerate(S_) if s_ is sec_)
c = af.compile_vis(tex=True, control=True); lay = af.layout(c); npix = af.HT * af.W
P = np.array([-416., 256.]); x, _, _ = af.embed(c, P, af.lv.floor_under(*P) + 41, 0.0)
x[int(d['pl'])] = torch.as_tensor(d['prow']); x[torch.as_tensor(d['mrows'])] = torch.as_tensor(d['mvals'])
marks = [tuple(m) for m in d['marks']]
names = ['r', 'g', 'b'] + sorted(k for k in c.outputs if k.startswith('dbg_') and not k.startswith('dbg_m')) + extra
OC = [0] + [next(iter(c.outputs[k])) for k in names]
rows = list(range(lay['pix'], lay['pix'] + npix))
out = {}
for dt in (torch.float32, torch.float64):                   # what the game runs, and the exact reference
    eng = af.engine(c, dt); xx = x.to('cuda', dt); eng.plan(xx, rows, OC)
    o = eng(xx, OC)[lay['pix']:lay['pix'] + npix]; o = (o[:, 1:] * (BALL / o[:, :1])).double().cpu().numpy()
    out[dt] = o.reshape(af.HT, af.W, -1); del eng, xx; torch.cuda.empty_cache()
f32, f64 = out[torch.float32], out[torch.float64]
img = lambda o: (np.nan_to_num(o[..., :3]).clip(0, 1) * 255).astype(np.uint8)
shown = d['img']
ch = {k: float(x[int(d['pl']), c.inputs[k]]) for k in ('px', 'py', 'ca', 'sa', 'e')}
print(f'{os.path.basename(path)}: note "{d["note"]}", at ({ch["px"] * af.SC:.2f}, {ch["py"] * af.SC:.2f}), eye '
      f'{ch["e"] * af.SC:.2f}, facing {np.degrees(np.arctan2(ch["sa"], ch["ca"])):.2f} deg')
rebuilt = np.abs(img(f32).astype(int) - shown.astype(int)).max()
diff = np.abs(img(f32).astype(int) - img(f64).astype(int)).max(-1) > 1
print(f'rebuilt frame vs shown: max diff {rebuilt}/255; fp32 vs float64: {diff.sum()} pixels differ ({100 * diff.mean():.2f}%)')
for i, (mx, my) in enumerate(marks):
    print(f'mark {i + 1} at column {mx}, row {my}:')
    print('   shown', shown[my, mx].tolist(), ' fp32', img(f32)[my, mx].tolist(), ' float64', img(f64)[my, mx].tolist())
    for j, nm in enumerate(names[3:], 3):
        print(f'   {nm:10s} fp32 {f32[my, mx, j]:14.6f}   float64 {f64[my, mx, j]:14.6f}'
              + ('   <-- differs' if abs(f32[my, mx, j] - f64[my, mx, j]) > 1e-3 * max(1.0, abs(f64[my, mx, j])) else ''))
# the sheet: per mark a zoomed crop (shown | fp32 | float64 | differs), then the whole frame's difference map
Z, R = 12, 6
tiles = []
for i, (mx, my) in enumerate(marks):
    ys, xs = slice(max(0, my - R), my + R + 1), slice(max(0, mx - R), mx + R + 1)
    dm = np.repeat(diff[..., None], 3, -1).astype(np.uint8) * 255
    row = [np.kron(a_[ys, xs], np.ones((Z, Z, 1), np.uint8)) for a_ in (shown, img(f32), img(f64), dm)]
    row = np.concatenate([np.pad(r_, ((0, 0), (0, 4), (0, 0))) for r_ in row], 1)
    tiles.append((row, (mx - xs.start, my - ys.start)))
full = np.concatenate([shown, np.repeat(diff[..., None], 3, -1).astype(np.uint8) * 255], 1)
full = np.kron(full, np.ones((3, 3, 1), np.uint8))
Wd = max([full.shape[1]] + [t[0].shape[1] for t in tiles])
pad = lambda a_: np.pad(a_, ((0, 6), (0, Wd - a_.shape[1]), (0, 0)))
sheet = np.concatenate([pad(t[0]) for t in tiles] + [pad(full)], 0)
im = Image.fromarray(sheet); dr = ImageDraw.Draw(im); y0 = 0
for i, (t, (cx, cy)) in enumerate(tiles):
    for k in range(4):                                          # outline the marked pixel in each panel
        x0 = k * (t.shape[1] // 4) + cx * Z; dr.rectangle([x0, y0 + cy * Z, x0 + Z - 1, y0 + cy * Z + Z - 1], outline=(255, 0, 255))
    dr.text((2, y0 + 2), str(i + 1), fill=(255, 0, 255)); y0 += t.shape[0] + 6
for mx, my in marks: dr.rectangle([mx * 3 - 3, y0 + my * 3 - 3, mx * 3 + 5, y0 + my * 3 + 5], outline=(255, 0, 255))
im.save(path[:-4] + '_trace.png'); print('->', path[:-4] + '_trace.png')
