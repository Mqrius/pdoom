"""Colour a visibility result: each wall its own hue, floors darker, ceilings lighter. Network | truth | differences."""
import sys, numpy as np
from PIL import Image
f = np.load(sys.argv[1]); out = sys.argv[2]
rng = np.random.default_rng(3); pal = rng.uniform(0.25, 1.0, (4096, 3))
def paint(i, p):
    c = pal[np.clip(i, 0, 4095)] * (i >= 0)[..., None]
    c = np.where((p == 1)[..., None], c * 0.45, c); c = np.where((p == 2)[..., None], 0.55 + c * 0.45, c)
    return c
a = paint(f['pid'], f['ppart']); b = paint(f['tid'], f['tpart'])
d = ((f['pid'] != f['tid']) | (f['ppart'] != f['tpart']))[..., None] * np.array([1.0, 0.2, 0.2])
img = np.concatenate([a, np.ones((a.shape[0], 2, 3)), b, np.ones((a.shape[0], 2, 3)), d], 1)
Image.fromarray((img * 255).astype('uint8')).resize((img.shape[1] * 3, int(img.shape[0] * 3 * 1.2)), 0).save(out)
