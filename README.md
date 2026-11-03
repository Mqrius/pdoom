# Doom-like frames from Qwen3.5 weights

Python 3.13, torch, transformers>=5.22, numba, numpy, pillow. Put freedoom1.wad (Freedoom 0.13.0) at the path set in the scripts.

- `stock_full.py 40 80 50`  crop through an unmodified Qwen3_5TextModel; needs about 4 GB; compares with the fast path
- `jt2.py 320 200 -416 256 41 0 out.png`  one full-level frame on the fast path
- `play.py 160 100 play.gif`  scripted walk; the next camera comes from the output vector

`compiler.py` units and channels; `scene.py` visibility and movement; `shade.py` depth, textures, sprites, overlays;
`stock.py` pours weights into the stock class; `jit.py` CPU executor that skips provably constant units.

GPU port: start with `Circuit.run_sparse` in torch, or port `jit.py`'s `frame_tiles` to a compute kernel.
Not implemented: monster AI or animation, doors and lifts, damage, sound, sprite rotations, sky texture.
