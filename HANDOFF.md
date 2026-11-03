# Handoff: Doom-like rendering from Qwen3.5 weights

Goal: a Doom-like game that looks and feels essentially like Doom at 35 fps, computed by a checkpoint with the
`Qwen3_5` architecture. It does not need to be 1:1 with Doom. The owner has an AMD 7900 XT (20 GB VRAM) and 64 GB RAM.

**First task: port the frame loop to that GPU and measure a real frame rate. Do this before adding gameplay.**

## Background links
- Qwenputer, a RISC-V CPU compiled into Qwen3.5: https://github.com/divagr18/qwenputer
- nesformer, a 6502 in stock Qwen3.5, with a zero-skipping forward pass: https://github.com/dbreunig/nesformer
- qwenputer-doom, the raycaster on E1M1's floor plan: https://github.com/mapestree/qwenputer-doom
- Weight-Space Programming: https://rikiyat.github.io/blog/weight-space-programming/
- Hand-written weights on toy tasks: https://csinva.io/weight-space-programming-autoresearch/analyze/toy_examples/report.html
- bitter-lesson, a skill for correcting stale priors: https://github.com/3xC1ibR/bitter-lesson
- LessWrong five minute timers: https://www.lesswrong.com/w/five-minute-timers
- LessWrong Challenging the Difficult: https://www.lesswrong.com/w/challenging-the-difficult

## How to work on this
Earlier forecasts in this project were repeatedly too low, because they assumed the serial CPU-trace design:
real time looked like about 1%, and a working renderer then took 47 minutes. So test impossibility claims with a
small experiment instead of reasoning about them. Spend a few minutes on design first, because that produced the
main architecture, then build, because that exposed the numerical problems. Do not extrapolate the earlier
token-per-instruction speed numbers to this design. They describe a different machine.

## The architecture
- No tokens. `inputs_embeds` carries camera, keys and pixel coordinates. RGB is read from `last_hidden_state`.
- One position per pixel. All positions share weights, so this behaves like a fragment shader.
- Read limit is one row per head **per position**, not per frame, so read-only tables serve every pixel in one pass.
- The final vector is copied into the next frame's input. That loop replaces the tokenizer.
- Channel 0 of the residual is a large ballast. It fixes the RMSNorm scale and supplies constants.
- Multiply without gates: `silu(K+a)*b - silu(K)*b`. With K=20 this needs fp32; bf16 is unusable.

## The tricks that made it cheap
1. Every visibility test is a half-space test on a small set of shared features (`dx, dy, v*px, v*py, e*dx, e*dy,
   dx*py, dy*px`, ...). Cross-multiplying removes all division, and walls and floors need no per-surface multiply.
2. BSP ordering takes constant depth: a leaf's `any hit` is a sum over its subtree, then `blocked` and `enabled`
   are one step each. Depth does not grow with map size.
3. Selection is a one-hot `c_s`, so per-surface constants are linear in `c_s`. Only a few multiplies are needed later.
4. `fract()` is one layer: a comb of steps, summed.
5. Texture rows are DeltaNet state, read with a one-hot query, then one texel is picked by `relu(col + onehot - 1)`.
6. Camera-only logic such as movement and sprite pair ordering is computed at every position in the stock module.
   The fast path proves it constant, so it costs about one pass per frame.
7. Fast path: interval arithmetic over units, first per frame, then per 16×16 tile. It knows nothing about Doom.

## Pitfalls already paid for
- `silu(g+7) - silu(g+6)` rounds to 0, 0.5 or 1 once |g| is large. Keep gates bounded (`clamp1`), and use `buf` to
  end a large cancellation before a sharp step.
- `side` from a BSP test must be cleaned to exactly 0 or 1 before scaling by N. Tails near a tie broke blocking.
- Leaf polygons must also be clipped by their own segs, or floors extend into the void.
- Tests are inclusive by about 6/S to avoid cracks, so surfaces inside a leaf need an explicit order.
- A priority chain like `step(x - ok)` with `ok` growing created 688 layers. Sum the raw hits instead.
- `causal_conv1d_fn` applies silu to q, k and v, and q/k are l2-normalised in the kernel.
- `RMSNormGated` normalises reads per head, so every state row has a ballast column.
- Seed DeltaNet state with `update_conv_state`, then `update_recurrent_state`, otherwise the state is ignored.
- Pass `position_ids` and a dict `attention_mask` to avoid `get_seq_length` failing on a linear-only cache.

## Measured
| Item | Result |
|---|---|
| Whole level | 27 layers, about 2.9M nonzero weights, 80,629 units, hidden 41,563, MLP 18,948 |
| Fast path, 320×200, one CPU thread | 7.2 s before sprite sorting; sorting raised unit evaluations from 515M to 626M per frame |
| Fast path, 160×100, with movement | 2.09 s per frame |
| Stock module, crop, 80×50, 2 cores | 46 s; 995M parameters, 477k nonzero, about 4 GB |
| Flat-shaded full level vs brute force | about 0.4% of pixels differ at 80×50 |
| Stock vs fast path, crop | 8.7% of pixels differ by more than 8/255, mean difference 0.0078 |
| Stock vs fast path, next camera | about 0.01 map units in position |

## Not proven
- Any GPU frame rate. 35 fps at 320×200 needs about 2.2e10 unit evaluations per second, about 300× one CPU thread.
- The whole level in the stock class. Dense MLP weights alone would be about 255 GB. Channel reuse is untried.
- Sprite depth sorting in the stock module, because the crop has one sprite.
- The textured image against a reference. Only geometry was compared, and only before textures.
- Why the fast path differs from stock. The fast path ignores per-pixel norm drift, but that is not confirmed as the cause.

## Known visual flaws
Dotted artifacts along some ledges, some opaque-looking dark sprite areas, a plain gradient sky, one sprite angle,
and 64×64 resampled textures.

## Not implemented
Monster AI and animation, doors and lifts, damage, sound, and a live status bar.

## Suggested order
1. Check the machine: OS, and whether ROCm PyTorch or a Vulkan compute path works on the 7900 XT. Do not assume CUDA.
2. Reproduce one fast-path frame on CPU, using `jt2.py`.
3. Port the per-tile unit loop in `jit.py` (`frame_tiles`, `spec`, `run_units`, `do_read`) to the GPU, keep tiles
   batched, and report fps. If the 300× gap is still large, profile before optimizing.
4. Reduce the work: texel selection and combs dominate per-pixel unit counts, roughly 9,800 units per pixel in total.
5. Close the fast-path gap against stock on the crop, and test sprite sorting with several sprites.
6. Only then add gameplay: doors, lifts and monster movement as state carried in the vector feedback.

## Setup
Files: `compiler.py`, `scene.py`, `shade.py`, `world.py`, `wad.py`, `stock.py`, `jit.py`, plus scripts (`README.md` lists them).
Needs Python 3.13, torch, transformers>=5.22, numba, numpy, pillow.
The WAD path is hardcoded in the scripts as `/tmp/wad_in/freedoom-0.13.0/freedoom1.wad`; change it or put the WAD there.
Freedoom 0.13.0: https://github.com/freedoom/freedoom/releases/download/v0.13.0/freedoom-0.13.0.zip
Some debug scripts (`slice1.py`, `dbg.py`, `jd.py`) are from earlier stages and may no longer run.
`stock_full.py 40 80 50` needs about 4 GB of RAM.
