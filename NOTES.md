# p(Doom) — working notes

State as of 2026-11-03. `HANDOFF.md` describes the first design, where the map is baked into the weights. These notes cover
what was built since and why. Read this first.

## The goal (owner's words, paraphrased)
Something that can be posted as "Does it run Doom?" / "What's your p(Doom)?" and is **not disappointing when people
look closely**. The pregnancy test is the owner's example of cheating: the test only supplied the screen. Prefer coolness of
execution over precision.
- **Exact skeleton, fuzzy skin:** geometry, collision and gameplay should be right; textures and lighting may be approximate.
  The owner's analogy is human vision, not bit-identical output. GameNGen-style dreaming does not count.
- **Speed bar:** "5 fps on my PC, 35 with a proper setup" is acceptable. Seconds per frame is not.
- **An LLM aspect is wanted.** Qwen should do something with prompts: a game master ("flood this room"), answering
  questions from the real game state ("where's the blue key?"), a squadmate, or Qwen playing Doom itself through its own
  vision. The cleanest form keeps the world (lights, textures, heights, monsters, ideally the map) in the model's own
  memory, so words can change it.
- **Prior art to beat:**
  - DoomNet: a fixed ReLU network, playable E1M1 with monsters, about 16 fps on a 7900 GRE.
  - Torchwright Doom: a renderer compiled into a Phi-3 transformer, 42 minutes per frame, criticised as a "transformer-hosted
    renderer" with no gameplay and no language.
  - GameNGen: learned.
  - qwenGPU / qwenFS (same author as Qwenputer) **merge** compiled layers in front of a real Qwen3.5-2B: widen the
    residual (2048 -> 3072), zero-pad Qwen's matrices, scale norm gains by sqrt(2048/3072); Qwen still chats (KL ~1e-3)
    and forced output tokens win via an output code read by the tied lm_head. qwenFS pages data in from a disk image
    only when the model asks for it. This is the route to "Qwen chats and runs Doom".
  - Qwenputer and nesformer are cool because they are real, exact, general, run in a stock model, the LLM uses its new
    organ, and they are honest about their cheats.
- **Working style:** the owner brings ideas (the last layer as display, MoE streaming, attention for ray hits). Explain the
  mechanism plainly enough that they can spot "why not X?".

## Architecture now: the map as tokens (`exp/attn_full.py`)
One stock `Qwen3_5TextModel`. Weights are written by `compiler.py`, with no training. Inputs are tokens and the output is
the last hidden state.

Token sequence, in order:
1. **Walls:** one per linedef, carrying map data (endpoints, normal, heights, texture alignment per side, id).
2. **Screen columns:** each carries a thermometer code of its x, like a positional embedding.
3. **Period tokens** `n = -80..79` (textured mode only).
4. **Texture-column tokens:** one per texture and flat per column, 64 rows of RGB (textured mode only).
5. **Pixels:** each carries its column one-hot, `v`, `1/v` and `u`.

The camera (px, py, eye, cos, sin) is in every token, and only those 5 channels change per frame.

Program stages:
1. **Wall tokens (per frame, MLP).** Each computes its own template:
   - which screen columns it covers, using a half-open rule (Doom's: own your first end, not your last);
   - the score `1 + invdepth/64` per covered column, written into the key as differences, so that
     thermometer · key = the cumulative sum = the score in that column;
   - which side the camera is on (`left = step(dist)`, which is also the orientation);
   - height thresholds and texture fields for the side facing the camera.
2. **Columns: K peel layers (full attention).** Each column attends to the nearest wall it crosses that is not yet on its
   checklist. The checklist is a one-hot added by the attention value, and the key carries `-LAM` at the wall's own id.
   The result is a front-to-back list of K walls. The column MLP turns each slot into v-thresholds, a shade, depth `t`
   and texture u.
3. **Pixels:** one attention layer reads the column's list (an exact one-hot match). For each slot the pixel tests
   below/above the opening and the floor/ceiling lines. The first stopping slot is found with the raw-sum priority trick.
   The last slot always stops the ray: fuzz in the distance, never holes.
4. **Textures:**
   - The pixel works out texture coordinates: walls from depth and along-wall position with Doom pegging and offsets;
     flats from world X and −Y.
   - It wraps each axis with a period-token attention. The score `2x(n+.5) - (n+.5)^2` equals
     `-(x-n-.5)^2 + const(query)`, so no squaring is needed.
   - It fetches the texture column by attention, matching the texture id as two base-16 one-hots plus the nearest column.
   - It picks the row as a running sum of `step(v >= r) * (row r - row r-1)`.
5. **See-through layer (masked middles and sprites):** sprites are extra tokens after the walls: walls whose ends
   turn with the camera (`A = T + offset * (sin, -cos)`, normal = -view), so the same peel lists them in depth order.
   They never block (`lo = -BIG`). Per pixel, a slot is a candidate when the ray got through every slot up to it, it
   carries a see-through texture (sprite, or a two-sided wall's middle texture: drawn once, not tiled vertically) and v
   is within its rows. `NSEE` layers (default 2: grate in front of a bottle) are fetched with alpha from a second, smaller
   set of texture tokens (see-through textures only, own key channels); the nearest opaque texel wins. Things come from
   `texdata.SPRITES` (type -> lump), skill bit 2; monsters optional (`MONSTERS`, frame A front). Real Doom has no layer
   limit: a third layer is needed only where two transparent margins overlap.
6. **Light (Doom's own rule):** colormap level = `startmap - 1280/distance`, clamped to 0..31, where
   `startmap = (15 - light/16)*4`; walls get fake contrast (±1 for east-west/north-south walls) and a cap of 23.5
   levels; sky ceilings are fullbright. Brightness is about `1 - level/32` (measured from Freedoom's COLORMAP). Walls use
   `0.3125 * invdepth`; flats use `|v| / |plane height - eye|`, with the reciprocal computed per wall token. Ours
   matches ViZDoom to within about 10% per screen band (`exp/real.py`). The flat-colour mode still uses the old curves.

Run: `exp/tex_test.py W H K [views]` (textured, engine) or `exp/attn_full.py W H K [views]` (flat colour, stock module).

## Fast engine (`engine.py`)
`engine.py` is a generic sparse forward pass read from the stock weights. It knows nothing about Doom. It skips:
- zero weights, as sparse gather plus `index_add`;
- all-zero token mixers;
- attention for queries whose output gate is shut (`gate < -20`);
- keys that cannot score: they score exactly 0, and their softmax mass is added in closed form, which is exactly 0 in
  fp32 once the max score is above 104.

Further:
- RMSNorm keeps a float64 sum of squares per token, updated only for written channels.
- Only the head dims each projection can write are computed (compact q/k/v).
- `plan(x, out_rows, out_chans)` probes one frame and groups tokens by attention role. Working backwards from the
  outputs, it keeps per group only the MLP units that can reach them, and caches the open queries and candidate keys.
- `verify(x)` re-derives the roles and checks them against the plan. It assumes roles are static; moving sprites keep
  their role.
- Sharp softmax rows are summed over their non-zero weights only; the work buffer is reused across frames and the
  squares are summed over non-zero inputs (a fresh 1 GB copy per frame cost ~165 ms; `exp/layer_prof.py` times layers).
- The only convention it relies on: channel 0 is the ballast.

**Faithfulness checks** (`exp/engine_test.py W H K stock plan [tex]`): flat-colour outputs match stock to about 1e-5.
Textured outputs differ from stock on about 0.5% of pixels (texel-edge ties).

## Numbers (RX 7900 XT, fp32, Windows ROCm)
| | 160×100 | 320×200 |
|---|---|---|
| Flat colour, K=16 | 10.6 fps | 3.8 fps |
| Textured, K=16 | ~155 ms per frame (6.4 fps) | ~700 ms per frame |
| + sprites and 2 see-through layers | ~190–200 ms per frame | (not measured) |

Frame time by stage, 160x100 K=16 (`exp/layer_prof.py`, synchronised so ~10% inflated): peel 62 ms (16 layers at ~4 ms,
mostly per-layer overhead for small matrices), pixel MLP 50, solid texture fetch 29, wraps 20 (4 at ~5), wall tokens 17,
see-through fetches 16, column MLP 10, pixel read 10, setup ~20.
| Stock module (flat, 160×100) | 45 s per frame | — |

- **List depth K:** cost is linear, about 5 ms per slot at 160×100 and 37 units per pixel per slot. In E1M1, K=24 fixes
  most long corridors and 32 adds nothing. Across random views, 99% of pixels pass ≤13 lines and the maximum is 25.
- **Visibility:** from a typical spot about 9% of surfaces are visible, so MoE zone routing could cut visibility work
  5–10×.
- **Accuracy against the brute-force reference** (`exp/truth25.py`): 0–1.2% of pixels differ per view, mostly the K
  fallback in long corridors.
- **Against the real game** (`exp/real.py`, ViZDoom): textures and geometry match in the start and water rooms.

## Pitfalls already paid for (do not relearn)
- **Norm drift:** RMSNorm assumes the ballast dominates the scale. B is now 1e7 (was 5e4). Garbage in unused slots can
  still swamp it, so **clamp before reciprocals**: an unbounded Newton step on a garbage inverse depth reached 1e7.
- **Equal key lengths:** attention normalises each key's length, so keys must have **equal raw length**. Data keys carry a
  pad entry (`pkpad`, `tkpad`). Computed keys get a big constant `kb=1e5` dimension in `stock.build_attn`.
- **Beat the zeros:** every unrelated token scores exactly 0, so the right key must score **> 0**. The period keys get +1.
- **Soft tests on short walls:** they go fuzzy. Use `dist`, not a cross product that scales with wall length, for
  orientation. Covers are half-open with sharp centred steps (S=1e6).
- **Ties:** exact ties average payloads, and averaged ids are nonsense. Each wall carries a tiny tie-break `tb·1e-5`.
  Texture coordinates get +0.01 texel.
- **Wall-part flags:** they must exclude floor **and** ceiling. A one-sided wall "blocks low" at every height. This was
  the grey-triangle bug.
- **`sel(flag, x)` returns 0 at flag = 0.5.** Never use a one-hot built from two half-steps; use running sums of steps.
- **Missing textures:** a missing upper/lower texture, or an upper wall between two sky ceilings, extends the front
  sector's ceiling or floor (Doom behaviour). See `exp/texdata.py`.
- **Player height:** the player stands on the highest floor under its 32×32 box (`Level.floor_under`). Movement code
  must do the same.
- **bf16 fails:** 100% wrong and only 1.5× faster. The multiply trick `silu(K+a)b - silu(K)b`, the sharp steps and the
  reciprocals need fp32. bf16 only worked for the wall-pick attention, at 0.15% near-ties.
- **`mul(a, b)`:** `a` must stay above about −10. Put the bounded operand first.
- **ViZDoom:** `TURN_LEFT_RIGHT_DELTA` had no effect, so comparisons face 0°. `warp x y` works. At (3120, 2240) the
  real game stands at z=224 where every nearby floor is 184: unexplained, so do not use that view.
- **Query length divides sharpness:** attention normalises the query, so a peel query (thermometer, |q| = sqrt(W))
  gets beta / sqrt(W). The peel now uses `3e6 * sqrt(W)`; before, score gaps of ~3e-5 blended two list entries.
- **Exact depth ties** (a thing standing on a wall line, seen square-on) blend list entries; sprites get +2e-5 score.
- **blocked can be 2** (floor above ceiling: below one threshold and above the other); earlier stops count double in
  the first-stop rule, or such a slot becomes a second "first" and the ids add up.
- **Odd heights:** the middle pixel row sits on the horizon (`v = 0`, `1/v` infinite, NaN). Use even H.
- **Paths:** keep the project out of paths with spaces (ROCm's offload-arch breaks).

## Plan (agreed 2026-11-03)
1. **Make it a game:** movement and collision, then the status bar (HUD) and weapon.
2. **When monsters come in:** rebuild the see-through and pixel stages Doom-style (see "Column-and-span rendering"),
   with a separate sprite list peeled in a parallel attention head.
3. **Engine speed pass last** (standalone): launch overhead and fusion, multi-head layers. Do it before measuring
   for the post.

### Movement and collision: starting design (step 1)
- The old baked-map `scene.control_stage` did a point-in-leaf test per BSP leaf (no radius, no sliding). Redo it with the
  map tokens. Inputs per frame are only the camera plus the buttons (forward/back, strafe, turn); outputs are the next
  camera state (px, py, eye, cos, sin), copied by the host into the next frame's camera channels. The host computes
  nothing.
- Doom's rules: player radius 16 (a 32x32 box), max step-up 24, head clearance 56 (eye at floor + 41). A line
  blocks if it is one-sided, flagged blocking (linedef flag 1), or two-sided with too high a step or too small a gap.
  Doom slides along the blocking wall (P_SlideMove; a simpler try-x-then-y fallback is close enough to start).
  Floor = the highest floor under the box (`Level.floor_under`).
- Idea: one player token (or every token, like `control_stage`) attends over wall tokens. Each wall token computes,
  per frame, "does the move box cross me, and do I block". Aggregate with attention (any blocker, nearest blocker
  normal for sliding, max floor touched). Walls are already tokens with endpoints, heights and sides.
- Test against ViZDoom: replay the same button sequence in both and compare positions frame by frame.

### HUD and weapon (step 1, after movement)
- Drop the pixel tokens under the status bar (16% at 320x200): Doom shrinks its 3D view the same way.
- The status bar is a static image plus numbers (health, ammo, armour) from game state: digit glyphs fetched from a
  small font token set.
- The weapon is a screen-space sprite. Only pixels in its rectangle need its fetch (a static pixel group in the plan).
  Pixels fully covered by the idle weapon could be skipped (needs a plan per weapon pose; small win, later).

## Ideas worth keeping
- **Column-and-span rendering (the high-level redesign):** Doom draws walls and sprites as vertical columns (one
  texture column per surface per screen column, just stretched) and floors/ceilings as horizontal spans (distance is
  constant along a screen row). For us:
  - column tokens fetch each list entry's texture column once, plus sprite opacity runs ("posts"), instead of once per
    pixel;
  - row tokens handle flats;
  - pixels only combine the two.
  The per-pixel stages are ~115 of ~200 ms now; estimate 1.5–2x overall (flats still need a fetch per pixel),
  unmeasured. It also tells a better story: a token per screen column, like Doom, and close to "last layer is the
  display".
- **Unlimited sprite layers via posts:** with each column entry carrying its opaque runs as v-thresholds, "nearest opaque
  entry" is the same cheap threshold test as for walls, across the whole list; only the winner needs a colour fetch.
  Today a sprite rectangle (transparent margins included) uses up one of only 2 layers: too few for monster crowds.
- **Parallel heads:** Qwen layers have several heads; we use one. A separate sprite list can be peeled in head 2 while
  walls peel in head 1 (no extra layers, and sprites stop crowding walls out of the K entries). Pipelining also works:
  fetch data for entry k in the same layer that peels entry k+1. Needs multi-head support in `stock.build_attn` and
  the engine.
- **Visibility culling (PVS / zone routing):** shrinks wall-token work (~17 ms), not K: the K entries are openings and
  steps in front of the first solid wall, which are visible by definition.
- **Previous frame as draft:** reuse last frame's lists as a guess; incompatible with a fixed plan for now.
- **qwenGPU/qwenFS merge** (see the goal section): for the LLM aspect, put our layers in front of a real Qwen3.5.

## Other open threads
- Native texture resolution (128/256) instead of 64x64.
- K per map, or adaptive.
- Sky: Doom draws the sky texture by view angle; we map a gradient flat in world space.
- Gameplay: doors, lifts, monsters as state (DeltaNet notebook or tokens). The LLM aspect (see the goal).
- FOV differs slightly from ViZDoom (only matters for pixel-exact comparisons). View 6 reads ~15% brighter than
  ViZDoom (flickering sector?).

## File map
- `compiler.py`: Circuit ops `mul`, `step`, `cstep`, `sel`, `relu`, `pwl`, `clamp1`, `buf`, `read` (DeltaNet) and
  `attend` (full attention); the ballast B.
- `stock.py`:
  - `build` / `build_tex`: the old design, DeltaNet reads;
  - `build_attn`: full-attention layers.
- `engine.py`: the fast engine.
- `world.py`: `Level`, `leaf_at`, `sector_at` (BSP walk), `floor_under`.
- `wad.py`: the WAD reader.
- Current experiments, in `exp/`:
  - `attn_full.py`: the renderer;
  - `texdata.py`: textures and flats;
  - `truth25.py`: the brute-force reference;
  - `real.py`: the ViZDoom comparison;
  - `tex_test.py`, `fps.py`, `engine_test.py`, `engine_prof.py`, `bf16_test.py`, `seams.py`, `show.py`.
- History, in `exp/`:
  - `attn_walls.py`: the first attention wall-pick test;
  - `attn25d.py`: the hand-wired 2.5D precursor;
  - `peels.py`: the depth analysis.
- The old baked-map pipeline: `scene.py`, `shade.py`, `jit.py`, `jt2.py`, `play.py`, `stock_full.py`; see `HANDOFF.md`.
- Setup:
  - `.venv`: Python 3.12, torch 2.9.1+rocm7.10 from `https://repo.amd.com/rocm/whl/gfx110X-dgpu/`, pinned via
    `constraints.txt`; also transformers 5.22.1, numba, pillow, vizdoom.
  - The WAD lives in `wad_in/freedoom-0.13.0/freedoom1.wad`.
