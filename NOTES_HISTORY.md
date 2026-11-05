# p(Doom) — history log (2026-11-03 .. 2026-11-05)

The dated record of how things were built, measured and debugged, moved out of NOTES.md on 2026-11-05 (before a
compact). **Not needed for normal work: read NOTES.md.** Numbers, plans and "next" items in here are as of their
dates and many are superseded; look here for the why of a design or an old measurement.

# p(Doom) — working notes

State as of 2026-11-03 (movement added the same day). `HANDOFF.md` describes the first design, where the map is baked into the weights. These notes cover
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
- **Test time:** estimate how long a run takes before starting it and size it to the question (20-60 tics, one seed,
  a small resolution) rather than long multi-seed sweeps; long or broad runs only when they are the point. (A 230-tic
  fp64 walk took over 10 minutes where 20 tics would have pointed at the same op.)
- **MVP first, then check against what is known to matter.** World state as tokens went smoothly: the owner cut it to
  an MVP (keep the player's sector in state), it was built in small steps with a check after each (`snap.py` renders,
  then a movement run), and the gaps were written down instead of solved. The range pass went the other way: hours of
  refining bounds before the first test of whether it caught the two known bugs, which it did not. Test a new tool on
  known cases after its first version, not its fifth.

## Architecture now: the map as tokens (`exp/attn_full.py`)
One stock `Qwen3_5TextModel`. Weights are written by `compiler.py`, with no training. Inputs are tokens and the output is
the last hidden state.

**World state as tokens (2026-11-04, MVP; textured mode):** the sequence now starts with **sector tokens** (floor,
ceiling, light level = Doom's light >> 4, floor and ceiling flat ids; id as two base-16 one-hots) and **one player
token** (camera, movement state, buttons). Every later token reads the player once (a broadcast attention:
`c.shared`, which `control.inp` prefers over inputs); walls, sprites and movement's line copies read their right and
left sector by id (two attention reads) and compute every sector-dependent field in the network: opening (max floor,
min ceiling), texture pegging, missing-texture floor/ceiling edges, masked-middle top and bottom, light (with Doom's
clamp and fake contrast), sky, flats, and movement's `ltop lbot lff lfc lbf lbc`. `texdata` now records *how* each
field depends on the sectors (`side['dep']`: constants and 0/1 coefficients). **All state is meant to be mutable**
(owner, 2026-11-04): an edit is a write to a state token. `exp/edit_demo.py` lowers a ceiling and floods and darkens a
room by editing three numbers in two sector tokens (`exp/edit_demo.png`). Known gaps, accepted for now: the player's
own sector stays in its state (`psf`, `psc`), not derived from position, so a teleport must set it too; a ceiling
"both sides sky" choice is still decided at build time from the flats; walls are not yet split into static and
per-frame parts (needed for prefix caching). Cost: 2 more attention reads, no extra layers (67), +~50 units.
Check: `exp/snap.py W H K save|cmp` (before/after renders of 3 views; ~1 min at 160x100): 0.6-1.2% of pixels moved,
all texel-edge ties (values now arrive through attention); `play_net.py 40 25 16 60`: moves match the reference to
0.0002, ViZDoom within 0.054 closed loop.

Token sequence, in order (before the world-state tokens above):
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
- **Exact zeros are what the engine skips** (2026-11-04): it treats a key as a candidate if it is non-zero at all, and
  a query as open if its gate is above -20. After the world-state change the game ran at 1.2 fps: non-walls' peel keys
  came out ~1e-20 instead of 0 (all 34k tokens became candidates; fixed by `on(isw, key)`), and a standing player put
  ~1e7 on five line tokens (`|sC| * inv` with inv at its 1000 cap), which swamped the ballast and opened their
  gates, sending the peels down the slow "invisible keys" path (fixed by capping |sC| at 128). Back to 332 ms at
  160x100. **After a structural change, run `exp/frame_time.py W H K [frames] prof`**: it lists the slowest layers,
  and for a few layers which token blocks are open queries and candidate keys.
- **Live play (`exp/play_live.py`, 2026-11-04): it walks.** Seen by the owner, to hunt later: occasional vertical
  streaks across a large region, the status bar included, so some pixel-stage values go bad now and then (the bar
  only runs the texture fetch, so suspect that or a gate opening by norm drift: `frame_time.py ... prof` on a bad
  frame; they last one frame and never touch the state, so the movement tokens are clean and it is pixel-side only);
  and texel-edge ties flicker while standing still. The input is identical frame to frame then, so the likely
  cause is the engine's `index_add_` (GPU atomics sum in a different order each run): a deterministic tie-breaker in
  the network, or deterministic sums, would settle it.
- **Frame time now** (game: textured, movement, status bar; engine, 7900 XT): 160x100 332 ms (3 fps), 80x50 221 ms,
  40x25 208 ms: below 160x100 it is per-layer overhead (~3 ms x 67 layers), not pixels.
- **Reading a before/after diff:** values arriving through attention instead of as inputs move ~1% of pixels at
  160x100 (scattered single pixels and short runs on texel and row boundaries: ties). A real bug looks different:
  whole surfaces, blocks, or full rows and columns.
- **Moving baked data into the network:** record *how* a field depends on state (constants and 0/1 coefficients, as
  `texdata`'s `dep`), not its value, and compute it per frame with `on()` (exact for 0/1 inputs). Reads by id are
  cheap and slot into layers that already exist; depth, not reads, is what costs.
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
- **Odd heights:** the middle pixel row sits on the horizon (`v = 0`); `embed` now samples off centre and sets
  `1/v` to 0 near the horizon, but play at even H.
- **Edges exactly on pixel centres** (whole-number geometry) made cover steps read 0.5 on both sides: no surface,
  a black line. Pixels sample a tenth of a row off centre (the tie rule).
- **`mul(a, b)` precision:** the error is ~ulp(K * |b|), so put the *large* factor in the first (gate) slot when
  the product is small (recip's Newton step `mul(r, a)`, not `mul(a, r)`).
- **Flags read back through an averaging attention** are 1 only to ~3e-5: `cstep` them clean before `sel` scales
  them into anything large (it was 0.004 a tic on carried heights, 63 units of closed-loop drift).
- **The stock module at full size on the GPU** (merged network, 18k tokens) crashed the ROCm driver; fp64 hit the
  2 s watchdog. Run big checks through the engine (`precision.check_engine`).
- **Check your own edits by A/B against the committed file** when a picture changes: a one-line edit that put a
  comment mid-line dropped `pu` and blacked out every floor; it first looked like a precision effect.
- **Paths:** keep the project out of paths with spaces (ROCm's offload-arch breaks).
- **fp32 flags are 1 only to ~ulp(gate):** `step(a, S=1e5)` on values near 1 is off by up to 0.8% (silu(g+7) -
  silu(g+6) rounds at g ~ 1e5). For sharp tests amplify, `clamp1`, then step with gates below ~1e3 (`control.py`
  `gt`/`ge`). Even then a "true" flag is 1 +- 6e-5, so **never multiply a flag into a large value** (16 * flag was
  0.002 units off); compute the variants without flags and mask instead.
- **Products with map coordinates:** `mul(a, b)` costs ~ulp(K * |b|); for `dx * (Py - Ay)` split the large factor
  by sign (`pmul`: relu(u), relu(-u) as the first operand) so the error is ulp(|u|).
- **Reciprocals over wide ranges:** `pwl` of 1/x as a sum of relu(a - k) cancels huge terms (garbage over a 64000x
  range); use ramps relu(k - a) that switch off above their knot (`control.recip`), then Newton.
- **Exact zeros:** `c.on(flag, a)` is exactly 0 where an input flag is 0. Keys built with it keep other token kinds
  out of an attention's candidates; the engine now computes keys only for groups some query can see.
- **ViZDoom ignores the first 7 actions** of an episode.

## Plan (agreed 2026-11-03)
1. **Make it a game:** movement and collision, then the status bar (HUD) and weapon.
2. **When monsters come in:** rebuild the see-through and pixel stages Doom-style (see "Column-and-span rendering"),
   with a separate sprite list peeled in a parallel attention head.
3. **Engine speed pass last** (standalone): launch overhead and fusion, multi-head layers. Do it before measuring
   for the post.

**Phase 1 done (2026-11-04): it is a game you can walk.** Movement and collision (ZDoom's rules), world state as
tokens (sectors and a player token, all of it editable), status bar and pistol, live play with WASD and mouselook at
~3 fps at 160x100. Next in the order below: monsters with column-and-span sprites, then the speed pass.

**Phase 2 (monsters), agreed 2026-11-04:** the sprite rewrite first (2 see-through layers are too few: a grate plus
two monsters already fails), brains later, possibly after the speed pass. Checkpoints, each checked with `snap.py`:
1. **Multi-head layers (DONE, 59c7152):** the compiler packs up to `MAXH` (16) independent attends into one layer as
   heads (a head's output reaches attention only from the next layer; a running total goes after its readers). The
   stock builder gives each head its slices of q/gate/k/v/o; the heads share q_norm, so a head's beta is its key
   constant (kb * beta_max / beta). `build_attn(c, lazy='cuda')` makes the dense layers one at a time and the engine
   frees each after reading it (with 4 heads of dim 2240 the whole dense model is ~48 GB; build 69 -> 16 s).
   67 -> 55 layers, 332 -> 279 ms at 160x100, render unchanged (11-17 tie pixels), movement unchanged.
   Qwen3.5's own shape is 16 query heads sharing 4 key/value heads (head dim 256, full attention every 4th layer); we
   give every head its own keys. Post fetches (same texture keys, different queries) would fit key sharing.
2. **Posts (DONE):** a post is Doom's word for one opaque run in a see-through texture column (a tree column might be
   solid from row 3 to 40, then 44 to 60). `texdata` stores each see-through column's runs (at most `MAXP` = 10,
   grates) as map units below the texture's top. Each column token, per list entry, wraps the entry's texture u and
   fetches its posts (two heads per entry, pipelined beside the peel), turning them into thresholds on v. A pixel
   takes the nearest entry whose posts contain it, in front of the hit, and fetches only that one's colour. Any
   number of see-through things stack (`exp/stack_test.py`: two trees and a lamp in a row, `exp/stack_test.png`);
   the 2-layer limit and `NSEE` are gone.
   - **Token order changed: static data first** (periods, texture columns, then sectors, player, walls, columns,
     pixels), because columns now read texture tokens. Also the cacheable prefix of Bigger-picture 5.
   - **Fallback key for empty peels:** the player token scores 1/2 in every column's peel (covering walls score >= 1).
     With textures moved in front, a column out of walls blended ~17k zero-score keys through the engine's slow
     cumsum path (late peels 3 -> 11 ms each); now it lands on the fallback decisively.
   - **Engine per-head overhead** was the other cost (~3 ms a head, mostly GPU syncs): the plan now keeps each head's
     visible keys (no boolean-mask syncs), and products below 2e6 key x value elements use a dense matmul (no
     nonzero() sync; deterministic). Attention 263 -> 159 ms. `exp/head_time.py` times every head.
   - Result: 279 -> 303 ms a frame at 160x100 (411 before the two fixes). Snap: tie noise only; movement unchanged.
3. **A separate sprite list (DONE):** walls and sprites are peeled into two lists (`K` walls, `KS` = 8 sprites, env
   `KS`), side by side as parallel heads; sprite slots carry only what a sprite needs (depth, light, texture id, top,
   scale, present, u, posts; no wrap: a sprite's u is 0..64). Per pixel: the first wall-list entry that is opaque
   here (blocks, or a grate post) is what the ray meets; a sprite shows when it is in a post and nearer than that
   (Doom clips sprites by wall silhouettes, not floors); otherwise the grate if that entry was one. One colour fetch.
   With sprites out of the wall list, the far room seen through the start view's grid now fits in K and draws
   (black rectangles before). 55 -> 58 layers, 303 -> 351 ms (16 more heads at ~2.5 ms of engine overhead each).
   - **fp32 lesson, again:** a depth compare needs a sharp step (S = 1e6, a 2e-5 hair decides). With "no grate" as
     depth 64 it saw 6.4e7 and read 0 (no sprites drawn). Clamping as an *expression* did not help: expressions are
     lazy, so the step computed 1e6 * d - 1e6 * relu(...) inside its own gate (6e7 - 6e7). The clamp must be its own
     op (`clamp1`, whose output is a channel) before the sharp step. Rule: **a sharp step's input must be a small
     materialised value, not a lazy difference of large ones.** ranges.py should be taught this (open).
   - Decision (for review): sprites need up to 10 posts too (ELECA0, the tall lamp), so both lists use `MAXP`.

### Speed pass (started 2026-11-04, after the sprite list)
Baseline 351 ms a frame at 160x100 (58 layers, ~80 heads); `snap.py ... cmp sl` is the picture to keep.
1. **GPU graphs (DONE): 351 -> 192 ms, 5.2 fps.** `Engine.capture(x)` after `plan()` records each layer of a
   planned frame as a HIP graph and later frames replay them (`frame_time.py ... graph`, `GRAPH=1 snap.py`,
   `play_live.py` uses it). One graph per layer: a whole frame (tens of thousands of kernels) overflowed the stack
   (0xC00000FD) when captured as one. Graphs work on this Windows ROCm build; tiny ops 5.5 -> 2 us each.
   To make a planned frame capturable (no host syncs, fixed shapes), the plan now also fixes, per head:
   - the visible keys (keys computed only for them), the masked output weights (made once at load);
   - the big texture fetch's sparse path: `topk(8)` per query instead of `nonzero()` (the softmax is sharp: the rest
     are 0 in fp32) — decision for review: exact unless a pixel's fetch has more than 8 non-zero weights;
   - whether the zero-score keys' values matter (decided on the probe frame). Their count always goes into the
     denominator: without it, a frame whose best score dropped below the probe's could divide 0 by 0 (seen: NaN
     column tokens, flaky, only in planned frames).
   Checks: snap vs `sl` 8-10 tie pixels (eager and graph alike); movement state from a replay is bit-identical to
   eager; replay vs eager differs in 11 tie pixels.
   Sync-free alone (no graph) changed nothing (359 vs 351 ms): the cost was Python and launches, not syncs.
2. **Top-k lookups (DONE): 192 -> ~170 ms, 5.8 fps.** Planned heads with > 256 visible keys that are not
   "zero-score keys matter" heads (fetches, peels, the list read: sharp by construction) take `topk(TOPK=8)` of the
   raw scores and exp/sum only those, and skip the causal mask when no visible key comes after an open query
   (textures first: true for the fetches). The main fetch 33 -> 19 ms; the dense 16000x2432 fetches stop paying
   for fp32 GEMMs. Few-key heads (movement's 15-answer average) stay exact. Snap vs `sl`: 2-9 tie pixels; movement
   state bit-identical.
3. **Tried, not kept (numbers for later):**
   - gating the weapon fetch to its rectangle: *slower* (192 -> 203 ms): the plan groups tokens by the heads they
     open, so it split the pixels into two index groups and every pixel MLP layer paid for it. Rule: per-pixel
     gates that split the pixel group cost more than they save, unless the engine learns to merge groups.
   - the residual stream channel-major (H, N) inside the engine: gathers 6x and writes 3.6x faster in isolation,
     but 169 -> 167 ms in practice (and the per-frame transpose costs 14.5 ms vs 6 for the copy). Kept aside in
     the session; worth it with fused kernels.
   - one chunk for the pixel group (`CHUNK=32768`): no change. fp32 sum of squares in `start()`: saves 6 ms at a
     3e-7 relative scale error; not taken (the engine keeps float64 bookkeeping).
   - torch.profiler on this Windows ROCm build attributes GPU time to view ops and adds 2 s a frame: useless.
     `exp/graph_prof.py` (each layer's graph timed alone) is the tool that works.
   **Where the ~170 ms is now:** ~2.5-3 ms per layer for most of the 58 layers whatever they hold (kernel count x
   a few us each, even in graphs), plus the main fetch (19), the list read with post tests (16), start() (16: copy
   + nonzero). Next levers, both structural: fewer layers (compiler fusion of op chains) and fused kernels
   (hiprtc, as in the ROCm notes) for the sparse MLP; then prefix caching of the static tokens.
4. **Monsters as state tokens (4a DONE: rotations and walk animation; not moving yet).**
   - Decision (for review): **imps only** (`texdata.MONTYPES`). One type's walk frames x rotations is 20 textures
     (Doom stores rotation pairs as one lump, e.g. TROOA2A8: 2 as is, 8 mirrored); (2026-11-05: no longer a limit:
     `nhi()` widens the high digit with the texture count, so ids are not capped at 256).
   - The 10 E1M1 imps are sprite tokens with `ismon`, a facing (`mca`, `msa`) and a tic counter `mtic`. The network
     picks Doom's rotation image, `(angle to the camera - facing + 202.5 deg) / 45` (three sign tests after a fixed
     turn), and the walk frame (A A B B C C D D, 3 tics each, from `mtic`); the image's texture id, size, offsets
     and mirroring come from texdata's table as sums of one-hots (gated by `ismon`, exact 0 elsewhere). Mirroring is
     u = width - along. Output `nmtic` is the next counter; the host copies it back (`play_live.py`, `IMP=1` puts an
     imp in front of the start). `exp/imp_test.py`: 8 facings and the 4 frames (`exp/imp_test.png`); rotation 8
     checked by hand against Doom's formula.
   - **4b (walking) DONE as an MVP** (`monster_stage` in attn_full.py, `exp/imp_walk.py`): an imp in the start
     room walks diagonally (Doom's 47000/65536 factor: 5.74 a tic per axis), straight once within 40 on one axis,
     and stops within 40 on both. Behind the start view's grate it was blocked (diagonal and x-only), stepped
     south, then went through the gap between the two grate panels into the room. Live play: `IMP=1` (the demo
     imp starts awake), `FRAMES=n SDL_VIDEODRIVER=dummy` runs headless and prints where the imps ended up.
     Decisions (for review): proposals are only Doom's first three tries (towards the player diagonally, then x,
     then y), no random turns, no movecount, and no sector change on crossing a line (an imp keeps its sector's
     floor for rendering); monsters sleep until the player is within 512 on both axes (`MWAKE`, a stand-in for
     sight and sound) and then stay awake (`nmawake`, copied back); imps are not solid for the player yet. The gap
     between the grate panels is a doorway (owner, 2026-11-04): passing it is right.
     **Texture ids (owner):** go to 3 digits where needed; keep walls and flats on 2 digits and give see-through
     textures (sprites, monsters, grates) their own id space (they already have their own texture-column tokens and
     key set, `s`), with 3 digits there. ~183 ms a frame
     (more with the 10 imps' rows kept in the plan, as play_live does). Snap vs `sl`: 159-246 tie pixels.
   - **4b plan (as built):** imps are sprite tokens, after the line tokens, so lines cannot see their
     moves in the same frame; the line *copies* (after the pixels, used by the player's round B) can. (1) each imp
     token computes its candidate steps (Doom's 8 directions towards the player, speed 8; then the two one-axis
     moves) and writes them into private channels (slot m per imp); (2) the copies read all of them with one
     equal-weight attention (the final token's trick) and test each candidate's 20-unit box against themselves (one-
     sided / blocking / monster-blocking lines, opening, step 24, headroom 56); (3) one decision token per imp after
     the copies takes "any copy blocks candidate j of imp m" by attention and outputs the first passing candidate's
     position; the host copies it back into the imp's token (as for the player). Sector changes when crossing a
     line (rendering reads the imp's sector by id) come after.
   - Not yet: walking (needs the mover stage with collision: Monsters step 2 design above), the player walks
     through imps (not in `move_ref.SOLID`), other monster types, attacks.
   - 58 layers, ~165 ms a frame with graphs. Snap vs `sl`: ~220 tie pixels a view (the hidden size changed, so fp
     rounding everywhere did; same pictures by eye).

**Order now (after the bigger-picture talk, 2026-11-03):** precision checker (DONE) -> world state as tokens (MVP
DONE 2026-11-04, see Architecture) + one mover stage (Bigger-picture 1, 2; camera in its own token) -> status bar and weapon (read the player token) ->
monsters + column-and-span sprites -> speed pass (multi-head, fusion, prefix caching). Not yet in movement: running
(moves over 15 units split into two), view bob, doors (come free with sector tokens).

### Movement and collision (step 1, done: `exp/control.py`)
One forward pass renders the frame **and** computes the next player state; the host copies the final token's outputs
into the next frame's state channels (it computes nothing). `exp/play_net.py W H K tics [seed]` plays a button sequence
closed-loop beside ViZDoom (`exp/play_net_side.gif`).
- **Rules: ZDoom's, as ViZDoom runs them** (`exp/move_ref.py`, the Python reference, checked by `exp/move_cmp.py`
  against ViZDoom traces; ViZDoom's own source is the authority, `src/vizdoom/src/p_map.cpp` and `p_mobj.cpp`):
  - turn 640/65536 of a circle per tic, the first 5 tics held at half speed; thrust on the ground, forward 25 and
    strafe 24 times 2048/65536, with the new angle; friction 0.90625 (none in the air), stop below 1/16 with no move;
  - P_TryMove: the 32x32 box at the destination; a line blocks if one-sided or flagged blocking; floor = max of the
    centre's sector and the touched lines' openings; ceiling - floor >= 56, ceiling - z >= 56, step <= 24;
  - otherwise P_SlideMove: traces from the 3 leading corners. **Short traces count a line in their blockmap cells when
    they cross its infinite line** (so walls catch a little past their ends); ZDoom also stops at two-sided lines flagged
    blocking. Move up to the nearest hit minus 1/32, then the rest projected exactly onto the wall (ZDoom; vanilla uses
    P_AproxDistance), momentum = the projected part; if that fails, stairstep (y only, then x only).
    **One slide iteration fits ViZDoom better than ZDoom's two** (measured).
  - gravity: the first tic off a ledge falls 2, then 1 more each tic.
- **Accuracy:** one tic from each real ViZDoom state, median ~5e-4 map units, 99% under 0.008, over 3600 tics.
  The compiled stage and the reference agree to 0.004 per tic, from either's states. The few larger misses
  (0.1–0.5) are corners pushed into, decided by fixed-point rounding 0.016 units from a wall. Closed loops drift
  slowly (fp32 vs fixed point) and eventually take a different side at a corner; that is chaos, not a bug.
- **How it is compiled** (tokens after the pixels):
  1. Round A on the wall tokens: each tests the full move, y only and x only against itself (box touches me? do I
     block? does the centre's path cross me, and into which sector?), and traces the 3 corner rays against itself.
  2. 7 query tokens, one attention layer: "max floor among touched lines (blockers score higher)", "crossed line",
     per candidate, and "nearest hit". Each query's own key (score 1) is the default when nothing answers.
  3. A copy of the lines (NL tokens) reads the hit, then tests: up to the wall, along it, and the two stairsteps.
  4. 8 query tokens for round B; then the final token reads all 15 answers with equal weights (each query writes its
     answer into private channels, so the average is exact) and picks ZDoom's outcome.
  The centre's sector is state (floor, ceiling), changed only by the crossed-line answer: no point-in-sector test.
- **Cost:** 4 attention layers; 52 -> 66 layers, ~205 -> ~280 ms a frame at 160x100. The peel holds layers 13-28,
  so movement's first attention waits until 29 and its tail runs past the renderer. Multi-head layers (speed pass)
  would hide it.
- **Solid things** (`move_ref.SOLID`: type -> radius; infinitely tall, as in ZDoom's Doom): the sprite tokens carry
  position and radius + 16; boxes overlapping strictly block, and outrank lines (P_CheckPosition checks things first).
  Blocked by a thing, ZDoom does not wall-slide: y alone (x speed dropped), else x alone (y speed dropped), else stop.
  Walking into 8 different things matches ViZDoom to 0.0065 per tic (`control_test.py 0 0 engine things`).
- **Not yet:** running (moves over 15 units are split into 2 steps: a second pass), view height smoothing on steps and view bob,
  doors and use.

### Monsters: movement and collision (step 2, design)
The player's stage (`control.py`) is most of it. What carries over and what is new:
- **Same check, own radius:** monsters move with P_TryMove like the player (box against lines, blocking flags, step
  24, headroom = their height), plus **no dropoff:** they refuse moves where floor - lowest floor under them > 24
  (`tmfloorz - tmdropoffz`; players have MF_DROPOFF). Monster-blocking lines (flag 2) block them too.
- **No sliding:** P_Move tries one step of `speed` in one of 8 directions (movedir); if blocked, P_NewChaseDir picks
  another (towards the target, then the other axis, then random order, then turnaround) and the move count resets.
  Doors are opened by monsters bumping into them (P_UseSpecialLine) - later, with doors.
- **In the network:** each monster is a token holding its state (x, y, z, movedir, movecount, state, tics, health,
  target, reaction time); its output is its next state, copied back by the host like the player's. One query token per
  monster per candidate direction attends to the line tokens with the round-A machinery (`test()` in control.py:
  max floor with blockers outranking, crossed line for the sector). All monsters share the same attention layers, so
  cost grows with tokens, not layers. Candidates: the current direction plus the fallbacks P_NewChaseDir would try, in
  its order, then pick the first that passes (like the player's outcome weights).
- **Things against things:** monster-monster and monster-player are the barrel test (box overlap, strict) with moving
  positions: mover tokens are also keys for each other. Watch the causal order: a mover only sees movers before it,
  so test against **last tic's** positions (all inputs), as Doom effectively does within its thinker order... check
  ViZDoom: Doom moves thinkers in sequence, so later ones see earlier ones' new positions. Decide by measurement.
- **Brains:** chase/attack/pain/death state machine from the info tables (states as data tokens: sprite, tics, action,
  next), line of sight (REJECT table, then a trace over lines: the same crossing tests as the slide traces), and
  Doom's random numbers: a fixed 256-entry table (data tokens) plus an index in the state, so it is deterministic and
  can match ViZDoom tic for tic, the way movement does.
- **Test** like movement: Python reference first (`move_ref.py` style), against ViZDoom with monsters and a fixed seed,
  then compile and compare against the reference one tic at a time.

### HUD and weapon (step 1, after movement)
**MVP done 2026-11-04** (textured + movement, i.e. the game; `exp/snap_hud.png`): the 3D view is Doom's 168 of 200 rows
(same scale, centre at row 84); the bottom 32/200 are bar pixels, which reuse the main texture fetch with their own
texture id and (u, v): the bar background (STBAR + arms panel + face + percent signs pasted at build time, five 64-wide
textures) or a big digit (STTNUM, consecutive ids; transparent texels filled with the colour under the number boxes).
Ammo, health and armour are player state (`HUD`, read through the broadcast); digits are floor(N/10), floor(N/100) as
sums of csteps, right-aligned, no leading zeros. The pistol (PISGA0, Doom's psprite placement) is one more alpha fetch
over everything, a static screen rectangle, constant light 0.85. Still 67 layers, +~560 units; frame time not yet
measured. Not yet: the numbers are not yet outputs (nothing changes them), the face is static, keys, small ammo
counts, weapon bob and light, other weapons.
Earlier plan notes:
- Drop the pixel tokens under the status bar (16% at 320x200): Doom shrinks its 3D view the same way.
- The status bar is a static image plus numbers (health, ammo, armour) from game state: digit glyphs fetched from a
  small font token set.
- The weapon is a screen-space sprite. Only pixels in its rectangle need its fetch (a static pixel group in the plan).
  Pixels fully covered by the idle weapon could be skipped (needs a plan per weapon pose; small win, later).

## Speed plan towards 50 fps (discussed 2026-11-04, after speed pass 2)
Where we are: ~170-180 ms, 58 layers at ~2.5 ms each. The real work is ~1 GFLOP a frame; the GPU is mostly idle,
waiting for hundreds of tiny kernels per layer. Two things set frame time: depth (layers) and per-layer overhead.
Ideas, roughly in order of size x ease:
- **Status-bar pixels out of the 3D pipeline** (16% of pixel work): they are the last rows (contiguous, so no group
  split). Not quite one line: the plan keeps units that reach the outputs r, g, b on every output row, and the 3D
  colour reaches r, g, b. Either per-row output sets in `Engine.plan` plus bar tokens with their own outputs, or
  (general) per-group constant propagation: the probe knows `isbar` = 1 for that group, so units gated by
  `on(1 - isbar, ...)` are exactly 0 there and can go. The general version also prunes monster units on walls etc.
  **Measured upper bound** (`frame_time.py ... graph nobar`: bar rows dropped from the plan entirely): 179 -> 169
  ms, ~6%, not 16%: while time goes by kernel count, fewer units or tokens per kernel barely help. Pruning pays in
  proportion only once layers are fused kernels. So: do the general version together with the fused kernels
  (where it is the same machinery: which units run for which token kind), not before.
- **Prefix caching:** the 15.5k texture/period tokens never change; compute their keys/values once.
- **Direct id lookups:** most attentions are lookups by id (player, sectors, columns, texture columns, periods); the
  softmax is one 1 and exact zeros. The engine can see that at plan time (keys are one-hot id digits, beta huge)
  and gather instead of scoring every key: same weights, same result, zeros skipped.
- **Persistent, dense state:** the host writes only changed tokens into the engine's buffer (no 2 GB copy + scan:
  16 ms); store each token kind's few hundred live channels instead of 14k mostly-zero ones.
- **Parallel peels:** split the walls into P interleaved sets, each peeled by its own head (K/P deep), merged by
  depth in the pixel stage. Exact as long as each set has at most K/P entries before its own first solid wall (the
  overall first solid wall is never farther than a set's, so everything in front of it is in that set's list):
  the same kind of budget as now, spread. 16 -> ~9 layers (P = 2) or ~6 (P = 4).
- **Reciprocals for free via the norms:** attention normalises each key (k_norm). A key carrying (nf, nl, ...)
  plus a large component C * |dist| comes out of the norm as (nf, nl) / (C |dist|): the inverse depth the peel
  scores with, without the pwl + Newton chain (~5 layers). Same trick as the per-head beta constant, reversed.
- **Speculate, then select:** compute per-slot values for every slot in parallel and select once at the end,
  instead of select-then-compute chains (trades width, which is cheap, for depth).
- **Make discrete things discrete:** step ladders build one-hots of discrete values (texture id: 30 csteps, the
  texel row: 63 csteps x 4 channels, ~380 units a pixel; octants; digits). A discrete function of discrete inputs
  is a table lookup, and a sharp softmax is the most precision-robust step we have. With direct id lookups these
  become cheap, and the fp32 sharpness problems go with them.
- **Textures per column entry** (column-and-span): columns fetch each entry's 64-row texture column once; pixels
  select entry and row (by lookup, not ladder). Floors stay per pixel (a cheap lookup once lookups are direct).
  Option: Qwen3.5's linear-attention (DeltaNet) layers are key -> value memories: a texture as a head's state is a
  lookup by one small product (the early `build_tex` did this), still built from editable texture tokens.
- **Fused kernels** (hiprtc): one GPU program per layer for the sparse MLP of all token groups instead of hundreds
  of launches: ~2.5 -> ~0.2 ms a layer. The biggest single lever and the most work.
- Estimate with fused kernels, direct lookups, persistent state and the cached prefix: 15-25 ms (40-60 fps);
  plausible, not promised.

### From qwenTPU (github.com/Bobliuuu/qwentpu, read 2026-11-04)
Same family as DeltaGraph/qwenGPU: a matmul array compiled into stock Qwen3.5 (exact integer arithmetic in bf16 via
bit planes, DeltaNet heads as RAM, CUDA graphs, Qwen's own layers muted for "chip" tokens). Worth taking:
- **A power-of-two ballast so RMSNorm is an exact constant.** They put 2^40 in m residual dims with
  m * B^2 / hidden = 4^k: every norm divides by exactly 2^k, and every other value (|x| <= 2^28) vanishes in the
  fp32 sum of squares. For us: the per-token scale would be exactly constant, so the engine's float64
  sum-of-squares bookkeeping goes (`start()`'s nonzero scan, ~16 ms; the fp64 work in every write), and planned
  frames get exact norms. Our largest live values are ~1e7 < 2^28. Cheap to try (compiler B, rms_ref; engine).
- **DeltaNet heads as exact RAM for small tables:** one-hot keys (key dim = rows, 128 per head), written by prompt
  tokens with decay 1 and beta 1 (exact overwrite), read with a one-hot query: q . S, no softmax over N keys.
  Fits sector tables, Doom's state tables, the random table, digits; and it uses Qwen3.5's linear-attention layers
  (3 of every 4 in the real model), which we leave empty. Big tables (13k texture columns, texels) need too many
  rows: those stay softmax lookups (engine-side direct lookup).
- **A multi-hot read is an exact sum** (their adder tree in one read): the gameplay plan's "many sources onto one
  target" primitive. Sources write (key = target id, value = damage) into a DeltaNet state; the target reads its
  row and gets the sum.
- Their 2D one-hot key AND(row, col) = silu(K(row + col - 1)) is our cstep-AND; their float64 "would bf16
  reproduce every bit" evaluator is our precision checker. bf16 is not for us (geometry is continuous).

**qwenTPU v2 (re-read 2026-11-04 evening):** the model emits its own tokens: a successor table compiled into the
embeddings maps each token to the next, a read emits `base + value`, and the host only runs "argmax, append" until
HALT, never inspecting a token. For us: game state fed back as *emitted tokens* (digit tokens per value; pixels as
palette-index tokens, Doom has 256 colours) would run the whole game inside a stock `model.generate()` loop instead of
the host copying output channels back into input rows: a much stronger "run it yourself" story. Consider with the
gameplay design (that is where the state feedback is defined). Also: exact integer relu/clamp/requant gadgets
(thresholds between integers cannot tie): keep gameplay counters integral and threshold between whole numbers.

Also read: **QwenPU** (github.com/divagr18/QwenPU): a RISC-V CPU + vector unit in Qwen3.5-4B's DeltaNet state, run
serially (one step per token, ~3,300 tokens/s): the opposite of our one-parallel-pass frame. Echoes of our ideas:
functions as lookup tables (fixed-point exp/SiLU units; for us, a lookup could replace the 48-knot reciprocal
ladders), and a memory layout where one read fetches a dimension across all positions (our channel-major idea).

**Power-of-two ballast, first result (2026-11-04):** B = 2^44, hidden = m * 4^j (16384 now), the norm exactly a
power of two. With the engine unchanged (still tracking sums of squares), movement got ~20x more precise: one-tic
max 0.0020 -> 0.0001, closed-loop drift over 150 tics 0.106 -> 0.007. The 1e7 ballast let values of ~1e4 move
the norm scale: a real error source. Snap vs `sl`: the usual ~180-200 tie pixels a view.
Then the engine's **constant-norm mode**: `plan()` checks on the probe frame that every token's sum of squares is
the same constant from start to finish; planned frames then use that scale and skip the bookkeeping (no nonzero
scan of the input, no float64 update in any write). **179 -> 146 ms a frame (6.8 fps)**; movement test 66 -> 52 ms
a tic, precision as above. (Unplanned frames and the float64 twin still track sums; nothing else changed.)

**Direct lookups (DONE, 2026-11-04): 146 -> 126 ms (7.9 fps); main texture fetch 20.5 -> 3.8 ms.** Generic, in the
engine (`_buckets`, `_bucketed`): on the probe frame, a head with > 1024 visible keys all before its queries is
checked for id dimensions (every key 0 or one same value: one-hot id digits); keys sharing their pattern form a
bucket (one texture's 64 columns). A query scores the patterns (224 for the main fetch), then only its bucket,
top-k within it. Used only if that reproduces the probe's result for every query with a real match (best score
>= 104: its weight elsewhere is exactly 0 in fp32); `eng.lookups` says what was found per head. The peels look
id-like (their one-hot "taken" channels) but fail the check, rightly. Compiler side: see-through lookups for
entries with nothing see-through now ask for a real see-through texture (`SEE0`; the result is discarded), so
every lookup has an exact match. Snap vs `p2`: 0-4 pixels; movement state bit-identical. A query with no match
gets its best bucket entry instead of a near-zero blend (decision for review; seen: 1 of 160 column queries in two
post heads, blended peel slots).
Where the ~105 ms of layers go now: the list read + post tests (12 ms, 17M token-units: 24 entries x 10 posts per
pixel), then ~2-4 ms per layer of overhead across the rest.

**Prefix cache (DONE, 2026-11-04): 126 -> 115 ms (8.7 fps).** `plan(..., prefix=P)`: if, on the probe frame, none
of the first P tokens opens a head or runs a unit (pure data), the engine stores every head's keys and values for
them (from their input embedding) and planned frames hold only the tokens after them: 18,208 period and texture
tokens leave the per-frame work (35k -> 17k rows). Callers still pass the full input and get full-size outputs
(prefix rows zero). Editing a prefix token (a texture) needs a new `plan()` (an LLM's KV cache works the same way).
Snap vs `p2`: 0-5 pixels; movement state bit-identical; live play fine.
**Prefix bank (DONE):** the engine's world is now only the tokens after the prefix; the prefix is a per-head bank of
keys and values at negative positions (-P..-1), used by the probe frame and planned frames alike, plus each head's
sum of all prefix values (the zero-score share). `set_prefix(P, rows, cols, vals)` builds it in chunks from the
prefix's non-zero inputs (never a dense matrix), checking that no prefix token opens a head; `plan()` checks that
the prefix needs no unit (it is a pseudo-token in the dependency analysis) and that its norm equals the frame's.
`plan(x, prefix=P)` does this from a dense input. Same speed (115 ms), same picture (2-4 pixels vs `p2`).
**Texel-block tokens (DONE, 2026-11-04):** a texture token is now one block of `RB` = 8 rows of a column (`NBLK` = 8
per column): 144k prefix tokens (114,688 for every texture, 29,696 for the see-through set), built compactly by
`af.prefix_inputs(c)` and cached by `af.engine(c)` (every script now builds its engine that way); `layout()` gives
positions from the first frame token (the prefix negative, `lay['P']` its size, `lay['N']` the total) and `embed()`
returns only the frame tokens. Fetch keys gain a block one-hot (bucketed by texture and block: 1,792 buckets of
64); the query adds its row's block (7 steps), the row within the block takes 7 more, instead of 63.
- A block starts just after its boundary (`v - 8k - 0.005`): the status bar's whole-number coordinates sat exactly
  on boundaries and asked for half of two blocks (no bucket can answer that; it was rejected, 557 ms a frame).
- Bucket verification bug found on the way: with "a query matches when one pattern scores best", the peels (whose
  fake id patterns all tie) had no matching queries and passed vacuously, got bucketed, and planned frames lost
  every wall (a uniform muddy picture). Now a head must have >= 99% uniquely matched queries.
- Result: pixel work 3,318 -> 2,408 units per pixel (the ladders are gone), picture vs `p2` 44-64 tie pixels,
  movement state bit-identical, **but frame time unchanged (115 -> 117 ms)**: the layers that held the ladders
  were already at the ~2.5 ms per-layer floor. As predicted for units vs kernels: what this bought (a prefix of
  any size, a third less pixel work) pays off with fused kernels; the frame is now ~40 layers x ~2.5 ms of
  overhead plus the post-test layer (12 ms).

## Gameplay plan (discussed 2026-11-04)
Doom's gameplay is thinkers: per tic, every monster, the player and some sectors run a small state machine with a
few kinds of spatial query. Pattern (already used by player and imps): dynamic state tokens, static tables as
tokens, test copies and decision tokens after them, outputs copied back by the host. Build reusable primitives
instead of per-feature code (owner: valuable, less bug-prone, easier to optimise; but no genericness that costs
speed or practicality):
| primitive | status | used by |
| lookup by id | have | Doom's state tables (sprite, tics, action, next), sectors, random numbers |
| state machine (thinker step) | **have** (`exp/thinker.py`) | monsters, weapon, missiles; doors, lifts, lights (same machine, other tables) |
| box against lines | have (player, imps) | movement, pickups, crushing |
| ray against lines and things, nearest hit | hitscan **= the crosshair pixel** (have); sight, use: to do | hitscan, sight, use (doors) |
| things against the player | missing | pickups, melee, contact |
| many sources onto one target (sum/count) | **have** (`thinker.sum_read`) | damage, sound alerts |
| per-sector state machines | = the thinker step on sector tokens | doors, lifts, flickering lights |
Then features are mostly data: health and damage, shooting, fireballs, pickups, HUD numbers and face, weapon
animation (the same state-machine primitive), doors, lifts, lights.
- **Random numbers: drawn in parallel** (per entity/tic, e.g. a hash of id and tic into the 256 table). Owner: the
  aim is something that feels like Doom, not bitwise determinism with ViZDoom; Doom's serial draw order is not a goal.

## Bigger-picture changes (agreed 2026-11-03, after movement)
1. **World state as tokens, not numbers copied into walls.** Today each wall token carries its sectors' floor and
   ceiling (and movement has its own copy: `ltop`, `lbot`, `lff`...). Instead: one token per sector (floor, ceiling,
   light, flats) and per dynamic thing; walls fetch their sectors' current values by attention every frame (an id
   match, like the texture fetch). A door is then "this sector's ceiling rises": renderer and collision both see it.
   It is also the LLM hook: "flood this room" edits one sector token. Every dynamic token's output is its own next
   state, copied back by the host (the player is one such token). Do this before doors and monsters.
2. **One mover stage.** Player, monsters and projectiles run the same collision test (`control.test()`); make the
   player mover 0 and monsters more movers with their own rules after the test (see "Monsters").
3. **Precision checker** (DONE, `precision.py`): `check(c, model, x, rows)` runs the stock model in fp32 and fp64 and
   lists, per channel, the end-to-end error and the error the channel's own layer adds (fp32 layer on the exact fp64
   input), with the op and call site that made it (`Circuit.op`, recorded at compile time), in layer order. Run it
   with `control_test.py N seed stock prec` (along the network's own walk; fp64 is slow, ~3 s a tic). First finds:
   - recip's Newton step had the large factor on the multiplier's up side (`mul(a, r)`: terms ~K r cancel to ~1,
     error 2e-3); `mul(r, a)` fixed it. **Rule: put the large factor on the gate side of `mul`.**
   - the closed loop drifted up to 63 units on seed 0 (engine and stock alike, so not the engine): flags read back
     through the final averaging attention (`cr_`, `tch_`) are 1 only to ~3e-5, and `sel` scaled them into heights,
     ~0.004 a tic, carried by the kept sector heights. Sharpened with `cstep` first: drift 63 -> 0.1, worst
     own-state tic 1.08 -> 0.009. `exp/engine_vs_stock.py` compares the engine and the stock model on one walk.
   - **Run it on the engine** (`check_engine`; `engine.Engine(model, torch.float64)` is the exact twin): sparse and
     chunked, so it is fast and safe on the GPU, and it checks what is played. The dense stock module in fp64 hit the
     Windows GPU watchdog (2 s per kernel), and its fp32 attention over the merged network's 18k tokens crashed the
     ROCm driver outright; on the CPU it took over 20 minutes. Pass `plan=(out_rows, out_chans)` so values no output
     reads (movement tests on pixel tokens) are skipped, not reported. `exp/render_prec.py W H K [x,y,deg] [y,x|col,x]`
     checks one view (160x100: ~3 min; 40x25: ~20 s), writes fp32 | fp64 | differing pixels to `exp/render_prec.png`,
     and with the last argument traces one pixel or column token channel by channel.
   - Renderer result (start view, 160x100): movement outputs exact to ~1e-8 (carried ceiling 0.007); 349 of 16000
     pixels differ by more than 8/255, all ties (texel edges, two rows exactly on a texture boundary). Saturated
     `clamp1`s on huge inputs show large local errors but the next sharp step flattens them: harmless.
   - Read the report from the outputs down: a large local error only matters if it reaches an output.
   - It also exposed a black line under the ceiling (in play too, see the first play_net frame): with whole-number
     heights and distances an edge projected exactly onto a row of pixel centres; both surfaces' cover `cstep`s read
     0.5, which `sel` maps to 0, so no surface took the pixel. Fixed with a tie rule: `embed` samples a tenth of a
     row off centre. Mismatching pixels 349 -> 129, no full rows left. (The structural alternative, neighbouring
     surfaces sharing one step as s and 1 - s, stays open if ties show up elsewhere.)
4. **Fewer layers.** At our sizes a layer costs a few ms whatever it holds, so depth is frame time. The compiler gives
   every op its own layer (mul -> clamp -> step -> AND); fuse chains and schedule the critical path. Same family as
   multi-head layers.
5. **The map is the prompt, a frame is a generated chunk.** Static tokens (textures, periods, static wall data) go
   first and are processed once into the KV cache; each frame runs only the per-frame tokens after them and is then
   **discarded** (roll the cache back to the prompt: prefix caching, as inference servers do with a shared system
   prompt). Unlike an LLM the frames do not pile up: the state tokens of frame t+1 replace those of frame t, because
   the whole present is in the current token set (with item 1, the world state too). Causality sets the order:
   static data first, then dynamic state (sectors, things, player), then walls (which read the state), columns,
   pixels, movers. Saves the static tokens' work; the camera-dependent wall work stays per frame.
   **Order = tiers by how often they change, within causality** (a cached token is only as static as the most
   dynamic thing it reads; a change in one tier invalidates that tier and everything after it, like popping a stack):
   - static prompt: map geometry, wall texture alignment (grates are wall middles: static), textures, sprite images,
     status bar background and digit font, state tables, Doom's random table;
   - rarely: sectors (doors, lifts, lights), which items and keys still exist;
   - every tic: player, monsters, projectiles, the camera;
   - derived per frame: everything that depends on the camera (wall coverage and depth, columns, pixels, status bar
     digits), whatever its data tier.
   **Prerequisite:** the camera is in every token today, which makes nothing cacheable. Give it its own token (in the
   every-tic tier) and let per-frame tokens read it; static tokens must not take camera inputs. Split a wall into its
   static part (prompt) and its per-frame part. The stock model already supports this (`past_key_values`), so the
   cached prompt is a real LLM mechanism, not an engine trick.

### Open question: how Qwen edits the world (discussed 2026-11-03, decide later)
Once textures, map and state are all prompt tokens, "make the monsters purple" or "flood this room" is an edit to
tokens. Options so far, none chosen:
- **Rewrite the tokens themselves** (texture rows, sector heights): fully general, "Qwen can change everything". Costs:
  an edit early in the prompt invalidates the cache from there on (one recompute, then cached again), and an LLM is
  bad at emitting thousands of exact values; it needs a compact way to say "every pixel of these sprites, shifted to
  purple" that still lands on the raw tokens.
- **An overrides tier** right after the static data (tints, sector height overrides): cheap to apply and undo, keeps
  the cache, but only covers what was anticipated as mutable. The owner's objection: not as cool as editing anything.
- **Words to state:** the host parses Qwen's output (honest if disclosed, but a host step), or after the qwenGPU-style
  merge the compiled layers read Qwen's generated tokens from the context (fully in the weights; a built-in word table
  again limits it to anticipated edits).
The goal is the general version: Qwen can change anything in the world, not a menu of knobs.

## Compile-time precision (agreed 2026-11-03, after the precision checker; do with or before world state)
Every fp32 bug so far was an op fed a far larger value than it was built for (a large up factor in `mul`, `clamp1`
on ~1e6, a ~1 flag times a height). The compiler knows the code but not the sizes. Plan: declare a range per input
(map coordinates +-4096, flags exactly 0/1, ...), propagate ranges through every op at compile time, and report
each op's worst-case fp32 error with its call site (`Circuit.op` already records it) before anything runs. Then:
- clean vs dirty flags as a type: a value read back through an averaging attention is dirty; `sel` into a large
  value requires a clean flag (insert or demand the `cstep`);
- let the compiler choose the cheap safe form (large factor first in `mul`, `pmul` splits) instead of the author.
The fp64 checker stays the ground truth that the range analysis is checked against.
Considered and not adopted: a one-hot-by-construction `choose()` primitive and automatic picture regression checks
(owner: too tailored to the bugs we happened to hit). Rounding carried integer state (heights) each tic so it cannot
drift: maybe later. Owner's angle on it: some state could live at *lower* precision (an 8-bit float height cannot
drift either). In one fp32 residual stream there is no per-channel dtype, so the equivalent is an in-network
rounding staircase (units, maybe a layer); the host must not round (it only copies). Not worth it while the drift
fix holds.

**First version built (2026-11-04): `ranges.py`, `exp/ranges_test.py` (movement stage, ~13 s, no GPU).** Each op
records its units as math on its arguments (`Circuit.spec`); inputs declare ranges (`c.input(name, rng)`, movement's
in `control.RANGES`); `c.assume(e, lo, hi, err=)` states what intervals cannot see (one-hot sums, minima, Newton
steps), costs no units, and is listed in the report. Value sets are pieces (lo, hi, err, tie) so flags stay {0, 1};
decisions near their threshold become ties (reported as blur, not error).
- **Found:** `frac = pwl(|sC| * inv)` gets inputs up to ~1e7 (far corner, near-parallel move), where the pwl's two
  ~1e11 gates round to garbage of a few units. Harmless in practice (non-crossing corners sit at frac + 2), fixed
  anyway: `2 - relu(2 - x)` is exact there (silu's far negative side is 0) and 2 units cheaper. Movement A/B, 150
  tics: one-tic max 0.0036 -> 0.0019, drift unchanged.
- **Did not find the two known bugs** when reintroduced: the `mul` order in `recip` (bad only because a large r
  comes with a small a; intervals do not pair them, so both orders bound the same) and the dirty flags (3.1 -> 3.4
  on a worst-case `npfz` bound already far above reality). Worst-case intervals run ~10-100x above real errors and
  lose correlations, so they catch gross problems (huge gates, range blow-ups, saturating ops fed millions) and not
  1e-3-level ones that depend on how values move together. Those stay with the fp64 checker. Open: whether to go
  further (relational ranges, or op error formulas evaluated on the values a short run actually sees).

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

**Next (agreed 2026-11-04, before a compact):** (1) merge small token groups (run the union of their units: always
correct; fewer kernels per layer) as a cheap measure of what fusion would buy; (2) fewer layers (split peels,
reciprocals through the key norm, speculate-then-select); (3) then fused kernels by hand (hiprtc) or a move to
Linux/WSL2 ROCm for `torch.compile` + Triton. Long term: column tokens instead of pixel tokens.

### Fused kernels (2026-11-04, after the compact): 117 -> 41 ms a frame at 160x100 (graphs)
`exp/kernel_count.py` counted a planned frame: 12.6k GPU ops (~9 us each: launch-bound), 6.2k MLP (~19 ops per token
group per layer, up to 13 groups) and 6.4k attention (~72 ops per head, even for a 10-query head). `hipk.py` runs
hiprtc-compiled kernels on torch's stream (graphs capture them). Both are generic engine code, same weights:
- **FusedMLP:** a layer's MLP over all its token groups as two launches: every (token, unit) silu(gate) * up, then
  every (token, written channel) sum of the down projection added to x (one thread per element: no races).
  114 -> 58 ms.
- **FusedHead:** a head as three launches: queries + gates (normalised, one block per query), the frame's keys and
  values (written after the cached prefix's, copied in once at plan time), then scores over every visible key or the
  lookup's bucket (best id pattern), causal mask, softmax with the zero-score count, gate, o-projection into x. All
  heads of a layer read before any writes. Softmax over all keys (stock), not the top-k shortcut. 77 of 82 heads;
  the 4 `inv` heads (zero-score values matter) and over-6144-key non-lookups stay on torch. 58 -> 41 ms.
- Checked with `exp/fuse_test.py` (torch vs fused, probe view and a turned/moved view): state exact, 0.04-0.07%
  tie pixels. `FUSE=0` turns it off, `FUSE=mlp` fuses the MLP only. fp32 planned frames with constant norm only.
- **Crash fixed:** a NaN query in a lookup kept the placeholder pattern index (2^31-1) and read far out of range: a GPU
  page fault, and Windows reset the driver (graph_prof replayed layers without restarting the frame, so values ran
  away). The kernel now falls back to pattern 0. Any index a kernel takes from data must be clamped.
- **Where the 41 ms go now** (`exp/graph_prof.py`, layers each replayed alone): layers 38 ms, the start copy 4 ms
  (x is 19k tokens x 16384 channels = 1.25 GB, copied every frame), read-back 0.2 ms. By layer: the peel layers 12-27
  ~1.1 ms each (~18 ms; 160 queries x 1176 keys should take far less: the kernels are untuned, few blocks), the
  torch `inv` heads add ~1-1.5 ms in layers 22-25 and 28-29, layer 39 3.2 ms (17M token-units of pixel MLP, real
  work), layer 48 2.4 ms (the texture lookup: every query scores every id pattern), the rest under 1 ms.

### Kernel tuning (2026-11-04): 41 -> 21 ms a frame at 160x100 (~48 fps)
`exp/head_bench.py W H K layer...` times each fused kernel alone (GPU events). What it found and what changed:
- **Mostly-zero work:** the wall-list heads are wide (1335 matched dims, 1222 value dims) but each query has few
  non-zero dims and the softmax picks 1-2 keys. The output kernel builds in-order lists of the non-zero query dims
  and non-zero weights (a block scan: fixed order, so frames stay deterministic) and loops over those. 41 -> 28 ms.
- **Any number of keys:** scores are computed twice (max, then weights) instead of stored; the weighted values are
  summed over chunks of up to 1024 keys. So the `inv` heads (zero-score values matter: a running sum over the frame's
  zero-score tokens, a block scan, plus the prefix's share) are fused too: all 82 heads.
- **Memory layout:** keys and lookup patterns stored transposed (neighbouring threads read neighbouring addresses);
  gates computed once per distinct gate row (layer 39: 1080 value dims share a few gates); list space sized to the
  head (more blocks resident); 1024-thread blocks for few-query heads.
- **Dirty rows:** `eng(x, OC, dirty=rows)` undoes the last frame's writes (every channel the plan writes, per group:
  `Restore`) and copies only the changed input rows, instead of the 1.25 GB input. 24 -> 21 ms. play_live passes
  the player and monster rows.
- Checks: `fuse_test.py` (state exact, 0.08-0.21% tie pixels, dirty frames = full copy exactly), `imp_test.py`
  (rotations, walk frames, tic loop unchanged).
- **Where the 21 ms go** (graph_prof): layers 20 ms: the 16 wall-list layers 12-27 ~9 ms (~0.5 each), layer 39
  1.9 ms (pixel MLP, real work), layer 0 0.9 ms, the rest 0.1-0.6 ms each.
- **Parallel peels, estimate:** two interleaved wall lists of 8 instead of one of 16: ~9 layers instead of 16. Each
  layer's heads scan half the keys each, so a layer costs about the same (~0.5 ms): saves ~7 x 0.5 = ~3.5 ms (21 ->
  ~17 ms), minus a merge in the pixel stage. Per-column work, so at 320x200 the peel's share of the frame shrinks
  (pixel layers scale 4x, columns 2x): worth less there. Reciprocals through the key norm: ~5 small layers, ~1 ms.

### Full resolution (2026-11-04): 320x200 at 51 ms (~20 fps); 160x100 at 18 ms (~55 fps)
First full-res run (fused, dirty rows): 65 ms (torch graphs: 728 ms), state exact, 0.09-0.27% tie pixels. Then:
- Scores kept in shared memory when a head's keys fit (wall lists: 1176 keys): computed once instead of three
  times (wall-list output 655 -> 200 us at 320 columns).
- Lookups: a per-id-dim index of the patterns using it; a query scores only the union of its non-zero dims' lists
  (~450 of 1792 for textures), exact; falls back to every pattern if none scores above 0.
- Threads per query by head shape (measured): 1024 for few-query heads, 64 for narrow many-query heads, 256 for wide
  ones (layer 39's 1080 value dims). 256 for all made the narrow pixel lookups 3x slower.
- Full res breakdown before these (graph_prof): layers 48-53 ms (layer 39 7-9 ms, the pixel layers 40-48 ~13 ms,
  wall lists ~0.6-1 ms each), restore 3.7 ms (180M written elements), full copy 14-18 ms (4.4 GB input).
- `play_live.py 320 200 16` runs full res (window scale 2).

### Snapshots for rendering bugs (2026-11-04)
- In `play_live.py`, **Tab** freezes the game: left-click marks pixels (right-click undoes), typing adds a note,
  Enter saves `exp/snaps/snap_<time>.npz/.png` (the picture with marks, the note, the displayed frame's player and
  monster input rows), Tab/Esc goes back.
- `exp/snap_trace.py [snap.npz | last]` rebuilds that exact frame (checked: 0/255 against what was shown), runs it
  in fp32 and float64, prints per mark the colours and every `dbg_` output (texture id, u/v, wraps, per-slot
  blocked/ids), and writes `<snap>_trace.png`: zoomed crops (shown | fp32 | float64 | differs) and the frame's
  fp32-vs-float64 difference map.
- First look (start view, 160x100): fp32 and float64 differ on 2.4% of pixels; the texture coordinate u is off by
  0.01-0.024 texels in fp32 (relative ~2e-5 in the wall-distance maths), enough to cross texel edges; differences
  cluster on floor/wall edge rows and the status bar (positions exactly on texel edges). Suspect for "panel gaps":
  the mod-64 wrap's soft step at texture seams gives an in-between coordinate (a column from mid-texture).

### Rendering fixes from the first snapshots (2026-11-04)
Eight snapshots at 320x200, traced (`snap_trace.py`): three causes.
- **Texel boundaries (panel gaps at seams, white specks at 8-row block edges):** Doom's geometry is whole numbers, so
  texture coordinates land exactly on texel edges constantly, and every texel decision (64 wrap, block, row) had
  its boundary there; a +0.01 nudge was within fp32's error (~0.02). Fix: sample half a texel on (`HALF`, round
  instead of floor): those values sit mid-texel, half a texel from any boundary. Plus sharper steps for chance
  near-misses: the wrap's period attention beta 1e5 -> 3e6 with its result buffered, block and row steps S 1e3 ->
  3e4 on that small stored value. Owner's idea behind it: a clean tie rule beats sharpening everywhere.
- **Lines through the eye (black bands, warped textures beside them):** standing on a step's edge (0.01 units from
  its line) made that line's side test a coin flip and its 1/dist garbage; it claimed columns as the nearest wall.
  Lines within 1 map unit cover no column (Doom: edge-on, not drawn). Not closer: extending 1/dist below 1 unit
  made close walls' scores dominate their normalised keys and broke depth ordering everywhere (tried, reverted).
- Engine: lookups are kept when >= 99% of all queries reproduce exactly and at most 1 in 10000 matched queries
  differ (one tie pixel had switched off the 64000-pixel texture lookup: 0.7 fps; on per-column heads one bad query
  is a whole column, so there none may). A head with no visible key in the probe no longer crashes.
- Tools: a disk cache (`.cache/`, keyed on source hashes, settings, sprites and the probe frame) for the circuit and
  the planned engine: start-up 53 -> 9 s at 160x100. `progress.py`: timestamped stage lines to the terminal and
  `logs/progress.log`. Stopping a background job leaves the venv's child python running: kill the process tree.

### Hard picks: a real tiebreaker (2026-11-04)
Owner: half-texel sampling only makes exact ties rare, it is not a tiebreaker. Second snapshot round showed the rest:
near-ties still blend (the wrap at u = 64.001 returned 12.998: an 80/20 mix of two periods; a wall list held the same
wall twice), fp32 loss at far grazing corners (a hit 8 units off its wall's end), and surface ids blended at
wall/floor edges (id 114.5: an unrelated third texture).
- **Engine, general:** a head picks hard when >= 99% of the probe's queries have one clear winner (beats the
  runner-up by > 5 in the exponent, weight > 99.3%, and the zero-score keys): it returns exactly the best key's value,
  lowest key position on an exact tie, no softmax (fused kernel and torch path, so the float64 checker agrees).
  Heads that average on purpose (movement's 10 answers) or whose winners are identical copies (a column's 8 block
  tokens) have margin 0 and stay softmax. 53-55 of 82 heads pick hard; frames slightly faster (17 ms at 160x100).
  Same weights; differs from stock only where stock blends. Owner: with real tiebreakers the sharps need not be as
  sharp, which opens mixed precision later (16-bit for lookups, scores, texels; geometry stays fp32: positions to
  ~4000 have a step of 4 in fp16, and the 2^44 ballast exceeds its range).
- **Network:** a hit is clamped onto the wall it belongs to (`wlen` input, sprites: their width).
- **Third round:** back faces: a one-sided line seen from behind covers no column (Doom never draws it; at a corner it
  could tie with the front wall and draw its missing side: full-height dotted columns). Texture tokens return their
  block number and the row is taken within the block the (hard) lookup picked: pixel centres sample half-integers when
  1 texel ~ 1 pixel, so with the half-texel shift they sat on block edges again (owner's objection, borne out).
  Compiler: `input()` refuses a name twice (a second call made a new channel the host never filled: the block number
  read zeros and smeared every texture into 8-row bands until found).
- Fused vs torch now differ on ~7% of pixels on the probe view: near-ties between neighbouring texture columns pick
  differently (scores summed in another order); each is one clean texel. Frame 17 -> 21 ms at 160x100 (the row now
  waits for the fetch: one more layer): to profile.
- Open: a dark floor sliver below a far corner (a two-sided line through the corner, edge-on; the corner's depth
  differs slightly through each wall: Doom's own "sparkles" are this kind); Still open: blended surface ids at wall/floor edges (pick one surface's whole id instead); a far black spot where
  the 16-slot wall list runs out (and holds one wall twice: to check); a 1-column texel streak at an edge-on corner
  wall (possibly real Doom behaviour: compare with ViZDoom).

### Real Doom as the referee (2026-11-04)
- ViZDoom 1.3.2 here ignores every turn input (delta and binary buttons, turn180; moving works): `exp/real_at.py`
  sets the pose where Doom does, a patch WAD whose E1M1 player 1 start has the position and facing (whole units and
  degrees). `REAL=1 snap_trace.py` adds `<snap>_real.png`: ours at exactly that rounded pose next to real Doom, plus
  crops at the marks.
- Findings: the far black spot was real (real Doom shows a wall): a step edge 2 units away scored ~31 in the peel,
  above the "taken" penalty (20), and was listed twice; the list ran out. Lines within 8 map units now cover no
  column (score bound ~12; such lines are off-screen from eye height anyway). Wall/floor edges: per-slot surface tests
  now sharp (clamp1, S 1e6): one surface, not an averaged id. Solid walls win corner depth ties (bias 1e-5).
- Several glitches do not reproduce at the rounded pose in either renderer (that pose-sensitive): the corner floor
  sliver, the black pixel in a trim band, the "shearing". The doorway corner column is absent in real Doom (it was a
  glitch: the back-face fix, likely).
- Bigger differences real Doom shows: texture resolution (ours 64x64 downsampled; open thread "native resolution"),
  and a taller vertical scale (partly ViZDoom/ZDoom's aspect correction, which vanilla Doom does not do).

### 128x128 textures, Doom's floor rule, channel budget (2026-11-04)
- Textures stored at 128x128 (`TS`, texdata; `TS=64` to compare): E1M1 uses 114 wall textures, mostly 64x128 (47) and
  128x128 (37); at 64x64 most lost half their vertical detail. Next to real Doom ours now looks very close. 160x100:
  17 -> 19 ms a frame. Flats (native 64x64) and the status bar/weapon coordinates scale by TS/64. One lamp sprite has
  16 opaque runs in a column at 128: the smallest gaps are closed down to MAXP = 10.
- Texel shift 0.5 -> 0.001 (owner: with robust tiebreakers, is the half-texel shift still needed?): seams, columns and
  blocks are hard picks (or derived from one), so only the row step inside a block needs a tie rule, and 0.001 is
  Doom's own floor rule. See-through runs (posts) now take the shift from texdata.HALF: they had kept the old +0.01
  and sat half a row off the fetched texels (a dark fringe under grate bars and sprite parts).
- Peel score capped below the taken penalty (closer than ~3.6 units all score the same) instead of dropping close
  lines: walls you stand next to render again; only lines through the eye (1 unit, beside the segment) are dropped.
- **Channel budget:** at 320 wide K = 16 uses 15981 of 16384 channels; K = 17 doubles the width (32768: twice the
  buffer, 8.8 GB, and planning overflowed: a 33M-GiB allocation, to fix). 160x100 has room up to K = 24 (~265
  channels and 2 layers per slot). The compiler never reuses a channel: liveness-based reuse (clear a dead value by
  writing its negative, one unit) is the general fix, and gameplay will need the room too.
- Open: the far black box through a grate (16 slots run out: needs K > 16, so channel reuse); an edge-on diagonal
  step edge (line 553) drew a dotted stripe at one pose; a black band at a floor/wall boundary (owner: hunt later);
  optional texture filtering (owner's idea: the row ladder with a ramp one texel wide is vertical filtering for free).

### Channel reuse (2026-11-04)
- Liveness at 320 wide, K 16: 15981 channels, of which ~4250 fixed (inputs, outputs, ballast) and at most ~3100
  temporaries alive at once: with full reuse ~7400 would do.
- `compiler._reuse` (in finish, `REUSE=0` off): a dead temporary's channel goes to a later value after an exact clear
  (one unit: gate 64, up the value, down -1/64; all powers of two with the ballast, so x + (-x) is exactly 0).
  Fixed channels are packed first. `exp/reuse_test.py`: REUSE=1 vs 0 give the same frames (state exact).
- Unrestricted reuse halved the width (160x100: 13901 -> 6709 channels, hidden 8192) but made frames 2.5-3x slower:
  7192 clears, many on the 64000 pixel tokens, and a clear makes the old value's whole chain run wherever the new value
  is needed. So reuse is per **pool**: `c.pool(name)` marks a stage on one kind of few tokens (the wall program, the
  columns); a channel only passes within its pool. 320 x 200, K 16: 15981 -> 13148 channels, same speed (52 ms); K 24:
  18101 -> 14511, fits 16384.
- **K 24 at full res costs 117 ms** (K 16: 52): every pixel tests every slot of its column (layer 49 alone 37 ms,
  94M token-units). The extra peel layers are cheap. The fix is per-column spans: each column works out which screen
  rows each slot covers, and a pixel finds its slot by one hard lookup (the column/run idea): pixel cost independent
  of K. Until then: K 16 at full res, K up to 24 at 160x100.
- Probe speed: at 128 textures the probe frame takes ~100 s at full res (64000 pixels scored against 578k texture
  tokens, unpruned); the cache skips it on later starts.

### Where things stand (2026-11-04, before a compact)
- Speed: 160x100 ~19 ms a frame (~50 fps), 320x200 ~52 ms (~19 fps; owner plays it at ~17 fps), 128x128 textures.
- Rendering correctness: snapshots (Tab in play_live) + `snap_trace.py` (fp32, float64, REAL=1 real Doom at the
  rounded pose) are the loop. Tie rules: hard picks in the engine, decide once and derive (block number, wall clamp),
  sharp steps on clamp1'd values, back faces culled, near lines only dropped through the eye, score cap below LAM.
- Open, tabled: per-column and per-row spans together (pixel cost independent of K: lets K grow, the far black boxes
  through grates go); the orange-black column near an edge-on step edge; a "panel gap of a sort"; the black band at
  a floor/wall boundary; the probe frame's ~100 s at full res (cached); planning overflow at hidden 32768.
- **Next (agreed): the gameplay primitives** (see "Gameplay plan": things against the player, many sources onto one
  target, per-sector state machines, ray against lines and things), then features as data. Robust tiebreakers are
  the base they need. Channel pools (`c.pool`) for any new stage on few tokens.

### Thinkers: gameplay primitive 1 (2026-11-04)
Gameplay primitives agreed (owner): state machine, ray with nearest hit, many-onto-one sum, box against things;
random numbers per thing and tic from Doom's table. Per-sector state machines are the same thinker on sector tokens.
**Sum** (for damage, next): an equal-score read plus one heavy "anchor" key of the target's own (weight ~2^20 x a
source's), so the average is ~sum / 2^20; scale back and round (integer damage: exact). DeltaNet not needed (owner:
game data is not "important"). Watch that the engine never hard-picks that head (the anchor's lead is ~14 logits,
below the hard-pick rule).
**State machine (`exp/thinker.py`):**
- Tables are prefix tokens after the textures (`layout()['tab']`), one per row, found by row number with the period
  tokens' quadratic score (2ik - k^2 + 1: neighbours 1 apart, beta set so that is ~1000 logits): the index is any
  whole number the network holds, no digits. The engine hard-picks it. `TABLES` maps a name to its fields.
- Doom's state rows (`STATES`, from info.c; the imp's 28 for now) store their own fields and their next row's, so one
  read covers "stay" and "move on". `step()`: tics 1 -> enter the next row; 0 -> enter this row (a jump asked for
  last tic); >= 2 count down; -1 forever. The row's action runs only on entry. An action's jump (A_Look seeing the
  player -> the see state) is taken next tic (tics 0), so actions never chain within a tic (1/35 s late).
- The imp: inputs `mst`, `mtics` (outputs `nmst`, `nmtics`, copied back) replace `mtic` and `mawake`. Spawn state
  STND with a fixed stagger of tics (Doom draws 1..10). A_Look = the old MWAKE box (sight comes with the ray
  primitive); A_Chase = monster_stage's step, now only on chase tics: **8 units every 3 tics, Doom's pace** (was
  every tic, 3x too fast). The frame shown comes from the row (frames past D have no images yet: shown as A).
- Checked: `imp_test.py 40 25 16`: 48 tics from spawn (wake on the 2nd look, walk cycle twice) match the Python
  reference exactly (raw outputs whole to 4 decimals); `imp_walk.py 40 25 16 30`: steps of 8 every 3rd tic.
  (imp_walk printed its result, then hung on exit once: kill the tree.)
- (Live play, owner: the imp follows at a normal pace. Once fell through the floor, not reproduced: unrelated?
  Watch for it.)

### Shooting: gameplay primitives step 2 (2026-11-04)
Hold fire (left mouse or Ctrl in `play_live.py`): the pistol fires every 15 tics, each shot costs a bullet (the
status bar's ammo counts down), rolls Doom's damage 5/10/15, and the imp flinches (pain rows, P_Random < 200),
dies on its health reaching 0 (death rows I-M, then a corpse), and ignores shots into its corpse.
- **The gun is a thinker** on a new **shot token** (after the pixels, before the imps' decision tokens): Doom's
  pistol rows (PISTOL..PISTOL4, info.c) in the same state table; A_WeaponReady / A_ReFire jump to PISTOL1 while fire
  is held and ammo >= 1; A_FirePistol fires. Player inputs `wst wtics prnd bfire` (`GAME`), copied back from the
  shot token's `nwst nwtics nam nprnd`.
- **Hitscan = the crosshair pixel.** The sprite list now carries each entry's id; every pixel outputs `shid`, the
  id of the sprite it shows (0: none); the shot token reads it from the one pixel flagged `iscross` (view centre,
  row 84 of 200). So the bullet hits exactly what is drawn there, see-through gaps and grates included, and passes
  over a fallen corpse. No vertical autoaim yet (Doom aims up and down at targets; ours needs the imp on the
  crosshair row); no spread on refire.
- **Random numbers:** Doom's own 256-entry table (from id's m_random.c) as a table; `prnd` counts tics 0..255; each
  use reads at `prnd + a fixed offset` (the shot: +0, imp m's pain roll: +1+m). Precomputed columns (`v3 = v % 3`)
  stand in for arithmetic on the draw.
- **Damage sum (`thinker.sum_read`), equal weights + a count:** sources and the target's own key score the same, so
  the read is sum/(n+1) and, in a second channel, 1/(n+1); n is read off by steps (up to `NSRC` = 16 sources a tic),
  sum = first * (n+1). Exact whatever the norms do. **The anchor version failed:** an anchor 2^20 x heavier gave
  10.12 for 10 (1.2% high): a weight ratio is only as exact as the score scale, which norms shift slightly. Scores
  stay at 50 (< 104): never hard-picked.
- **Decision tokens** now own the imp's state: they read its thinker step, health `mhp`, the damage sum and a pain
  roll, and output `nmst nmtics nmhp` (pain or death: a jump taken next tic).
- **Sprite table:** the monster's image is a table read at row frame * 8 + rotation (`spr_rows`: texture id, size,
  offsets, mirroring) instead of 32 hard-wired combinations; frames A-M are textures now (249 of 256 ids; gib frames
  N-U wait for 3-digit ids).
- **Bug found on the way (engine):** the probe decides which prefix keys a head can ever see: those non-zero in a
  dimension some probe query uses. Table key `1 - k^2` is 0 at row 1, so with every probe query at row 0 (the gun)
  row 1 was dropped for good and the gun stuck there. Now `0.5 - k^2` (never 0). Watch for this with any prefix
  table whose probe queries all sit at one index.
- Checked: `shoot_test.py 40 25 16 120`: 120 tics vs a Python reference (weapon rows, ammo, random index, damage,
  health, pain/death jumps), all match; damage exact. `exp/shoot_test.png`: walk, pain, fall, corpse.
  `play_live.py 160 100 16 imp` runs headless. (Scripts hang on exit, even with os._exit: kill the tree by PID.)
- Not yet: sound, vertical autoaim, imps shooting back (A_TroopAttack, fireballs: a moving thinker + box against
  things), the player's health.

### Gun animation, muzzle flash, face (2026-11-04)
- **Texture ids past 256:** the high digit of a texture id takes as many values as needed (`nhi()`: ceil(n/16), at
  least 16); 258 textures now. A few more one-hot steps per fetch, nothing else.
- **Gun:** every gun frame (PISG A-C), alone and with the flash (PISFA0) on top, is pasted on one canvas in screen
  coordinates (texdata `ui['gun']`, `ui['gcanvas']`), so a pixel's place on it is static and only the texture id
  changes. The flash is Doom's second psprite: its own thinker (PISTOLFLASH 7 tics -> LIGHTDONE), set going by
  A_FirePistol. Table `psp`: state * 2 + flash -> texture. The shot token outputs the next frame's texture `nwtid`
  (copied back to `wtid`; pixels read it in the player broadcast). While the flash is lit (`xlight`) every sector is
  one light level brighter (A_Light1) and the gun is drawn at full light.
- **Face (Doom's ST_updateFaceWidget, part):** dead; rampage after fire held 70 tics; else looking straight / right
  / left at random (Doom's table, P_Random % 3) for 17 tics; pain level 4 - floor(min(hp,100)*5/101). The 42 faces
  sit on one canvas size backed by the bar, 16 to a texture (an atlas: 3 textures instead of 42, ~6k prefix tokens
  instead of 86k); table `face`: index -> atlas texture and cell; the face pixels add the cell's offset to their
  static place (no multiply). State `flook fcnt frage`, picture `ftid fu0 fv0`, all on the shot token, copied back.
- **Engine bug found:** the probe scores 4096 queries x all texture keys at once; with 258 textures that passed 2^31
  entries and the GPU's nonzero() overflowed (asked for 33M GiB). Query chunks now keep score blocks <= 2^30.
- Checked: `shoot_test.py 160 100 16 80`: all 80 tics match the reference; frames show the gun frames, the flash and
  the brighter room; face crops show it looking around, then the rampage face.

### Imps fight back, player damage (2026-11-04)
- **Movers:** imps and one fireball slot per imp share `monster_stage` (proposals, line-copy tests, one decision
  token each; `nmovers('imp'|'ball')`). The sprite table holds every type (`spr_base`: each type's first row; `msb`
  per token) and a last "no picture" frame (present 0: a fireball not in flight). Fireballs are fullbright sprites
  whose height is their own (`mz`).
- **Imp brain:** A_Chase steps, or with `mcnt` (Doom's movecount, rerolled P_Random % 16) out, attacks: always in melee
  range (60), else when P_Random() >= min(200, P_AproxDistance - 64) (P_CheckMissileRange minus sight). The attack
  rows face the player exactly (unit vector: control.recip_ of the approximate distance, two Newton steps to length 1).
  A_TroopAttack: scratch (P_Random % 8 + 1) * 3 in melee range, else the fireball (P_SpawnMissile: 32 up, half a step
  out, speed 10 along the aim; the fireball's decision token reads its owner's throw).
- **Fireball:** flies while in its flying rows; Doom's missile line rule (blocking flags don't stop it; a one-sided
  line, too low an opening, a ceiling under its top or a floor over 24 above it do); explodes there, or on touching the
  player (boxes 6 + 16, heights overlap), dealing (P_Random % 8 + 1) * 3.
- **Player's last token (`player_stage`):** `sum_read` of every scratch and fireball hit (with the sum of where they
  came from), health (clamped at 0), and the face (moved here from the shot token): hurt -> ouch over 20, else
  head-on (within 45 degrees: the rampage face) or turned left / right, for 35 tics. Dead: the gun stops.
- **Host copy-back in one place:** `af.FEED` / `af.Feedback` (copies and rounds, computes nothing); play_live,
  shoot_test, attack_test use it.
- **Engine soundness fix, `attend(keyon=[input flags])`:** the probe frame decided which tokens can supply keys from
  their values, so a key that is exactly 0 on the probe frame (no fireball touching the player yet; no line blocking an
  imp yet!) was dropped for good. Heads now declare their key tokens; the engine takes candidates from those flags.
  Used for the damage sums and the movers' "blocked" reads. (Before this, an imp could in principle walk through a
  wall that blocked no mover on the probe frame.) keyon channel ids must be remapped by compiler.finish (they were
  not at first: the engine gathered out of range and the GPU hung).
- **Constant-norm hazard:** squared map distances on every token (walls included) reached 1e8 and broke the constant
  norm ("prefix: its norm differs"); a wide piecewise-linear 1/sqrt ladder cancelled 3e13-sized terms. Use
  control.recip_ (ramps that switch off) and keep per-token values far below 3e7. `exp/norm_diag.py` finds the token
  and channel.
- **Runs:** `exp/run.py SECONDS script args` (hard deadline, kills the process tree, dumps the Python stack 15 s
  before; also kills scripts that finished but hang on GPU teardown). Owner: every run gets a timeout.
- Checked: `attack_test.py 40 25 16 120` (attacks, fireballs at 10 a tic, hits 3 and 12, face reactions),
  `shoot_test.py 40 25 16 120` all match, `imp_test.py` 48 tics match (reference now knows the attack rule),
  `play_live.py 160 100 16 imp` headless 60 frames. One uncached 160x100 play_live hung in capture's warm-up once
  (not reproduced; cached runs fine).
- Not yet: imps blocking each other, fireballs hitting other monsters (infighting), the player's death view, sounds,
  the fireball's vertical aim.

### Sight, Doom's chase directions, the cache filling the disk (2026-11-04)
- **Sight (P_CheckSight, simplified):** on the line copies, imp m's eye (z + 42) to the player's (z + 41) crosses the
  line, and the line is one-sided or closed or its opening lies wholly above / below both eyes (grates see through).
  The decision token reads "any copy blocks" -> `nmsee`, copied back to `msee` (used next tic). Waking (A_Look):
  seen in its front half or within melee range, or a shot heard (the muzzle flash) within MWAKE. Attacks need sight.
  `attack_test` behind a wall at (-572, 208): 0 attacks in 100 tics; in view: attacks as before.
- **Chase (A_Chase + P_NewChaseDir):** each imp keeps `mdir` (Doom's 8 movedirs; 8 = none) and `mcnt`; it walks its
  direction while movecount lasts and the step is free, else picks: diagonal towards the player, the two axes
  (swapped when P_Random() > 200 or |dy| > |dx|), the old direction, all 8 in a random order, the reverse; never the
  reverse before the end; a new direction draws movecount P_Random() % 16. A step is free when no line blocks it and
  it does not run into the player (solid, boxes 20 + 16: no more MSTOP). After A_TroopAttack (MF_JUSTATTACKED): a new
  direction and movecount, so it walks before attacking again. The line copies test each imp's box in all 8
  directions; one read brings all 8 bits (averaged over the copies that block any: non-zero only if some copy blocks
  that one), replacing the three reads. Behind the wall the imp now walks along it and searches (it stood still).
- **The disk was full:** `.cache` had grown to 134 GB (every code change makes new keys; engines are 1-5 GB) and
  drive D: had 19 MB left. Scripts that "hung at exit" were stuck on that; with space they exit on their own. The
  cache now keeps its newest entries up to `CACHE_GB` (20) and drops the rest (by modification time; a load touches
  the entry; Windows keeps no access times: the first trim, by access time, dropped the newest engines instead).
- Checked: imp_test 48 tics (its imp now sees the player: msee is not copied back there), shoot_test 120 tics,
  play_live 160x100 headless 60 frames.

### Full res fell to <3 fps after the gameplay; back to ~50 ms (2026-11-04)
Four causes, found with `play_live`'s per-phase timing (logged every 30 frames), `graph_prof.py W H K top imp` (plans as
play_live does; `imp`: its cached engine) and `group_units.py W H K imp [layers]` (units per token group; GU=g:l lists
a group's units by source line):
1. **The hidden width doubled.** At 320 wide the renderer alone needs ~16k channels (column and pixel one-hots grow
   with W); the gameplay pushed it to 16,418 > 16,384, and the next allowed width (m * 4^j) is 32,768: an 8.8 GB
   residual, everything memory-bound twice as slow, and the out-of-memory reports. Fix: the gameplay stages (shot,
   movers, player) share a channel pool ('game'): 14,137 channels. (Pooling the early mover-thinker block too saved
   little.) **Watch the channel count at 320 wide: ~2,200 left.**
2. **Pixels computed the gameplay.** `Engine.plan(x, rows, chans)` made every planned row need every output channel,
   so the 64,000 pixels ran ~1,300-1,560 mover units in layers 3-6 (60-100M token-units each). Now `plan` takes
   `[(rows, chans), ...]`: pixels need ballast + rgb, each game token what is read from it (`Feedback.plan_outs()`).
   Layers 3-6: 60-100M -> < 5M token-units. (The tests still plan the old way: they read debug outputs.)
3. **A fresh plan left GBs of probe data on the GPU** and the card spilled into system memory (frames 2-5x slower,
   erratically). `planned()` now drops a freshly built engine and loads the saved one: a session starts clean.
4. **The cache key hashed the script** (play_live etc.), so editing a host script replanned (6 min at full res). The
   main script is no longer part of the key (sprite moves are in it separately).
Result: 320x200 with the imp: network ~50 ms, copy-back 2 ms (~19 fps), 13.9 of 20 GB.
Also: ROCm's nonzero() miscounts past ~2^30 entries (it asked for 33M GiB twice); the engine chunks it (`_nz`).
**Planning time** (full res, 16k wide): engine setup 37 s, prefix bank 8 s, probe frame 140 s -> **35 s**, groups /
lookups / fused kernels 20 s, save 7 s: ~4 min -> ~1.75 min. `exp/probe_prof.py W H K [imp]` (PROBE_PROF=1: every
head and MLP of the probe timed): 134 of 139 s were the three texture fetches (64,000 pixels x 534k / 188k texture
keys, scored densely). Two exact changes: (1) a query's PK = 64 best keys give its answer when the 64th scores >= 104
below the best (every other weight is exactly 0 in fp32; the margin record comes from the same top two); queries that
are not that sharp take the dense path (at full res: 9 rows); (2) score blocks of <= 2^28 entries (a 4 GB block beside
the residual spilled into system memory: 40 s -> 17 s for the main fetch); and no causal mask where no key comes after
a query (prefix keys). snap.py cmp at 160x100: 0 of 16,000 pixels differ in 3 views. Sampling pixels in the probe
was rejected (quiet bugs: keys only unsampled pixels see would be dropped).
**Engine setup 42 s -> 13 s** (full res; `exp/setup_prof.py`): 31 s were a dense round trip, the compiler's sparse
attention specs written into dense D x 16k matrices by stock.fill and scanned back by Engine (nonzero, unique). Now
`stock.build_attn` also gives a sparse view per layer (`model._sparse(i)`: what fill writes, as {(row, col): value})
and Engine builds its heads from it (`Sparse.coo`, values rounded to float32, row-major order as nonzero gives them);
the MLP from the compiler's sparse matrices. `exp/setup_check.py`: identical to the dense read, entry for entry and in
order; snap.py cmp: 0 pixels differ. The stock model is unchanged (the "runs in plain transformers" check).
**Planning now:** full res ~13 + 35 + 20 + 7 s (~1.3 min, from ~6); 160x100 plans in ~37 s.

### Open from the owner's playtest (2026-11-04, after imps fight back; all done 2026-11-05, see below)
- **Imps don't collide with solid things** (barrels, pillars, lamps: the player's movement tests them, the movers' line
  tests do not: `lw` excludes the thing copies), nor with each other. They walk through grates (possibly the same
  cause, or a grate line not flagged blocking: check) and won't walk onto the "beds" in the start area.
- **An imp keeps its starting sector's floor** (no sector change on crossing a line): its step / dropoff test uses
  the wrong floor after it changes sectors. Likely the "beds" (if they are raised floors) and possibly the next item.
- **Imps sometimes phase through walls.** Not reproduced yet: write a test that walks imps around and flags any
  move that crosses a one-sided line.
- **Bullets stop at fireballs.** The shot hits whatever the crosshair pixel shows; Doom's hitscan passes through
  everything not MF_SHOOTABLE (fireballs, corpses, decorations). Fix: the crosshair pixel picks the nearest shootable
  sprite behind any non-shootable ones (a shootable flag per sprite: live imps; barrels later). Only the crosshair
  pixel computes it (per-row planned outputs).

### Structural planning (2026-11-05): big-picture item 4, done
The probe frame no longer decides which tokens supply keys. `Engine._structure(x)` (run by plan when `eng.writable`
is set; `af.engine` sets it from `af.writable(c)`) works out, from the weights alone, which channels can ever be
non-zero on which tokens:
- **What the host may write** is declared: `af.writable(c)` = [(flag channels, input channels)]: on rows where a flag
  is non-zero those inputs may change (the FEED copy-back on the player and movers, the buttons, sector world state).
  Any other input that is 0 in the embedded frame is 0 forever. That declaration is the whole assumption.
- **Exact zeros only:** tokens are grouped by input pattern (which inputs can be non-zero: 3,600 patterns at full res);
  per layer a unit is 0 where all its gate inputs are 0 (silu(0) = 0) or all its up inputs are; a head's output is 0
  where its gate provably stays shut (gate inputs all constant: its exact value); channel-reuse clears (compiler
  `_reuse`: constant gate, one channel in and out, factor -1) empty their channel. Everything else counts as maybe.
- **Per head:** candidates = tokens whose key can be non-zero; the query dims any open query can use; visible = the
  candidates whose key can meet those dims. The probe then uses these sets (keys 0 on this frame are still computed
  and scored) and only measures margins, hard picks and lookups as before.
- **Checked on every plan:** the probe's actual open queries, non-zero keys, query dims and visible keys must lie
  inside the structural sets, or plan raises ("unsound"). This caught one real case on the first run: a clear
  leaves ~1e-35 where a cancelling product left dust (fp32 underflow inside the clear), so "zero" means |x| < 1e-20
  (`DUST`).
- **Result:** 0 pixels changed (snap cmp), imp_test 48/48, shoot_test 120/120, attack_test identical tic for tic.
  Frame time unchanged at full res (58.8 -> 59.4 ms in graph_prof, noise); planning +4.3 s (the analysis).
  Widened 20 of 100 heads: the keyon heads (~1,370 line copies, as keyon already forced) and the three column-peel
  heads (+200 sprite keys each: the analysis cannot prove an off-screen sprite stays unlisted; cheap). Every gate's
  open set is provable (no "cannot prove shut" heads): the probe's open queries are the structural ones.
- `keyon` is now only a cross-check (plan logs candidates outside a head's keyon flags). `STRUCT=0`: the old way.
  Debug tools: `exp/struct_trace.py W H K row layer head` (why a token is a candidate), `exp/struct_sound.py W H K row`
  (first layer where a token holds a non-zero the analysis calls 0), `exp/head_of.py` (which attend is head (l, h)).
- Not done: token groups and units per group could also come from the structure (they already follow from the open
  and visible sets, which are now structural); probe-free planning would still need margins (hard picks, lookups).

### The owner's playtest items, done (2026-11-05)
- **Wall phasing: not a movement bug.** `exp/imp_phase.py W H K [tics] [walk]` wakes every imp and checks every move
  against Doom's rules in Python (box touching a blocking line, the centre crossing a one-sided line, too low an
  opening or too high a step, solid things, other imps, floorz). 600 tics (player walking a loop), 2,595 moves: no
  wall or opening violations, before or after the fixes below. What did look like phasing, in the renderer: a
  sprite picture is wider than its thing (attack frames: arms out), and the per-column depth test cut it where it
  crossed a wall's line (sinking into walls it stands against; poking through walls it stands behind). Now Doom's
  rule (R_DrawSprite): a wall hides a sprite only when the sprite's centre is behind the wall's line (the line's
  inverse depth on the centre's column, `ia + uT ib`; sprite slots carry uT, wall slots ia, ib), and never when the
  wall is > 32 units behind it at this column (Doom skips segs wholly behind: a line's far extension must not clip).
  `exp/sprite_wall.py` shows it (an attacking imp against the start room's north wall, seen along it). 0 pixels
  changed on the snap views; one more layer (64), +2 ms at full res.
- **Grates:** every grate line is flagged blocking or has an opening under 56 (the start room's, line 1052: 40), so
  Doom blocks them too, and the movement check confirms the imps never cross one.
- **Solid things and other imps block imps** (PIT_CheckThing): thing copies test each step's box (strict overlap,
  Doom's things are infinitely tall; fireballs explode on them too). Imps: each decision token reads every mover's
  position and liveness (one equal-weight read); a step towards a live imp within 56 per axis is blocked (the boxes
  touch at 40, and both may step in the same tic: Doom moves them one after another), a step away is free (so
  overlapping imps part). Fireballs still pass other imps (Doom: they explode on them without damage; not done).
- **Floorz (the "beds", and sprites drawn at the wrong height):** an imp kept its spawn sector's floor. Now Doom's
  floorz (P_CheckPosition), on the line copies in parallel with the existing reads (no extra depth): the highest
  opening bottom of the two-sided lines the box touches (a max-read: keys 2 + bot/256, the own key 1 means "none");
  touching none, the centre's sector floor `mcf`, which only changes when the centre crosses a line (and the box then
  touches it): the centre-side floor of the nearest touched segment (a second max-read, keys 2 - distance/64; the
  distance to the segment, not the line: a short segment's extension once won and gave the wrong side). One tic of
  lag right after a step (computed where the imp stood this tic). `mz` is now every mover's bottom: the sprite's
  height too (texdata: imps' af18 = 0). New inputs `mcf`, `llen` (line length); FEED copies `mcf`. The embed takes an
  imp's floor from its sector id (tests move imps and set only 'sec'). imp_phase: 919 checks off the spawn floor,
  all equal to Doom's floorz.
- **Bullets pass what is not shootable** (MF_SHOOTABLE): sprite field 13 (unused for sprites) = shootable (a live imp;
  `shoot` input: barrels, which only stop bullets for now); the crosshair aims at the first shootable sprite in front of
  the wall, folded into the same step as visibility (no extra layer). `exp/shoot_through.py`: the crosshair shows a
  lamp, shots hit the imp behind it until it dies, then the one behind that.
- Still open: an imp's light comes from its spawn sector (sprite field 12 via its static 'sec'); fireballs vs other
  imps; barrels have no health; Doom's pistol spread on refire (the crosshair is always exact).
- Channels at full res: 15,327 of 16,384 (the cliff is close: pool new gameplay stages, see big-picture item 5).

### The play recorder (2026-11-05, the owner's suggestion)
play_live records every tic without stopping (`exp/playrec.py`): the host's inputs for that tic (af.writable's
channels on the player and mover rows, ~1.5 KB a tic) to `exp/recs/rec_<time>.npz` (saved every 350 tics and at the
end), and a readable line per tic to `logs/play_<time>.log` (player position, angle, health, ammo, buttons; every awake
imp's state, position, floorz, health; flying fireballs). F2 in the window writes a MARK line. `exp/replay.py REC|last
[t0 [t1 [step]]]` rebuilds those tics exactly (a picture, or a numbered contact sheet) and checks the recording against
the network (the copy-back must give the next recorded tic: "matches" over a 120-tic headless run). So: play, press F2
when something looks wrong, then point at the tic numbers in the log. REC=0 turns it off.

### Channels, grate list, spans (2026-11-05, owner awake: "do both")
Full res, graph_prof (layers only; play_live copies only dirty rows): 46 -> 41 ms; channels 15,327 -> 13,111; pixel MLP
units 2,681 -> 1,379; layers 64 -> 64 (61 before spans); every step checked by snap.py cmp (a few boundary pixels) and
the gameplay tests.
- **Column index by the table trick:** pixels found their column through 320 one-hot inputs (x0..x319); now `pxi`
  and the column tokens' keys `ck1, ck2, ckpad` (thinker.read's 2ik - k^2). -316 channels, 0 pixels changed.
- **Grate list** (`KG=4`, peeled like sprites from the lines with a see-through middle, `issee`, checks `chkg#`):
  the wall list's entries no longer carry posts (10 per entry, tested by every pixel). A grate shows where the pixel
  is in a post, inside its line's opening (not its own upper/lower wall) and no solid is strictly nearer; sprites
  behind a visible grate are hidden by column-precomputed depth flags. -4 layers, -20 heads (post fetches).
- **Spans:** per column the wall list's entry k stops rows below `lo_k` and above `hi_k`; with `B_k` = running max of
  lo (Doom's floorclip) and `T_k` = running min of hi (ceilingclip; a 4-round Hillis-Steele scan on the column), entry
  k owns `[B_k-1, min(B_k, T_k))` from below and `(max(T_k, B_k), T_k-1]` from above; the run between `B_K-1` and
  `T_K-1` (nothing stops) goes to the last entry (no wall: fuzz, as before). 2K+1 span tokens per column (after the
  columns, before the pixels: `isspan`, `spk#` its entry, `slo/shi/smid`) read their entry's fields from the column
  (K heads into shared channels) and key their run: `[a+b, -ab]` scores `-(v-a)(v-b)`, > 0 only inside; empty runs
  -2; plus the column's id digits (`cxh#`, `cxl#`, 2 per matching digit). A pixel's one read of the spans is a
  bucketed lookup (the engine found it: 320 buckets of 33, every query a unique match). The pixel then only splits
  floor / wall / ceiling by the run's floor and ceiling stops. The untextured renderer keeps the old per-slot path.
- Left per pixel: sprite posts (KS 8 x MAXP 10: 320 units) and grate posts (160). Raising K is not free: the peels
  are sequential (one layer each).

### Native texture sizes (2026-11-05, the owner's suggestion)
Every wall texture, flat and sprite is stored at its own size: its own columns (the renderer keeps its stored u,
0..TS wrapped by the period tokens; a texture's columns sit TS / width apart in the fetch's nearest-column keys, so a
64-wide texture has 64 column tokens and a 256-wide one keeps its detail) and its own rows (walls and flats tiled to
128 rows: Doom wraps a wall column at 128; v is in texel rows: `sy` = 1, flats v = -Y SC; sprites keep their height,
unwrapped). The status bar, digits, face atlas and gun canvas stay resampled to TSxTS (their screen coordinates are
built for it). `texdata` returns per-texture arrays and `vsc` (stored rows per map unit); `af.tex_tokens(ids)` builds the
prefix tokens per texture. Texture tokens 723,685 -> 327,401; full-res layers 41 -> 38 ms. The bar, face and gun now
sample HALF on (as the scene): their whole-number coordinates had tied two texels, so the main fetch stayed soft (93%
clear) and the bar's labels blended; now it picks hard and the bar is crisp. Not Doom-exact: a texture shorter than 128
repeats from row 0 at 128 (Doom: garbage, "tutti-frutti").

### World state: doors and lifts (2026-11-05, the owner's suggestion)
- **Sector decision tokens** (`sdec`, one per sector, at the end; `issd`, `sdid`, digits `dzh#/dzl#`, static `stag`,
  `sdtop` = lowest surrounding ceiling - 4, `slow` = lowest surrounding floor, `shome`, the sector's box widened by the
  player's radius `sbx0..sby1`; `af.world_data()`) run Doom's sector thinkers in `world_stage`: a mode per sector
  (`smode`: 0 none; door 1 opening, 2 waiting 150 tics, 3 closing, 4 opening for good, 5 open; lift 6 down 4 a tic,
  7 waiting 105, 8 up; 9 floor lowering 1 a tic), `stimer`, `sspd` (2, blazing 8), outputs `nsf nsc nsmode nstimer
  nsspd`, copied back into the sector tokens (FEED `sdec -> sectors`; `issec` marks sector rows: af.writable).
- **Triggers** on the line copies: the use button (`buse`: space or E in play_live) casts a 64-unit ray (P_UseLines),
  entering a line from its front, with a usable special (`luse`: manual doors 1 and 117 open their back sector `lbid`;
  switches 62 lift / 23 floor-lower act on sectors with their tag `ltag`); walking over a line (the last step,
  `opx, opy` -> `px, py`, crossed it: 88 lift, 2 door open for good). Each decision token reads both events with a
  max-read (its own key 1: "nothing happened"). A closing door reopens while the player is in its sector's box.
- **The player rides them:** the player's sector is tracked by id (`psid`: crossing reads carry the destination
  sector's id) and its floor and ceiling are read live on the final token every tic (control.py), so lifts carry the
  player (on the way up one tic behind: 4 units low while rising; Doom moves the player with the floor in the same tic).
- Tests: `door_test.py` (line 537: every tic of a use, open, wait, close, reuse vs Doom's T_VerticalDoor; the player
  then walks through), `lift_test.py` (line 593, walk-over 88: every tic vs T_PlatRaise), `ride_test.py` (the player
  follows the lift). All match. Not done: keys (the blue-key doors 26 stay locked: no pickups), the exit (11), monsters
  opening doors, lifts reversing on a blocking thing, W1 lines firing only once, switch textures changing.
- The status bar at 160x100: each screen pixel covers 2x2 bar pixels; a single sample lost the face's pupils or the
  ammo box's border (owner's reports). The bar, digits, face and gun are now pre-filtered for the render size
  (`texdata.ui_k`, `box`: each stored texel holds the box one screen pixel covers) and each screen pixel samples one
  texel at its centre: a clean half-size bar, unchanged at 320x200, no texel ties (the main fetch picks hard).

### Wall-list slots (2026-11-05, a finding from another session)
The peel has no occlusion test, so every line a column's ray crosses takes a slot, visible or not. Lines that draw
nothing (`af.invisible_lines()`: both sides the same floor, ceiling, flats and light, no middle texture, no moving
sector; 16 lines) are left out of the peel keys (`nopeel`): at the start 12 -> 8 columns ran out of 16 slots, 11 black
pixels filled. Over the whole map (292 thing positions x 8 angles, 160 wide): columns that run out at K=16 1.54%,
K=20 0.46%, K=24 0.09%, the worst needs 31. Since spans, K costs only the peels' layers: full-res layers 39 / 40 / 43 ms
at K 16 / 20 / 24. play_live's default is now K=24 (owner's choice, 2026-11-05). Another 34 lines change only the flat or light (same heights): a
short "flat boundary" list (like the grates) could take them out of the wall list too (0 overflows at the start).

### Wall-list groups: peeling in parallel (2026-11-05, the owner's idea; built, measured, off by default)
`WG=6`: the wall list as 6 groups (line index mod 6), each peeled ceil(K / 6) deep side by side (shared coverage keys;
a line of another group carries -LAM in the group's penalty dimension, `wng#`, below the empty fallback; each group's
own 'taken' channels), per-group spans, and per pixel 6 bucketed lookups (one per group: keys gated by `spg#`) then the
nearest answer (pairwise depth tests, nearer_than's scale; ties: the lower group). Matches ground truth exactly as the
single list does (ml.truth: 0.27% / 0% at view 2; snap vs sequential K=24: 1 pixel). Over the map, overflowing
columns: 6x6 0.18%, 6x7 0.03%, 8x6 0.06% (sequential: K=20 0.46%, K=24 0.09%). But it is slower at full res: 6x6 is
58 ms of layers vs 40 (K=20) / 43 (K=24) sequential: a peel layer with 6 heads over all 1,376 walls plus 6 entries'
column work costs ~2.6 ms (vs 0.55), and the 6 pixel lookups 4.9 ms. The per-entry work, not the depth, sets the cost
here. So `WG=1` (sequential) is the default. Found on the way (kept, both modes):
- an empty peel takes the fallback (the player token): its entry is garbage. Walls now carry their `isw` in the payload
  (`RW`), and an entry without it blocks nothing (a running total read later shows the group's final count, not the
  count at that peel: that version failed).
- the spans' sentinels are +-1, not +-2: a run's key term -(v - a)(v - b) must stay <= 1, below one column digit's
  score 2 (an empty group's run [-2, 2] scored 3.8 and beat the right column's run).
- clamp1 on values ~1e6 (depth differences x 1e6) breaks in fp32: keep the step inputs as nearer_than scales them.

### Where the slot discussion landed (2026-11-05)
- Parallel wall-list groups (above) pay for steps, but the cost is the per-entry column work; dropped for now. Ideas
  discussed and not built: column-group tokens (one token per group per column, so one head serves all groups: more
  queries in one kernel, not more kernels), and an all-pairs "final round" over the 36 winners (each entry computes the
  max / min bound of the entries in front of it directly, then spans and one pixel lookup as today).
- The need for slots is local (lines a ray crosses before a solid wall), not level size. What grows with level size is
  each peel step's cost: every step scores every line in the level. **Recommended next for bigger levels:** a
  precomputed visibility table (per sector: the lines that can possibly be seen from it, Doom's REJECT / PVS idea) so
  each peel considers a few hundred lines. **For raw speed:** big-picture items 2 (per-group residual storage) and 3
  (fusing runs of MLP-only layers).

### Pickups, keys, armour, palette flashes, more status bar (2026-11-05, gameplay step 1 of the owner's list)
Order agreed with the owner: pickups and keys, then dying and the exit, then the other monster types (E1M1 at skill 3:
10 shotgun guys, 4 zombiemen, 5 demons besides the 10 imps), then weapons (shotgun, chainsaw, fist, switching).
- **Pickups** (`texdata.PICKUPS`: health, armour, ammo of all four kinds, keys, berserk, soulsphere, the chainsaw) are
  the sprite tokens they already were, plus `ispick` and static inputs: the state each checks (`pn_<state>` one-hot,
  `pcap`; `palw`: always taken) and what it gives (`pg_<bucket>`, `texdata.PGAIN`). `pickup_stage` on the item's own
  token: touched when the player's last step ended with the boxes overlapping strictly (20 + 16; only after a step:
  P_TryMove), heights within [-8, 56], alive, wanted; output `ngone` (copied back into `gone`, FEED 'pick' ->
  'pickups'), and `gone` is subtracted from the sprite's present field (no longer drawn).
- **The player's last token** sums what was taken this tic (`thinker.sum_read`, one more read: up to 16 items a tic)
  and applies Doom's caps (health/armour to 100 never lowered, bonuses to 200; ammo maxima 200/50/50/300; keys; armour
  type: suits set it, a bonus gives type 1 if none). Ammo: the shot token's count after firing is read here, plus
  pickups (FEED copies `npam` now). Several items in one tic are summed (Doom: one at a time; only differs when caps
  interact in the same tic).
- **Armour** (P_DamageMobj): saved = damage / 3 (green) or / 2 (blue), at most what is left (then the type goes).
- **Palette flashes** (ST_doPaletteStuff): `dcnt` (damagecount: + damage, at most 100) red, else `bcnt` (bonuscount,
  + 6 an item) gold; both count down a tic. PLAYPAL's palettes are exact linear blends of the base towards one
  colour (fitted to < 1/255, `pal_rows`), so each pixel does colour * (1 - pf) + (ptr, ptg, ptb), status bar included.
- **Status bar:** every number of `texdata.UI_NUMS` (the three big ones and Doom's small ammo table, with its maxima
  pasted static), the key boxes (`UI_KEYS`: blue, yellow, red; skulls count as their card and show the card), the arms
  panel numbers (static: pistol owned). `exp/hud_snap.py W H K state=value...` shows the bar enlarged.
- **Locked doors:** 26/27/28 (DR with blue/yellow/red key) are usable only with the key (`lkb/lky/lkr`). E1M1's blue
  door (line 421, sector 71).
- **Bug found and fixed on the way: play_live never showed world state.** The engine's fused frames copy only the
  rows the host marks dirty, and play_live marked the player and monsters only, so doors and lifts (sector rows) moved
  in the network's outputs but never in what was rendered; the tests copied whole frames and passed. Feedback now
  lists every row it writes (`fb.dirty`), play_live uses it, and door_test, pickup_test and armour_test run as
  play_live does (graphs, dirty rows).
- Tests: `pickup_test.py` (17 walks onto items with set health/armour/ammo, every tic vs a reference written from
  P_TouchSpecialThing, every item in reach, palette included; the blue door without and with the key),
  `armour_test.py` (green, blue, running out, none; every tic incl. the red palette). All match; imp, attack, shoot,
  door, lift, ride tests still pass (shoot_test reads the shot's `nam` itself now).
- Cost: full res 43 -> 44 ms of layers (74 layers; x still 16,384 wide).
- Not done: weapons switching on pickup (chainsaw, berserk fist), backpack, other powerups, dropped items (monsters'
  drops), pickup messages and sounds, the face's evil grin.

### Dying, the exit switch and the tally, switch textures, nukage, secrets (2026-11-05, gameplay step 2)
- **Dying** (P_KillMobj, P_DeathThink, A_Lower, PST_REBORN): with health 0 the buttons do nothing (control_stage
  gates them; momentum keeps sliding with friction), the view height `pvh` sinks 1 a tic to 6, the player turns 5
  degrees a tic towards the killer (`kilx, kily`: where the last hits came from) and within 5 degrees faces it exactly
  (`dbg_kface`); only then does the red count fade (Doom keeps the red while turning); the gun drops 6 a tic to 96
  (`wdy`, the canvas sampled that much higher); no more damage is taken; imps lose their target (A_Look skips a dead
  player, A_Chase goes back to standing), fireballs pass the corpse, imps walk over it. Use restarts the level: the
  player's last token says `nreborn`, and `Feedback.apply` puts back the frame it first saw (Doom reloads the map).
- **The exit switch** (line special 11, `lexit`) starts the tally: Doom's WI_updateStats as a state machine on the
  player's last token (`wis` 1..10, `wip` pause, counts `wck wci wcx wct wcp`, -1 not drawn): a second's pause, kills
  +2% a tic to the target, pause, items, pause, secrets, pause, time and par +3 s a tic, pause, done; use or fire newly
  pressed (`pbu`, `pbf`) jumps to the end; at the end it restarts the level (Doom: the next map; we have one).
  Counters: kills (imps dying this tic, `c.kill`, summed), items (MF_COUNTITEM pickups: the `cnt` gain), secrets
  (special 9 sectors, found standing on their floor: `sfound` on the sector, by the sector decision tokens; counted by
  the last token reading the player's sector by id), level time (`ltic`, `lsec`; stops at the tally). Par 30 s.
- **The tally screen** is drawn by the pixels: WIMAP0 with the static words pasted on (level name, "finished",
  kills, items, secret, time, par), 64x50 tiles (each pixel's place static: `itid iu iv`); the numbers' glyphs
  (WINUM on a 15-wide cell, %, :) drawn over it through the gun's fetch (no gun on that screen: no extra fetch),
  per pixel its field (`in#`), digit (`ip#`), leading zeros (`ibz`) or sign (`isy`); the values `wn0..6` (percents,
  seconds and minutes of time and par, -1 hidden) from the last token.
- **Switch textures** (P_ChangeSwitchTexture, P_StartButton): a used switch line (11, 23, 62) shows its SW1 texture's
  SW2 partner (`texdata ui['switch']`: the side fields and the texture id delta); the line's copy holds `swon` (and
  an SR switch's timer: back after 35 tics), copied to the wall token. E1M1: the floor switch (23) and the exit.
- **Damaging floors** (P_PlayerInSpecialSector): nukage (7: 5), 5 (10), 4 and 16 (20) every 32 tics (`lmod`) while
  standing on the floor; through armour, red flash.
- **Bug fixed:** two names clashed (`ky` the yellow key vs the killer's place: now `kilx, kily`; `wcs` the chainsaw vs
  the secret count: `wcx`).
- Tests (all as play_live runs: graphs, dirty rows): `death_test.py` (every tic after death vs Doom: view, turn,
  red, gun, no damage, the imp standing; use restarts), `exit_test.py W H K [accelerate tic]` (every tic of the tally
  vs WI_updateStats, accelerate, restart; `exp/exit_test.png`), `switch_test.py` (the floor switch: SW2 shown and
  kept, S1), `hazard_test.py` (nukage: hurt at tics 0, 32, 64 through armour; a secret counted once). All match;
  every earlier test rerun and matching; a 120-tic headless play_live recording replays exactly.
- Cost: full res 44 -> 48 ms of layers (74 -> 76 layers; the tally's targets use the counts the tic started with, so
  they do not wait for this tic's kills: that alone was 5 layers, 2 ms). The tally's per-pixel digits cost the rest;
  they could be skipped outside the tally only with a second plan (not worth it yet).
- Not done: the screen melt between level and tally, the tally's sounds, "you are here" on the next map, monsters
  opening doors, crushing; the player's death scream and corpse (not visible in first person anyway).

### Vertical bar artefacts: a sliver run took the column (2026-11-05, owner's playtest snaps)
- The owner's two snaps (one wrong column each) were rebuilt exactly (fp32 = float64: the network's real answer).
  `exp/col_check.py snap.npz | x y angle` compares every pixel's wall (d0..d2) with truth25's ray cast and, built with
  `DBGCOL=1` (extra debug outputs; its own cache key), prints the bad column's wall list, its span runs and the run
  each pixel matched. The column's list and runs were right; every wrong pixel had matched a run of near-zero width
  (a door frame's lower run, [-0.0142, -0.0142)) whose `valid` step had overshot to 1.03: the key's penalty
  -2 (1 - valid) became a +0.06 bonus, above any real run's score (~0.005 for a far wall's narrow window). Fix: the
  penalty is -2 relu(1 - valid) (it can never reward).
- `exp/col_sweep.py W H K [poses]`: random poses, wrong-wall columns (pixels the ray cast credits to invisible lines
  are skipped: it credits floors to them, the renderer skips those lines). After the fix: K=24 0.04% of columns
  (5 single columns in 40 views, not yet looked at), K=16 0.66% (mostly lists running out of slots).
- The owner's snapshots were taken at K=16 (an explicit argument to play_live): use 24 (the default).
- `exp/play_doom.py`: real Doom (ViZDoom, freedoom1 E1M1, skill 3, status bar, real time) to compare by hand.
- A full-res DBGCOL compile/plan crashed the owner's PC (PSU power spikes, 2026-11-05; a new PSU is coming): keep GPU
  runs small until then.

### The other E1M1 monsters: zombiemen, shotgun guys, demons (2026-11-05, gameplay step 3)
- All 29 of E1M1's monsters at skill 3 now spawn (10 imps, 10 shotgun guys, 4 zombiemen, 5 demons); their state
  rows are Doom's (thinker.STATES: POSS, SPOS, SARG; MOBJ: health, painchance, radius 30 for the demon, speed 10).
  Sprites: texdata.MONTYPES (452 textures now; the high id digit grows with them).
- **Per-type constants for free:** a mover's type is known at compile time (`mover_types()`), so its speed, radius,
  pain chance and state rows are sums of its one-hot (`mone#` on mover tokens, `mdq#` on decision tokens): linear,
  no units. The thinker's jump targets take expressions.
- **Doom's A_Chase attack choice** for every type: a melee attack whenever in range and in sight (no movecount
  wait: the imp used to wait for it); else with the movecount out, in sight and P_Random() >= min(200, distance - 64,
  128 more for a type without melee, P_CheckMissileRange). Ambush monsters (MTF_AMBUSH, `mdeaf`) wake on sound
  only with sight.
- **Attacks:** A_PosAttack (one bullet) and A_SPosAttack (three pellets): spread (P_Random() - P_Random()) << 20, a
  hit when the monster sees the player and |spread| x distance x 2pi/4096 < 16 (the bullet passes within the
  player's radius; small-angle, within 2.5% at the widest spread), damage (P_Random() % 5 + 1) * 3 each;
  A_SargAttack: in melee range (P_Random() % 10 + 1) * 4. Bullets do not hit other monsters (no infighting yet).
- **Channels: monsters' own line copies.** Testing every mover's 8 steps, sight and floorz on every line copy made
  the channels grow ~265 per monster (12,543 -> 17,573: over the 16,384 cliff, 32,768 wide). Now the monsters run on
  their own copies of the lines (`mcp`, after the ordinary copies) in groups of `MSLOT` (10): each group's copies
  read their monsters into 10 slots (positions x group size: the read averages) and test those; each slot's radius
  and speed are constants of the group one-hot (`mcg#`); a decision token reads its group's copies with the same
  keys as before. Fireballs stay on the ordinary copies. 13,257 channels; the work per copy is 10 monsters, the
  copies 3x more (4,182 tokens).
- Tests: `monster_test.py` (a zombieman, a shotgun guy and a demon awake in the start room, the rest dead: every tic
  each one's next row and the player's damage vs Doom's rules with the same draws: all 160 tics, 11 attacks);
  imp_phase (29 monsters, 1,668 moves: no wall, line, opening, thing, monster or floor violations; per-type radius
  now); the imp tests pick the imp (mover order changed) and use its mover index for the draws.
- **Cost: full res 48 -> 61 ms** (it was 65: the decision tokens' 16 random draws now come from one read of
  `rnds`, a table whose row i holds every draw at i + offset, thinker.ROLLS: one head instead of 16, and offsets past
  255 wrap exactly; the 8 steps share their parts: the line side is the centre's plus a per-step constant offset, the
  box edges take 5 offsets per axis, the opening rule and the floorz box are computed once; the player's side of each
  line once for every slot's sight). What is left scales with monsters x lines (every monster's steps and sight
  against every line, ~45M MLP token-units in layers 1-6). Ideas: test only lines near each monster (needs a spatial
  index the plan can use), or let sleeping monsters skip the step tests.
- Not done: drops (zombieman: a clip; shotgun guy: the shotgun: with the weapons), gibs (X death frames), monsters
  hurting monsters (infighting), the reaction time (Doom: 8 tics before a first missile).

### Weapons and drops (2026-11-05, gameplay step 4)
- Doom's psprite rows (thinker.STATES, info.c) for the fist (PUNCH*), pistol (+ PISTOLDOWN/UP), shotgun (SGUN*,
  flash SHTF A/B: SGUNFLASH1/2) and chainsaw (SAW*; SAW3's 0 tics are 1 here: the thinker cannot chain two rows in
  a tic, so a chainsaw cycle is 9 tics, not 8); thinker.WEAPONS (0 fist, 1 pistol, 2 shotgun, 3 chainsaw).
- **shot_stage** (p_pspr.c): A_WeaponReady lowers when a weapon is pending or the player is dead, else fires with fire
  held and ammo; P_CheckAmmo out of ammo: the best weapon with ammo (shotgun, pistol, chainsaw, fist) becomes pending
  and this one lowers; A_Lower 6 a tic, at the bottom the pending one swaps in (its raise rows); A_Raise 6 a tic, then
  ready; A_ReFire again while fire is held (counts `refire`; the pistol spreads then). Weapon keys 1 (fist, or the
  chainsaw when owned), 2, 3 (`bw1..3`; play_live keys 1-3) set the pending weapon the same tic, before the psprites
  run (P_PlayerThink). Pickups set it a tic later (P_GiveWeapon: a new shotgun or chainsaw; berserk: the fist).
- **Hits:** up to 7 reads of the crosshair row's pixels by column (`qk1, qk2, qkpad` on those pixels, the table trick):
  the pellet's angle (P_Random() - P_Random()) << 18 is a column (u = tan: linear here, under 0.1 column at 5.6
  degrees); the read gives the shootable sprite shown there (`shid`) and its depth (`shd`; melee: within 64 of its
  edge, radius ~20). Damage: bullets and pellets 5 (P_Random() % 3 + 1), fist (P_Random() % 10 + 1) * 2 (x10 berserk),
  chainsaw (P_Random() % 10 + 1) * 2; the draws from one read of `rndw` (thinker). Per monster its own damage
  (pellets may hit several). Not done: autoaim up and down (a target must cover the crosshair row; Doom aims at
  any height), the fist and chainsaw turning the player to the target, monsters' bullets hitting monsters.
- **Pictures:** one canvas per weapon (texdata: native size, cropped to the view, every frame and flash combination;
  the pistol is now as sharp as Doom's); per pixel its place on each canvas (`isweap#`, `wu#`, `wv#`), chosen by the
  ready weapon; psp table row = state * 3 + flash frame. The big ammo number is the ready weapon's (`wam`, none for
  fist and chainsaw); the arms panel's 3 turns yellow when the shotgun is owned.
- **Drops** (P_KillMobj, MF_DROPPED): per zombieman a clip (5 bullets), per shotgun guy a shotgun (the weapon and 4
  shells: wanted when new or shells below 50); a pickup that follows its monster (FEED from its decision token:
  position, floor `mz`, health `dhp`), drawn and takeable once the monster is dead (`isdrop`).
- Tests: `weapon_test.py` (switching with and without the weapon, lowering, swapping, raising, the shotgun's pellets
  against what each column shows, the chainsaw and refire: every tic vs Doom), `drop_test.py` (a zombieman's clip and
  a shotgun guy's shotgun appear only at death, at the body, and give what Doom gives); shoot_test updated (the
  pistol's damage draw), death_test (the gun drops 6 a tic: A_Lower only).
- Cost: full res 61 -> 66 ms of layers (76 -> 79 layers: the shot token's chain of reads and decisions). Every
  earlier test rerun and matching.

### Next jobs the owner suggested (2026-11-05)
- **Native Doom texture sizes (done, above)** instead of everything resampled to 128x128: a visual improvement (no resampling blur
  or squash) and fewer texture tokens (most Doom textures are 64 wide; flats 64x64).
- **World state (doors and lifts done, above):** doors, lifts (elevators) etc., so the game is playable beyond the first area (sector heights are
  already editable tokens: edit_demo; needs specials, use button, movers as thinkers).

### qwenlab (github.com/DeepakSingh98/qwenlab, read 2026-11-05)
Qwen3.5-9B with 2,382 constructed layers appended (a tiny ML lab: trains six small transformers in DeltaNet-state
weight memories, AdamW in-circuit). Same toolbox as qwenTPU/QwenPU (DeltaNet heads as RAM, custom tick executor with
graph capture, fp64 reference to 1e-15). New framing: Qwen's own 32 layers stay intact and *talk*; it calls the lab
through a tool call (grammar-masked logits, a printer forcing the tool response), and lab positions skip Qwen's
layers. For us: "Qwen plays Doom through a tool call" is a possible stock-runtime / tweet variant.

### Big picture: where to go next (discussed 2026-11-04, end of day)
Speed and soundness levers, roughly by impact (owner agreed to note them; none started):
1. **Spans, the way Doom renders (done 2026-11-05 for solid surfaces, see above):** walls per column (one slice, top/bottom clip, texture step), floors and ceilings
   per row span (R_MapPlane: constant distance along a screen row, so the texture coordinate steps linearly). Column
   and row tokens do the geometry; a pixel only finds its span and fetches a texel. Per-pixel work drops several-fold
   and stops growing with K (frees K for the far grates). The tabled "column and row spans" item.
2. **Per-group residual storage (engine only):** the stock model needs every token to have every channel, the engine
   does not. Keep each token group's residual as its own block of only the channels it ever touches (pixels use a few
   thousand of 16k). Shrinks the 4.4 GB residual, the input copy and the norm bookkeeping, and makes the 16k-channel
   cliff a stock-model-only concern (the stock width could be 32k). Attention reads across groups need channel maps.
3. **Fuse runs of MLP-only layers per group (engine only):** pixels pass layers 42-48 with no attention at all;
   one kernel could run the stretch with values kept on-chip (a megakernel per stretch) instead of 7 launches and 7
   round trips through GPU memory. Attacks depth, our cost floor.
4. **Structural planning (done 2026-11-05, see above):** derive key candidates, token groups and units per group from the compiler (a value made by
   c.on(flag, ...) is 0 wherever the flag is 0: infer each channel's token kinds), as keyon does by hand; the probe then
   only measures margins. Removes the class of bugs where the probe frame decides structure (table row 1, damage keys,
   unseen walls) and speeds planning.
5. **Channel budget meanwhile (column one-hots done 2026-11-05):** ~2,200 left at full res. The column one-hots (x0..x319) could match by the table
   trick (2ik - k^2: 2 channels, not 320); pool every few-token stage by default.
6. **A spatial index for gameplay (Doom's blockmap):** today every line copy tests every mover in 8 directions
   (lines x movers x 8); movers could fetch only lines in nearby cells with a bucketed id lookup.
7. **Doom's low-detail mode** (160 doubled columns x 200 rows): halves the pixels, an authentic Doom setting.
8. **16-bit where safe** (texels, colours, flags; checked per stage with the precision checker): the frame is mostly
   memory-bound.
9. **The stock-runtime story:** close the loop with `generate()` (the model emits its next state as tokens: qwenTPU
   v2); compile MLPs into an MoE config (route by token-kind flags: standard runtimes then skip other kinds' units
   natively); move lookups into the DeltaNet layers (O(N); stock attention is the plain run's real bottleneck:
   67k x 67k per head). Other compiled-Qwen projects (Qwenputer/Locals, qwenTPU) also run custom executors for speed
   and treat the stock model as the definition; keep "the stock model gives the same frames" demonstrable.
Owner's picture of the architecture, for reference: tokens are rows of a spreadsheet, channels are its columns (named
variables, every row has all of them), a layer = attention (rows read from other rows: selectors) then MLP (each row
computes alone). Stages run side by side in the same layers; width = variables alive at once; channel reuse = register
allocation; our engine skips zeros, closed gates and unneeded units, so cost = work + depth + width, not idle capacity.

## The engine as it stands (2026-11-04, ~117 ms a frame at 160x100 with graphs)
`engine.py` runs a stock Qwen3_5TextModel from its weights, skipping provable zeros. What each piece does and what
it assumes (all plan-time decisions are made on one probe frame and fixed until the next `plan()`):
- **Building:** `stock.build_attn(c, lazy='cuda')` makes the dense layers one at a time; `Engine(model)` reads each
  into sparse form and frees it. Heads: one per attend, own q/gate/k/v slices; per-head beta via the key constant.
- **Prefix bank** (`set_prefix(P, rows, cols, vals)`): the first P prompt tokens (periods, 144k texel-block tokens)
  as per-head keys/values at positions -P..-1, built in chunks from compact inputs, plus each head's sum of all
  prefix values. Assumes pure data: no prefix token opens a head (checked in set_prefix) and none needs a unit
  (checked in plan: the prefix is a pseudo-token in the dependency analysis). Calls then take the frame tokens only
  (or a dense full input after `plan(x, prefix=P)`). Editing a prefix token = `set_prefix` + `plan` again.
- **Constant norm:** with the power-of-two ballast every token's sum of squares is the same constant; plan checks
  it (start and end of the probe, prefix included) and planned frames skip all norm bookkeeping.
- **Groups:** tokens grouped by which heads they open and supply visible keys to; per group only the MLP units that
  reach the requested outputs (`out_rows`, `out_chans`). A token kind that splits a group costs kernels.
- **Per head, fixed by the plan:** the open queries, the visible keys (keys computed only for them), whether the
  zero-score keys' values matter (`inv`; their count always goes into the denominator: no 0/0), the masked output
  weights, whether any visible key follows an open query (else no causal mask).
- **Lookups** (`_buckets`, `_bucketed`, `eng.lookups` reports): a head with > 1024 visible keys all before its
  queries whose key "id" dimensions (0 or one same value) bucket the keys; queries score patterns, then their
  bucket, top-k inside. Enabled only if >= 99% of queries have a unique best pattern and all of those reproduce the
  probe exactly (a verification over "the cases that apply" must also require that enough cases apply: the peels
  passed vacuously once). Compiler side: every lookup must have an exact match (`SEE0` for "nothing see-through";
  blocks start just after their boundary).
- **Top-k:** other planned heads with > 256 visible keys and no `inv` keep the 8 best keys (`TOPK`); few-key
  heads (movement's 15-answer average) stay exact.
- **Graphs:** `capture(x)` after plan records one HIP graph per layer; calls of the same shape replay them.
- **Where the time goes** (`exp/graph_prof.py`): ~40 layers at a ~2.5 ms floor (kernel count, not work), the
  post-test layer 12 ms, `start()` copy. Pruning units barely helps until kernels are fused (`nobar` measured 6%).
- **attn_full side:** `af.engine(c)` = engine + prefix bank; `layout()` positions count from the first frame token
  (`lay['P']` prefix size, `lay['N']` total); `embed()` returns frame tokens; `prefix_inputs(c)` the prefix.

## File map
- `precision.py`: fp32 against fp64, per op (see Bigger-picture item 3); `check_engine(..., prefix=...)` takes the
  prefix bank (render_prec passes `af.prefix_inputs(c)`; 40x25: movement outputs exact to ~1e-9, 14 tie pixels).
  Drivers: `exp/control_test.py N seed stock prec [engine]`, `exp/render_prec.py`; `exp/row_probe.py` prints debug outputs along a pixel row (fp32 and fp64);
  `exp/engine_vs_stock.py` compares the two runtimes along a walk.
- `exp/snap.py`: before/after renders for big changes; `exp/edit_demo.py`: edit sector tokens, render.
- `ranges.py`: compile-time ranges and worst-case fp32 error per op (see Compile-time precision); `exp/ranges_test.py`.
- `compiler.py`: Circuit ops `mul`, `step`, `cstep`, `sel`, `relu`, `pwl`, `clamp1`, `buf`, `read` (DeltaNet) and
  `attend` (full attention); the ballast B.
- `stock.py`:
  - `build` / `build_tex`: the old design, DeltaNet reads;
  - `build_attn`: full-attention layers.
- `engine.py`: the fast engine (see "The engine as it stands").
- `world.py`: `Level`, `leaf_at`, `sector_at` (BSP walk), `floor_under`.
- `wad.py`: the WAD reader.
- Current experiments, in `exp/`:
  - `attn_full.py`: the renderer;
  - `texdata.py`: textures and flats;
  - `truth25.py`: the brute-force reference;
  - `real.py`: the ViZDoom comparison;
  - `control.py`: movement and collision; `control_test.py` (the stage alone against move_ref or ViZDoom);
  - `move_ref.py`: movement in Python (the reference); `move_probe.py`, `move_cmp.py`: against ViZDoom;
  - `play_net.py`: closed-loop play beside ViZDoom;
  - `play_live.py`: the live window (WASD, mouse; `IMP=1` an imp in front; `FRAMES=n` + `SDL_VIDEODRIVER=dummy`
    headless); `frame_time.py W H K [frames] [prof] [graph] [nobar]`; `pickup_test.py`, `armour_test.py`, `hud_snap.py`
    (pickups, armour, the status bar); `death_test.py`, `exit_test.py`, `switch_test.py`;
  - speed tools: `graph_prof.py` (each layer's graph timed, lookups found), `head_time.py` (each head eager),
    `pixel_units.py` (a pixel's MLP units by source line), `kernel_prof.py` (torch.profiler: useless on this build);
  - play recordings: `playrec.py` (play_live's recorder), `replay.py REC|last [t0 [t1 [step]]]`;
  - gameplay checks: `imp_phase.py` (every imp move vs Doom's rules), `shoot_through.py` (bullets pass non-shootables),
    `shoot_test.py`, `attack_test.py`; `sprite_wall.py` (sprite clipping against walls);
  - structural planning debug: `struct_trace.py`, `struct_sound.py`, `head_of.py`;
  - monsters: `imp_test.py` (8 rotations, then 48 tics of the thinker vs its Python reference), `imp_walk.py W H K [tics] [x y]` (an imp walking);
    `stack_test.py W H K [x,y,deg ...]` (see-through stacking: sprites moved into a row);
  - `tex_test.py`, `fps.py`, `engine_test.py`, `engine_prof.py`, `bf16_test.py`, `seams.py`, `show.py`.
- Snap baselines: `snap.py ... save|cmp NAME`; current `p2` (power-of-two ballast); `GRAPH=1` replays graphs.
- History, in `exp/`:
  - `attn_walls.py`: the first attention wall-pick test;
  - `attn25d.py`: the hand-wired 2.5D precursor;
  - `peels.py`: the depth analysis.
- The old baked-map pipeline: `scene.py`, `shade.py`, `jit.py`, `jt2.py`, `play.py`, `stock_full.py`; see `HANDOFF.md`.
- Setup:
  - `.venv`: Python 3.12, torch 2.9.1+rocm7.10 from `https://repo.amd.com/rocm/whl/gfx110X-dgpu/`, pinned via
    `constraints.txt`; also transformers 5.22.1, numba, pillow, vizdoom.
  - The WAD lives in `wad_in/freedoom-0.13.0/freedoom1.wad`.
