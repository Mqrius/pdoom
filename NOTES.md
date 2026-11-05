# p(Doom) — working notes (current state, 2026-11-05)

Read this first. It says what exists now, what to watch out for, and what is next. The dated record of how it got
here (measurements, bugs, designs tried) is `NOTES_HISTORY.md`: look there only for the why of something.
`HANDOFF.md` describes the very first design (the map baked into the weights), long gone.

## The goal (owner's words, paraphrased)
Something that can be posted as "Does it run Doom?" / "What's your p(Doom)?" and is **not disappointing when people
look closely** (the pregnancy test that only supplied the screen is the example of cheating).
- **Feels like Doom beats bit-exact:** geometry, collision and gameplay right; textures and light may be approximate.
  Random numbers are drawn in parallel (per entity and tic from Doom's table), not in Doom's serial order.
- **Interactive full resolution (320x200) is the fun version** (owner, 2026-11-05): not 160x100, not offline replays.
  So speed at full res matters.
- **An LLM aspect is wanted later:** Qwen as game master ("flood this room"), answering questions from the real game
  state, a squadmate, or playing. The world is editable tokens for this. Route to "Qwen chats and runs Doom":
  qwenGPU/qwenFS-style merge (widen the residual, zero-pad Qwen's matrices) or a tool call (qwenlab).
- **Working style:** the owner brings ideas; explain mechanisms plainly so they can spot "why not X?". MVP first, test
  new tools on known cases early. Size test runs to the question. Quiet bugs are not acceptable: verify per tic
  against a reference written from Doom's code, and make checks fail loudly when nothing was tested.
- **Safety:** GPU runs only through `exp/run.py SECONDS script args` (kills the process tree; leftover python can hold
  GPU memory and crash the driver: check `tasklist | grep -i python` after stopping anything). A full-res compile +
  plan once crashed the owner's PC (power spikes; a new PSU since).

## What it is now
One stock `Qwen3_5TextModel` whose weights are written by `compiler.py` (no training), run by a custom sparse engine
(`engine.py`) that skips provable zeros. Input: tokens (the map, the state, the screen); output: the last hidden
state, read as pixel colours and the next game state. The host (`play_live.py`) only copies outputs back into input
channels each tic (`af.FEED` / `af.Feedback`: no computation, whole numbers rounded) and reloads the start frame when
the network says so (death + use, end of tally).

**Gameplay (all of E1M1, skill 3), each part tested tic by tic against a reference written from Doom's code:**
movement and collision (ZDoom's rules), doors and lifts and switches (SW1 -> SW2), walk-over lines, the exit and
Doom's tally screen (counting up), keys and locked doors, all pickups (health, armour, ammo of every kind, keys,
berserk, chainsaw, dropped clips and shotguns), armour, palette flashes (red damage, gold pickup), damaging floors,
secrets, kills / items / secrets / time, dying (view sinks, turn to the killer, gun lowers, use restarts), all 29
monsters (imps with fireballs, zombiemen, shotgun guys, demons: Doom's state tables, A_Chase, attacks, pain, death,
ambush flags, blocking each other), weapons (fist, pistol, shotgun, chainsaw: switching with keys 1-3, lowering and
raising, refire spread, P_CheckAmmo, pellets), the full status bar (numbers, small ammo table, keys, arms panel, face).

**Known differences from Doom** (open): no vertical autoaim (a target must cover the crosshair row; Doom aims at any
height, and tries 5.6 degrees left and right); no infighting (monster attacks only hit the player); no gibs for the
new monster types; the chainsaw cycle is 9 tics (Doom's 0-tic row); weapon pickups switch a tic late; melee does not
turn the player to the target; no reaction time (Doom: 8 tics before a first missile); no screen melt, no sounds;
monsters do not open doors; sight is a simplified P_CheckSight; sprites take their light from their spawn sector.

## Token layout (in sequence order; `af.layout(c)`)
1. **Prefix (cached by the engine, never per frame):** period tokens (wraps), texture tokens (every texture at native
   size, per column per block of RB rows; see-through ones again with their posts), table rows (`thinker.TABLES`:
   Doom's state table, random tables `rnd`, `rnds`, `rndw`, sprite, psp, face, palette). ~611k tokens.
2. **Sectors:** floor, ceiling, light, flats, door/lift state, secret flag; read by id (two base-16 digits).
3. **Player:** position, angle, movement state, buttons, health/armour/ammo/keys/weapons, timers; every later token
   reads it once (`c.shared`, broadcast).
4. **Walls:** one per linedef, then sprites (things as camera-facing walls): decorations, pickups, monsters, fireball
   slots, drops (in that order; movers are in sprite order).
5. **Columns** (one per screen column): the wall list (K-deep peel, front to back), the sprite list (KS), the grate
   list (KG), clip arrays.
6. **Spans** (per column, per list entry from below and above, plus the middle): the run of rows each surface owns.
7. **Pixels:** find their span (one bucketed lookup), fetch a texel; sprites and grates by posts; status bar, weapon
   canvases, tally picture; palette blend.
8. **Movement:** queries `qa`, line copies (one per line and sprite: collision, use lines, walk-over, switches),
   monster copies `mcop` (groups of MSLOT = 10 monsters: their step tests, floorz, sight), queries `qb`, the final
   token (the player's next state).
9. **Shot token** (the weapon thinker, hits), **mover decision tokens** `mdec` (one per monster and fireball slot),
   **player's last token** `pend` (damage, pickups, armour, palette, counters, tally, restart), **sector decision
   tokens** `sdec` (door and lift thinkers, secrets).

## Numbers (RX 7900 XT, fp32, Windows ROCm; `exp/graph_prof.py W H K`)
- Full res 320x200, K=24: **55 ms of layers** (79 layers), whole frame ~74 ms with the full input copy (play_live
  copies only the dirty rows). 66 before two exact engine fixes (2026-11-05, below).
- Where the 55 ms go (2026-11-05): layers 0-12 ~17 ms (movement and monster line tests: copies 7,040 and mcop 4,224
  tokens, MLP-heavy, plus a pixel fetch at 7); wall-list peel 13-36 ~15 ms (~0.4 ms per peel, plus the pixel head at
  32/33, 4 ms); spans 37-52 ~2 ms; pixels 53-66 ~17 ms; gameplay tail 67-78 ~2.5 ms. A quiet MLP-only layer costs
  ~0.1 ms: removing layers by itself saves little.
- Critical path (`exp/depth.py`): walls 1-13, peel 14-36, hit 37-46, spans 46-61, then **the shot reads the
  crosshair column (61)**, monsters 67-76, player 76-79. All gameplay waits for the renderer; pixels end at 73.
- 160x100: not measured since the gameplay steps (was ~20 ms before them).
- Channels ~12.2k of the 16,384 cliff (the residual doubles past it); x is 87k frame tokens x 16,384.
- Wall-list overflow over E1M1: K=16 1.54% of columns, K=24 0.09% (default 24; the owner's command line had 16).

## Engine fixes 2026-11-05 (both bit-identical: `exp/exact_ab.py`, 12 played tics at full res)
- Heads whose zero-score keys' values matter (`inv`: sum_read) computed those values for all 87k frame tokens; the
  structure analysis now records per head which tokens' values can be non-zero (`vnz_t`), only those are summed.
- Fused heads with the same key tokens, projections and norms, whose inputs no layer in between can write, reuse the
  earlier head's key / value buffers (`Engine._share_kv`: the 24 peels, sprite and grate peels; 40 heads).
- Tried and dropped: looping over each key's non-zeros (peel keys hold the column coverage: ~167 non-zeros, not 4);
  pointing empty sprite/grate entries at a fixed texture column (the 3 texture heads at 25-27 still miss the
  bucketed lookup: 2-5 of 320 columns without a unique match; they scan 150k keys, ~0.9 ms each; cause not found).

## Plan (agreed 2026-11-05; reordered by the measurements above)
In order; each with the usual per-tic tests and a full-res graph_prof before and after.
1. **Blockmap as digit-keyed lookups** (was 4; the biggest measured cost after the renderer: layers 0-12). Monsters
   (and the player) fetch only the lines of their 128x128 cell (a static table: cell -> lines within reach, ~20-40)
   in one layer of parallel reads, and test them on their own tokens: ~100x less work than every copy testing every
   monster, and it scales to bigger levels. Sight: Doom's REJECT table (sector -> sector, one read) rules most pairs
   out; the rest keep line tests. Enables infighting.
2. **Shot off the renderer + autoaim** (was 5). The shot token traces its own ray (nearest blocking line and nearest
   shootable sprite in front of it: argmin attentions over line and sprite tokens, early layers) instead of reading
   the crosshair column at 61; then gameplay runs beside the renderer and its small layers hide in busy ones.
   Autoaim (P_AimLineAttack's slope window narrowed by the openings in front) fits the same place.
3. **Infighting** (after 1): target id per monster (read the target's position like `ipos`), pairwise hit tests on the
   decision tokens (39 tokens: cheap work, ~300 channels), damage through `sum_read`, Doom's retarget rules.
4. **Column texture slices** (the big renderer rewrite; pixels are ~17 ms): a column token reads each surface's
   texture column once and lays out its pixels in its residual (16k wide), instead of one texel lookup per pixel.
5. **Closed forms instead of counters** (tally, damage/bonus counts, doors and lifts between interruptions): mainly
   simpler state and fewer copy-back channels, little speed (the tail is ~2.5 ms).
6. **Compiler: flatten boolean trees** (was 1): AND-of-AND / OR-of-OR / NOT into single steps; AND(a, OR(b, c)) is
   cstep(2a + b + c - 2.5). Upper bound measured small (~1-2 ms: quiet layers are ~0.1 ms); do it with step 2.
7. Engine, still open: the 3 texture heads at 25-27 (bucketed-lookup miss, ~2.7 ms); a peel step's scoring (~0.25 ms
   per peel for 320 x 1,409 x 1,496 dims).
8. Later: per-sector visibility for the renderer's peels (scales to big levels); step ladders -> table reads on
   pixels; Doom's low-detail mode; 16-bit where safe; the LLM aspect.

## Pitfalls already paid for (do not relearn)
- **Exact zeros are what the engine skips:** a key is a candidate if non-zero at all, a query open if its gate is
  above -20, an MLP unit skipped only if its gate or up inputs are exactly 0 (|x| < 1e-20). Gate values by input
  flags with `c.on(flag, x)` (exactly 0 where the flag is 0). After a structural change run `graph_prof` and look
  for groups and keys that grew.
- **fp32 sharp tests:** amplify, `clamp1`, then step with gates below ~1e3 (`gt`/`ge`); a sharp step's input must be a
  small *materialised* value, not a lazy difference of large ones; clamp1 near 1e6 breaks (scale like
  `nearer_than`, x1e3). A "true" flag is 1 +- 6e-5: never multiply a flag into a large value (mask variants instead);
  flags read back through an averaging attention must be `cstep`ped clean first.
- **`mul(a, b)`:** keep `a` above ~-10, put the large factor in the gate slot; `pmul` splits a large factor by sign.
- **Soft steps overshoot:** a cstep/step output near its threshold can read 1.03 or -0.03. Never let such a value
  *reward* in a score: use relu(1 - valid), not (1 - valid) (the vertical-bar bug: a near-zero-width span won whole
  columns).
- **Attention:** keys need equal raw lengths (pad dims); the right key must score > 0 (unrelated tokens score 0);
  the query's length divides sharpness (scale beta); exact ties average payloads (tie-breakers, or decide once and
  derive); a hard pick needs >= 99% clear queries. Values read with an equal-weight read are averages: scale at the
  source (x group size).
- **The table trick** (`thinker.read`): score 2ik - k^2 picks row k nearest any number i; keys padded to equal
  length. Any integer function is one read. Shifted copies of a table (`rnds`, `rndw`) give many draws in one read.
- **A running total read later shows its final value**, not its value at an intermediate step.
- **Channel names are global:** two features named `ky` or `wcs` collide silently in a dict; `I = c.input` in
  `_compile_vis` declares on each call (call once per name; `ct.inp` returns the existing one).
- **Dirty rows:** fused frames copy only the rows `Feedback.dirty` lists; anything the host writes must be in a FEED
  group (play_live once never showed doors). Tests should run as play_live does (`eng.capture`, `dirty=`).
- **Per-type constants are free:** a mover's type is known at compile time, so speed, radius, state rows are sums of
  its one-hot (`mone#`, `mdq#`): linear, no units. Same for per-group constants (`mcg#`).
- **Tests must not pass vacuously:** require a minimum of cases (attacks, hits, taken items); the reference must be
  written from Doom's code, not from our tables. Exact ties (a killer exactly 180 or exactly 5 degrees off) can go
  either way: accept both explicitly.
- **Missing textures, sky, player height (highest floor under the 32x32 box), odd heights (play at even H), ViZDoom
  ignores the first 7 actions and TURN_LEFT_RIGHT_DELTA, the stock module at full size crashes the ROCm driver (run
  checks through the engine), keep the project out of paths with spaces (ROCm's offload-arch).**
- **bf16 fails** (100% wrong, 1.5x faster): the multiply trick, sharp steps and reciprocals need fp32.

## Engine (`engine.py`), briefly
Sparse forward pass from the stock weights, knows nothing about Doom. Structural planning (`_structure`: which tokens
can be non-zero where, from the weights and `af.writable(c)`; checked against a probe frame every plan, "unsound"
otherwise), token groups by heads opened, per group only the units that reach requested outputs, hard picks (one
key), bucketed lookups by id digits (accepted only if they reproduce the probe), top-k, a prefix bank (cached static
tokens), constant norm (power-of-two ballast), fused hiprtc kernels (`hipk.py`), one HIP graph per layer
(`capture`), dirty-row frames. Disk cache in `.cache/` keyed on every repo source file and `ENVS`.

## Tools and tests (`exp/`; run through `exp/run.py SECONDS`)
- Play: `play_live.py W H K` (WASD, mouse, Space/E use, 1-3 weapons, F2 mark, Tab snapshot; records to `exp/recs/`
  and `logs/`), `replay.py REC|last [t0 [t1 [step]]]` (rebuilds and checks a recording), `play_doom.py` (real Doom in
  ViZDoom to compare by hand).
- Rendering checks: `snap.py W H K save|cmp`, `snap_trace.py` (play_live snapshots: rebuild, trace pixels, REAL=1
  real Doom), `col_check.py snap.npz | x y deg` (wrong-wall columns vs the ray cast; DBGCOL=1: the column's list,
  runs, the matched run), `col_sweep.py W H K [poses]`, `hud_snap.py W H K state=value...`, `truth25.py`, `real.py`.
- Gameplay tests (per tic vs Doom): `imp_test`, `imp_phase` (every monster move vs Doom's rules), `shoot_test`,
  `monster_test`, `weapon_test`, `drop_test`, `pickup_test`, `armour_test`, `death_test`, `exit_test`, `hazard_test`,
  `door_test`, `lift_test`, `ride_test`, `switch_test`, `attack_test` (log only), `control_test` (movement).
- Speed: `graph_prof.py W H K [top]` (each layer's graph timed, what it holds), `layer_kern.py W H K L1,L2` (each
  head's and the MLP's graph within a layer), `depth.py W H K [n]` (critical path, CPU only), `exact_ab.py W H K
  save|cmp name` (bit-for-bit A/B of an engine change over played tics), `frame_time.py`. (`head_time.py` is stale.)
- Precision: `precision.py` (fp32 vs fp64 per op), `ranges.py` (compile-time ranges), `render_prec.py`.

## File map
- `compiler.py` (Circuit: ops, attend, pools, channel reuse), `stock.py` (`build_attn`: weights), `engine.py`,
  `hipk.py`, `ranges.py`, `precision.py`, `world.py` (Level, sector_at, floor_under), `wad.py`.
- `exp/attn_full.py`: the whole game network (`_compile_vis`: renderer; `control.control_stage`: movement;
  `shot_stage`, `monster_stage`, `pickup_stage`, `world_stage`, `player_stage`; `embed`, `layout`, `FEED`,
  `Feedback`, `writable`).
- `exp/texdata.py`: textures, sprites, status bar, weapon canvases, tally picture, pickups and drops tables.
- `exp/thinker.py`: Doom's state rows, mobjinfo, weapons, random tables, the thinker step, `sum_read`.
- `exp/control.py`: movement and collision; `exp/truth25.py`: brute-force ray cast; `exp/move_ref.py`.
- Setup: `.venv` (Python 3.12, torch 2.9.1+rocm7.10 from `https://repo.amd.com/rocm/whl/gfx110X-dgpu/`, pinned in
  `constraints.txt`; transformers 5.22.1, numba, pillow, vizdoom, pygame); WAD `wad_in/freedoom-0.13.0/freedoom1.wad`.
