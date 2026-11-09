# pDoom

Running Doom in the brain of an LLM. Gamestate and textures go in, pixels come out.

No training: every wall, monster and pixel is computed by the attention heads and MLPs of a Qwen3.5-architecture
network, and each forward pass is one game tic. The weights are written by a compiler, so this is Qwen3.5's
machinery with a program in it. It cannot chat, and it contains none of Alibaba's trained weights.

## Run it

You need Windows, Python 3.12 and an AMD Radeon RX 7900 card. 320x200 needs about 18 GB of GPU memory.
It has only been tested on a 7900 XT (20 GB).

```bash
py -3.12 pdoom.py
```

The first run installs the dependencies into `.venv` (a few GB) and downloads Freedoom. The first start of each level
and resolution compiles the network, which takes several minutes and caches about 4 GB in `.cache/`. Later starts
take seconds.

`py -3.12 pdoom.py 160` runs at 160x100, which is smoother. Other options: `E1M5` (start on that level), `mute`, `rec`.

| Key | Action |
|---|---|
| WASD, arrows, mouse | move and turn |
| Left mouse or Ctrl | fire |
| Space or E | use (doors, switches) |
| 1, 2, 3 | fist or chainsaw, pistol, shotgun |
| Tab | freeze and inspect the frame |
| Esc | quit |

## What it is, and what it isn't

**The network.** One `Qwen3_5TextModel` configuration: hidden size 16,384, 86 layers, up to 11 attention heads per layer,
about 775,000 positions at 320x200. About 610,000 of those are a static prefix holding textures and tables. The input
is `inputs_embeds`, not token ids, and the output is read from the last hidden state.

**Computed by the network, each tic:** visibility, wall and sprite rendering, texturing, lighting, the status bar and
weapon sprites, player movement and collision, doors, lifts and switches, monster AI, attacks, damage, pickups, secrets,
the tally screen, and which sound to play.

**Tested tic by tic against a reference written from Doom's source** (`exp/suite.py`): movement, doors, lifts, switches,
pickups, armour, weapons, autoaim, monster moves and attacks, death, exits and teleporters. The reference is our own
reading of Doom's code, not a run of the Doom binary.

**Close to Doom, not identical**
- Random numbers come from Doom's table, drawn per entity and tic in parallel, not in Doom's serial order.
- A ray sees only its 12 nearest intercepts that can matter. A column sees 24 walls.
- Autoaim measures a thing's distance to its centre rather than its box diagonal.
- Melee fires at slope 0.
- Monster sight tests each line alone, so two lines that shut a window only together are missed.
- Sprites take their light from their spawn sector.
- The player arrives from a teleporter one tic late, and monsters ride lifts one tic late.
- There is no monster reaction time before a first missile, and the chainsaw cycle is 9 tics.

**What the host program does, which you could call cheating**
- It runs a custom sparse engine (`engine.py`), not the `transformers` forward pass. The engine reads only the weights
  and knows nothing about Doom, and it skips work it can prove is zero.
- It writes the keyboard and mouse into the player's position in the input, and shows the output pixels.
- It copies the network's next-state outputs back into the input. That copy does no game logic, apart from rounding
  whole numbers.
- It plays the sound ids the network outputs, and works out their distance and stereo itself.
- It reloads the start frame on a restart. Changing level starts a new process with a new network, and health, ammo and
  weapons are carried over in a file.
- The weights are compiled per level and per resolution, and the static tables (blockmap slots, lines that can block
  sight) are precomputed by the compiler.
- It uses Freedoom's levels and art, not id's.

**The whole game has never run through the unmodified `transformers` model.** Dense, it would be 94 to 128 billion
parameters and 0.4 to 0.5 TB at fp32, with a 51 GB hidden state. We estimate roughly half a day per frame on this card
if it fitted, which it does not. That figure is computed, not measured. The stock class has run small circuits, and the
engine has been compared with it on a movement walk.

**Not implemented:** spectres, lost souls, barons (so E1M8's boss floor), stairs, crushers, scrolling walls, glow and fire
lights, infighting, monsters opening doors, gibs for most monsters, exploding barrels, the screen melt, pickup messages,
menus, saving, difficulty levels (skill 3 only), multiplayer, and episodes after the first. An unknown line special is
ignored.

**Speed.** One tic per frame, so below 35 fps the game is in slow motion. On a 7900 XT, E1M1 runs at about 20 fps at
320x200 and about 30 fps at 160x100.

| Level | Status |
|---|---|
| E1M1 | plays through, 320x200 and 160x100 |
| E1M5, E1M8 | scripted walks run at 160x100; E1M8 has no barons |
| E1M2, E1M3, E1M4, E1M9 | run at 160x100, about 16 fps; not played to the end |
| E1M6, E1M7 | do not fit in 20 GB |

Other levels start at 160x100, because only E1M1 has been measured at full resolution.

**Hardware.** AMD only for now. The kernels are compiled for `gfx1100` through ROCm's Windows DLLs. They are plain CUDA
C++, so an NVIDIA port needs an NVRTC twin of `hipk.py` (58 lines) and a non-Windows `hard_exit`. Pull requests welcome.

## Technical details

**A compiler instead of training** (`compiler.py`, `stock.py`). Values live in named residual channels. A program of
arithmetic becomes SwiGLU units and attention reads, and is written straight into the weight matrices. The
token order is the program order, because attention only looks back. From [weight-space programming](https://rikiyat.github.io/blog/weight-space-programming/),
[Qwenputer](https://github.com/divagr18/qwenputer) and [nesformer](https://github.com/dbreunig/nesformer).

**Multiplying with no gate.** `silu(K + a) * b - silu(K) * b` is `a * b` with a large offset `K`, which is why this needs
fp32. bf16 got 100% of frames wrong.

**The ballast.** Channel 0 holds a huge power of two, so every RMSNorm divides by an exact constant and every other value
vanishes in its sum of squares. The norm stops being something the engine has to compute. From
[qwenTPU](https://github.com/Bobliuuu/qwentpu), which also gave the rule that counters are whole numbers and tests sit between
whole numbers, so nothing can tie.

**Any integer function is one attention read.** Score `2ik - k^2` peaks at row `k = i`, so a query holding the number `i`
picks that row of a table. Doom's state table, random tables, sprites and palette are all read this way.

**One position per pixel,** all sharing weights, like a fragment shader. Columns come before pixels: each column token
peels its 24 nearest walls front to back by attention, then span tokens work out which surface owns which rows, as
Doom's renderer does, and a pixel only finds its span and fetches a texel. Earlier compiled-Qwen Doom work, such as
[qwenputer-doom](https://github.com/mapestree/qwenputer-doom), ran serially on a CPU compiled into the model. Doing the
whole frame in one parallel pass is what makes it interactive.

**Prefer one-hot queries and keys carrying the value.** Thermometer-coded queries made each key sum about 320 products,
and a one-hot column query is one. This halved the cost of a peel.

**Blockmap pairs.** One token per monster and blockmap slot fetches that wall by index and tests one monster against one
wall. It replaces 4,224 copies of the map per ten monsters with 1,044 tokens.

**Sound as an output.** Each token that decides an event also outputs a sound id, the way pixels output colours.

**The sparse engine** (`engine.py`, from [nesformer](https://github.com/dbreunig/nesformer)'s zero-skipping forward pass).
From the weights alone it works out which positions can be non-zero, groups positions by which heads they open, and
keeps only the units that reach an output that is read. The plan is checked against a probe frame every time and rejected
as unsound if it disagrees. Hard picks and bucketed lookups replace softmax over hundreds of thousands of keys. Static
tokens are cached in a prefix bank.

**Making it fast on a GPU.** Each attention head runs as one fused kernel instead of a chain of small ones (`engine.FusedHead`), compiled at runtime
with hiprtc so nothing but Python and pip is needed (`hipk.py`). Each layer is replayed as a captured GPU graph, and
only the rows the host wrote are copied between frames.

## Credits and licence

Doom's game logic and tables are from [id Software's GPL source](https://github.com/id-Software/DOOM), so this project is
licensed GPL-2.0-or-later (see `LICENSE`). Levels and art are [Freedoom](https://freedoom.github.io/), downloaded at first
start. The commentator that talks beside the game lives on the `qvetch` branch. `NOTES.md` and `NOTES_HISTORY.md`
are the full working record, including what didn't work.
