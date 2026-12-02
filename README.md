# pDoom

**Playable Doom, compiled straight into Qwen3.5 weights. Game state and textures go in, pixels come out.**

<img src="docs/play.gif" width="640" alt="A recorded fight in E1M1: a demon charges across the nukage, the player shoots it and imps, and takes a hit">

This started with a joke prompt after seeing [Qwenputer](https://github.com/divagr18/qwenputer) and [nesformer](https://github.com/dbreunig/nesformer):

> *"A RISC CPU and a NES CPU embedded entirely in neural weights. Very clever, but it begs the question: what's your current P(Doom)? Aka the chance that we can run Doom in Qwen weights."*

Claude's forecast: **~1% within 5 years** for real-time play (nudged up to ~2% when I suggested compiling Doom directly instead of emulating a CPU, with ~25 seconds per frame even for an aggressive single-map build).

Turns out that estimate assumed a serial CPU stepping token-by-token. pDoom throws out the CPU and runs the entire frame in parallel in **one forward pass** of an 86-layer Qwen3.5 transformer. Nobody trained it on gameplay footage—this isn't a diffusion world model hallucinating hallways. A compiler (`compiler.py`) translates Doom's actual renderer, physics, weapons, and monster AI directly into attention heads and MLP weights, the way a C compiler emits machine code.

Run through a custom sparse engine that skips the compiled model's zeros, it plays live on a single GPU at ~20 fps at full 320×200 (or ~30 fps at 160×100): WASD and mouse look, walls and lighting, doors, lifts, teleporters, pickups, imps throwing fireballs, demons charging you, death and restart, and the end-of-level tally screen. One forward pass is one game tic.

## How a single frame works

A language model runs a stack of layers over a sequence of positions, letting each one attend to earlier positions and update its residual stream. Normally the input is word embeddings and an LM head turns the final residual into next-word probabilities.

pDoom keeps the transformer stack, drops the LM head, and uses the sequence as working memory. Every tic, roughly **775,000 positions** go in as `inputs_embeds`, laid out in causal order: every texture and Doom lookup table (~611k positions, cached once), your keys and the live map (sectors, doors, walls, monsters), a blank screen of 64,000 pixel positions plus 12 shot-ray positions, and game-state slots at the end.

<img src="docs/one-tic.svg" width="660" alt="775,000 input positions (textures and tables, keys and map, blank screen and shot rays, logic and state slots) pass through 86 layers in one forward pass. With no LM head, the final residual stream yields RGB channels on the pixel positions and next-tic state channels on the game-state positions, which loop back into the next input.">

They pass through 86 layers of causal attention and SwiGLU MLPs. There is no token sampling at the end—what comes out is the **final residual stream** (`last_hidden_state`). Three channels (`r`, `g`, `b`) on the 64,000 pixel positions are read straight out as the frame you see, and state channels on the game-state positions hold the world one tic later. A thin host loop copies those updated state channels back into `inputs_embeds` for the next pass, and the whole thing runs again.

<img src="docs/kill.png" width="800" alt="Four frames of the network's output: firing at a demon, the demon recoiling at point-blank range, being shot apart, and collapsing">

## How you actually cram Doom into a transformer

Building a 3D shooter out of matrix multiplies and softmax takes a few fun hacks:

- **Sequence order is control flow.** Causal attention can only look backwards, so the layout of the sequence *is* the program's execution order. Textures and map geometry sit up front; walls and monsters come next; the 12 autoaim and pellet ray positions sit after the walls (with the 9 shot rays after the 3 autoaim tries so they can read the winning aim slope), and monster updates sit after the shot so they know when they got hit. The only way information flows backwards is through the next tic.
- **Depth peeling in 24 attention layers.** Each screen column uses an attention layer to find the nearest wall it hasn't drawn yet, marks it off, and repeats 24 layers deep (and each shot ray peels its 12 nearest wall/monster intercepts the same way).
- **Lookup tables by attention.** With query `i` and row `k`, an attention score of `2ik - k²` peaks cleanly at `k = i`. That's how the network reads Doom's RNG table, monster state tables, and colour palette.
- **Multiplying in SwiGLU and pinning RMSNorm.** SwiGLU's gated product approximates `a * b` as `silu(K + a) * b - silu(K) * b` when the offset `K` is large. To stop RMSNorm from rescaling everything unpredictably, channel 0 holds a huge power of two (`2^44`), locking the denominator to a known exact constant (borrowed from [qwenTPU](https://github.com/Bobliuuu/qwentpu)).
- **Running a 0.5 TB model at 20 fps.** Written out densely in fp32, this would be a ~100B-parameter (~0.5 TB) Qwen3.5 model—way too big for a consumer card, and hours per frame on unmodified Hugging Face `transformers`, so the full game has never run on the stock dense runtime. Almost all of those weights are exact zeros, though. `engine.py` reads the weights alone (knowing nothing about Doom), prunes everything it can prove is zero (inspired by [nesformer](https://github.com/dbreunig/nesformer)), and fuses what's left into GPU kernels. On smaller stages like movement, `exp/engine_vs_stock.py` checks the sparse engine directly against the unmodified `Qwen3_5TextModel`.

## Play it

Out of the box, this is set up for my machine: **Windows**, **Python 3.12**, and an **AMD Radeon RX 7900 XT (20 GB)**.

```bash
py -3.12 pdoom.py
```

The first run sets up `.venv`, downloads [Freedoom](https://freedoom.github.io/), and compiles the level (a few minutes once, then cached). Controls are WASD + mouse to move and aim, click to fire, Space to use doors and switches, `1`–`3` for weapons, and `Esc` to quit.

- **Smoother (~30 fps at 160×100):** `py -3.12 pdoom.py 160`
- **Other Episode 1 levels (160×100 only for now):** `py -3.12 pdoom.py E1M5` (`E1M6` and `E1M7` don't fit in 20 GB VRAM yet)
- **Other GPUs / Linux:** Only the ~50-line loader in `hipk.py` is AMD/HIP-specific (and a couple of small bits in the launcher are Windows-specific)—the fused kernels are already plain CUDA-style C++. Point a coding agent at it and it should be able to adapt it to any GPU with 20+ GB VRAM in a few minutes (16 GB might also work, especially at 160×100). Pull requests are very welcome.
- **Want an actual LLM watching you play?** Check out the `qvetch` branch, where a real Qwen reads the live game state and comments on your run.

## The fine print

- **What the host does:** `exp/play_live.py` is just an I/O wrapper. It feeds in your keyboard/mouse state, displays the output pixels, copies the updated game-state channels back for the next tic, and plays Freedoom's sound lumps when the network flags a sound event. No game logic or rendering runs in Python.
- **Qwen's architecture, not Qwen's mind:** `main` has none of Qwen's trained weights, so it can't chat with you.
- **Close to Doom, not demo-exact:** Mechanics are tested tic-by-tic against a reference ported from Doom's source, aiming for *feels like Doom* rather than bit-exact demo compatibility (e.g. parallel RNG, no monster infighting). Still missing: spectres, lost souls, barons, the chaingun and heavier weapons, stairs, crushers, menus, and saves. See [NOTES.md](NOTES.md) for the full list of differences.

## Prior art & licence

Other compiled-transformer projects worth seeing: [Qwenputer](https://github.com/divagr18/qwenputer), [qwenTPU](https://github.com/Bobliuuu/qwentpu), [nesformer](https://github.com/dbreunig/nesformer), and [weight-space programming](https://rikiyat.github.io/blog/weight-space-programming/).

Licensed under **GPL-2.0-or-later**, since the game logic and tables derive from [id Software's Doom source](https://github.com/id-Software/DOOM). Levels and art are from [Freedoom](https://freedoom.github.io/).
