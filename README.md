# pDoom

**Doom, running in the brain of an LLM. Game state and textures go in, pixels come out.**

<img src="docs/hero.png" width="640" alt="A hall in the first level with the pistol raised and Doom's status bar, as output by the network">

The picture and the game logic are computed by a neural network with Qwen3.5's architecture. Nobody trained it. A
compiler turned the game into weights, the way C becomes machine code.

## What is this?

A language model is a stack of layers working on a long row of tokens. In each layer, every token can look at the
tokens before it and do a little arithmetic. Normally the tokens are words, training sets the weights, and what
comes out is the next word.

pDoom keeps the machinery and changes the rest. The row is 775,000 tokens holding the textures, the map, your key
presses and one blank token per pixel. They pass through 86 layers.

<img src="docs/one-tic.svg" width="660" alt="Textures, the map, your keys and a blank screen go in as tokens. 86 layers draw the frame and play the game. The last layer's activations are the pixels and the next tic's state, which loops back in.">

The last layer's numbers are the output. On the pixel tokens they're the colours on your screen. On the game tokens
they're the world one step later, which is copied back in as the next input. One forward pass is one tic, Doom's
unit of game time.

<img src="docs/kill.png" width="800" alt="Four frames: firing at an imp at point-blank range, the imp hit and bleeding, collapsing, and dead on the floor">

## What it is, and what it isn't

| | |
|---|---|
| **In the network** | Drawing, movement, collision, doors, lifts, monsters, shooting, damage, pickups, the status bar, and which sound to play. |
| **Close, not exact** | Rules are tested step by step against logic written from Doom's source, but some details differ. |
| **Outside the network** | A small host passes in your keys, shows the pixels, copies the state back and plays the sounds. |
| **Not the stock runtime** | A custom engine runs the weights, skipping work it can prove is zero. Written out in full the model would be about 0.5 TB, so the whole game has never run on the unmodified `transformers` code. |
| **Not Qwen's mind** | It has Qwen3.5's shape and none of its trained weights. It can't chat. |
| **Missing** | Spectres, lost souls, barons, stairs, crushers, menus and saves. |

The levels and art are [Freedoom](https://freedoom.github.io/)'s, a free replacement for Doom's. The full list of differences is in [NOTES.md](NOTES.md).

<img src="docs/vs_doom.png" width="800" alt="The same spot in pDoom, left, and in the ViZDoom engine, right">

*pDoom on the left, the ViZDoom engine on the right. Only the view is matched, so ammo and armour differ.*

## Run it

You need Windows, Python 3.12 and an AMD Radeon RX 7900 card with 20 GB. It has only been tested on a 7900 XT.

```bash
py -3.12 pdoom.py
```

The first run sets everything up, and compiling each level takes a few minutes once. WASD and mouse to move, click to
fire, Space to use, 1-3 for weapons, Esc to quit. It runs at about 20 fps at 320x200.

For about 30 fps at 160x100:

```bash
py -3.12 pdoom.py 160
```

Other levels run at 160x100 only, for example `py -3.12 pdoom.py E1M5`. E1M6 and E1M7 don't fit yet. NVIDIA isn't supported, but only
`hipk.py` is AMD-specific, so pull requests are welcome. On the `qvetch` branch, a real Qwen comments on your play.

## For the transformer-curious

- **Multiplying with an MLP.** SwiGLU's gate gives `silu(K + a) * b - silu(K) * b`, close to `a * b` when the offset `K` is large.
- **Table lookups by attention.** With query `i` and row `k`, the score `2ik - k²` peaks at `k = i`. Doom's state table,
  random numbers and palette are read this way.
- **Exact normalisation.** One channel holds a huge power of two, so each RMSNorm divides by a known constant
  (from [qwenTPU](https://github.com/Bobliuuu/qwentpu)).
- **Peeling walls.** Each screen column's token finds its nearest wall not yet taken, one attention layer at a time, 24 deep.
- **Token order is program order,** because attention only looks back.
- **A sparse engine.** From the weights alone, knowing nothing about Doom, `engine.py` works out what can't be zero and
  runs the rest as fused GPU kernels (zero-skipping from [nesformer](https://github.com/dbreunig/nesformer)).

Compiled-transformer prior art: [Qwenputer](https://github.com/divagr18/qwenputer) and [weight-space programming](https://rikiyat.github.io/blog/weight-space-programming/).

## Licence

GPL-2.0-or-later, because the game logic and tables derive from [id Software's Doom source](https://github.com/id-Software/DOOM).
