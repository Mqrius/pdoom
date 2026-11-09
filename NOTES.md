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

**Known differences from Doom** (open): autoaim measures a thing's distance to its centre, not to where the ray
crosses its box diagonal (slopes within ~5%, `hitscan_test` shows them; no hit changed); melee fires at slope 0 (Doom
aims it within 64 at the punch's angle); a ray sees only its 12 nearest intercepts that can matter; no infighting (monster attacks only hit the player); no gibs for the
new monster types; the chainsaw cycle is 9 tics (Doom's 0-tic row); weapon pickups switch a tic late; melee does not
turn the player to the target; no reaction time (Doom: 8 tics before a first missile); no screen melt, no sounds;
monsters do not open doors; sight is Doom's P_CheckSight per line (each line's opening tested alone against the
window to the player's body: two lines shutting it together are missed; `sight_test` saw none in 1,740 cases); sprites
take their light from their spawn sector.
**Playtest wishes (owner, 2026-11-06):** blood where a shot hits a monster (Doom's P_SpawnBlood) and puffs where it
hits a wall (P_SpawnPuff), so hits are obvious. Fixed: random damage from gunners below a ledge (the old sight test
let any opening overlapping the two eye heights through; and closed doors, gap 0, did not block).
**First release (owner, 2026-11-06):** done: autoaim, flickering lights (1, 12; not 8 glow, 17 fire), puffs and
blood, berserk's red haze, **sound** (`exp/sound.py`: the host plays Doom's DS* lumps for what changed in the
state the network hands back, as it shows the pixels; Doom's distance and stereo; `sound_test` checks the events
against the state; `play_live ... mute` turns it off), **exits and level transitions** (switches 11, 51 secret;
walk-over 52, 124 secret: `exit_lines_test`; at the tally's end play_live starts itself again as the next map
(E1M3's secret exit: E1M9), carrying health, armour, ammo, weapons and the ready weapon (raised from the bottom);
keys and power-ups dropped; a death restarts the level from a pistol start; E1M6-7 skipped until they fit; after
E1M8 a new game. The transition itself is untested in the window). Left: Qwen integration (the owner: maybe the
most important); sound ids from the network instead of the host's diffing (the owner's idea: the tokens that
decide an event output its sound, as pixels output colours).
**Playtest notes (owner, 2026-11-06), open:** a twitching sprite (the body on a pole, far ahead and right of the
start: a snap note); ViZDoom missing geometry (snap note); vertical render glitches; fireballs may not fly
diagonally down (unsure); 160x100 plays at ~30 fps, not the ~40 the frame time allows (the host's Python?); the
owner doesn't know where the secrets are (not a bug). Fixed: falling through the floor by the lift's corner (a step
crossing several lines at a vertex kept an arbitrary one's sector: now the one crossed furthest along the step;
`sector_test`, 94 of 385 wrong before, 0 after).
**Post-release (owner):** messages for pickups and secrets; the screen melt before the tally; a difficulty choice;
exploding barrels; the FPS budget; the MoE-streaming ideas (item 9 below).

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
- Full res 320x200, K=24: **43 ms of layers** (74 layers), whole frame ~50 ms (2026-11-06, with autoaim's ray
  tokens: +1 layer, +2 ms; 41 / 73 / 48 before). 66 before two exact
  engine fixes, the blockmap pairs and the see-through runs (below). GPU memory 11.4 GB steady, 17.5 GB peak while
  planning (the owner's limit: ~18 GB of the 20; frames run in place in x, Engine.adopt).
- Where the 55 ms go (2026-11-05): layers 0-12 ~17 ms (movement and monster line tests: copies 7,040 and mcop 4,224
  tokens, MLP-heavy, plus a pixel fetch at 7); wall-list peel 13-36 ~15 ms (~0.4 ms per peel, plus the pixel head at
  32/33, 4 ms); spans 37-52 ~2 ms; pixels 53-66 ~17 ms; gameplay tail 67-78 ~2.5 ms. A quiet MLP-only layer costs
  ~0.1 ms: removing layers by itself saves little.
- Critical path (`exp/depth.py`): walls 1-13, peel 14-36, hit 37-46, spans 46-61, then **the shot reads the
  crosshair column (61)**, monsters 67-76, player 76-79. All gameplay waits for the renderer; pixels end at 73.
- **35 FPS budget (2026-11-06, `exp/pix_ceiling.py`, `graph_prof.py`):** a frame must fit 28.6 ms; it is 48: start
  5.7 ms (zeroing last frame's writes in place), layers 41, read-back 2.1. All 64,000-query pixel heads together are
  only **10.4 ms** (layers 64, 55, 7, 58, 60, 53...): free pixel lookups would still leave ~37.6 ms. So warp-per-query
  alone cannot reach 35; it needs all of: faster pixel heads (~-5), no start zeroing (first writes assign instead
  of add, ~-5), read-back overlapped with the next frame (~-2), and the rest from overlapping logic with rendering
  (two streams, one tic of lag) or fewer small layers (~43 layers of ~0.2 ms floor = ~8 ms). Game layers 0-9 ~11 ms
  (MLP-heavy: copies, mpair). (Timing one head's graph repeatedly corrupts the residual: heads add. Restore the
  head's output channels on its query tokens between timings, as pix_ceiling does; x is 8.3 GB, no full copy.)
- 160x100: not measured since the gameplay steps (was ~20 ms before them).
- Channels 13.4k of 16,384 (the residual doubles past it; 12,288 would need <= 12,286); x is 127k frame tokens x
  16,384 = 8.3 GB (38.7k of them post tokens).
- Wall-list overflow over E1M1: K=16 1.54% of columns, K=24 0.09% (default 24; the owner's command line had 16).

## Engine fixes 2026-11-05 (both bit-identical: `exp/exact_ab.py`, 12 played tics at full res)
- Heads whose zero-score keys' values matter (`inv`: sum_read) computed those values for all 87k frame tokens; the
  structure analysis now records per head which tokens' values can be non-zero (`vnz_t`), only those are summed.
- Fused heads with the same key tokens, projections and norms, whose inputs no layer in between can write, reuse the
  earlier head's key / value buffers (`Engine._share_kv`: the 24 peels, sprite and grate peels; 40 heads).
- Tried and dropped: looping over each key's non-zeros (peel keys hold the column coverage: ~167 non-zeros, not 4);
  pointing empty sprite/grate entries at a fixed texture column (the 3 texture heads at 25-27 still miss the
  bucketed lookup: 2-5 of 320 columns without a unique match; they scan 150k keys, ~0.9 ms each; cause not found).

## Other levels (2026-11-06: `MAP=E1Mn`, `exp/map_probe.py` on the CPU, `exp/map_frame.py` on the GPU)
Every freedoom E1 map compiles and embeds. At 160x100:

| map | lines | movers | residual | x | notes |
|---|---|---|---|---|---|
| E1M1 | 1175 | 39 | 16,384 | 3.4 GB | the one everything is tuned on |
| E1M2 | 2290 | 116 | **32,768** | 10.3 GB | 13 unhandled line specials, spectres, glow/fire lights |
| E1M3 | 2169 | 132 | **32,768** | 10.4 GB | |
| E1M4 | 2283 | 157 | **32,768** | 11.3 GB | |
| E1M5 | 1215 | 140 | 16,384 | 4.5 GB | **plays**: a 150-tic scripted walk, floor and sector right every tic, a monster's hit |
| E1M6 | 2818 | 227 | **32,768** | 16.0 GB | lost souls |
| E1M7 | 4337 | 268 | **32,768** | 21.1 GB | over the card even at 160x100 |

(2026-11-06, playtest: E1M2 ran at 142 ms a frame against E1M1's 29. Found (`exp/unfused.py`, `graph_prof.py`
MAP=E1M2): 36 wall-peel heads (rays' 12, columns' 24: a checklist dim per wall, ~2,500 query and value dims) did not
fit FusedHead's shared memory and ran unfused at ~2.8 ms each. Now each head picks its key-chunk size (2048, 1024,
512: FusedHead.cap_for); E1M2 bit-identical (`exact_ab.py`, 12 tics), layers 136 -> 56 ms, frame 142.6 -> 63.2 ms.
Then monster sight: the copies hold only lines that can ever block sight (sight_lines: one-sided, a height step,
or a moving sector; no things): exact, 2,640 -> 1,990 lines a group, frame 59.1 ms. Tried and reverted: sight slots
for only the imps that read sight next tic (A_Look / A_Chase entered, a hitscan now; ranked, 3 groups instead of 9):
the copies fell 17,910 -> 5,970 tokens but the frame only to 58.7 ms (the slot reads cost a layer of 2.1 ms) and
3% of E1M2's sight checks went wrong (ranks of high-index imps). Sight was not the cost: layers 0-4 are the movement
pairs (mpair: 87 imps x 60 blockmap slots, MLP-heavy) and the line copies. The start copy 6 ms (x 4.8 GB). Earlier: With Qwen beside it
(+8.5 GB in fp16) E1M2-E1M4 were over the owner's 18 GB limit; with the 4-bit engine (+2.6 GB) they fit. Loading E1M2 crashed in capture: a host read of "can a key
come after this query" inside graph recording, which E1M1's plan never needed; now kept from the warm-up.)
| E1M8 | 930 | 0 | 12,288 | 2.2 GB | **plays**: a 150-tic walk right (fixed: no monsters left out the player's last token); the barons (3003) are not monsters yet |
| E1M9 | 1935 | 143 | **32,768** | 10.4 GB | |

- **Channels are the wall**: four families have one channel per wall or line: the walls' one-hot ids (`w#`, NW), the
  columns' and sprites' 'taken' lists (`chk#` NL, `chks#`), the ray tokens' (`chkr#`, NW). E1M2: 4 x ~2,600 of
  18,222 channels before reuse. Plan: (1) the 'taken' channels can be the same channel numbers as the wall ids (a
  column's taken mark for wall j and wall j's id live on different tokens; never one head's keys or queries on both):
  a compiler alias for inputs; saves ~NW, enough for E1M2-4 and E1M9. (2) E1M6-7 need the routed visible walls
  (post-release item 9: a fixed number of wall slots per frame, filled from a visibility table): every NW-sized
  family becomes slot-sized, and render work stops growing with the map.
- **Done (2026-11-06):** doors, lifts and floors by kind (`attn_full.LINE_KINDS`: manual, switch, walk-over;
  stay-open; blazing; floor targets lowest, highest, highest + 8 turbo): `special_test` (MAP=E1M2: all 25 sectors of
  its 19 kinds match Doom for 250 tics). **Fixed: sector ids over 255** (two digits, 16 x 16: E1M2's sector 258 read
  as 2, for walls, collision and movers alike): the high digit now takes as many values as needed (`SH`).
- **Done: teleporters** (39, 97 for the player: the destination thing in the tagged sector; `teleport_test`: E1M4's
  12 walkable lines from the front teleport, from behind not). Differences: the player arrives a tic after Doom (found
  as walk-over lines are, from last tic's step: reading the destination with this tic's crossed line in the move came
  out 0 there, cause not found), no 18-tic freeze, no fog; monster-only teleports (125, 126) not yet.
- **Gameplay not there yet** (per map in `exp/map_probe.py`'s survey): line specials: stairs (7),
  crushers (6, 77), scrolling walls (48), switches (61, 63, 133, 138), exit W1 (52); sector lights 8 (glow) and 17
  (fire flicker), 2/3 strobes (built, untested); monsters: spectres (58: the demon, drawn fuzzy), lost souls (3006),
  barons (3003, E1M8's boss and its floor at their death); things: teleport destinations (14).
- Every unknown special is ignored (the level plays, that line does nothing). Player 1's start comes from the map.

**Qvetch moved (2026-11-09): every Qwen-commentator file and the `qwen` flag of play_live live on the `qvetch` branch now.**
The next sections describe that work; on `main` the files they name are gone.

## Qwen integration: the plan (agreed with the owner 2026-11-06: options 1 + 2)
**What:** live commentary you can talk back to ("Doom itself backseat-driving your Doom"), plus a dungeon master that
now and then edits the game. Not a player.
**Model:** bigger and quantized beats small and 16-bit. At batch size 1 a token costs one read of the weights:
0.6B 16-bit ~1.2 GB (~3-6 ms a token), 4B 4-bit ~2.2 GB (~5-8 ms), 8B 4-bit ~4.5 GB (~10-14 ms). One token a tic
at 160x100 keeps ~25-30 fps. Memory: 160x100 fits either; at full res planning peaks ~16 GB, so 4B is the safe size.
Context stays small (a few dozen words of game state plus the owner's lines).
**Phases:**
0. *Prototype beside the network* (one session): the real Qwen in play_live's process (fp16 first; measure tokens/s
   on ROCm Windows), fed the game's facts (temporarily as host-formatted text); the owner types replies. Answers:
   is it fun, how fast really. Also test 4-bit there (whatever runs on ROCm Windows; else our own GEMV kernel).
1. *Words from the network*: the compiled stages write Qwen's own token embeddings into a few text-slot tokens each
   tic (health, ammo, the nearest monster's kind, kills, this tic's events: the sound ids already say what happened),
   by a table read of embedding rows (thinker-style tables: a vocabulary of numbers 0-200, monster and weapon names,
   event words). Qwen reads the game as words; no trained adapter.
2. *Qwen in the checkpoint*: its layers block-diagonal with ours (its dims on text tokens only; the engine skips the
   zeros, so the game's tokens never run Qwen and Qwen's never run the game). Engine work: a dense (and 4-bit GEMV)
   path for the text tokens, RoPE and Qwen's QK-norm on their heads, real RMSNorm on them (our tokens fake it with the
   ballast). Placement: Qwen reads last tic's word slots (host feedback), so it adds no depth to the frame.
3. *Talk back and the dungeon master*: the owner's typed words are appended as text tokens (prefilled over a frame or
   two); Qwen's commands come from a small allowed vocabulary (constrained sampling: spawn, lights, open, ...), the host
   turns them into state edits (the sector and mover tokens are already host-editable: edit_demo.py).
**Open:** which Qwen (the family our checkpoint's architecture comes from; the owner mentions newer ones), 4-bit
format and kernel, how often it speaks (every few tics, or on events).
**Decided after (owner, 2026-11-06):** (a) Qwen stays out of the engine's planning: a dense block of its own in the same
layers (planning finds sparse structure; Qwen has none, and its growing text would break the cached plan); only the
game's writes into the word slots are planned. (b) No game words inside its sentences: the game is a *dashboard* of
fixed slots (state plus a short rolling list of recent events) rewritten in place each tic; new tokens read it, old
ones keep what they saw. **Turns (owner's idea): Qwen always has one.** Every tic it gets a look and either speaks or
emits a pass token; a pass is computed and thrown away (no growing transcript: 35 a second of silence). Once speaking
it emits a word-piece a tic, each reading the current dashboard, so it can switch tack mid-sentence. The owner's typed
line goes on the dashboard (seen at its next look, mid-sentence too) and into the transcript at its next pause.
Chattiness: a bias on the pass token's probability (drifting with time since its last comment), tuned so it decides
for itself but neither chatters nor reacts robotically to every hit. Unknown until phase 0: whether a small model
uses the pass token well from a prompt alone (else the bias and a minimum gap, still no training).
**Tuned live, shown live (owner):** prompting is a vibe, not a test: the system prompt, pass bias, minimum gap and
temperature live in a small file play_live re-reads when it changes (edit it mid-playtest; no restart, no replan: Qwen
is outside the plan), plus hotkeys for chattier / quieter; each change is logged beside the play recording. Its
tokens show the moment they come (a panel beside the game, or the terminal): a pass is a line break, runs of passes
collapse into one.

## Qwen phase 0: built (2026-11-06; `play_live ... qwen`, `exp/commentator.py`, knobs `exp/qwen.toml`)
- Qwen3.5-4B fp16 in its own thread and CUDA stream beside the network (the game loop syncs only its own stream).
  The host writes the facts as text (commentator.Facts: diffs of the player's and movers' state, sound ids). Named
  Qvetch (owner's pick of a name is open). Panel beside the game (a pass: a line break), Enter to talk, [ ] bias.
- Measured (7900 XT): load 9 s, 8.5 GB; a look (~200 new tokens on the cached prompt) ~200 ms alone, ~475 ms beside
  the game; a token 46 ms alone (kernel-launch bound: the DeltaNet layers fall back to PyTorch's reference code),
  93 ms beside the game; the network's frame 29 ms -> 50-60 ms while Qwen works. Memory 17.7 GB together at 160x100:
  at the owner's limit. 4-bit (or our own engine running Qwen) is needed before full res.
- Prompting (owner: rules hurt a small model; give a vibe and a conversation shape): a history of real turns that all
  speak teaches it to always speak, so its lines are quoted in the question, or (doc style, the Janus way) there is
  no assistant at all: a game log it writes into, the decision being whether the next line starts with its name.
  `exp/qwen_lab.py` runs prompt variants (`exp/qwen_prompts.toml`) over one scripted 3-minute session.
- The pass token is a knob (owner: "@", which it never says otherwise); a line starting with it is a pass, a pass
  or a newline later in a line ends it unseen. The turn's end token works too but needs a huge bias.
- Lab results (`logs/qwen_lab_run1.txt`, `run2.txt`; 180 looks of the scripted session):
  rules-first prompt: 4 lines, answered the player with "..."; vibe + a preloaded conversation that is mostly @
  (`chat_shape`): by far the most alive voice, but 81 rambling lines with verbatim repeats; the game's log as a
  document (`doc_log`, Janus-style): tender and odd, but it copies its own lines into loops, and looks cost 0.5 s
  (the whole log is prefilled); a commentary-track document: trivia-bot, loops. Round 2 with two output filters
  (not rules): `sentences` (a line ends after one or two) and `repeat_words` (a line sharing four words in a row
  with a recent line is dropped, already-shown words taken back): `chat_shape2` 13 lines, no repeats, every player
  line answered in character -> the default (`use = "chat_shape2"` in qwen.toml). `doc_log2`: 8 lines, the most
  unhinged ("The imp was my boyfriend."), slow. Lesson: a vibe plus a conversation shape, then filter the output;
  repetition and length are fixed outside the prompt, not with more rules.
- **Made cheap (2026-11-06, `engine = "q4"`, the default):** the profile said "CPU-bound" (40.6 of 45.8 ms
  issuing) but a GPU graph of our own decoder (`exp/qfast.py`: fixed-size state, the DeltaNet recurrence and the
  attention's key buffers; matches transformers, 20/20 greedy picks) only gave 39 ms: the CPU was waiting on a full
  queue. The real cost: rocBLAS's batch-1 matrix-vector runs at 180-300 GB/s on these shapes (the card: ~620;
  `exp/gemv_bench.py`). So `exp/q4.py`: 4-bit weights (groups of 64, scale + offset, round-to-nearest) and our own
  hiprtc kernel (a wave per 4 rows, 32 weights a lane a step; 660 GB/s on the output matrix), prefills dequantize
  per matrix (a kernel, 0.1 ms) into a scratch buffer for torch's matmul; loaded on the CPU and quantized onto the
  GPU (fp16 never on the GPU). Alone: 17.6 ms a token. Beside the game (700 frames, imp): the frame 31-35 ms (was
  50-60; 29 alone), a token 33 ms (was 93), a look 133-201 ms (was 475), both together 13.4 GB (was 17.7); Qwen
  itself 2.6 GB (was 8.6). The lab's voice survives 4 bits (`logs/qwen_lab_run3_q4.txt`). Trap met on the way: a
  check holding fp16 and its cache peaked at 16.4 GB and spilled into system memory (100 ms a token, 6.8 s prefills).
  Left: the ~1 ms a layer outside the matrices (small ops; fuse them), the small matrices' 160-180 GB/s (latency).
- **Context as a story (2026-11-06, `use = "story1"`, the default; owner: "story style makes more sense"):** three
  layers by rate of change. The level: sectors grouped into areas (`exp/areas.py`: joined across walkable openings
  64+ wide; doors, lifts, secret spots apart; features: size, sky, liquid floor, light, what it holds), named once per
  map by Qwen ("Area 59: the chainsaw yard"; cached `.cache/areas_<MAP>.json`, raw reply `logs/areas_<MAP>_raw.txt`).
  The story so far: Qvetch's own notes on "the marine" (3 sentences, every 30 s with something new; from the game's
  log of events and area changes, and a profile in words: kills, accuracy, deaths, secrets). Both in the cached part.
  The scene each look (`exp/story.py` scene_words): the area (and whether it is a revisit), monsters with sight of
  you and where (front / side / behind, distance in words), standing still, health and weapon, what just happened.
  Lab: names fit, notes mostly factual (some confabulation: an invented death), 6 lines in 180 looks, using places
  ("The vast hall... vast for one thing: the silence between blows."). In the game: scenes from the real state.
  Traps met: Qwen copied the literal "id:" label (ask for "Area N: name"); two rooms got one name (deduped); F.conv1d
  on ROCm goes to MIOpen, which compiles per new length: a long prompt hung 20 min, and it was also most of a token's
  time (fp16 graph 39 -> 18.4 ms a token, a 200-token prefill 292 -> 99 ms once replaced by shifted multiply-adds).
- **Is it coherent at all? (`exp/qwen_chat.py`, plain multi-turn chats, no game):** fp16 is fully coherent: facts,
  arithmetic, memory across turns, an exact log summary (55 damage, added right), and as Qvetch a vivid, in-character
  persona that remembers what you said ("You told me... you died to an Imp for the third time"). Its natural register
  is long theatrical replies with stage directions. Our 4-bit (round-to-nearest, groups of 64) costs: plain chat
  still fine, but it added 8+10+20+17 = 45, the persona turned shouty, and it lost the thread when asked to recall.
  So the game was starving it (a pass-or-one-line job, no real turns, its own lines only quoted), and 4-bit RTN also
  hurts. Options: better weights (8-bit, or 4-bit with smaller groups / sensitive layers kept), real dialogue turns
  when the player talks.
- **Thinking mode and 8-bit (2026-11-07):** with thinking on (`Brain.write(think=N)`), 4-bit adds right and keeps the
  thread, but it thinks to the 800-token cap nearly every reply: 9-18 s (fp16 11-41 s); only for background work.
  8-bit (`engine = "q8"`, the default now; `q4.py` Q8Linear: symmetric int8, groups of 64, our kernel): weight error
  16x below 4-bit; the layer matrices as fast as 4-bit (latency-bound), the output matrix 0.92 vs 0.53 ms; 4.34 GB.
  Plain chats without thinking: 55 right, recall right ("Tom, Doom"; "you died to an imp for the third time").
  Beside the game (600 frames): frames 30-31 ms (as with 4-bit; 36-38 while it writes its notes), a token 52 ms
  speaking, ~15 GB together.
- **9B at 4 bits (2026-11-07, the default now: `model = "Qwen/Qwen3.5-9B"`, `engine = "q4"`):** in the plain chats
  it is as right as 4B at 8 bits (55, both recalls) and a better Qvetch: calmer, literary, uses its own prompt ("It's
  just a cat to me, really. A fluffy, horned cat that wants to play."). Our simple 4-bit is fine at this size. 6.25
  GB alone (the shared ASCII vocabulary); beside E1M1 at 160x100 16.7 GB together (the owner's limit ~18), frames
  32-35 ms (4B at 8 bits: 30-31; copy-back and read-back a little slower too), a token 35 ms speaking, a look ~130-190
  ms. No room left for bigger maps or full res beside it: there 4B at 8 bits (~15 GB) or a better 3-bit 9B (GPTQ).
- **Told about "the user" (2026-11-07, owner's idea; `who`, `use = "story2"` the default):** in a user message "you"
  is the assistant, so "You are in the healing chamber, health 118%" told Qwen it was there ("the chamber you're
  bleeding out in" at 118%). Lab, the 9B, one session each: "you" 10 lines, mostly mood; "the user" 14, reacting to
  the events (the shotgun, the imp, the blue key) and quoting the profile ("Sixty percent. In this place, that's
  better than hope."); "the player" 12, between. Also found by the readout (`exp/qwen_readout.py`): its own six
  recent lines were most of each look (it reads itself), the brief is 800 tokens of "the passage between...".
- **Real turns (2026-11-08, `use = "story4"`, the default; owner):** "You said lately" is gone. Each user turn is "[Game
  m:ss] readout", then the user's own words if any; its lines are real assistant turns; a quiet stretch keeps one real
  `@` turn. Past turns are cached and the cache grows by what was added (a look reads ~70-100 new tokens: 97 ms median
  alone); a notes rewrite no longer drops it. Context limit 6,144 tokens: ~100 tokens an exchange, so 3-4 minutes
  (~45 exchanges) of history, then the oldest quarter goes (a full re-read, ~1.8 s on Qwen's thread). Lab: 21 lines (was
  14), following the rooms, fights and health (it overuses the health percent). In the game: frames 36-38 ms.
  Each look is read from scratch; the only memory is the text. Two prompts: the commentary and the notes call.
- Monsters ride lifts (2026-11-06): a sector id per mover (msid: the touched line's side, else kept), its live
  floor read by id when it touches no line. A tic late (the sector decisions come after the movers', since they need
  the player's last token); `exp/monster_lift_test.py`.

## Next: split Qvetch off, release standalone p(Doom) (agreed with the owner 2026-11-09; not started)
**Split.** GitHub cannot fork a repo into its own owner's account, so "fork" means a `qvetch` branch from today's main
(8a33bc6), or a second repo. Main then drops it in one commit, no history rewrite. Qvetch-only: exp/ areas, commentator,
gemv_bench, prompt_view, q4, q4_bench, q4_check, q8_bench, qfast, qfast_check, qwen.toml, qwen_bench, qwen_chat, qwen_lab,
qwen_prof, qwen_prompts.toml, qwen_readout, story; 13 lines of QWEN hooks in play_live. Stays in main: hard_exit, the
excepthook, the exit deadline, the frame watchdog (none are Qwen's), engine fixes.
**Facts found for the release (2026-11-09):**
- No LICENSE in the repo (nothing is licensed until one is added). Qwen3.5 is Apache 2.0; Freedoom is BSD-style.
- Runs on AMD only as written: engine.py's fused kernels go through hipk.py (hiprtc, ROCm on Windows, gfx1100). README and
  HANDOFF.md are stale (README: "Python 3.13", old scripts). constraints.txt is the only dependency record.
- `pdoom.py` is the one-command start (venv, torch from AMD's index, Freedoom checked by hash). First start compiles and
  plans (minutes); .cache/ holds 3.4-4.3 GB per level and size and `cache_trim` keeps it bounded.
**Open decisions (the owner's):** what the release is (code that builds the weights; or a downloadable checkpoint too, e.g.
on Hugging Face: it would hold Freedoom's art, which BSD allows); supported hardware (AMD only, or a CUDA port first); default
resolution and levels; what the headline claim is, stated so it survives a close look (see The goal).
**Decided (owner, 2026-11-09):** Qvetch goes on a `qvetch` branch. Code on GitHub only, no Hugging Face. 320x200 is the default
(the owner plays 160x100 for smoothness). The README gets an honest list (exact / fuzzy / cheated / not implemented / doesn't
run), then a technical section: the tricks and where they came from (HANDOFF.md lists the prior work: Qwenputer,
nesformer, qwenputer-doom, weight-space programming). The one-sentence claim: the owner has one, take the best of both.
Licence: GPL-2.0-or-later (decided: thinker.py copies Doom's GPL tables, info.c's states and m_random.c, and much logic is
ported from its code). LICENSE file still to add.
Draft announcement (owner's line, then the technical one; fps and level scope to add once final): "pDoom: running Doom in the
brain of an LLM. Gamestate and textures go in, pixels come out. No training: every wall, monster and pixel is computed by a
Qwen3.5 model's own attention heads and MLPs, each forward pass one game tic."
**CUDA (sized 2026-11-09):** the 10 fused kernels are already plain CUDA C++ (the engine has nothing HIP-specific in them).
hipk.py (58 lines) would need an NVRTC + cuLaunchKernel twin; hard_exit is Windows-only. An hour or so, but nothing here
can test it (one AMD card): ship AMD, invite the PR, or include it marked untested.
**Unmodified Qwen FPS (computed 2026-11-09, not measured):** the whole game does not fit. Dense in the stock class: 88-128 B
parameters (hidden 16,384, 86 layers), 0.4-0.5 TB at fp32, 700-775k tokens, hidden state 46-51 GB. A forward pass without
a cache is ~1.5 EFLOP (crude): about half a day per frame on this card even if it fitted; hours with the prefix cached. The
stock class has only ever run an 80x50 crop of an old version (46 s a frame on CPU, HANDOFF). A real number needs another
way: every layer through the stock module's code, one at a time (5 GB each), checked against the engine.
**Before release, unverified or unfinished:**
- The full suite has not run since the sight cull and FusedHead.cap_for (run at 160x100 and 320x200).
- Stock-transformers proof: stock_full.py (removed, in git history) belonged to the first design (the map in the weights) and said nothing
  about today's network. Needed: every layer through the stock module's code, one at a time, compared with the engine.
- Which levels ship: E1M1, E1M5 play; E1M2-4 ~16 fps at 160x100, unplayed to the end; E1M6-7 too big. Missing content
  (spectres, lost souls, barons, E1M8's boss floor, stairs, crushers) decides how far a player can get.
- A level's transition and a real Esc exit, by hand; a run from a clean clone on a clean venv.
- A technical / interactive explainer page: the owner has one from an outdated snapshot to reuse or replace,
  https://claude.ai/code/artifact/64b65670-290b-4a1f-9f18-24d2f32abcac
- Presentation: README, a short video or GIF, the tweet ("Does it run Doom?" / "What's your p(Doom)?"), an honest
  list of what the host does (input, display, copy-back, sound playback) and what it does not.

## What this session taught (2026-11-06)
- **Token order is the dataflow.** Attention only looks back: whatever must be read has to sit earlier in the
  sequence, and the only way backwards is the host's copy-back (one tic). Autoaim needed its own ray tokens after
  the walls; the teleport is found from last tic's step. Design new stages by where their tokens go first.
- **Channels belong to tokens, not to the model.** Two inputs can share a channel when no head reads both kinds of
  token (the rays' checklist on the walls' ids: 25% less frame memory). The same idea is the packed residual, and the
  room for Qwen. But writes are ordered per channel by the compiler: two stages writing one channel serialize.
- **Every fixed width is a level-size assumption:** 256 sector ids, 16-wide one-hots, 'a level has monsters', the
  E1M1 special list. map_probe / map_frame walk / special_test found them in minutes without a playtest.
- **A test that checks only its endpoint can pass while the rest breaks:** hitscan matched while the renderer read
  ray values (shadowed names in the giant compile function: stages go in their own functions now), and a commented-out
  door flag slipped through until door_test ran. Run the tests a change touches, the suite at a batch's end.
- **The network as the source of every output stream:** pixels, sound ids, soon words. The host is an I/O device
  (shows, plays, types in); the deciding token emits what happened. Qwen's commentary is the same pattern.
- **Depth grows with features** (160x100: 74 -> 86 layers today); sequential choices become one-step forms
  (the sound pick), and reads split so slow values don't hold up fast ones (the shot's hit vs its effects' point).
- **Write ordering is the compiler's, not the transformer's:** heads and MLPs of one layer may add into one channel
  together (that is the residual); only same-token writes the reader needs both of must be ordered. The compiler keys
  "when is this channel ready" by channel alone, not by the token kind written (the pools half-know kinds): teaching it
  that would let stages share write channels without serializing.
- **To do: a frame debugger** (`trace_frame.py`): a frame's state (a play recording or a test's), run on the GPU layer
  by layer saving chosen tokens' rows, and on the CPU with compiler.run_sparse (the same arithmetic); per layer the
  value of a chosen output or channel on those tokens, the first layer where they differ, and that unit's or head's
  source line (the compiler records each channel's origin; depth.py prints them). It would place the mystery below.
- **Unexplained, watch for it:** reading a teleport line's values through the movement's crossing read came out 0
  (the inputs were there; the same values read like the world stage's walk-over reads came through). An engine or
  planner behaviour not understood yet; it may bite elsewhere.

## Plan (agreed 2026-11-05; reordered by the measurements above)
In order; each with the usual per-tic tests and a full-res graph_prof before and after.
- **Done: blockmap pairs for the monsters' moves** (`bmap`, `monster_stage`): one token per (monster, slot) reads
  its monster's position, its cell's slot in a static table (lines within 41 of a 128 cell, solid decorations within
  r + 41; max 36 on E1M1), fetches that wall by index (`wk1/wk2` keys on the walls) and tests one monster x one wall.
  1,044 tokens instead of 4,224 copies x 10 monsters. Only 55 -> 54 ms: the early layers are mostly pixel work.
  Still on line copies: sight (`mcop`, 10 monsters per copy), fireballs and the player (`copies`): ~1 ms each.
  Sight by sector-pair lists does not pay: REJECT rules out 71% of pairs but the rest list up to 561 possible
  blockers (median 58). Per-sector visibility for the renderer: the same table idea, plus an engine change (the
  fused peel scans a fixed key set: keys switched off per frame must be compacted to save anything).
- **Done: see-through runs** (design below; commit 08d50bf): sprites and grates by one exact lookup per pixel over
  post tokens, Doom's sprite clipping on the columns. Images match the old renderer; 54 -> 49 ms, 79 -> 74 layers.
  Left on the table: the post tokens' 12 slot reads (layers 48-49, ~3.4 ms) and two row-table reads (~1 ms).
- **Done: peels by one-hot column** (2026-11-06): thermometer queries made the fused kernel sum ~320 products per
  key; a one-hot column query against per-column scores is one. Peel steps 0.45 -> 0.2 ms, 49 -> 45 ms. (Cluster
  bounds, the exact form of latent sparse attention, would not have helped here: per-dimension bounds on
  thermometer-coded scores are loose.) Same lesson as the post lookup: **prefer one-hot queries and keys carrying
  the value, over thermometer queries and difference keys.**
- Open: 3 pixels of snap view 2 differ since the see-through runs (sprite edges at (212, 62), (188, 63), (312, 76)):
  check against real Doom when touching sprite clipping again. One see-through post read (layer 26) still scans
  150k keys (its block digits tie: its values are per column, any block would do).
1. **The fetch by numbers** (the owner's "apply the whole texture at once", squinted; see the design's last item):
   an engine that buckets table-trick pairs (2k, -k^2) by round(query) would let fetches take tid, block and row as
   plain numbers: texture-id one-hots (~170 units per pixel left) and block / row picking (~210) go.
2. **Done 2026-11-06: autoaim, on ray tokens** (12 tokens after the walls, `lay['rays']`: 3 aim tries, 7 pellets,
   the centre, melee). Each wall and shootable thing scores per ray where it can matter (a crossed line that is
   one-sided or whose floors or ceilings differ; a thing whose box the ray crosses); each ray token peels its 12
   nearest such intercepts like a column (same check channels) and walks them in order: the aim tries narrow Doom's
   window line by line and take the first thing meeting it (P_AimLineAttack, exact); the shot rays read the tries
   (earlier tokens) and take the first intercept that stops the bullet at that slope (P_LineAttack). The shot token
   reads the shot rays. **Why tokens: attention only looks back.** The player token (before the walls) cannot read
   them, and the walls cannot learn a slope found later; a first try that did both crashed the plan (a head with no
   key candidates: `vpos.max()` on an empty tensor) and then hung on exit. Then a logic-only pass (no renderer) could run extra tics between frames for real-time
   35 tics a second (now one tic per frame: ~20 a second, mild slow motion).
3. **Infighting**: target id per monster (read the target's position like `ipos`), pairwise hit tests on the decision
   tokens, damage through `sum_read`, Doom's retarget rules. (The pairs make per-monster line work cheap.)
4. **Column texture slices** (the big renderer rewrite): a column token reads each surface's texture column once and
   lays out its pixels in its residual (16k wide), instead of one texel lookup per pixel.
5. **Closed forms instead of counters** (tally, damage/bonus counts, doors and lifts between interruptions): mainly
   simpler state and fewer copy-back channels, little speed (the tail is ~2.5 ms).
6. **Compiler: flatten boolean trees**: upper bound measured small (~1-2 ms); do it with item 2.
7. Engine, still open: the 3 texture heads at 25-27 (bucketed-lookup miss, ~2.7 ms); the player broadcast read at
   layer 0 (91 values to 72k tokens, 0.9 ms: pixels need few of them); a peel step's scoring (~0.25 ms per peel).
8. Later: per-sector visibility for the peels; Doom's low-detail mode; 16-bit where safe; the LLM aspect.
9. **Post-release (owner, 2026-11-06):** the 35 FPS budget (above); exploding barrels; and three ideas from MoE
   expert streaming (Strata, Project Maya: a router picks which experts a token needs, the engine streams them from
   RAM/NVMe and caches hot ones in VRAM), where the 20 GB limit becomes RAM + VRAM and only speed counts:
   - **Mode graphs:** the host already knows the game's mode from the fed-back state (playing, dead, intermission,
     menu). Plan and capture a graph per mode, each without the others' units; keep them in RAM, swap on a mode
     change. First measure what the rare paths cost per tic now (`group_ops.py`): the engine skips only what the
     structure analysis proves zero, so death/intermission/tally work may run every tic.
   - **Visible walls as routed tokens:** a fixed number of wall slots filled per frame from a per-sector visibility
     table (host or a first stage), instead of every line of the map: render work then scales with what is in view,
     not with the level (big maps). Monsters keep their own line work (blockmap pairs) and are unaffected.
   - **Packed residual:** x is 8.3 GB at full res (127k tokens x 16,384 channels, dense) while most tokens use a few
     hundred channels. Per token kind, store only the channels it can touch; heads and MLPs map channel ids per kind
     (a head's queries, keys and values can come from different kinds). Several times less memory (room for a Qwen)
     and a cheaper start (the ~5 ms of zeroing). Invasive in the fused kernels and the in-place start.

## Design: see-through runs (2026-11-05; built, commit 08d50bf)
**Why not "column texture slices" as first written.** The idea was: a column reads each surface's texture column
once and lays out its pixels in its residual. But a pixel reads by attention, and a read returns the whole value
vector: picking "my row" out of 200 rows' worth of channels costs a unit per row on every pixel, more than the
lookup it replaces. Rows can only be picked by keys, which means one token per row or per run: that is what pixels,
spans and texture tokens already are. Also floors and ceilings are not columns of a texture at all (Doom draws them as
horizontal spans), so they could never be sliced per column. What does carry over: work that is the same for a whole
run of rows belongs on a run token, and the pixel should do one lookup.
**Measured why the pixels are expensive** (`exp/group_ops.py`, `exp/zero_units.py`): ~1,580 units per pixel, only 13%
exactly zero on a real frame, so engine-side skipping cannot help; the cost is the shape "per row x per sprite slot x
per post": each pixel tests all 8 sprite slots against all 10 posts (and 4 grate slots), present or not.
**Rejected on the way:** a smaller post limit for sprites (imp frames really have 5-10 posts per column); judging
sprites by their outline and only the front two in full (wrong where three stack: crowds of imps would show holes);
splitting spans per surface so texture ids are per run (triples the span tokens, which costs what the pixels save);
the bar's digit math gated by a flag (bar pixels share an engine token group with the 3D view, so nothing is skipped).
**The design.**
- *Post tokens:* one token per (column, see-through slot, post): 320 columns x (8 sprite + 4 grate slots) x 10 posts =
  38,400 tokens, after the spans. Each reads its slot's fields from its column (one head per slot, into shared
  channels, as spans read their entry) and becomes one run of rows [a, b) with that slot's texture id (as one-hot
  digits, computed once here), texture u, its vertical mapping and light. Empty slots and unused posts: an empty run.
- *Clipping as Doom does it (R_DrawSprite):* on the column, per sprite slot, find the farthest wall-list entry that is
  in front of the sprite (the current front/far rule per entry, 8 x 24 tests per column: cheap) and take the running
  floor/ceiling clip there (`Bs`/`Ts`, already built for the spans: Doom's cumulative sprtopclip/sprbottomclip). Each
  post is cut to that window. Grates: their line's opening, cut the same way. This replaces the per-pixel
  front/far/occg/gvis tests and is closer to Doom than today's per-pixel solid-stop side test.
- *Order:* rank every slot of a column by depth (sprites and grates merged: 12 x 12 depth tests per column), as
  Doom's R_DrawMasked sorts sprites and masked segs.
- *One lookup per pixel, exact:* bucketed by column (as the span lookup). A pixel's row is static, so its query
  carries its row as a one-hot (200 static input dims). A post token's key carries the rows it covers as a 0/1
  indicator over the same 200 dims, built by two reads of a 200-row prefix table (the table trick on its first and
  last row; the second read's field negated: thermometer(first) - thermometer(last)). The score is then exactly 1
  inside the run and exactly 0 outside, so a small priority lam x (12 - rank) on top orders overlapping runs with no
  edge error at all; a "nothing here" key per column scores 0.5. The query has 2 non-zeros, so the fused kernel's
  score loop stays cheap. (First draft scored "inside" as 1 - ((v - m) / h)^2: that varies from 0 to 1 inside the
  run, so no bonus can both beat the variation inside and not leak past the run's edge outside. Rejected.)
  The winner's fields come back: texture id digits, u, mapping, light; the pixel computes vt and does the
  see-through fetch as today, minus its one-hots.
- *Posts per column (measured):* most in one column 10 (ELECA0, a lamp; texdata already closes the smallest gaps
  beyond 10), monsters up to 7 (SARG, TROO frames), 1.7 on average over drawn columns. Posts belong to one texture
  column, not shared. With this design MAXP only sets the number of post tokens, not the per-pixel cost.
- *The shot:* today it reads "first shootable sprite" from the crosshair pixels' post tests. It would read the post
  tokens of its 7 columns at the crosshair row instead (a second key with only shootable slots: 7 queries, cheap).
  (Doom's hitscan really tests the thing's box, not its picture: plan item 2 fixes that.)
- *Expected:* ~650 of the ~1,580 units per pixel gone (~40M token-units, ~5 ms); costs: one 64000-query lookup with
  ~120 keys per bucket (~1-1.5 ms, like the span lookup), 38,400 post tokens of ~60 units (~2M token-units), the
  column-side clip and rank work (tiny). Net ~3-4 ms of 54, and 8 / 4 slots or 10 posts no longer multiply per-pixel cost.
- *Open questions:* post tokens add ~38k tokens to x (5.8 GB now: +2.5 GB at 16,384 channels; the owner's limit is
  ~18 GB on the 20 GB card: check the plan's peak); the probe frame must have overlaps so the lookup gets checked.
- *Next after it (the owner's idea, 'apply the whole texture to the wall at once', squinted):* the per-pixel fetch
  already is that: one attention row per pixel picks its texel, a view-dependent resampling matrix. What costs is the
  bookkeeping around it: texture ids as one-hot digits (264 units per pixel) and block / row picking (209), there
  only so the engine can bucket the keys. An engine that buckets by whole numbers given as table-trick pairs
  (2k, -k^2: the bucket is round(query)) would let the fetch take tid, block and row as plain numbers: ~470 units
  per pixel less, and every table read gets bucketed too.

## Pitfalls already paid for (do not relearn)
- **A stage written inline in `_compile_vis` shares its names with what follows.** The ray tokens' code once reused
  `u` (the column/pixel coordinate) and `lo`/`hi` (the walls' heights): the renderer computed from ray values, 108
  layers instead of 74 and a pixel lookup that could not bucket (2.8 s a frame), while hitscan_test still passed.
  New stages go in their own function (`_ray_tokens`).
- `into=` channels shared by two stages on different tokens still order every write: the columns' peels waited for
  the rays' (74 -> 86 layers). Each peeling stage gets its own 'taken' channels (`chkr`).
- When a test 'hangs', look at the frame time first (graph_prof): a slow plan looks like a hang.
- `c.mul(a, b)` is exact only while a > ~-K (K = 20: a silu gate on K + a). Put the factor that cannot go very
  negative first (sight's cross-product magnitudes, not its height differences: those made far ledge sights fail).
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
- **Compiler pools decide channel sharing:** a value made while `c.pool('spans')` is set may share a channel with a
  span token's value, and the planner then runs every earlier writer of a channel live on a group for that group
  (span tokens ran the columns' whole texture work: +17 ms). Set the pool of the tokens a value lives on.
- **One-hot inputs per token explode the structure analysis** (a row one-hot made every pixel its own input pattern:
  124k patterns, tables over 10 GB): declare them in `onehot_families`.
- **Debug taps:** `c.dbg_post` / `c.dbg_pix` dicts of expressions survive channel reuse (compiler maps them);
  `exp/post_dbg.py` reads them at their own layer (attention outputs: one layer later than MLP outputs).
- **Row geometry:** with the status bar the view is 168 rows centred on row 84 (`row_v`), not HT / 2.
- **Test scripts end with `os._exit(0)`** (GPU teardown can hang on exit): inside the suite that hung the whole
  process; the suite turns it into the end of the test.
- **Lookups and fp32:** ids stay one-hot digits (as plain numbers a 600-id score needs weights ~1e5 and scores ~1e10:
  fp32 rounding swamps the column term). Within a bucket, scores near the peak are equal up to rounding: search
  positions from the key structure, never scores.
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
- **Tests: `exp/suite.py W H K [tests]`** runs them all in one process on one shared plan (~4.5 minutes after a code
  change at 160x100; the old way re-planned per test, ~30). Gameplay tests (per tic vs Doom): `hitscan_test`, `sight_test`, `fx_test` (lights, puffs, blood), `sector_test` (the player's sector at vertices), `sound_test` (sound events vs the state), `special_test` (MAP=E1Mn: every door, lift, floor kind vs Doom), `teleport_test`, `exit_lines_test`, `imp_test`, `imp_phase` (every monster move vs Doom's rules), `shoot_test`,
  `monster_test`, `weapon_test`, `drop_test`, `pickup_test`, `armour_test`, `death_test`, `exit_test`, `hazard_test`,
  `door_test`, `lift_test`, `ride_test`, `switch_test`, `attack_test` (log only), `control_test` (movement).
- Speed: `graph_prof.py W H K [top]` (each layer's graph timed, what it holds), `layer_kern.py W H K L1,L2` (each
  head's and the MLP's graph within a layer), `depth.py W H K [n]` (critical path, CPU only), `exact_ab.py W H K
  save|cmp name` (bit-for-bit A/B of an engine change over played tics), `layer_work.py W H K L0-L1` (MLP work per
  layer by token kind), `group_ops.py W H K kind L0-L1` (which ops a token kind's units come from), `frame_time.py`. (`head_time.py` is stale.)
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
