"""Qwen as a plain chat model, no game (is it coherent when given a fair chance?): qwen_chat.py [fp16|q4|both].
Multi-turn conversations through commentator.Brain.write (the same model and engine as the commentator): ordinary
questions, a little reasoning, memory across turns, Qvetch's persona with plain turns, and summarizing a game log.
Each reply follows the conversation so far (its own earlier replies included). Greedy-ish (temperature 0.3).
-> DONE"""
import sys, time, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import commentator as cm
which = sys.argv[1] if len(sys.argv) > 1 else 'both'
THINK = int(sys.argv[2]) if len(sys.argv) > 2 else 0          # thinking mode: at most this many thinking tokens (0: off)
base = cm.load_cfg('exp/qwen.toml')
if len(sys.argv) > 3: base['model'] = sys.argv[3]               # (another model: qwen_chat.py q4 0 Qwen/Qwen3.5-9B)
PERSONA = base['prompt'].replace('{name}', base.get('name', 'Qvetch')).replace(
    ' You watch quietly and speak only when something is worth it; when you have nothing to say you write @.', '')
LOG = """[0:03] went into the start hall
[0:09] a zombieman noticed you
[0:10] you took 8 damage
[0:12] you killed a zombieman
[0:25] went into the water medikit room
[0:31] you took 10 damage
[0:33] you killed a zombieman
[0:44] you found the shotgun!
[0:58] went into the secret spot
[1:00] you found a secret!
[1:03] went into the chainsaw yard
[1:11] you took 20 damage
[1:12] you took 17 damage
[1:14] you killed an imp"""
CONVS = [
    ('plain assistant', 'You are a helpful assistant.',
     ['What is the capital of Australia, and why is it not Sydney?',
      'I have 3 apples, I eat one and buy two packs of 4. How many do I have? Show the steps briefly.',
      'My name is Tom and my favourite game is Doom. Remember that.',
      'Write two sentences about a rainy day.',
      'What did I say my name and favourite game were?']),
    ('Qvetch, plain chat', PERSONA,
     ['Hi. Who are you?',
      'What is your favourite room in this level?',
      'I just died to an imp for the third time. Any advice?',
      'Why do you love your monsters so much?',
      'What did I tell you happened to me earlier in this conversation?']),
    ('the log, summarized', 'You are a careful note-taker.',
     ['Here is the log of a Doom player\'s first minute and a quarter:\n' + LOG + '\n\nSummarize it in three sentences. '
      'Only what the log says.',
      'How much damage did the player take in total? Add it up.',
      'Did the player die? Answer from the log.']),
]


def run(engine):
    cfg = dict(base); cfg['engine'] = engine
    torch.manual_seed(0); t0 = time.time(); b = cm.Brain(cfg)
    print(f'\n######## {engine} (loaded in {time.time() - t0:.0f} s)', flush=True)
    for title, sysm, turns in CONVS:
        print(f'\n=== {title}', flush=True); msgs = [dict(role='system', content=sysm)]
        for u in turns:
            msgs.append(dict(role='user', content=u)); t1 = time.time()
            r = b.write(msgs, max_tokens=160, temperature=0.3, think=THINK); msgs.append(dict(role='assistant', content=r))
            tn = f', thought {b.think_n} tokens' if THINK else ''
            print(f'> {u}\n{r}\n  ({time.time() - t1:.1f} s{tn})', flush=True)
    del b; torch.cuda.empty_cache()


for e in (['fp16', 'q4'] if which == 'both' else [which]): run(e)
print('DONE')
