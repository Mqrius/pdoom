"""One look, as Qwen sees it (CPU only): qwen_readout.py [qwen log] [look time, e.g. 01:23:19] -> logs/qwen_readout.txt.
Rebuilds the cached part from exp/qwen.toml (the system prompt, the level brief from the cached area names, the notes
in force at that time from the log's STORY lines, the example turns) and takes that look's fresh part (the scene,
the conversation, the player's line) and Qwen's answer from the log; writes them as the chat template renders them,
special tokens included, with token counts per section."""
import sys, os, ast, json, re
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import commentator as cm, story as sty, areas as ar
log = sys.argv[1] if len(sys.argv) > 1 else sorted((os.path.join('logs', f) for f in os.listdir('logs') if f.startswith('qwen_2') and f.endswith('.log')), key=os.path.getmtime)[-1]
at = sys.argv[2] if len(sys.argv) > 2 else None
argv = sys.argv; sys.argv = argv[:1] + ['160', '100', '24']
import attn_full as af
sys.argv = argv
from transformers import AutoTokenizer
cfg = cm.load_cfg('exp/qwen.toml')
lines = open(log, encoding='utf-8').read().splitlines()
looks = [i for i, l in enumerate(lines) if ' LOOK ' in l and (at is None or l.startswith(at))]
i = looks[-1] if at else next((j for j in looks if 'The player says' in lines[j]), looks[-1])
fresh = ast.literal_eval(lines[i].split(' LOOK ', 1)[1])
answer = lines[i + 1] if i + 1 < len(lines) and ':' in lines[i + 1] else '(passed)'
notes = ''
for l in lines[:i]:
    m = re.match(r'\S+ STORY \([\d.]+ s\): (.*)', l)
    if m: notes = m.group(1)
R = ar.areas(af.mp, af.ml, af.lv)
names = {int(k): v for k, v in json.load(open(os.path.join('.cache', f'areas_{af.MAP}.json'))).items()}
brief = sty.level_brief(R['areas'], names, af.MAP)
extra = brief + ('\n\nYour notes on the marine so far: ' + notes if notes else '')
tok = AutoTokenizer.from_pretrained(cfg['model'])
cached, _ = cm.chat_texts(tok, cfg, 'X', extra)
n = lambda t: len(tok.encode(t, add_special_tokens=False))
sysm = cached[:cached.index('<|im_end|>') + len('<|im_end|>')]
shots = cached[len(sysm):]
out = [f'# One look as Qwen sees it ({cfg["model"]}): from {log}, the look at {lines[i][:8]}',
       f'# The cached part ({n(cached)} tokens) is prefilled once and reused until it changes (new notes, an edited prompt);',
       f'# each look adds the fresh part ({n(fresh)} tokens) and Qwen writes on from its end (one line, or @ to pass).',
       '', f'======== CACHED 1/2: the system message ({n(sysm)} tokens: the prompt {n(cfg["prompt"])}, the level {n(brief)}, the notes {n(notes)})',
       sysm, '', f'======== CACHED 2/2: the example turns ({n(shots)} tokens)', shots,
       '', f'======== FRESH: this look ({n(fresh)} tokens: the scene, what it said lately, what you said)', fresh,
       '', '======== WHAT IT WROTE', answer]
open(os.path.join('logs', 'qwen_readout.txt'), 'w', encoding='utf-8').write('\n'.join(out) + '\n')
print('\n'.join(out[:3])); print('-> logs/qwen_readout.txt')
