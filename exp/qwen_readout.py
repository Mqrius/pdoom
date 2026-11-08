"""One look, exactly as Qwen got it, to a file: qwen_readout.py [trace file] [look time, e.g. 01:23:19] ->
logs/qwen_readout.txt. From logs/qwen_<stamp>_trace.jsonl (the token ids the model really used, decoded with nothing
hidden). By default the newest look where the player spoke, else the newest. The notes are inside the cached part."""
import sys, os, json
path = sys.argv[1] if len(sys.argv) > 1 else max((os.path.join('logs', f) for f in os.listdir('logs') if f.endswith('_trace.jsonl')), key=os.path.getmtime)
at = sys.argv[2] if len(sys.argv) > 2 else None
R = [json.loads(l) for l in open(path, encoding='utf-8')]
looks = [i for i, r in enumerate(R) if r['k'] == 'look' and (at is None or r['ts'] == at)]
i = looks[-1] if at else next((j for j in reversed(looks) if R[j]['answer']), looks[-1])
c = next(r for r in reversed(R[:i]) if r['k'] == 'cached'); l = R[i]
out = (f"# {path}, the look at {l['ts']}: cached {c['n']} tokens + this look {l['n']} tokens, then it wrote {l['gen_n']}\n"
       f"# p(speak) log10 {l['p_speak']:.2f}, pass logit {l['bias']:+.2f}; {l['why']}{': ' + l['line'] if l['line'] else ''}\n"
       f"# Below this line: exactly what it got, then what it generated, with nothing added.\n" + c['text'] + l['text'] + l['gen'] + '\n')
open(os.path.join('logs', 'qwen_readout.txt'), 'w', encoding='utf-8', newline='').write(out)
print('-> logs/qwen_readout.txt')
