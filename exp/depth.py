"""Where the layers go: compiles the game network (CPU only) and walks back from the deepest outputs along the
longest chain of dependencies, printing each step's op and its place in our code; then per layer which stages
make channels there.   depth.py W H K [n_outputs]   -> DONE"""
import sys, collections
sys.path.insert(0, '.'); sys.path.insert(0, 'exp')
import compiler
snap = {}
_fin = compiler.Circuit.finish
def finish(s):
    dep = collections.defaultdict(set)                       # channel -> channels it is computed from
    for L, us in s.units.items():
        for gate, up, out in us:
            for o in out: dep[o] |= set(gate) | set(up)
    for a in s.attns:
        ins = set().union(*[set(e) for e in a['query'] + a['key'] + a['value'] + [a['gate']]])
        for ch in a['chans']: dep[ch] |= ins
    for r in s.reads:
        ins = set().union(*[set(e) for e in r['query'] + [r['gate']]])
        for ch in r['chans']: dep[ch] |= ins
    snap.update(dep=dep, level=dict(s.level), op=dict(s.op), outputs={k: dict(v) for k, v in s.outputs.items()})
    return _fin(s)
compiler.Circuit.finish = finish
import attn_full as af
af._compile_vis(tex=True, control=True)
dep, level, op, outs = snap['dep'], snap['level'], snap['op'], snap['outputs']
lv = lambda ch: level.get(ch, 0)
N = int(sys.argv[4]) if len(sys.argv) > 4 else 3
deep = sorted(outs, key=lambda k: -max(lv(ch) for ch in outs[k]))
print('deepest outputs:', [(k, max(lv(ch) for ch in outs[k])) for k in deep[:15]])
for k in deep[:N]:
    ch = max(outs[k], key=lv); print(f'\n=== chain to output {k} (level {lv(ch)})')
    seen = {ch}
    while dep.get(ch, set()) - seen:
        kind, where = op.get(ch, ('?', ''))
        p = max(dep[ch] - seen, key=lv); seen.add(p)
        print(f'{lv(ch):3d} {kind:10s} {where[:150]}' + ('' if lv(p) >= lv(ch) - 1 else f'   (waits {lv(ch) - lv(p) - 1})'))
        ch = p
print('\n=== per layer: the functions making channels there (top 4)')
per = collections.defaultdict(collections.Counter)
for ch, L in level.items():
    kind, where = op.get(ch, ('?', ''))
    fn = where.split(' < ')[0].split(' ', 1)[-1] if where else kind
    per[L][fn] += 1
for L in sorted(per): print(f'{L:3d}', ', '.join(f'{f} {n}' for f, n in per[L].most_common(4)))
print('DONE')
