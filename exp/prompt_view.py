"""Exactly what Qvetch gets, live: a window beside the game (play_live opens it with qwen; PROMPTVIEW=0: not). It follows
logs/qwen_<stamp>_trace.jsonl, which the model code writes from the token ids it really used, decoded with nothing
hidden. The big pane is one continuous stream, in the order Qwen reads it, with no text of ours in it: the cached part
(white), this look's part (yellow), then what it generated (green), including anything the filters then threw away.
Everything of ours is in the status line above it. Each look is read from scratch: this is the whole of what the model
has, nothing carries over but what is in the text. "notes call" swaps in the separate prompt that rewrites its notes
(a model call of its own, every 30 s). "freeze" holds it still; "follow" keeps the view at the end.
prompt_view.py <trace file> [pid of the game: the window closes with it]; PV_DUMP=file: write the big pane once and exit."""
import os, sys, re, json, ctypes, tkinter as tk

path = sys.argv[1]; game = int(sys.argv[2]) if len(sys.argv) > 2 else None; DUMP = os.environ.get('PV_DUMP')
BG, FG, DIM, HOT, ME = '#101010', '#d8d8d8', '#6f8fb0', '#ffd98a', '#7ed67e'
root = tk.Tk(); root.title('Exactly what Qvetch gets'); root.geometry('820x1000+40+20'); root.configure(bg=BG)
top = tk.Frame(root, bg=BG); top.pack(fill='x')
status = tk.StringVar(value='waiting for the first look...')
tk.Label(top, textvariable=status, bg=BG, fg=ME, font=('Consolas', 10, 'bold'), anchor='w', justify='left', wraplength=660).pack(side='left', fill='x', expand=True, padx=6)
freeze, follow, notes = tk.BooleanVar(value=False), tk.BooleanVar(value=True), tk.BooleanVar(value=False)
for t_, v_ in (('freeze', freeze), ('follow', follow), ('notes call', notes)):
    tk.Checkbutton(top, text=t_, variable=v_, bg=BG, fg=FG, selectcolor=BG, activebackground=BG, activeforeground=FG,
                   command=lambda: show()).pack(side='right')
pane = tk.PanedWindow(root, orient='vertical', bg=BG, sashwidth=6); pane.pack(fill='both', expand=True)


def box(h):
    f = tk.Frame(pane, bg=BG); t = tk.Text(f, wrap='word', bg=BG, fg=FG, font=('Consolas', 10), height=h, relief='flat', padx=6, pady=4)
    b = tk.Scrollbar(f, command=t.yview); t.configure(yscrollcommand=b.set); b.pack(side='right', fill='y'); t.pack(side='left', fill='both', expand=True)
    t.tag_configure('cached', foreground=FG); t.tag_configure('fresh', foreground=HOT); t.tag_configure('gen', foreground=ME)
    t.tag_configure('special', foreground=DIM); t.tag_raise('special'); pane.add(f); return t


main = box(58)
pos, partial, cached, look, write = 0, '', None, None, None
SPECIAL = r'<\|[a-z_]+\|>|</?think>'


def render(t, parts):
    y = t.yview()[0]; t.configure(state='normal'); t.delete('1.0', 'end')
    for text, tag in parts: t.insert('end', text, tag)
    full = ''.join(p[0] for p in parts)
    for m in re.finditer(SPECIAL, full): t.tag_add('special', f'1.0+{m.start()}c', f'1.0+{m.end()}c')
    t.configure(state='disabled'); return y


def show():
    if notes.get():                                            # (the separate call, instead: a prompt of its own)
        if write is None: status.set('no notes call yet'); return
        render(main, [(write['text'], 'cached'), (write['gen'], 'gen')]); main.see('end')
        status.set(f"{write['ts']}  the separate call: {write['why']} ({write['n']} tokens, then it wrote {write['gen_n']}). Not part of the commentary prompt; its result appears there as the notes.")
        return
    if cached is None or look is None: return
    y = render(main, [(cached['text'], 'cached'), (look['text'], 'fresh'), (look['gen'], 'gen')])
    if follow.get(): main.see('end')
    else: main.yview_moveto(y)
    pc = f"{100 * 10 ** look['p_speak']:.0f}%"
    status.set(f"{look['ts']}  cached {cached['n']} + this look {look['n']} tokens, then it wrote {look['gen_n']}\n"
               f"p(not passing) before the bias {pc}, pass logit {look['bias']:+.2f}{', forced to answer' if look['answer'] else ''}, T {look['T']}, repeat penalty {look['rp']} on {look['avoid']} lines\n"
               f"{look['why']}" + (f": {look['line']}" if look['line'] else ''))


def poll():
    global pos, partial, cached, look, write
    if game is not None:                                       # (the game gone: so are we)
        h = ctypes.windll.kernel32.OpenProcess(0x1000, False, game); code = ctypes.c_ulong()
        alive = h and ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code)) and code.value == 259
        if h: ctypes.windll.kernel32.CloseHandle(h)
        if not alive: root.destroy(); return
    try:
        with open(path, encoding='utf-8') as f:
            f.seek(pos); new = f.read(); pos = f.tell()
    except OSError: new = ''
    if new:
        partial += new; lines = partial.split('\n'); partial = lines.pop()
        for ln in lines:
            r = json.loads(ln)
            if r['k'] == 'cached': cached = r
            elif r['k'] == 'look': look = r
            elif r['k'] == 'write': write = r
        if not freeze.get(): show()
    if DUMP:
        open(DUMP, 'w', encoding='utf-8', newline='').write(main.get('1.0', 'end-1c')); root.destroy(); return
    root.after(150, poll)


root.after(150, poll); root.mainloop()
