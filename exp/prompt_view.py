"""What Qvetch sees, live: a window beside the game (play_live opens it with qwen; PROMPTVIEW=0: not). It follows
logs/qwen_<stamp>_prompts.txt, which the commentator writes, in the order Qwen reads it: at the top the cached part (the
system prompt, the level, its notes, the example turns), replaced whenever it changes; below it the latest look (the
fresh part: the scene, its recent lines, what you said), then what it answered, or @. p(speak) is in the title line.
Tick "freeze" to hold it still and read.
prompt_view.py <prompts file> [pid of the game: the window closes with it]"""
import os, sys, re, ctypes, tkinter as tk

path = sys.argv[1]; game = int(sys.argv[2]) if len(sys.argv) > 2 else None
BG, FG, DIM, HOT, ME, YOU = '#101010', '#d8d8d8', '#808080', '#ffbe5a', '#7ed67e', '#78c8ff'
root = tk.Tk(); root.title('Qvetch sees'); root.geometry('760x980+40+20'); root.configure(bg=BG)
top = tk.Frame(root, bg=BG); top.pack(fill='x')
status = tk.StringVar(value='waiting for the first look...')
tk.Label(top, textvariable=status, bg=BG, fg=HOT, font=('Consolas', 11, 'bold'), anchor='w').pack(side='left', fill='x', expand=True, padx=6)
freeze = tk.BooleanVar(value=False)
tk.Checkbutton(top, text='freeze', variable=freeze, bg=BG, fg=FG, selectcolor=BG, activebackground=BG, activeforeground=FG).pack(side='right')
pane = tk.PanedWindow(root, orient='vertical', bg=BG, sashwidth=6); pane.pack(fill='both', expand=True)


def box(h):
    f = tk.Frame(pane, bg=BG); t = tk.Text(f, wrap='word', bg=BG, fg=FG, font=('Consolas', 10), height=h, insertbackground=FG, relief='flat', padx=6, pady=4)
    s = tk.Scrollbar(f, command=t.yview); t.configure(yscrollcommand=s.set); s.pack(side='right', fill='y'); t.pack(side='left', fill='both', expand=True)
    for n, c in (('dim', DIM), ('hot', HOT), ('me', ME), ('you', YOU)): t.tag_configure(n, foreground=c)
    pane.add(f); return t


cached, fresh = box(32), box(24)                               # (top to bottom: the order Qwen reads them in)
pos, buf, last, cach = 0, '', None, None


def show(t, text, spans=()):
    y = t.yview()[0]; t.configure(state='normal'); t.delete('1.0', 'end'); t.insert('1.0', text)
    for pat, tag in spans:
        for m in re.finditer(pat, text, re.M):
            t.tag_add(tag, f'1.0+{m.start()}c', f'1.0+{m.end()}c')
    t.configure(state='disabled'); return y


SP = [(r'<\|im_start\|>\w*|<\|im_end\|>|</?think>', 'dim'), (r'^>> .*$', 'me'), (r'^.*says to you now.*$', 'you'),
      (r'^You said lately.*$', 'dim')]


def poll():
    global pos, buf, last, cach
    if game is not None:                                       # (the game gone: so are we)
        h = ctypes.windll.kernel32.OpenProcess(0x1000, False, game); code = ctypes.c_ulong()
        alive = h and ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code)) and code.value == 259
        if h: ctypes.windll.kernel32.CloseHandle(h)
        if not alive: root.destroy(); return
    try:
        with open(path, encoding='utf-8') as f:
            f.seek(pos); new = f.read(); pos = f.tell()
    except OSError: new = ''
    buf = (buf + new)[-400000:]
    if new and not freeze.get():
        parts = re.split(r'(?m)^(?========= \d\d:\d\d:\d\d THE CACHED PART|---- \d\d:\d\d:\d\d LOOK)', buf)
        looks = [p for p in parts if p.startswith('---- ')]; cs = [p for p in parts if p.startswith('======== ')]
        if cs and cs[-1] != cach:
            cach = cs[-1]; show(cached, cach, SP); cached.see('end')   # (its end joins the look below)
        complete = [p for p in looks if '\n>> ' in p]
        if complete and complete[-1] != last:
            last = complete[-1]; head, _, body = last.partition('\n')
            m = re.search(r'LOOK \(log10 p\(speak\) (-?[\d.]+)\)', head); spoke = '>> @' not in last
            pct = f'{100 * 10 ** float(m.group(1)):.0f}%' if m else '?'
            spoken = sum('\n>> ' in p and '>> @' not in p for p in looks)
            status.set(f"{head[5:13]}   p(speak) before the bias {pct}   {'SPOKE' if spoke else 'passed'}   {spoken} lines of {len(looks)} looks")
            show(fresh, body.strip() + '\n', SP); fresh.see('end')
    root.after(150, poll)


root.after(150, poll); root.mainloop()
