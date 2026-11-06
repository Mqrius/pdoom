"""Run a script with a hard deadline: python exp/run.py SECONDS script.py args...   (with the venv's python)
Streams its output. Kills the whole process tree (the venv launcher and its child) when the deadline passes, or
5 s after the script prints its last line ("-> file" or a line starting "DONE"), or 20 s after a traceback's last line
(a script that died): GPU scripts here can hang on exit,
even with os._exit, and a hung one holds GPU memory and slows the next run. On a timeout it prints the last lines
of logs/progress.log, and 15 s before it the script's Python stack (faulthandler), to show where it stopped.
Exit code: the script's, 124 on a timeout."""
import os, re, subprocess, sys, threading, time

secs, args = float(sys.argv[1]), sys.argv[2:]
DONE = re.compile(r'^(-> |DONE)')
# the script runs under faulthandler: 15 s before the deadline it prints every thread's Python stack (where it hangs)
boot = ('import faulthandler, runpy, sys; faulthandler.dump_traceback_later(%r, exit=False); sys.argv = %r; '
        'runpy.run_path(sys.argv[0], run_name="__main__")' % (max(5.0, secs - 15.0), args))
p = subprocess.Popen([sys.executable, '-c', boot], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
done_at = [None]; err_at = [None]; last_at = [time.time()]   # (a Traceback at column 0: the script died


def kill():
    subprocess.run(['taskkill', '/F', '/T', '/PID', str(p.pid)], capture_output=True)


def pump():
    for line in p.stdout:
        sys.stdout.write(line); sys.stdout.flush()
        last_at[0] = time.time()
        if DONE.match(line): done_at[0] = time.time()
        if line.startswith('Traceback'): err_at[0] = time.time()          # ... and may hang in GPU teardown)


threading.Thread(target=pump, daemon=True).start()
t0 = time.time(); code = None
while code is None:
    code = p.poll()
    if code is not None: break
    if done_at[0] and time.time() - done_at[0] > 5: kill(); code = 0; break
    if err_at[0] and time.time() - last_at[0] > 20:              # (died: 20 s with no more output after a traceback)
        kill(); code = 1; print('\nrun.py: the script died (traceback above); killed', flush=True); break
    if time.time() - t0 > secs:
        kill(); code = 124
        print(f'\nrun.py: TIMEOUT after {secs:.0f} s, killed. Last progress lines:', flush=True)
        try: print(''.join(open(os.path.join('logs', 'progress.log'), encoding='utf-8').readlines()[-5:]), flush=True)
        except OSError: pass
        break
    time.sleep(0.5)
sys.exit(code)
