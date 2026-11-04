"""Progress lines for slow steps: "[  12.3s] message", to the terminal and appended to logs/progress.log (follow it with
`tail -f logs/progress.log`). Each process starts its own section with its command line."""
import os, sys, time

_t0 = time.time()
_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'logs', 'progress.log')
_started = False


def log(msg):
    global _started
    line = f'[{time.time() - _t0:7.1f}s] {msg}'
    print(line, flush=True)
    try:
        os.makedirs(os.path.dirname(_path), exist_ok=True)
        with open(_path, 'a', encoding='utf-8') as f:
            if not _started:
                f.write(f'\n==== {time.strftime("%Y-%m-%d %H:%M:%S")} pid {os.getpid()}: {" ".join(sys.argv)}\n'); _started = True
            f.write(line + '\n')
    except OSError:
        pass
