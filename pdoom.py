"""Start pDoom: py -3.12 pdoom.py [160] [E1Mn] [mute] [rec] [setup]

The first run makes .venv (AMD's ROCm build of torch and the packages in requirements.txt) and downloads Freedoom.
    160     160x100 instead of 320x200: smoother, and what levels other than E1M1 need
    E1Mn    start on that level
    mute    no sound
    rec     record every tic to exp/recs/ (about 1 GB per long session; exp/replay.py rebuilds any frame)
    setup   only install, do not play
Standard library only: this runs before anything is installed."""
import hashlib, io, os, subprocess, sys, urllib.request, zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))
VENV_PY = os.path.join(ROOT, '.venv', 'Scripts', 'python.exe')
TORCH_INDEX = 'https://repo.amd.com/rocm/whl/gfx110X-dgpu/'
WAD = os.path.join(ROOT, 'wad_in', 'freedoom-0.13.0', 'freedoom1.wad')
WAD_ZIP = 'https://github.com/freedoom/freedoom/releases/download/v0.13.0/freedoom-0.13.0.zip'
WAD_SHA256 = '7323bcc168c5a45ff10749b339960e98314740a734c30d4b9f3337001f9e703d'
MAPS = ['E1M1', 'E1M2', 'E1M3', 'E1M4', 'E1M5', 'E1M8', 'E1M9']
TOO_BIG = ['E1M6', 'E1M7']
FULL_RES_MAPS = ['E1M1']                     # measured at 320x200; the rest may not fit a 20 GB card


def die(msg):
    print(f'pDoom: {msg}'); sys.exit(1)


def deps_ok():
    if not os.path.isfile(VENV_PY): return False
    return subprocess.run([VENV_PY, '-c', 'import torch, transformers, numba, pygame, PIL'], capture_output=True).returncode == 0


def install():
    if sys.version_info[:2] != (3, 12): die('the ROCm torch build needs Python 3.12. Run: py -3.12 pdoom.py')
    print('pDoom: installing into .venv (a few GB, once)')
    if not os.path.isfile(VENV_PY): subprocess.run([sys.executable, '-m', 'venv', os.path.join(ROOT, '.venv')], check=True)
    pip = [VENV_PY, '-m', 'pip', 'install']
    subprocess.run(pip + ['--index-url', TORCH_INDEX, '-r', os.path.join(ROOT, 'constraints.txt')], check=True)
    subprocess.run(pip + ['-r', os.path.join(ROOT, 'requirements.txt'), '-c', os.path.join(ROOT, 'constraints.txt')], check=True)


def sha256(path):
    with open(path, 'rb') as f: return hashlib.sha256(f.read()).hexdigest()


def fetch_wad():
    if os.path.isfile(WAD) and sha256(WAD) == WAD_SHA256: return
    print(f'pDoom: downloading Freedoom 0.13.0 from {WAD_ZIP}')
    with urllib.request.urlopen(WAD_ZIP) as r: data = r.read()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        name = next(n for n in z.namelist() if n.endswith('/freedoom1.wad'))
        wad = z.read(name)
    if hashlib.sha256(wad).hexdigest() != WAD_SHA256: die('the downloaded freedoom1.wad is not the expected file')
    os.makedirs(os.path.dirname(WAD), exist_ok=True)
    with open(WAD, 'wb') as f: f.write(wad)


def main():
    if os.name != 'nt': die('Windows only: the GPU kernels load ROCm for Windows\' DLLs (see README).')
    args = [a.lower() for a in sys.argv[1:]]
    known = {'160', 'mute', 'rec', 'setup'} | {m.lower() for m in MAPS + TOO_BIG}
    for a in args:
        if a not in known: die(f'unknown option "{a}". Options: 160, E1Mn, mute, rec, setup')
    level = next((a.upper() for a in args if a.upper() in MAPS + TOO_BIG), 'E1M1')
    if level in TOO_BIG: die(f'{level} does not fit in 20 GB of GPU memory yet. See README.')
    w, h = (160, 100) if '160' in args else (320, 200)
    if w == 320 and level not in FULL_RES_MAPS:
        print(f'pDoom: {level} is only measured at 160x100: using that'); w, h = 160, 100
    if ' ' in ROOT: print('pDoom: warning: ROCm tools can trip over spaces in this folder\'s path')

    if not deps_ok(): install()
    fetch_wad()
    if 'setup' in args: print('pDoom: ready'); return

    print(f'pDoom: {level} at {w}x{h}. The first start on a level and size compiles the network (several minutes), then it is cached.')
    env = dict(os.environ, MAP=level, REC='1' if 'rec' in args else '0')
    cmd = [VENV_PY, os.path.join('exp', 'play_live.py'), str(w), str(h), '24'] + (['mute'] if 'mute' in args else [])
    sys.exit(subprocess.run(cmd, cwd=ROOT, env=env).returncode)


if __name__ == '__main__':
    main()
