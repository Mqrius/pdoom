"""Runtime-compiled HIP kernels on ROCm torch for Windows (no hipcc, no MSVC): hiprtc compiles the source, the HIP
runtime loads it and launches it on torch's current stream, so graph capture records it like any torch kernel.

    k = Kernel(src, 'name'); k(grid, block, arg, ...)   # args: torch tensors (their pointers), ints (int32), floats
"""
import ctypes, os, torch

_bin = os.path.join(os.path.dirname(torch.__file__), '..', '_rocm_sdk_core', 'bin')
_rtc = ctypes.CDLL(os.path.join(_bin, 'hiprtc0702.dll'))
_hip = ctypes.CDLL(os.path.join(_bin, 'amdhip64_7.dll'))
_vp = ctypes.c_void_p


def _ok(r, what, log=None):
    if r != 0: raise RuntimeError(f'{what} failed ({r})' + (f':\n{log}' if log else ''))


def _compile(src, name, opts):
    prog = _vp()
    _ok(_rtc.hiprtcCreateProgram(ctypes.byref(prog), src.encode(), (name + '.hip').encode(), 0, None, None), 'hiprtcCreateProgram')
    o = [b'--offload-arch=gfx1100', b'-O3'] + [s.encode() for s in opts]
    r = _rtc.hiprtcCompileProgram(prog, len(o), (ctypes.c_char_p * len(o))(*o))
    n = ctypes.c_size_t(); _rtc.hiprtcGetProgramLogSize(prog, ctypes.byref(n))
    log = ctypes.create_string_buffer(n.value); _rtc.hiprtcGetProgramLog(prog, log)
    _ok(r, 'hiprtcCompileProgram', log.value.decode(errors='replace'))
    _rtc.hiprtcGetCodeSize(prog, ctypes.byref(n)); code = ctypes.create_string_buffer(n.value)
    _ok(_rtc.hiprtcGetCode(prog, code), 'hiprtcGetCode'); _rtc.hiprtcDestroyProgram(ctypes.byref(prog))
    return code


class Kernel:
    def __init__(s, src, name, opts=()):
        s.code = _compile(src, name, list(opts))                   # (kept alive: the module points into it)
        s.mod, s.fn = _vp(), _vp()
        _ok(_hip.hipModuleLoadData(ctypes.byref(s.mod), s.code), 'hipModuleLoadData')
        _ok(_hip.hipModuleGetFunction(ctypes.byref(s.fn), s.mod, name.encode()), 'hipModuleGetFunction')

    def __call__(s, grid, block, *args, shared=0):
        vals = []
        for a in args:
            if a is None: vals.append(_vp(None))                       # a null pointer
            elif isinstance(a, torch.Tensor): vals.append(_vp(a.data_ptr()))
            elif isinstance(a, float): vals.append(ctypes.c_float(a))
            else: vals.append(ctypes.c_int(int(a)))
        ptrs = (_vp * len(vals))(*[ctypes.cast(ctypes.byref(v), _vp) for v in vals])
        g = tuple(grid) + (1,) * (3 - len(grid)) if isinstance(grid, (tuple, list)) else (grid, 1, 1)
        b = tuple(block) + (1,) * (3 - len(block)) if isinstance(block, (tuple, list)) else (block, 1, 1)
        st = _vp(torch.cuda.current_stream().cuda_stream)
        _ok(_hip.hipModuleLaunchKernel(s.fn, *[ctypes.c_uint(v) for v in g], *[ctypes.c_uint(v) for v in b],
                                       ctypes.c_uint(shared), st, ptrs, None), 'hipModuleLaunchKernel')


if __name__ == '__main__':                                         # a smoke test: y = 2 x + 1
    k = Kernel('extern "C" __global__ void f(const float* x, float* y, int n, float a) {'
               ' int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) y[i] = a * x[i] + 1.0f; }', 'f')
    x = torch.arange(1000, dtype=torch.float32, device='cuda'); y = torch.empty_like(x)
    k((1000 + 255) // 256, 256, x, y, 1000, 2.0); torch.cuda.synchronize()
    print('ok' if torch.equal(y, 2 * x + 1) else 'WRONG', float(y[999]))
