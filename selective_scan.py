import ctypes
import os
from pathlib import Path

import torch

_functions = {}
_dll_dirs = []


def _check(status, operation):
    if status:
        raise RuntimeError(f"{operation} failed with CUDA status {status}")


def _load_kernels():
    candidate_dirs = [Path(torch.__file__).parent / "lib"]
    if nvrtc_dir := os.environ.get("DRUM_NVRTC_DIR"):
        candidate_dirs.insert(0, Path(nvrtc_dir))
    candidates = [dll for folder in candidate_dirs for dll in sorted(folder.glob("nvrtc64*.dll"))]
    if not candidates:
        raise RuntimeError("NVRTC DLL missing from PyTorch lib and DRUM_NVRTC_DIR")
    library = candidates[0]
    _dll_dirs.append(os.add_dll_directory(str(library.parent)))
    nvrtc = ctypes.WinDLL(str(library))
    cuda = ctypes.WinDLL("nvcuda.dll")
    ptr = ctypes.c_void_p
    program = ptr()
    source = Path(__file__).with_suffix(".cu").read_text(encoding="utf-8-sig").encode()
    _check(nvrtc.nvrtcCreateProgram(ctypes.byref(program), ctypes.c_char_p(source),
                                   ctypes.c_char_p(b"selective_scan.cu"), 0, None, None),
           "nvrtcCreateProgram")
    try:
        major, minor = torch.cuda.get_device_capability()
        options = (ctypes.c_char_p * 1)(f"--gpu-architecture=compute_{major}{minor}".encode())
        status = nvrtc.nvrtcCompileProgram(program, len(options), options)
        if status:
            size = ctypes.c_size_t()
            nvrtc.nvrtcGetProgramLogSize(program, ctypes.byref(size))
            log = ctypes.create_string_buffer(size.value)
            nvrtc.nvrtcGetProgramLog(program, log)
            raise RuntimeError(log.value.decode(errors="replace"))
        size = ctypes.c_size_t()
        _check(nvrtc.nvrtcGetPTXSize(program, ctypes.byref(size)), "nvrtcGetPTXSize")
        ptx = ctypes.create_string_buffer(size.value)
        _check(nvrtc.nvrtcGetPTX(program, ptx), "nvrtcGetPTX")
    finally:
        nvrtc.nvrtcDestroyProgram(ctypes.byref(program))
    module = ptr()
    _check(cuda.cuModuleLoadData(ctypes.byref(module), ptx), "cuModuleLoadData")
    for name in ("forward_scan", "backward_scan"):
        fn = ptr()
        _check(cuda.cuModuleGetFunction(ctypes.byref(fn), module, ctypes.c_char_p(name.encode())),
               "cuModuleGetFunction")
        _functions[name] = fn
    return cuda


_driver = None
_context = ctypes.c_void_p()


def _launch(name, source, target, steps, width):
    global _driver
    if _driver is None:
        _driver = _load_kernels()
        _check(_driver.cuCtxGetCurrent(ctypes.byref(_context)), 'cuCtxGetCurrent')
    batch_size = source[0].shape[0]
    ptr = ctypes.c_void_p
    arguments = [ptr(x.data_ptr()) for x in (*source, *target)]
    arguments.extend((ctypes.c_int(steps), ctypes.c_int(width)))
    param_ptrs = (ptr * len(arguments))(*(ctypes.addressof(arg) for arg in arguments))
    stream = ptr(torch.cuda.current_stream().cuda_stream)
    _check(_driver.cuCtxPushCurrent_v2(_context), "cuCtxPushCurrent")
    try:
        _check(_driver.cuLaunchKernel(_functions[name], (width + 63) // 64, batch_size, 1,
                                      64, 1, 1, 0, stream, param_ptrs, None), "cuLaunchKernel")
    finally:
        previous = ptr()
        _check(_driver.cuCtxPopCurrent_v2(ctypes.byref(previous)), "cuCtxPopCurrent")

class _Scan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u, step, a, b, c):
        batch, steps, width = u.shape
        states = u.new_empty((batch, steps, 16, width))
        y = torch.empty_like(u)
        _launch("forward_scan", (u, step, a, b, c), (states, y), steps, width)
        if any(ctx.needs_input_grad):
            ctx.save_for_backward(u, step, a, b, c, states)
        return y

    @staticmethod
    def backward(ctx, grad):
        u, step, a, b, c, states = ctx.saved_tensors
        batch, steps, width = u.shape
        du, dstep = torch.empty_like(u), torch.empty_like(step)
        da = a.new_empty((batch, 16, width))
        db, dc = torch.empty_like(states), torch.empty_like(states)
        _launch("backward_scan", (u, step, a, b, c, states, grad.contiguous()),
                (du, dstep, da, db, dc), steps, width)
        return du, dstep, da.sum(0), db.sum(-1), dc.sum(-1)


def selective_scan(u, step, a, b, c):
    return _Scan.apply(*(value.float().contiguous() for value in (u, step, a, b, c)))


def check_scan():
    torch_rng = torch.cuda.get_rng_state()
    try:
        u = torch.randn(2, 7, 35, device="cuda")
        step = torch.rand_like(u) / 10
        a = -torch.rand(16, 35, device="cuda")
        b = torch.randn(2, 7, 16, device="cuda")
        c = torch.randn_like(b)
        args = [x.requires_grad_() for x in (u, step, a, b, c)]
        h = torch.zeros(2, 16, 35, device="cuda")
        frames = []
        for t in range(7):
            d = step[:, t, None, :]
            h = (d * a).exp() * h + d * u[:, t, None, :] * b[:, t, :, None]
            frames.append((h * c[:, t, :, None]).sum(1))
        expected = torch.stack(frames, 1)
        actual = selective_scan(*args)
        grad = torch.randn_like(actual)
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=1e-4)
        for calc, ref in zip(torch.autograd.grad(actual, args, grad),
                             torch.autograd.grad(expected, args, grad)):
            torch.testing.assert_close(calc, ref, atol=2e-5, rtol=1e-4)
        print("CUDA selective scan output and all five gradients verified", flush=True)
    finally:
        torch.cuda.set_rng_state(torch_rng)


