#!/usr/bin/env python3
"""Measure real device copy bandwidth and FP16/BF16 GEMM throughput for ceiling.py inputs.

Zero required dependencies: lazily imports torch (CUDA/ROCm/XPU/MPS) or mlx.core if installed.
Outputs JSON matching ceiling.py hardware fields:
  bandwidth_gbs, peak_tflops (4096^3), peak_tflops_8192 (8192^3), mfu (0.5 default).

  python3 hw_probe.py [--copy-mib 256] [--iters 10] [--gemm-iters 5]
"""
import json, statistics, sys, time


def _opt(args, flag, default, cast=int):
    if flag in args:
        i = args.index(flag)
        if i + 1 < len(args):
            return cast(args[i + 1])
    return default


def _probe_torch(copy_mib, iters, gemm_iters):
    import torch

    if torch.cuda.is_available():
        backend = "rocm" if getattr(torch.version, "hip", None) else "cuda"
        device = torch.device("cuda")
        name = torch.cuda.get_device_name(0)
        sync = torch.cuda.synchronize
    elif hasattr(torch, "xpu") and torch.xpu.is_available():
        backend = "xpu"
        device = torch.device("xpu")
        name = torch.xpu.get_device_name(0)
        sync = torch.xpu.synchronize
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        backend = "mps"
        device = torch.device("mps")
        name = "Apple Silicon (MPS)"
        sync = torch.mps.synchronize
    else:
        return None

    dtype = torch.float16
    n_bytes = copy_mib * 1024 * 1024
    n_elems = n_bytes // 2
    src = torch.ones(n_elems, dtype=dtype, device=device)
    dst = torch.empty_like(src)
    for _ in range(3):
        dst.copy_(src)
    sync()
    bw_samples = []
    for _ in range(iters):
        t0 = time.perf_counter()
        dst.copy_(src)
        sync()
        dt = time.perf_counter() - t0
        bw_samples.append((2.0 * n_bytes) / dt / 1e9)  # read + write
    del src, dst

    def gemm_tflops(dim):
        a = torch.randn((dim, dim), dtype=dtype, device=device)
        b = torch.randn((dim, dim), dtype=dtype, device=device)
        for _ in range(2):
            _ = a @ b
        sync()
        samples = []
        flops = 2.0 * (dim ** 3)
        for _ in range(gemm_iters):
            t0 = time.perf_counter()
            _ = a @ b
            sync()
            dt = time.perf_counter() - t0
            samples.append(flops / dt / 1e12)
        del a, b
        return round(statistics.median(samples), 2)

    tf_4096 = gemm_tflops(4096)
    tf_8192 = gemm_tflops(8192)
    return {
        "backend": backend,
        "device": name,
        "bandwidth_gbs": round(statistics.median(bw_samples), 2),
        "peak_tflops": tf_4096,
        "peak_tflops_8192": tf_8192,
        "mfu": 0.5,
    }


def _probe_mlx(copy_mib, iters, gemm_iters):
    import mlx.core as mx

    n_bytes = copy_mib * 1024 * 1024
    n_elems = n_bytes // 2
    src = mx.ones((n_elems,), dtype=mx.float16)
    mx.eval(src)
    bw_samples = []
    for _ in range(iters):
        t0 = time.perf_counter()
        dst = src + 0
        mx.eval(dst)
        dt = time.perf_counter() - t0
        bw_samples.append((2.0 * n_bytes) / dt / 1e9)

    def gemm_tflops(dim):
        a = mx.random.normal((dim, dim), dtype=mx.float16)
        b = mx.random.normal((dim, dim), dtype=mx.float16)
        mx.eval(a, b)
        for _ in range(2):
            mx.eval(a @ b)
        samples = []
        flops = 2.0 * (dim ** 3)
        for _ in range(gemm_iters):
            t0 = time.perf_counter()
            mx.eval(a @ b)
            dt = time.perf_counter() - t0
            samples.append(flops / dt / 1e12)
        return round(statistics.median(samples), 2)

    return {
        "backend": "mlx",
        "device": str(mx.default_device()),
        "bandwidth_gbs": round(statistics.median(bw_samples), 2),
        "peak_tflops": gemm_tflops(4096),
        "peak_tflops_8192": gemm_tflops(8192),
        "mfu": 0.5,
    }


def main(args):
    copy_mib = _opt(args, "--copy-mib", 256, int)
    iters = _opt(args, "--iters", 10, int)
    gemm_iters = _opt(args, "--gemm-iters", 5, int)

    for probe in (_probe_torch, _probe_mlx):
        try:
            res = probe(copy_mib, iters, gemm_iters)
            if res is not None:
                print(json.dumps(res, indent=2))
                return 0
        except ImportError:
            continue

    sys.stderr.write(
        "No supported GPU backend found (tried torch CUDA/ROCm/XPU/MPS and mlx.core).\n"
        "Install PyTorch or MLX, or measure device copy + GEMM manually and populate ceiling.py JSON.\n"
    )
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
