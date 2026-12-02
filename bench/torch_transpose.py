#!/usr/bin/env python3
"""PyTorch reference: out.copy_(x.t()) into a preallocated buffer.

Same protocol and output format as the CUDA binaries (include/common.cuh):
10 warm-up runs, median of 100 individually timed runs.
Usage: python3 bench/torch_transpose.py [M [N]]
"""
import statistics
import sys

import torch

M = int(sys.argv[1]) if len(sys.argv) > 1 else 4096
N = int(sys.argv[2]) if len(sys.argv) > 2 else M
x = (torch.arange(M * N, device="cuda", dtype=torch.int64) % 100003).float().view(M, N)
out = torch.empty(N, M, device="cuda")
nbytes = x.numel() * x.element_size()


def bench(name, fn, check):
    if check:
        out.fill_(float("nan"))
        fn()
        if not torch.equal(out, x.t()):
            print(f"{name:<10} WRONG")
            return
    for _ in range(10):
        fn()
    t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(100):
        t0.record()
        fn()
        t1.record()
        t1.synchronize()
        times.append(t0.elapsed_time(t1))
    ms = statistics.median(times)
    print(f"{name:<10} {ms:8.4f} ms  {2 * nbytes / (ms * 1e-3) / 1e9:7.1f} GB/s  {'correct' if check else ''}")


bench("memcpy", lambda: out.view(-1).copy_(x.view(-1)), False)
bench("pytorch", lambda: out.copy_(x.t()), True)
