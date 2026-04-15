"""fn/07_latency_routing.py — GPU routing strategies.

Zylora's router picks which GPU provider / region to send work to.
Three strategies:
  cost_optimized       — cheapest available GPU (default)
  latency_optimized    — lowest round-trip time
  reliability_optimized — highest uptime / fewest preemptions

Shows all three on the same function body so you can compare cost vs speed.

Deploy (each creates a separate function slug):
    zy deploy fn/07_latency_routing.py

Run:
    python fn/07_latency_routing.py
"""

import time

import zylora


@zylora.fn(gpu="h100", routing="cost_optimized", name="matmul-cheap")
def matmul_cheap(n: int) -> float:
    """Matrix multiply on the cheapest available H100."""
    import torch

    a = torch.randn(n, n, device="cuda")
    b = torch.randn(n, n, device="cuda")
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    _ = a @ b
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000  # ms


@zylora.fn(gpu="h100", routing="latency_optimized", name="matmul-fast")
def matmul_fast(n: int) -> float:
    """Same workload, but routed to the lowest-latency H100."""
    import torch

    a = torch.randn(n, n, device="cuda")
    b = torch.randn(n, n, device="cuda")
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    _ = a @ b
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000


@zylora.fn(gpu="h100", routing="reliability_optimized", name="matmul-reliable")
def matmul_reliable(n: int) -> float:
    """Same workload, routed for maximum reliability."""
    import torch

    a = torch.randn(n, n, device="cuda")
    b = torch.randn(n, n, device="cuda")
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    _ = a @ b
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000


if __name__ == "__main__":
    N = 4096
    print(f"Matrix multiply  {N}x{N}  on H100\n")

    for label, fn in [
        ("cost_optimized    ", matmul_cheap),
        ("latency_optimized ", matmul_fast),
        ("reliability       ", matmul_reliable),
    ]:
        kernel_ms = fn.remote(N)
        print(f"  {label}  kernel: {kernel_ms:.2f} ms")
