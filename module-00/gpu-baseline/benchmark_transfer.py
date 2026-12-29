import time
import torch

from device_utils import get_device, synchronize


SIZE_MB = 256
ITERATIONS = 20

device = get_device()

assert device != "cpu", "No GPU accelerator available"

num_elements = SIZE_MB * 1024**2 // 4

cpu = torch.ones(num_elements, dtype=torch.float32)
gpu = torch.ones_like(cpu, device=device)
gpu_target = torch.empty_like(gpu)


def benchmark(name, source, target):
    for _ in range(3):
        target.copy_(source, non_blocking=True)

    synchronize(device)

    start = time.perf_counter()

    for _ in range(ITERATIONS):
        target.copy_(source, non_blocking=True)

    synchronize(device)

    elapsed = time.perf_counter() - start

    total_bytes = source.numel() * source.element_size()
    bandwidth = total_bytes * ITERATIONS / elapsed / 1e9

    print(
        f"{name:32s} "
        f"{elapsed / ITERATIONS * 1000:8.3f} ms "
        f"{bandwidth:8.2f} GB/s"
    )


print(f"Device: {device}")
print(f"Transfer size: {SIZE_MB} MiB")
print(f"Iterations: {ITERATIONS}")
print()

benchmark("CPU -> GPU", cpu, gpu)
benchmark("GPU -> CPU", gpu, cpu)
benchmark("GPU -> GPU", gpu, gpu_target)

if device == "cuda":
    cpu_pinned = torch.empty_like(cpu, pin_memory=True)
    cpu_pinned.fill_(1)

    benchmark("CPU -> GPU (pinned)", cpu_pinned, gpu)
    benchmark("GPU -> CPU (pinned)", gpu, cpu_pinned)