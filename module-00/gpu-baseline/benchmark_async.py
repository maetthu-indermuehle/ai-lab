import time
import torch
from device_utils import get_device, synchronize

N = 4096
device = get_device()

assert device != "cpu", "No GPU accelerator available"

torch.set_float32_matmul_precision("highest")

a = torch.randn((N, N), device=device)
b = torch.randn((N, N), device=device)
c = torch.empty_like(a)

print("Device:", device)

# Warm up
for _ in range(5):
    torch.mm(a, b, out=c)

synchronize(device)

for i in range(5):
    synchronize(device)

    if device == "cuda":
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()

    start = time.perf_counter()

    torch.mm(a, b, out=c)

    submitted = time.perf_counter()

    if device == "cuda":
        end_event.record()

    synchronize(device)
    finished = time.perf_counter()

    print(f"Run {i + 1}")
    print(f"  CPU submission: {(submitted-start)*1000:.4f} ms")
    print(f"  Synchronized:   {(finished-start)*1000:.4f} ms")

    if device == "cuda":
        print(f"  CUDA event time: {start_event.elapsed_time(end_event):.4f} ms")
