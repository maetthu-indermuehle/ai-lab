import time
import statistics

import torch

from device_utils import get_device, synchronize, device_name


SIZES = [128, 512, 1024, 2048, 4096]
WARMUP = 3
RUNS = 7

torch.manual_seed(42)
torch.set_float32_matmul_precision("highest")


@torch.inference_mode()
def benchmark(n, device, dtype):
    a = torch.randn((n, n), device=device, dtype=dtype)
    b = torch.randn((n, n), device=device, dtype=dtype)

    # Warm up
    for _ in range(WARMUP):
        c = a @ b

    synchronize(device)

    timings = []

    # Measure execution time
    for _ in range(RUNS):
        synchronize(device)

        start = time.perf_counter()

        c = a @ b

        synchronize(device)

        timings.append(time.perf_counter() - start)

    duration = statistics.median(timings)
    gflops = 2 * n**3 / duration / 1e9

    return duration * 1000, gflops


def main():
    accelerator = get_device()

    print("PyTorch:", torch.__version__)
    print("CPU threads:", torch.get_num_threads())
    print("Accelerator:", device_name(accelerator))

    configurations = [
        ("cpu", torch.float32),
    ]

    if accelerator != "cpu":
        configurations.extend([
            (accelerator, torch.float32),
            (accelerator, torch.float16),
            (accelerator, torch.bfloat16),
        ])

    print(
        f"\n{'Size':>6} "
        f"{'Device':>6} "
        f"{'Dtype':>10} "
        f"{'Time (ms)':>12} "
        f"{'GFLOPS':>12}"
    )

    for n in SIZES:
        for device, dtype in configurations:
            duration, gflops = benchmark(n, device, dtype)
            precision = str(dtype).replace("torch.", "")

            print(
                f"{n:>6} "
                f"{device:>6} "
                f"{precision:>10} "
                f"{duration:>12.3f} "
                f"{gflops:>12.1f}"
            )


if __name__ == "__main__":
    main()
