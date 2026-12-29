import torch

values = [
    1.0001,
    1.001,
    1.01,
    1.23456789,
    0.00001,
    0.00000001,
    0.0000000001,
    65_504,
    100_000,
    1e20,
]

print(f"{'Original':>16} {'FP32':>16} "
      f"{'FP16':>16} {'BF16':>16}")

for value in values:
    fp32 = torch.tensor(value, dtype=torch.float32).item()
    fp16 = torch.tensor(value, dtype=torch.float16).item()
    bf16 = torch.tensor(value, dtype=torch.bfloat16).item()

    print(f"{value:>16.10g} {fp32:>16.10g} "
          f"{fp16:>16.10g} {bf16:>16.10g}")