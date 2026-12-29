import torch
from device_utils import get_device

device = get_device()

learning_rate = 0.0001
iterations = 1000

for dtype in [
    torch.float32,
    torch.float16,
    torch.bfloat16,
]:
    weight = torch.tensor(
        1.0,
        dtype=dtype,
        device=device,
    )

    for _ in range(iterations):
        weight -= learning_rate

    print(f"{str(dtype):20s} {weight.item():.10f}")

print(f"{'Expected':20s} {0.9:.10f}")