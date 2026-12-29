import torch
from device_utils import get_device, synchronize, device_name

device = get_device()

print("PyTorch:", torch.__version__)
print("CUDA build:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
print("MPS available:", torch.backends.mps.is_available())
print("Selected device:", device)
print("Hardware:", device_name(device))

assert device != "cpu", "No GPU accelerator available"

if device == "cuda":
    print("Compute capability:", torch.cuda.get_device_capability(0))

    free, total = torch.cuda.mem_get_info()
    print(f"VRAM free: {free / 1024**3:.2f} GiB")
    print(f"VRAM total: {total / 1024**3:.2f} GiB")

a = torch.rand((2048, 2048), device=device)
b = torch.rand((2048, 2048), device=device)
c = a @ b

synchronize(device)

print("Result shape:", c.shape)
print("Result device:", c.device)
print("Result finite:", torch.isfinite(c).all().item())
