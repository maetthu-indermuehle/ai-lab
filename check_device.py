import sys
import torch

device = sys.argv[1]
x = torch.arange(12, dtype=torch.float32).reshape(6, 2)
w = torch.ones(2, 309)
expected = x @ w
actual = x.to(device) @ w.to(device)
torch.testing.assert_close(actual.cpu(), expected)
print(actual, actual.shape, actual.dtype, actual.device)
print("Input bytes:", x.numel() * x.element_size())

z = x.to(device).requires_grad_()
loss = z.square().sum()
loss.backward()
torch.testing.assert_close(z.grad.cpu(), 2*x)
print("Gradient:", z.grad)
