
import torch
from network import Mini9CNN

model = Mini9CNN()

# Create 4 random RGB images
x = torch.randn(4, 3, 32, 32)

# Forward pass
output = model(x)

print("Input shape:", x.shape)
print("Output shape:", output.shape)
print("Number of parameters:",
      sum(p.numel() for p in model.parameters()))