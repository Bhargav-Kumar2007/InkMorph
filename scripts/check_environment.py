
import sys
import torch
import torchvision
import cv2
import numpy as np

print("=" * 45)
print("INKMORPH ENVIRONMENT VERIFICATION")
print("=" * 45)

print("\nPython:", sys.version)
print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("OpenCV:", cv2.__version__)
print("NumPy:", np.__version__)

print("\nCUDA AVAILABLE:", torch.cuda.is_available())

if not torch.cuda.is_available():
    raise RuntimeError(
        "CUDA is unavailable. Check the NVIDIA driver "
        "and CUDA-enabled PyTorch installation."
    )

print("CUDA VERSION:", torch.version.cuda)

print("GPU NAME:", torch.cuda.get_device_name(0))

properties = torch.cuda.get_device_properties(0)

print(
    "GPU MEMORY:",
    round(properties.total_memory / 1024**3, 2),
    "GB"
)

# Test an actual GPU operation.

device = torch.device("cuda")

a = torch.randn(2048, 2048, device=device)
b = torch.randn(2048, 2048, device=device)

result = torch.matmul(a, b)

torch.cuda.synchronize()

print("\nGPU MATRIX MULTIPLICATION: PASSED")
print("Output device:", result.device)
print("Output shape:", result.shape)

# Test image tensor operations.

image = torch.randn(4, 1, 64, 256, device=device)

conv = torch.nn.Conv2d(
    in_channels=1,
    out_channels=32,
    kernel_size=3,
    padding=1
).to(device)

output = conv(image)

print("CNN GPU TEST: PASSED")
print("CNN output shape:", output.shape)

print("\n" + "=" * 45)
print("INKMORPH ENVIRONMENT READY")
print("=" * 45)
