
import torch

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():

    print("CUDA version:", torch.version.cuda)
    print("GPU name:", torch.cuda.get_device_name(0))

    # Perform calculations on the GPU
    x = torch.rand(3, 3, device="cuda")
    y = torch.rand(3, 3, device="cuda")

    result = torch.matmul(x, y)

    print("\nGPU computation successful!")
    print(result)

else:
    print("\nGPU not detected by PyTorch.")
