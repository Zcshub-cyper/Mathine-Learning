import torch
import torchvision
print(f"PyTorch版本: {torch.__version__}")
print(f"torchvision版本: {torchvision.__version__}")
print("安装成功！" if torch.cuda.is_available() else "CPU模式运行")
