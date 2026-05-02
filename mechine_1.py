import torch
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import os

# 修正路径问题：原始字符串或双反斜杠
image_path = r'C:\Users\又是一年风起时\Pictures\Saved Pictures\touxiang.png'  # 使用原始字符串
# 或者：image_path = 'C:\\Users\\又是一年风起时\\Pictures\\Saved Pictures\\touxiang.png'

# 检查文件是否存在
if not os.path.exists(image_path):
    print(f"错误：找不到图片文件，请检查路径: {image_path}")
    print("请确保：")
    print("1. 文件确实存在")
    print("2. 路径正确（注意中文字符）")
    exit(1)

# 定义图像变换序列
transform = transforms.Compose([
    transforms.Resize((224, 224)),  # 调整图像大小到224x224
    transforms.ToTensor()           # 转换图像到Tensor
])

try:
    # 读取图像
    image = Image.open(image_path).convert('RGB')
    
    # 应用变换
    image_tensor = transform(image)
    
    # 打印图像张量的大小
    print("原始图像张量大小:")
    print(image_tensor.size())  # 输出: torch.Size([3, 224, 224])
    
    # 水平翻转（沿宽度维度，索引2）
    flipped_horizontal = torch.flip(image_tensor, [2])
    
    # 垂直翻转（沿高度维度，索引1）
    flipped_vertical = torch.flip(image_tensor, [1])
    
    # 将张量转换回PIL图像
    to_pil_image = transforms.ToPILImage()
    
    # 水平翻转图像
    flipped_horizontal_image = to_pil_image(flipped_horizontal)
    
    # 垂直翻转图像
    flipped_vertical_image = to_pil_image(flipped_vertical)
    
    # 显示图片（使用matplotlib替代display）
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    
    axes[0].imshow(image)
    axes[0].set_title('原始图像')
    axes[0].axis('off')
    
    axes[1].imshow(flipped_horizontal_image)
    axes[1].set_title('水平翻转')
    axes[1].axis('off')
    
    axes[2].imshow(flipped_vertical_image)
    axes[2].set_title('垂直翻转')
    axes[2].axis('off')
    
    plt.tight_layout()
    plt.show()
    
    # 保存翻转后的图片
    flipped_horizontal_image.save('horizontal_flipped.png')
    flipped_vertical_image.save('vertical_flipped.png')
    print("翻转图片已保存到当前目录！")
    
except Exception as e:
    print(f"运行出错: {e}")
    print("\n可能的原因:")
    print("1. 未安装必要的库: pip install torch torchvision pillow matplotlib")
    print("2. 图片文件损坏或格式不支持")
    print("3. 内存不足")