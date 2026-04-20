import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import os
from tqdm import tqdm

# 1. 初始化 ResNet18 (预训练)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
resnet = models.resnet18(pretrained=True)
resnet.fc = nn.Identity()  # 去掉分类层
resnet = resnet.to(device)
resnet.eval()

# 图像预处理
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# 2. 批量提取 300 张正常图的特征
normal_dir = '无隐患-300张/' # 请确认路径
normal_files = [os.path.join(normal_dir, f) for f in os.listdir(normal_dir) if f.endswith(('.jpg', '.png'))]

all_features = []

print("正在构建正常基准库...")
with torch.no_grad():
    for img_path in tqdm(normal_files):
        img = Image.open(img_path).convert('RGB')
        img_t = preprocess(img).unsqueeze(0).to(device)
        feature = resnet(img_t)
        all_features.append(feature.cpu())

# 3. 将特征保存下来，以后直接加载，不需要再跑这 300 张图
# 我们计算一个平均特征向量（原型距离中的“原型”）
normal_prototype = torch.mean(torch.stack(all_features), dim=0)
torch.save(normal_prototype, 'normal_prototype.pt')
print("✅ 正常基准库已保存为 normal_prototype.pt")