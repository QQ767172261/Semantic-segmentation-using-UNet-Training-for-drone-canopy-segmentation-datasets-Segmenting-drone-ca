使用 U-Net 进行语义分割任务  无人机树冠类分割数据集的训练 分割无人机树冠 使用 **PyTorch + torchvision + COCO API
@[toc]

**数据集文字描述：
4633 张
无人机航拍视角的图像 无人机树冠类分割数据集，数据集划分为两个部分，：
Train集: 3243 张图片
Val集: 1390 张图片
已完成分割标注，为json的COCO格式**



1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/fb166104a7124187b1b82537058694c0.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/810eb02ba3d84ddba3f4db5b662bf2ba.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/31b9008734ae471fbb864e655ffebe74.png)


### **无人机树冠类分割数据集**

| **项目** | **内容** |
|----------|----------|
| **数据集名称** | 无人机树冠类分割数据集 |
| **图像总数** | 4,633 张 |
| **数据来源** | 无人机航拍视角 |
| **任务类型** | 实例分割（Instance Segmentation） |
| **标注格式** | JSON 格式（COCO 标准格式） |
| **标注内容** | 每棵树冠的多边形轮廓（polygon）分割掩码 |

---

### **数据集划分**

| **划分类型** | **图像数量** | **占比** | **用途** |
|--------------|--------------|----------|----------|
| **训练集 (Train)** | 3,243 张 | ~70% | 模型训练 |
| **验证集 (Val)** | 1,390 张 | ~30% | 模型验证与调优 |


---

### **标注信息（COCO格式）**

| **字段** | **说明** |
|----------|----------|
| `images` | 包含每张图像的文件名、宽度、高度、ID等信息 |
| `annotations` | 每个实例的分割多边形坐标（`segmentation`）、边界框（`bbox`）、类别ID（`category_id`）、图像ID（`image_id`）等 |
| `categories` | 类别定义，例如：<br>`{ "id": 1, "name": "tree", "supercategory": "plant" }` |
| **文件结构示例** |  
| ```
annotations_train.json  
annotations_val.json  
train/  
  ├── image_0001.jpg  
  ├── image_0002.jpg  
  └── ...  
val/  
  ├── image_3244.jpg  
  └── ...  
```|  

---

### **数据集**

- ✅ **高质量航拍图像**：来自无人机视角，分辨率高，适合林业监测  
- ✅ **完整实例分割标注**：每棵树冠均以多边形标注，可用于精确分割任务  
- ✅ **标准COCO格式**：兼容主流框架（如 Detectron2、MMDetection、YOLOv8-seg）  
- ✅ **合理划分**：训练集与验证集已划分好，便于直接训练与评估  

---



使用 **U-Net** 进行语义分割任务。使用 **PyTorch + torchvision + COCO API** 完成以下流程：

- ✅ 数据预处理（COCO JSON → Mask 图像）
- ✅ 构建 U-Net 模型
- ✅ 数据加载器
- ✅ 训练与验证代码
- ✅ 推理与可视化

---

## 🌳 一、项目结构建议

```
tree_canopy_segmentation/
├── dataset/
│   ├── images/
│   │   ├── train/
│   │   └── val/
│   ├── annotations/
│   │   ├── train.json
│   │   └── val.json
│   └── masks/              # 自动生成的二值 mask
│       ├── train/
│       └── val/
├── unet_model.py           # U-Net 定义
├── dataset.py              # 自定义 Dataset
├── train.py                # 训练脚本
├── infer.py                # 推理脚本
├── utils.py                # 工具函数（COCO转mask）
└── requirements.txt
```

---

## ✅ 二、环境安装

```bash
# 创建虚拟环境
conda create -n unet_tree python=3.9 -y
conda activate unet_tree

# 安装依赖
pip install torch torchvision opencv-python matplotlib pycocotools scikit-image pillow
```

---

## ✅ 三、将 COCO JSON 转为二值 Mask 图像（`utils.py`）

```python
# utils.py
import os
from pycocotools.coco import COCO
from PIL import Image
import numpy as np
import cv2

def coco_to_masks(coco_json, image_dir, mask_dir):
    """
    将 COCO 格式标注转换为单类二值 mask 图像
    :param coco_json: COCO 格式 json 文件路径
    :param image_dir: 原图路径
    :param mask_dir: 输出 mask 路径
    """
    os.makedirs(mask_dir, exist_ok=True)
    
    coco = COCO(coco_json)
    cat_ids = coco.getCatIds()  # 获取所有类别 ID
    img_ids = coco.getImgIds()

    for img_id in img_ids:
        img_info = coco.loadImgs(img_id)[0]
        ann_ids = coco.getAnnIds(imgIds=img_id, catIds=cat_ids, iscrowd=None)
        anns = coco.loadAnns(ann_ids)

        # 读取图像大小
        h, w = img_info['height'], img_info['width']
        mask = np.zeros((h, w), dtype=np.uint8)

        # 合并所有实例的 mask
        for ann in anns:
            seg_mask = coco.annToMask(ann)
            mask = np.maximum(mask, seg_mask)

        # 保存为 0/255 二值图
        mask = (mask * 255).astype(np.uint8)
        mask_path = os.path.join(mask_dir, img_info['file_name'].replace('.jpg', '_mask.png'))
        Image.fromarray(mask).save(mask_path)

    print(f"Mask 生成完成，保存至 {mask_dir}")

# 转换训练集和验证集
if __name__ == "__main__":
    coco_to_masks(
        coco_json='dataset/annotations/train.json',
        image_dir='dataset/images/train',
        mask_dir='dataset/masks/train'
    )
    coco_to_masks(
        coco_json='dataset/annotations/val.json',
        image_dir='dataset/images/val',
        mask_dir='dataset/masks/val'
    )
```

> 📌 运行一次即可生成 `masks/train/` 和 `masks/val/` 中的二值 mask 图像。

---

## ✅ 四、U-Net 模型定义（`unet_model.py`）

```python
# unet_model.py
import torch
import torch.nn as nn

def double_conv(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True)
    )

class UNet(nn.Module):
    def __init__(self, n_classes=1):
        super(UNet, self).__init__()
        self.dconv_down1 = double_conv(3, 64)
        self.dconv_down2 = double_conv(64, 128)
        self.dconv_down3 = double_conv(128, 256)
        self.dconv_down4 = double_conv(256, 512)

        self.maxpool = nn.MaxPool2d(2)
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

        self.dconv_up3 = double_conv(256 + 512, 256)
        self.dconv_up2 = double_conv(128 + 256, 128)
        self.dconv_up1 = double_conv(128 + 64, 64)

        self.conv_last = nn.Conv2d(64, n_classes, 1)

        self.sigmoid = nn.Sigmoid() if n_classes == 1 else nn.Identity()

    def forward(self, x):
        # 下采样
        conv1 = self.dconv_down1(x)
        x = self.maxpool(conv1)

        conv2 = self.dconv_down2(x)
        x = self.maxpool(conv2)

        conv3 = self.dconv_down3(x)
        x = self.maxpool(conv3)

        x = self.dconv_down4(x)

        # 上采样 + 跳跃连接
        x = self.upsample(x)
        x = torch.cat([x, conv3], dim=1)
        x = self.dconv_up3(x)

        x = self.upsample(x)
        x = torch.cat([x, conv2], dim=1)
        x = self.dconv_up2(x)

        x = self.upsample(x)
        x = torch.cat([x, conv1], dim=1)
        x = self.dconv_up1(x)

        x = self.conv_last(x)
        if self.sigmoid is not None:
            x = self.sigmoid(x)
        return x
```

---

## ✅ 五、自定义 Dataset（`dataset.py`）

```python
# dataset.py
import os
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as T

class TreeCanopyDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.images = sorted(os.listdir(image_dir))
        self.masks = sorted(os.listdir(mask_dir))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = os.path.join(self.image_dir, self.images[idx])
        mask_path = os.path.join(self.mask_dir, self.masks[idx])

        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")  # 灰度图

        if self.transform:
            image = self.transform(image)
            mask = T.ToTensor()(mask)  # [1, H, W]
            mask = (mask > 0.5).float()  # 二值化

        return image, mask
```

---

## ✅ 六、训练脚本（`train.py`）

```python
# train.py
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from unet_model import UNet
from dataset import TreeCanopyDataset
import torchvision.transforms as T
from tqdm import tqdm

# 参数设置
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = 100
LR = 1e-4
BATCH_SIZE = 8
IMG_SIZE = 256

# 数据增强
transform = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 数据集
train_dataset = TreeCanopyDataset(
    image_dir='dataset/images/train',
    mask_dir='dataset/masks/train',
    transform=transform
)
val_dataset = TreeCanopyDataset(
    image_dir='dataset/images/val',
    mask_dir='dataset/masks/val',
    transform=transform
)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

# 模型
model = UNet(n_classes=1).to(DEVICE)
criterion = nn.BCELoss()  # 二分类交叉熵
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# 训练循环
best_loss = float('inf')

for epoch in range(EPOCHS):
    model.train()
    train_loss = 0.0
    for images, masks in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
        images, masks = images.to(DEVICE), masks.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    # 验证
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for images, masks in val_loader:
            images, masks = images.to(DEVICE), masks.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, masks)
            val_loss += loss.item()

    train_loss /= len(train_loader)
    val_loss /= len(val_loader)

    print(f"Epoch [{epoch+1}/{EPOCHS}], Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")

    # 保存最佳模型
    if val_loss < best_loss:
        best_loss = val_loss
        torch.save(model.state_dict(), "weights/best_unet_tree.pth")
        print(f"模型已保存: weights/best_unet_tree.pth")
```

---

## ✅ 七、推理与可视化（`infer.py`）

```python
# infer.py
import torch
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from unet_model import UNet
from torchvision import transforms

# 加载模型
model = UNet(n_classes=1)
model.load_state_dict(torch.load("weights/best_unet_tree.pth", map_location='cpu'))
model.eval()

# 预处理
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 推理单张图像
def predict(image_path):
    image = Image.open(image_path).convert("RGB")
    orig_size = image.size  # (W, H)
    input_tensor = transform(image).unsqueeze(0)  # [1, 3, 256, 256]

    with torch.no_grad():
        output = model(input_tensor)
        output = torch.sigmoid(output)
        output = (output > 0.5).float().squeeze().cpu().numpy()  # [H, W]

    # 可视化
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.imshow(image)
    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(output, cmap='gray')
    plt.title("Predicted Mask")
    plt.axis("off")

    plt.show()

# 使用
predict("dataset/images/val/tree_001.jpg")
```

---



---

## ✅ 九、总结

你已具备完整流程：

1. ✅ COCO JSON → 二值 Mask
2. ✅ U-Net 模型定义
3. ✅ 数据加载与训练
4. ✅ 推理可视化

运行命令：

```bash
python utils.py        # 生成 mask
python train.py        # 开始训练
python infer.py        # 测试推理
```

如需扩展：
- 支持多类树种分割
-


