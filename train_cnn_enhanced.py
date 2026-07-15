"""
训练CNN字符识别模型 - 强增强版
相比原版增强了数据增强，提升真实照片识别率

新增增强: 透视变形、弹性形变、随机遮挡、高斯噪声、对比度抖动、锐化/模糊
"""
import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
import random

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils.dataset import ProvinceDataset, AlphanumericDataset
from utils.model import CharCNN

DATA_ROOT = r'C:\Users\123\Desktop\接单-但为君故\数据集\5 车牌识别\train_images\training-set'
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')
BATCH_SIZE = 64
EPOCHS = 100
LR = 0.001
VAL_SPLIT = 0.15
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class StrongAugment:
    """强数据增强 - 模拟真实拍摄条件"""

    @staticmethod
    def apply(img):
        """对单张字符图应用随机增强组合"""
        # 旋转 (±12°)
        if random.random() < 0.8:
            angle = random.uniform(-12, 12)
            img = img.rotate(angle, resample=Image.BILINEAR, expand=False, fillcolor=0)

        # 透视变形 (模拟拍摄角度)
        if random.random() < 0.4:
            w, h = img.size
            skew = random.uniform(0.02, 0.08)
            coeffs = [
                1, skew, 0,
                random.uniform(-0.05, 0.05), 1, 0,
                0, 0
            ]
            img = img.transform(img.size, Image.AFFINE,
                              (1, skew, 0, random.uniform(-0.05, 0.05), 1, 0),
                              resample=Image.BILINEAR, fillcolor=0)

        # 弹性形变 (模拟镜头畸变)
        if random.random() < 0.3:
            img_np = np.array(img, dtype=np.float32)
            h, w = img_np.shape
            dx = np.random.uniform(-1, 1, (h, w)).astype(np.float32)
            dy = np.random.uniform(-1, 1, (h, w)).astype(np.float32)
            x, y = np.meshgrid(np.arange(w), np.arange(h))
            x = np.clip(x + dx, 0, w-1).astype(np.float32)
            y = np.clip(y + dy, 0, h-1).astype(np.float32)
            from scipy.ndimage import map_coordinates
            try:
                img_np = map_coordinates(img_np, [y, x], order=1, mode='constant')
                img = Image.fromarray(img_np.astype(np.uint8))
            except:
                pass

        # 亮度抖动 (模拟光照变化)
        if random.random() < 0.8:
            factor = random.uniform(0.5, 1.6)
            img = ImageEnhance.Brightness(img).enhance(factor)

        # 对比度抖动
        if random.random() < 0.7:
            factor = random.uniform(0.5, 1.8)
            img = ImageEnhance.Contrast(img).enhance(factor)

        # 高斯模糊 (模拟失焦/运动模糊)
        if random.random() < 0.4:
            radius = random.uniform(0.3, 1.5)
            img = img.filter(ImageFilter.GaussianBlur(radius=radius))

        # 随机噪声
        if random.random() < 0.3:
            img_np = np.array(img, dtype=np.float32)
            noise = np.random.normal(0, random.uniform(10, 40), img_np.shape)
            img_np = np.clip(img_np + noise, 0, 255).astype(np.uint8)
            img = Image.fromarray(img_np)

        # 随机遮挡 (模拟污渍/反光)
        if random.random() < 0.2:
            w, h = img.size
            bw = random.randint(2, 6)
            bh = random.randint(4, 10)
            bx = random.randint(0, max(1, w - bw))
            by = random.randint(0, max(1, h - bh))
            img_np = np.array(img)
            img_np[by:by+bh, bx:bx+bw] = random.randint(0, 255)
            img = Image.fromarray(img_np)

        # 锐化
        if random.random() < 0.3:
            factor = random.uniform(0.5, 2.0)
            img = ImageEnhance.Sharpness(img).enhance(factor)

        # 阈值抖动 (模拟二值化差异)
        if random.random() < 0.3:
            img_np = np.array(img, dtype=np.float32)
            threshold = random.uniform(100, 180)
            binary = (img_np > threshold).astype(np.float32) * 255
            # 不完全二值化,保留一些灰度过渡
            if random.random() < 0.5:
                blend = random.uniform(0.3, 0.7)
                img_np = img_np * (1 - blend) + binary * blend
                img_np = np.clip(img_np, 0, 255).astype(np.uint8)
                img = Image.fromarray(img_np)

        return img


class AugmentedDataset:
    """包装SubSet, 训练时加入强数据增强"""
    def __init__(self, subset):
        self.subset = subset
        self.base = subset.dataset

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx):
        path, label = self.base.samples[self.subset.indices[idx]]
        img = Image.open(path).convert('L')
        # 应用强增强
        img = StrongAugment.apply(img)
        # 缩放到模型输入尺寸
        img = img.resize((16, 28), Image.BILINEAR)
        tensor = torch.from_numpy(np.array(img, dtype=np.float32) / 255.0).unsqueeze(0)
        return tensor, label


def get_dataloader(dataset_class, num_classes, data_root):
    """创建训练集和测试集数据加载器"""
    dataset = dataset_class(data_root)

    val_size = int(len(dataset) * VAL_SPLIT)
    train_size = len(dataset) - val_size
    train_ds, val_ds = torch.utils.data.random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    train_aug = AugmentedDataset(train_ds)

    train_loader = DataLoader(train_aug, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    print(f"  训练集: {len(train_ds)} 张, 验证集: {len(val_ds)} 张, 类别数: {num_classes}")
    return train_loader, val_loader


def train_model(model, train_loader, val_loader, model_name, num_epochs=EPOCHS):
    """训练模型"""
    model = model.to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    best_acc = 0.0

    for epoch in range(num_epochs):
        # 训练
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()

        train_acc = train_correct / train_total

        # 验证 (不用增强)
        model.eval()
        val_correct = 0
        val_total = 0
        val_loss = 0.0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        val_acc = val_correct / val_total
        scheduler.step()

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  Epoch [{epoch+1:2d}/{num_epochs}] "
                  f"Train Loss: {train_loss/len(train_loader):.4f}, "
                  f"Train Acc: {train_acc:.4f}, "
                  f"Val Loss: {val_loss/len(val_loader):.4f}, Val Acc: {val_acc:.4f}")

        # 保存最佳模型
        if val_acc > best_acc:
            best_acc = val_acc
            model_path = os.path.join(MODEL_DIR, f'{model_name}.pth')
            torch.save(model.state_dict(), model_path)
            print(f"  >>> 保存最佳模型 (Val Acc: {val_acc:.4f})")

    return best_acc


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    print(f"设备: {DEVICE}")
    print(f"数据增强: 旋转±12°, 透视, 弹性形变, 亮度(0.5-1.6), 对比度(0.5-1.8), "
          f"模糊, 噪声, 遮挡, 锐化, 阈值抖动")

    # 1. 省份识别 (8类)
    print("\n===== 训练省份识别模型 (8类) =====")
    train_loader, val_loader = get_dataloader(ProvinceDataset, 8, DATA_ROOT)
    model_prov = CharCNN(8)
    best_prov = train_model(model_prov, train_loader, val_loader, 'province_model')
    print(f"省份模型最佳验证准确率: {best_prov:.4f}")

    # 2. 字母数字识别 (36类)
    print("\n===== 训练字母数字识别模型 (36类) =====")
    train_loader, val_loader = get_dataloader(AlphanumericDataset, 36, DATA_ROOT)
    model_alnum = CharCNN(36)
    best_alnum = train_model(model_alnum, train_loader, val_loader, 'alphanum_model')
    print(f"字母数字模型最佳验证准确率: {best_alnum:.4f}")

    print("\n===== 训练完成 =====")
    print(f"模型已保存至: {MODEL_DIR}")
    print(f"  省份模型: province_model.pth (acc={best_prov:.4f})")
    print(f"  字母数字模型: alphanum_model.pth (acc={best_alnum:.4f})")


if __name__ == '__main__':
    # 检查scipy是否可用 (用于弹性形变)
    try:
        from scipy.ndimage import map_coordinates
    except ImportError:
        print("安装 scipy 以获得更好的数据增强: pip install scipy")
    main()
