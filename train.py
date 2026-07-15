"""
训练车牌字符识别模型
分别训练省份识别模型和字母数字识别模型
"""
import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from PIL import Image
import random

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils.dataset import ProvinceDataset, AlphanumericDataset
from utils.model import CharCNN

DATA_ROOT = r'C:\Users\123\Desktop\接单-但为君故\数据集\5 车牌识别\train_images\training-set'
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')
BATCH_SIZE = 64
EPOCHS = 50
LR = 0.001
VAL_SPLIT = 0.2
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class AugmentedDataset:
    """包装SubSet, 训练时加入数据增强"""
    def __init__(self, subset):
        self.subset = subset
        self.base = subset.dataset

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx):
        path, label = self.base.samples[self.subset.indices[idx]]
        img = Image.open(path).convert('L')
        # 随机小角度旋转 (±5°)
        if random.random() < 0.5:
            angle = random.uniform(-5, 5)
            img = img.rotate(angle, resample=Image.BILINEAR, expand=False)
        # 随机亮度抖动
        if random.random() < 0.3:
            factor = random.uniform(0.8, 1.2)
            img = img.point(lambda p: min(255, int(p * factor)))
        # 随机轻微模糊 (通过缩放到更小再放大)
        if random.random() < 0.2:
            scale = random.uniform(0.85, 0.95)
            w, h = img.size
            img_small = img.resize((max(1, int(w*scale)), max(1, int(h*scale))))
            img = img_small.resize((w, h), Image.BILINEAR)
        img = img.resize((16, 28))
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

    # 训练集使用数据增强
    train_aug = AugmentedDataset(train_ds)

    train_loader = DataLoader(train_aug, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    print(f"  训练集: {len(train_ds)} 张, 验证集: {len(val_ds)} 张, 类别数: {num_classes}")
    return train_loader, val_loader


def train_model(model, train_loader, val_loader, model_name, num_epochs=EPOCHS):
    """训练模型"""
    model = model.to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    best_acc = 0.0

    for epoch in range(num_epochs):
        # 训练阶段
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

        # 验证阶段
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                _, predicted = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        val_acc = val_correct / val_total
        scheduler.step()

        print(f"  Epoch [{epoch+1:2d}/{num_epochs}] "
              f"Train Loss: {train_loss/len(train_loader):.4f}, "
              f"Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}")

        # 保存最佳模型
        if val_acc > best_acc:
            best_acc = val_acc
            model_path = os.path.join(MODEL_DIR, f'{model_name}.pth')
            torch.save(model.state_dict(), model_path)
            print(f"  -> 保存最佳模型 {model_path} (Val Acc: {val_acc:.4f})")

    return best_acc


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    print(f"设备: {DEVICE}")

    # 1. 训练省份识别模型 (8类)
    print("\n===== 训练省份识别模型 (8类) =====")
    train_loader, val_loader = get_dataloader(ProvinceDataset, 8, DATA_ROOT)
    model_prov = CharCNN(8)
    best_prov = train_model(model_prov, train_loader, val_loader, 'province_model')
    print(f"省份模型最佳验证准确率: {best_prov:.4f}")

    # 2. 训练字母数字识别模型 (36类)
    print("\n===== 训练字母数字识别模型 (36类) =====")
    train_loader, val_loader = get_dataloader(AlphanumericDataset, 36, DATA_ROOT)
    model_alnum = CharCNN(36)
    best_alnum = train_model(model_alnum, train_loader, val_loader, 'alphanum_model')
    print(f"字母数字模型最佳验证准确率: {best_alnum:.4f}")

    print("\n===== 训练完成 =====")
    print(f"模型已保存至: {MODEL_DIR}")
    print(f"  省份模型: province_model.pth")
    print(f"  字母数字模型: alphanum_model.pth")


if __name__ == '__main__':
    main()
