"""
车牌识别 - CNN实装版
流水线: 传统CV检测车牌 → 字符分割 → CNN识别每个字符

使用的训练好的模型:
  - models/province_model.pth  (省份汉字, 8类: 京津沪渝苏浙皖闽)
  - models/alphanum_model.pth  (字母数字, 36类: 0-9 + A-Z)

不依赖 hyperlpr3
"""
import os
import sys
import cv2
import numpy as np
import torch
from PIL import Image

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_DIR)

from utils.plate_detection import detect_plate
from utils.char_segmentation import segment_characters, refine_character
from utils.model import CharCNN

# ========== 类别映射 ==========
CHINESE_MAP = {
    0: '京', 1: '津', 2: '沪', 3: '渝',
    4: '苏', 5: '浙', 6: '皖', 7: '闽'
}

def _build_alphanum_map():
    m = {}
    for i in range(10):
        m[i] = str(i)
    for i in range(10, 36):
        m[i] = chr(ord('A') + (i - 10))
    return m

ALPHANUM_MAP = _build_alphanum_map()


# ========== CNN 模型加载 ==========
def load_model(model_path, num_classes, device='cpu'):
    model = CharCNN(num_classes)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model


def predict_char(model, char_img, device='cpu'):
    """
    CNN 单字符预测
    char_img: numpy (28, 16) uint8 灰度图
    return: class_id
    """
    img = char_img.astype(np.float32) / 255.0
    tensor = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        return model(tensor).argmax(1).item()


# ========== 图片读取 ==========
def imread_chinese(path):
    """支持中文路径的图片读取"""
    pil_img = Image.open(path).convert('RGB')
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


# ========== 主流程 ==========
def recognize_plate(image_path, province_model, alphanum_model, device='cpu'):
    """单张图片车牌识别，返回 (车牌文字, 置信度)"""
    plate_img, plate_rect = detect_plate(image_path)
    if plate_img is None:
        return None, 0.0

    chars, regions, binary = segment_characters(plate_img)
    if len(chars) == 0:
        return None, 0.0

    result_chars = []
    for i, char_img in enumerate(chars[:7]):
        refined = refine_character(char_img)
        if i == 0:
            cls_id = predict_char(province_model, refined, device)
            char = CHINESE_MAP.get(cls_id, '?')
        else:
            cls_id = predict_char(alphanum_model, refined, device)
            char = ALPHANUM_MAP.get(cls_id, '?')
        result_chars.append(char)

    return ''.join(result_chars), 1.0


def main():
    import argparse
    parser = argparse.ArgumentParser(description='车牌识别 - CNN实装版')
    parser.add_argument('image_path', nargs='?', help='待识别图片路径')
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"设备: {device}")

    model_dir = os.path.join(PROJECT_DIR, 'models')
    print("加载 CNN 字符识别模型...")
    province_model = load_model(os.path.join(model_dir, 'province_model.pth'), 8, device)
    alphanum_model = load_model(os.path.join(model_dir, 'alphanum_model.pth'), 36, device)
    print("模型加载完成")

    if args.image_path:
        paths = [args.image_path]
    else:
        paths = []
        while True:
            path = input("\n输入图片路径 (输入 q 退出): ").strip()
            if path.lower() == 'q':
                break
            if os.path.exists(path):
                paths.append(path)
            else:
                print(f"文件不存在: {path}")

    for path in paths:
        if not os.path.exists(path):
            continue
        print(f"\n处理图片: {os.path.basename(path)}")
        plate_text, _ = recognize_plate(path, province_model, alphanum_model, device)
        if plate_text:
            print(f"  车牌: {plate_text}")
        else:
            print("  未识别到车牌")


if __name__ == '__main__':
    main()
