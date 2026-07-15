"""
快速测试脚本 - 使用 HyperLPR3 进行车牌识别测试
"""
import os
import cv2
import numpy as np
from PIL import Image

# 使用 HyperLPR3
try:
    import hyperlpr3 as lpr3
except ImportError:
    print("错误: 缺少 hyperlpr3 模块，请在终端运行: pip install hyperlpr3")
    exit(1)


def imread_chinese(path):
    """支持中文路径的图片读取"""
    pil_img = Image.open(path).convert('RGB')
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def main():
    catcher = lpr3.LicensePlateCatcher()

    # 测试1: 合成车牌（用训练集字符合成）
    print("\n===== 测试1: 合成车牌 =====")
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'predict_output')
    os.makedirs(out_dir, exist_ok=True)

    from utils.dataset import CHINESE_MAP, get_alphanumeric_mapping
    CHINESE_REVERSE = {v: k for k, v in CHINESE_MAP.items()}
    ALNUM_MAP = get_alphanumeric_mapping()
    ALNUM_REVERSE = {v: k for k, v in ALNUM_MAP.items()}

    DATA_ROOT = r'C:\Users\123\Desktop\接单-但为君故\数据集\5 车牌识别\train_images\training-set'

    def pick_char(char, is_province=False):
        if is_province:
            label = CHINESE_REVERSE.get(char)
            if label is None: return None
            d = os.path.join(DATA_ROOT, 'chinese-characters', str(label))
        else:
            label = ALNUM_REVERSE.get(char)
            if label is None: return None
            d = os.path.join(DATA_ROOT, str(label)) if label < 10 else os.path.join(DATA_ROOT, 'letters', str(label))
        if not os.path.isdir(d): return None
        files = [f for f in os.listdir(d) if f.lower().endswith(('.jpg','.png','.bmp'))]
        if not files: return None
        return np.array(Image.open(os.path.join(d, files[0])).convert('L'), dtype=np.uint8)

    def make_plate(text="京ALZ089"):
        w, h = 480, 120
        img = np.full((h, w, 3), (105, 25, 5), dtype=np.uint8)
        step, target_w = 60, 45
        start_x = (w - step * 6) // 2
        for i, ch in enumerate(text):
            gray = pick_char(ch, i == 0)
            if gray is None: continue
            scale = target_w / gray.shape[1]
            h_new = min(int(gray.shape[0] * scale), h - 10)
            char_r = cv2.resize(gray, (target_w, h_new))
            _, mask = cv2.threshold(char_r, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            x, y = start_x + i * step, (h - h_new) // 2
            for c in range(3):
                img[y:y+h_new, x:x+target_w, c] = np.where(mask > 128, char_r, img[y:y+h_new, x:x+target_w, c])
        cv2.circle(img, (start_x + 2 * step - 5, h // 2), 4, (255, 255, 255), -1)
        return cv2.GaussianBlur(img, (3, 3), 0.3)

    plate = make_plate("京ALZ089")
    cv2.imwrite(os.path.join(out_dir, 'test_plate.png'), plate)
    results = catcher(plate)
    if results:
        print(f"合成车牌识别结果: {results[0][0]} (期望: 京ALZ089)")
    else:
        print("合成车牌识别失败")

    # 测试2: 真实图片
    print("\n===== 测试2: 真实图片测试 =====")
    test_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'test_images')
    if os.path.isdir(test_dir):
        for fname in sorted(os.listdir(test_dir)):
            if not fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue
            path = os.path.join(test_dir, fname)
            print(f"\n测试图片: {fname}")
            try:
                img = imread_chinese(path)
                results = catcher(img)
                if results:
                    print(f"  车牌: {results[0][0]}  置信度: {results[0][1]:.4f}")
                else:
                    print("  未识别到车牌")
            except Exception as e:
                print(f"  检测失败: {e}")


if __name__ == '__main__':
    main()
