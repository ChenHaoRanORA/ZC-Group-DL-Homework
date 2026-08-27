# FER2013 单张图片表情识别脚本
#
# 输入一张图片路径，预处理为 48×48 灰度后输入 ResNet18，输出分类结果。
#
# 用法：
#   python src/scripts/predict_fer.py --image path/to/face.jpg
#   python src/scripts/predict_fer.py --image path/to/face.png --checkpoint outputs/fer2013_best_model.pt
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 保证脚本在任意 CWD 下都能导入 src 包
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from PIL import Image

from src.data import EMOTIONS, EMOTIONS_CN, build_transform

IMG_SIZE = 48  # FER2013 灰度图边长

from src.models import build_resnet18
from src.utils import get_device, load_checkpoint

DEFAULT_CHECKPOINT = REPO_ROOT / 'outputs' / 'fer2013_best_model.pt'


def predict_fer(image_path: str, checkpoint=DEFAULT_CHECKPOINT) -> dict:
    """对单张人脸图片做表情分类，返回 {label, label_cn, probs}。

    预处理与训练一致：转灰度 → resize 48×48 → ToTensor + Normalize。
    """
    cfg, vocab, state_dict = load_checkpoint(checkpoint)
    device = get_device(cfg.device)

    model = build_resnet18(num_classes=cfg.num_classes)
    model.load_state_dict(state_dict)
    model.to(device).eval()

    # 读取图片 → 灰度 → resize 48×48（与训练数据格式一致）
    img = Image.open(image_path).convert('L').resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img, dtype=np.uint8)  # (48, 48)

    # 与评估一致的预处理：ToTensor + Normalize（不带增强）
    transform = build_transform(train=False)
    input_tensor = transform(img_array).unsqueeze(0).to(device)  # (1, 1, 48, 48)

    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1)[0].tolist()

    pred_id = int(logits.argmax(dim=1).item())
    return {
        'label': EMOTIONS[pred_id],
        'label_cn': EMOTIONS_CN[pred_id],
        'probs': {EMOTIONS_CN[i]: round(p, 4) for i, p in enumerate(probs)},
    }


def main():
    parser = argparse.ArgumentParser(description='FER2013 单张图片表情识别')
    parser.add_argument('--image', type=str, required=True, help='图片路径')
    parser.add_argument('--checkpoint', type=str, default=None, help='模型文件路径')
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint) if args.checkpoint else DEFAULT_CHECKPOINT
    result = predict_fer(args.image, checkpoint)

    print(f'输入：{args.image}')
    print(f'表情：{result["label"]}（{result["label_cn"]}）')
    print('概率：')
    for name, prob in result['probs'].items():
        print(f'  {name}: {prob:.4f}')


if __name__ == '__main__':
    main()
