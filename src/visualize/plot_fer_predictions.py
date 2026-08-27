# FER2013 预测结果可视化脚本
#
# 从测试集（PrivateTest）随机抽 side×side 张人脸图，用 matplotlib 以方阵展示，
# 每张图下方标注模型预测类别与真实类别（预测正确绿色、错误红色）。
#
# 用法：
#   python src/visualize/plot_fer_predictions.py --side 5     # 5×5=25 张
#   python src/visualize/plot_fer_predictions.py --side 3 --seed 0
#   python src/visualize/plot_fer_predictions.py --side 4 --checkpoint outputs/fer2013_best_model.pt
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

import matplotlib

matplotlib.use('Agg')  # 无显示环境也能保存图片
import matplotlib.pyplot as plt

# 支持中文标签（Windows 常见中文字体）
matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial']
matplotlib.rcParams['axes.unicode_minus'] = False

from src.data import EMOTIONS_CN, build_transform, load_fer2013
from src.models import build_resnet18
from src.utils import get_device, load_checkpoint

DEFAULT_CHECKPOINT = REPO_ROOT / 'outputs' / 'fer2013_best_model.pt'


def plot_fer_predictions(
    test_images,
    test_labels,
    model,
    device,
    side: int = 5,
    seed: int = 42,
    save_path='outputs/fer2013_predictions.png',
) -> Path:
    """随机抽 side×side 张测试图推理并画方阵图，返回保存路径。

    Args:
        test_images: (N, 48, 48) uint8 测试图像。
        test_labels: (N,) 真实标签。
        model: 已加载权重的分类模型。
        device: 推理设备。
        side: 方阵边长（2~5），共展示 side² 张图。
        seed: 随机抽样种子（固定可复现）。
        save_path: 图片保存路径。
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    # 随机抽样 side² 张测试图
    rng = np.random.RandomState(seed)
    n = min(side * side, len(test_labels))
    indices = rng.choice(len(test_labels), size=n, replace=False)

    # 与评估一致的预处理：ToTensor + Normalize（不带增强）
    transform = build_transform(train=False)
    batch = torch.stack([transform(test_images[i]) for i in indices])
    with torch.no_grad():
        preds = model(batch.to(device)).argmax(dim=1).cpu().tolist()
    trues = test_labels[indices].tolist()

    # 画方阵
    fig, axes = plt.subplots(side, side, figsize=(2.2 * side, 2.2 * side))
    for ax, img, pred, true in zip(axes.flat, test_images[indices], preds, trues):
        ax.imshow(img, cmap='gray')
        ok = pred == true
        ax.set_title(
            f'pred: {EMOTIONS_CN[pred]}\ntrue: {EMOTIONS_CN[true]}',
            fontsize=8,
            color='green' if ok else 'red',
        )
        ax.axis('off')

    fig.suptitle(
        f'FER2013 predictions ({n} samples, seed={seed})',
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def main():
    parser = argparse.ArgumentParser(description='FER2013 预测结果方阵图')
    parser.add_argument('--side', type=int, default=5, choices=[2, 3, 4, 5],
                        help='方阵边长（2~5），共展示 side² 张图')
    parser.add_argument('--seed', type=int, default=42, help='随机抽样种子')
    parser.add_argument('--checkpoint', type=str, default=None, help='模型文件路径')
    parser.add_argument('--save-dir', type=str, default='outputs',
                        help='图片保存目录（文件名固定 fer2013_predictions.png）')
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint) if args.checkpoint else DEFAULT_CHECKPOINT
    cfg, vocab, state_dict = load_checkpoint(checkpoint)
    device = get_device(cfg.device)

    model = build_resnet18(num_classes=cfg.num_classes)
    model.load_state_dict(state_dict)
    model.to(device).eval()

    _, _, _, _, test_images, test_labels = load_fer2013(cfg.data_csv)
    save_path = Path(args.save_dir) / 'fer2013_predictions.png'
    result = plot_fer_predictions(
        test_images, test_labels, model, device,
        side=args.side, seed=args.seed, save_path=save_path,
    )
    print(f'saved: {result}')


if __name__ == '__main__':
    main()
