# FER2013 人脸表情识别训练入口（ResNet18 + 数据增强）
#
# 用法：
#   python src/train_fer.py                        # 默认配置训练
#   python src/train_fer.py --epochs 5 --batch-size 64 --max-samples 2000  # 调试用
#
# 数据划分（规范的三段式）：
#   icml_face_data.csv 的 Training 按 cfg.val_split 划分为 训练集/验证集（可复现），
#   验证集用于每个 epoch 评估与最优模型选择（准确率）；
#   PrivateTest 作为测试集，只在训练结束后一次性评估（本地评分标准）。
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 保证以 `python src/train_fer.py` 方式运行（CWD 不在 sys.path）时也能导入 src 包
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn as nn

from src.config import FER2013Config
from src.data import (
    EMOTIONS,
    load_fer2013,
    make_fer_loader,
)
from src.models import build_resnet18
from src.trainer import evaluate_fer, train_fer_epoch
from src.utils import get_device, save_checkpoint, set_seed
from src.visualize import plot_curves


def parse_args():
    parser = argparse.ArgumentParser(description='FER2013 人脸表情识别训练')
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--batch-size', type=int, default=None)
    parser.add_argument('--max-samples', type=int, default=None,
                        help='调试：仅用前 N 条训练样本')
    parser.add_argument('--device', type=str, default=None, help='auto/cpu/cuda')
    parser.add_argument('--save-dir', type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = FER2013Config()
    # argparse 参数名与 cfg 字段同名，覆盖非默认值
    for key, value in vars(args).items():
        if value is not None:
            setattr(cfg, key, value)

    set_seed(cfg.seed)
    device = get_device(cfg.device)
    save_dir = Path(cfg.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    print(f'device: {device}')

    # 1. 读取数据 + 划分训练/验证索引
    (train_images, train_labels,
     val_images, val_labels,
     test_images, test_labels) = load_fer2013(cfg.data_csv)
    if args.max_samples:
        train_images = train_images[:args.max_samples]
        train_labels = train_labels[:args.max_samples]
    print(f'train: {len(train_images)}, val: {len(val_images)}, test: {len(test_images)}')

    # 2. 数据加载（训练集带数据增强）
    train_loader = make_fer_loader(
        train_images, train_labels,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        train=True,
        pad_crop=cfg.pad_crop,
    )
    val_loader = make_fer_loader(
        val_images, val_labels,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
    )
    test_loader = make_fer_loader(
        test_images, test_labels,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
    )

    # 3. 模型
    model = build_resnet18(num_classes=cfg.num_classes)
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    # 4. 训练：用验证集准确率选择最优模型
    best_val_acc, best_state = 0.0, None
    train_losses, train_accs, val_accs = [], [], []
    for epoch in range(1, cfg.epochs + 1):
        loss, acc = train_fer_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = evaluate_fer(model, val_loader, criterion, device)
        train_losses.append(loss)
        train_accs.append(acc)
        val_accs.append(val_metrics['acc'])
        print(f'epoch {epoch:02d}/{cfg.epochs}: train_loss={loss:.4f} '
              f'train_acc={acc:.4f} val_acc={val_metrics["acc"]:.4f} '
              f'val_f1={val_metrics["macro_f1"]:.4f}')
        if val_metrics['acc'] > best_val_acc:
            best_val_acc = val_metrics['acc']
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    # 5. 保存最优模型（按验证集挑选）、训练曲线
    model_path = save_dir / 'fer2013_best_model.pt'
    curves_path = save_dir / 'fer2013_curves.png'
    save_checkpoint(
        model_path,
        cfg,
        {'emotions': EMOTIONS, 'img_size': cfg.img_size},
        best_state,
    )
    plot_curves(train_losses, train_accs, val_accs, curves_path)

    # 6. 训练结束后用测试集（PrivateTest）一次性评估
    model.load_state_dict(best_state)
    test_metrics = evaluate_fer(model, test_loader, criterion, device)
    print('\n--- test result (PrivateTest) ---')
    print(f"loss={test_metrics['loss']:.4f} acc={test_metrics['acc']:.4f} "
          f"macro_f1={test_metrics['macro_f1']:.4f}")

    print(f'\nbest val acc: {best_val_acc:.4f}')
    print(f'model saved: {model_path}')
    print(f'curves saved: {curves_path}')


if __name__ == '__main__':
    main()
