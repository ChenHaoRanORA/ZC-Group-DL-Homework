# TextCNN 微博情感分类训练入口
#
# 用法：
#   python src/train_weibo.py                        # 默认配置训练
#   python src/train_weibo.py --epochs 5 --batch-size 128 --max-samples 2000  # 调试用
#
# 数据划分（规范的三段式）：
#   train.csv 按 cfg.val_split 划分为 训练集/验证集（划分可复现，词表只从训练子集构建），
#   验证集用于每个 epoch 评估与最优模型选择；test.csv 只在训练结束后一次性评估，避免泄漏。
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 保证以 `python src/train_weibo.py` 方式运行（CWD 不在 sys.path）时也能导入 src 包
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from src.config import TextCNNConfig
from src.data import WeiboSentiDataset, build_vocab, collate_fn, split_indices
from src.metrics import accuracy, confusion_matrix, macro_f1
from src.models import TextCNN
from src.trainer import evaluate, predict, train_epoch
from src.utils import get_device, save_checkpoint, set_seed
from src.visualize import plot_curves


def parse_args():
    parser = argparse.ArgumentParser(description='TextCNN 微博情感分类训练')
    parser.add_argument('--epochs', type=int, default=None, help='训练轮数，默认用配置')
    parser.add_argument('--batch-size', type=int, default=None)
    parser.add_argument('--max-samples', type=int, default=None,
                        help='仅用前 N 条训练样本（调试用）')
    parser.add_argument('--device', type=str, default=None, help='auto/cpu/cuda')
    parser.add_argument('--save-dir', type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = TextCNNConfig()
    # argparse 参数名与 cfg 字段同名，覆盖非默认值
    for key, value in vars(args).items():
        if value is not None:
            setattr(cfg, key, value)

    set_seed(cfg.seed)
    device = get_device(cfg.device)
    save_dir = Path(cfg.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    print(f'device: {device}')

    # 1. 划分训练/验证索引，词表只从训练子集构建
    train_df = pd.read_csv(cfg.train_csv)
    train_idx, val_idx = split_indices(len(train_df), cfg.val_split, cfg.seed)
    vocab = build_vocab(
        train_df['query'].iloc[train_idx].astype(str).tolist(),
        min_freq=cfg.min_freq,
        max_size=cfg.vocab_size_limit,
    )
    print(f'vocab size: {len(vocab)}')
    print(f'train: {len(train_idx)} samples, val: {len(val_idx)} samples')

    # 2. 数据加载：训练/验证来自 train.csv 的划分，测试用 test.csv
    def build_loader(csv_path: str, indices=None, shuffle: bool = False) -> DataLoader:
        dataset = WeiboSentiDataset(csv_path, vocab, max_len=cfg.max_len)
        if indices is not None:
            dataset = Subset(dataset, indices)
        if args.max_samples and csv_path == cfg.train_csv:
            dataset = Subset(dataset, range(min(args.max_samples, len(dataset))))
        return DataLoader(
            dataset,
            batch_size=cfg.batch_size,
            shuffle=shuffle,
            num_workers=cfg.num_workers,
            collate_fn=collate_fn,
        )

    train_loader = build_loader(cfg.train_csv, indices=train_idx, shuffle=True)
    val_loader = build_loader(cfg.train_csv, indices=val_idx)
    test_loader = build_loader(cfg.test_csv)

    # 3. 模型
    model = TextCNN(
        vocab_size=len(vocab),
        embed_dim=cfg.embed_dim,
        num_filters=cfg.num_filters,
        filter_sizes=cfg.filter_sizes,
        num_classes=2,
        dropout=cfg.dropout,
        padding_idx=vocab.pad_id,
    )
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    # 4. 训练：用验证集准确率选择最优模型
    best_val_acc, best_state = 0.0, None
    train_losses, train_accs, val_accs = [], [], []
    for epoch in range(1, cfg.epochs + 1):
        loss, acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = evaluate(model, val_loader, criterion, device)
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
    model_path = save_dir / 'weibo-senti_best_model.pt'
    curves_path = save_dir / 'weibo-senti_curves.png'
    save_checkpoint(model_path, cfg, vocab, best_state)
    plot_curves(train_losses, train_accs, val_accs, curves_path)

    # 6. 训练结束后用测试集一次性评估（跑一遍推理，同时得到混淆矩阵）
    model.load_state_dict(best_state)
    y_true, y_pred = predict(model, test_loader, device)
    cm = confusion_matrix(y_true, y_pred)
    print('\nconfusion matrix (rows=true, cols=pred):')
    print(cm.numpy())

    print(f'\nbest val acc: {best_val_acc:.4f}')
    print(f'test acc: {accuracy(y_true, y_pred):.4f}, '
          f'test macro_f1: {macro_f1(y_true, y_pred):.4f}')
    print(f'model saved: {model_path}')
    print(f'curves saved: {curves_path}')


if __name__ == '__main__':
    main()
