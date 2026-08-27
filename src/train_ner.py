# BiLSTM-CRF MSRA 命名实体识别训练入口
#
# 用法：
#   python src/train_ner.py                        # 默认配置训练
#   python src/train_ner.py --epochs 5 --batch-size 32 --max-samples 2000  # 调试用
#
# 数据划分（规范的三段式）：
#   train.txt 按 cfg.val_split 划分为 训练集/验证集（划分可复现，词表/标签表只从训练子集构建），
#   验证集用于每个 epoch 评估与最优模型选择（实体级 F1）；test.txt 只在训练结束后一次性评估。
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 保证以 `python src/train_ner.py` 方式运行（CWD 不在 sys.path）时也能导入 src 包
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Subset

from src.config import BiLSTMCRFConfig
from src.data import (
    MsraNerDataset,
    build_char_vocab,
    build_label_vocab,
    msra_collate_fn,
    read_msra_file,
    split_indices,
)
from src.models import BiLSTMCRF
from src.trainer import evaluate_ner, train_ner_epoch
from src.utils import get_device, save_checkpoint, set_seed
from src.visualize import plot_curves


def parse_args():
    parser = argparse.ArgumentParser(description='BiLSTM-CRF MSRA 命名实体识别训练')
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--batch-size', type=int, default=None)
    parser.add_argument('--max-samples', type=int, default=None,
                        help='调试：仅用前 N 条训练样本')
    parser.add_argument('--device', type=str, default=None, help='auto/cpu/cuda')
    parser.add_argument('--save-dir', type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = BiLSTMCRFConfig()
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
    train_sentences = read_msra_file(cfg.train_file)
    test_sentences = read_msra_file(cfg.test_file)
    train_idx, val_idx = split_indices(len(train_sentences), cfg.val_split, cfg.seed)
    train_set = [train_sentences[i] for i in train_idx]
    val_set = [train_sentences[i] for i in val_idx]

    # 2. 词表/标签表只从训练子集构建
    token2id, _ = build_char_vocab(
        [chars for chars, _ in train_set],
        min_freq=cfg.min_freq,
    )
    label2id, id2label = build_label_vocab([labels for _, labels in train_set])
    print(f'char vocab: {len(token2id)}, num_tags: {len(label2id)}, labels: {label2id}')
    print(f'train: {len(train_set)}, val: {len(val_set)}, test: {len(test_sentences)}')

    # 3. 数据加载
    def build_loader(sentences, shuffle=False):
        dataset = MsraNerDataset(sentences, token2id, label2id, max_len=cfg.max_len)
        if args.max_samples and sentences is train_set:
            dataset = Subset(dataset, range(min(args.max_samples, len(dataset))))
        return DataLoader(
            dataset,
            batch_size=cfg.batch_size,
            shuffle=shuffle,
            num_workers=cfg.num_workers,
            collate_fn=msra_collate_fn,
        )

    train_loader = build_loader(train_set, shuffle=True)
    val_loader = build_loader(val_set)
    test_loader = build_loader(test_sentences)

    # 4. 模型
    model = BiLSTMCRF(
        vocab_size=len(token2id),
        embed_dim=cfg.embed_dim,
        hidden_dim=cfg.hidden_dim,
        num_tags=len(label2id),
        num_layers=cfg.num_layers,
        dropout=cfg.dropout,
        padding_idx=token2id['<pad>'],
    )
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=cfg.lr)

    # 5. 训练：用验证集实体级 F1 选择最优模型
    best_f1, best_state = -1.0, None
    train_losses, train_f1s, val_f1s = [], [], []
    for epoch in range(1, cfg.epochs + 1):
        loss = train_ner_epoch(model, train_loader, optimizer, device)
        train_report = evaluate_ner(model, train_loader, device, id2label)
        val_report = evaluate_ner(model, val_loader, device, id2label)
        train_losses.append(loss)
        train_f1s.append(train_report['f1'])
        val_f1s.append(val_report['f1'])
        print(f'epoch {epoch:02d}/{cfg.epochs}: loss={loss:.4f} '
              f'train_f1={train_report["f1"]:.4f} '
              f'val_f1={val_report["f1"]:.4f} '
              f'val_p={val_report["precision"]:.4f} val_r={val_report["recall"]:.4f}')
        if val_report['f1'] > best_f1:
            best_f1 = val_report['f1']
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    # 6. 保存最优模型与训练曲线
    model_path = save_dir / 'msra-ner_best_model.pt'
    curves_path = save_dir / 'msra-ner_curves.png'
    save_checkpoint(
        model_path,
        cfg,
        {'token2id': token2id, 'label2id': label2id},
        best_state,
    )
    plot_curves(train_losses, train_f1s, val_f1s, curves_path, metric_name='entity F1')

    # 7. 训练结束后用测试集一次性评估
    model.load_state_dict(best_state)
    test_report = evaluate_ner(model, test_loader, device, id2label)
    print('\n--- test result (MSRA test.txt) ---')
    print(f"loss={test_report['loss']:.4f} token_acc={test_report['token_acc']:.4f}")
    print(f"entity precision={test_report['precision']:.4f} "
          f"recall={test_report['recall']:.4f} f1={test_report['f1']:.4f}")
    for entity_type, stats in test_report['per_type'].items():
        print(f"  {entity_type:>4}: P={stats['precision']:.4f} R={stats['recall']:.4f} "
              f"F1={stats['f1']:.4f}")

    print(f'\nbest val f1: {best_f1:.4f}')
    print(f'model saved: {model_path}')
    print(f'curves saved: {curves_path}')


if __name__ == '__main__':
    main()
