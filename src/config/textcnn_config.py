# TextCNN 超参数配置
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TextCNNConfig:
    """微博情感分类 TextCNN 训练配置。"""

    # 数据
    train_csv: str = 'data/datasets/weibo-senti-100k/train.csv'
    test_csv: str = 'data/datasets/weibo-senti-100k/test.csv'
    max_len: int = 64                 # 单条样本最多保留词数
    min_freq: int = 1                 # 词频低于该值的词丢弃
    vocab_size_limit: int | None = None   # 词表大小上限，None 为不限
    val_split: float = 0.1            # 从 train.csv 中划分验证集的比例（其余为训练集）

    # 模型
    embed_dim: int = 128              # 词向量维度
    num_filters: int = 100            # 每种卷积核数量
    filter_sizes: tuple = (3, 4, 5)   # 卷积核窗口大小
    dropout: float = 0.5

    # 训练
    batch_size: int = 64
    epochs: int = 10
    lr: float = 1e-3
    num_workers: int = 0
    seed: int = 42
    device: str = 'auto'              # auto / cpu / cuda

    # 输出
    save_dir: str = 'outputs'
