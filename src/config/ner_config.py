# BiLSTM-CRF 超参数配置
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class BiLSTMCRFConfig:
    """MSRA 命名实体识别 BiLSTM-CRF 训练配置。"""

    # 数据
    train_file: str = 'data/datasets/msra-ner/train.txt'
    test_file: str = 'data/datasets/msra-ner/test.txt'
    max_len: int | None = 128          # 单条句子最多保留字符数，None 为不截断
    min_freq: int = 1                  # 字频低于该值的字符丢弃
    val_split: float = 0.1             # 从 train.txt 划分验证集的比例

    # 模型
    embed_dim: int = 128               # 字符嵌入维度
    hidden_dim: int = 256              # LSTM 隐层维度
    num_layers: int = 1
    dropout: float = 0.5

    # 训练
    batch_size: int = 64
    epochs: int = 10
    lr: float = 1e-3
    num_workers: int = 0
    seed: int = 42
    device: str = 'auto'               # auto / cpu / cuda

    # 输出
    save_dir: str = 'outputs'
