# 微博情感分析数据集（weibo-senti-100k）加载模块
#
# 使用 torch.utils.data.Dataset / DataLoader 加载 train.csv / test.csv。
# 文本用 jieba 分词，构建词表后转为 token id，由 DataLoader 批量产出
# padding 后的张量，可直接用于后续模型训练。

from __future__ import annotations

from collections import Counter
from pathlib import Path

import jieba
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, Subset, random_split

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = REPO_ROOT / 'data' / 'datasets' / 'weibo-senti-100k'

DEFAULT_TRAIN_CSV = DATASET_DIR / 'train.csv'
DEFAULT_TEST_CSV = DATASET_DIR / 'test.csv'

PAD_TOKEN = '<pad>'
UNK_TOKEN = '<unk>'

# train.csv / test.csv 中 response 列的标签到数值的映射
_SENTIMENT_MAP = {'positive': 1, 'negative': 0}


class Vocabulary:
    """词表：token 与 id 的双向映射。"""

    def __init__(self, token2id: dict[str, int]):
        self.token2id = token2id
        self.id2token = {i: t for t, i in token2id.items()}

    def __len__(self) -> int:
        return len(self.token2id)

    def __getitem__(self, token: str) -> int:
        return self.token2id.get(token, self.token2id[UNK_TOKEN])

    @property
    def pad_id(self) -> int:
        return self.token2id[PAD_TOKEN]

    @property
    def unk_id(self) -> int:
        return self.token2id[UNK_TOKEN]


def build_vocab(texts, min_freq: int = 1, max_size: int | None = None) -> Vocabulary:
    """根据文本列表构建词表。

    Args:
        texts: 用于统计词频的文本列表。
        min_freq: 词频低于该值的 token 丢弃。
        max_size: 词表大小上限（不含 <pad>/<unk>），为 None 则不限。
    """
    counter = Counter()
    for text in texts:
        counter.update(jieba.lcut(str(text)))

    tokens = [t for t, c in counter.most_common() if c >= min_freq]
    if max_size is not None:
        tokens = tokens[:max_size]

    token2id = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    token2id.update({t: i for i, t in enumerate(tokens, start=2)})
    return Vocabulary(token2id)


def _to_label(value) -> int:
    """把标签转为数值：positive/negative 字符串映射为 1/0，数字原样保留。"""
    if isinstance(value, str):
        return _SENTIMENT_MAP.get(value.strip(), 0)
    return int(value)


class WeiboSentiDataset(Dataset):
    """weibo-senti-100k 情感分析数据集。

    Args:
        csv_path: 数据文件路径（train.csv 或 test.csv）。
        vocab: 词表。
        max_len: 单条样本最多保留的词数，超出截断。
        text_col: 文本列名。
        label_col: 标签列名。
    """

    def __init__(
        self,
        csv_path,
        vocab: Vocabulary,
        max_len: int = 64,
        text_col: str = 'query',
        label_col: str = 'response',
    ):
        df = pd.read_csv(csv_path)
        self.vocab = vocab
        self.max_len = max_len
        self.texts = df[text_col].astype(str).tolist()
        self.labels = [_to_label(v) for v in df[label_col].tolist()]

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx):
        token_ids = [self.vocab[t] for t in jieba.lcut(self.texts[idx])][:self.max_len]
        return torch.tensor(token_ids, dtype=torch.long), torch.tensor(
            self.labels[idx], dtype=torch.long
        )


def collate_fn(batch):
    """把一批样本 padding 成定长张量，并附带 attention_mask。"""
    ids, labels = zip(*batch)
    max_len = max(len(x) for x in ids)
    padded = torch.zeros(len(batch), max_len, dtype=torch.long)
    mask = torch.zeros(len(batch), max_len, dtype=torch.long)
    for i, seq in enumerate(ids):
        padded[i, :len(seq)] = seq
        mask[i, :len(seq)] = 1
    return {
        'input_ids': padded,
        'attention_mask': mask,
        'label': torch.stack(labels),
    }


def make_dataloader(
    csv_path,
    vocab: Vocabulary,
    batch_size: int = 32,
    shuffle: bool = False,
    num_workers: int = 0,
    max_len: int = 64,
    text_col: str = 'query',
    label_col: str = 'response',
) -> DataLoader:
    """创建 weibo 数据集的 DataLoader。"""
    dataset = WeiboSentiDataset(
        csv_path,
        vocab,
        max_len=max_len,
        text_col=text_col,
        label_col=label_col,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
    )


def split_indices(total: int, val_ratio: float = 0.1, seed: int = 42) -> tuple[list[int], list[int]]:
    """把 0..total-1 的索引划分为 (训练索引, 验证索引)。

    用固定种子的随机采样实现，保证多次调用划分结果一致，方便
    在词表构建和数据加载时使用同一份划分。
    """
    val_size = int(total * val_ratio)
    train_size = total - val_size
    generator = torch.Generator().manual_seed(seed)
    train_sub, val_sub = random_split(range(total), [train_size, val_size], generator=generator)
    return train_sub.indices, val_sub.indices


def main():
    train_df = pd.read_csv(DEFAULT_TRAIN_CSV)
    train_idx, val_idx = split_indices(len(train_df), val_ratio=0.1, seed=42)
    vocab = build_vocab(train_df['query'].iloc[train_idx].astype(str).tolist())
    print(f'vocab size: {len(vocab)}')

    def loader(csv_path, indices, shuffle=False):
        ds = WeiboSentiDataset(csv_path, vocab, max_len=64)
        if indices is not None:
            ds = Subset(ds, indices)
        return DataLoader(ds, batch_size=32, shuffle=shuffle, collate_fn=collate_fn)

    train_loader = loader(DEFAULT_TRAIN_CSV, train_idx, shuffle=True)
    val_loader = loader(DEFAULT_TRAIN_CSV, val_idx)
    test_loader = loader(DEFAULT_TEST_CSV, None)

    for name, dl in [('train', train_loader), ('val', val_loader), ('test', test_loader)]:
        batch = next(iter(dl))
        print(f'{name} batch:', {k: tuple(v.shape) for k, v in batch.items()})
    print(f'train: {len(train_loader)} batches, val: {len(val_loader)}, test: {len(test_loader)}')


if __name__ == '__main__':
    main()
