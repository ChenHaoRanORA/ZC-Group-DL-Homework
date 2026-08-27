# MSRA 命名实体识别数据集（msra-ner）加载模块
#
# 数据格式：每行一个"字符\t标签"（BIO 标注），空行分隔句子。
# 标签集：O / B-PER / I-PER / B-ORG / I-ORG / B-LOC / I-LOC
# 使用 torch.utils.data.Dataset / DataLoader 加载，字符级输入。

from __future__ import annotations

from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / 'data' / 'datasets' / 'msra-ner'

DEFAULT_TRAIN_FILE = DATA_DIR / 'train.txt'
DEFAULT_TEST_FILE = DATA_DIR / 'test.txt'

PAD_CHAR = '<pad>'
UNK_CHAR = '<unk>'


def read_msra_file(path) -> list[tuple[list[str], list[str]]]:
    """读取 MSRA 格式文件，返回 [(字符列表, 标签列表), ...]。"""
    sentences = []
    chars, labels = [], []
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.rstrip('\n')
            if not line.strip():
                if chars:
                    sentences.append((chars, labels))
                    chars, labels = [], []
                continue
            parts = line.split('\t')
            if len(parts) != 2:
                continue
            chars.append(parts[0])
            labels.append(parts[1])
    if chars:
        sentences.append((chars, labels))
    return sentences


def build_char_vocab(char_lists, min_freq: int = 1, max_size: int | None = None):
    """根据字符列表构建字符词表，返回 (token2id, id2token)。"""
    counter = Counter()
    for chars in char_lists:
        counter.update(chars)
    tokens = [c for c, n in counter.most_common() if n >= min_freq]
    if max_size is not None:
        tokens = tokens[:max_size]
    token2id = {PAD_CHAR: 0, UNK_CHAR: 1}
    token2id.update({t: i for i, t in enumerate(tokens, start=2)})
    id2token = {i: t for t, i in token2id.items()}
    return token2id, id2token


def build_label_vocab(label_lists):
    """根据标签列表构建标签映射，返回 (label2id, id2label)。"""
    label2id = {}
    for labels in label_lists:
        for lab in labels:
            if lab not in label2id:
                label2id[lab] = len(label2id)
    id2label = {i: l for l, i in label2id.items()}
    return label2id, id2label


class MsraNerDataset(Dataset):
    """MSRA 命名实体识别数据集（字符级 BIO）。"""

    def __init__(self, sentences, token2id, label2id, max_len: int | None = None):
        self.sentences = sentences
        self.token2id = token2id
        self.label2id = label2id
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.sentences)

    def __getitem__(self, idx):
        chars, labels = self.sentences[idx]
        if self.max_len is not None:
            chars, labels = chars[:self.max_len], labels[:self.max_len]
        char_ids = [self.token2id.get(c, self.token2id[UNK_CHAR]) for c in chars]
        label_ids = [self.label2id[l] for l in labels]
        return torch.tensor(char_ids, dtype=torch.long), torch.tensor(
            label_ids, dtype=torch.long
        )


def collate_fn(batch):
    """把一批句子 padding 成定长张量；labels 的 padding 位置用 -1（计算时被 mask 掉）。"""
    char_ids, label_ids = zip(*batch)
    max_len = max(len(x) for x in char_ids)
    batch_size = len(batch)
    padded_chars = torch.zeros(batch_size, max_len, dtype=torch.long)
    padded_labels = torch.full((batch_size, max_len), -1, dtype=torch.long)
    mask = torch.zeros(batch_size, max_len, dtype=torch.long)
    for i, (cid, lid) in enumerate(zip(char_ids, label_ids)):
        length = len(cid)
        padded_chars[i, :length] = cid
        padded_labels[i, :length] = lid
        mask[i, :length] = 1
    return {
        'input_ids': padded_chars,
        'attention_mask': mask,
        'labels': padded_labels,
    }


def main():
    train_sentences = read_msra_file(DEFAULT_TRAIN_FILE)
    test_sentences = read_msra_file(DEFAULT_TEST_FILE)
    token2id, _ = build_char_vocab([c for c, _ in train_sentences])
    label2id, _ = build_label_vocab([l for _, l in train_sentences])
    print(f'train sentences: {len(train_sentences)}, test sentences: {len(test_sentences)}')
    print(f'char vocab: {len(token2id)}, label vocab: {label2id}')

    dataset = MsraNerDataset(train_sentences[:8], token2id, label2id)
    loader = DataLoader(dataset, batch_size=4, collate_fn=collate_fn)
    for batch in loader:
        print('batch:', {k: tuple(v.shape) for k, v in batch.items()})
        break


if __name__ == '__main__':
    main()
