# TextCNN 文本分类模型（Kim, 2014）
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TextCNN(nn.Module):
    """基于词嵌入 + 多尺度一维卷积的文本分类模型。

    Args:
        vocab_size: 词表大小。
        embed_dim: 词向量维度。
        num_filters: 每种窗口尺寸的卷积核数量。
        filter_sizes: 卷积核窗口大小（n-gram 范围）。
        num_classes: 类别数。
        dropout: dropout 概率。
        padding_idx: embedding 的 padding 索引。
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        num_filters: int = 100,
        filter_sizes: tuple = (3, 4, 5),
        num_classes: int = 2,
        dropout: float = 0.5,
        padding_idx: int = 0,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
        self.convs = nn.ModuleList(
            [nn.Conv1d(embed_dim, num_filters, k, padding=k // 2) for k in filter_sizes]
        )
        self.fc = nn.Linear(num_filters * len(filter_sizes), num_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        # input_ids: (B, L)
        x = self.embedding(input_ids)      # (B, L, E)
        x = x.transpose(1, 2)              # (B, E, L)  Conv1d 输入格式
        pooled = []
        for conv in self.convs:
            c = F.relu(conv(x))            # (B, F, L)
            pooled.append(F.max_pool1d(c, c.size(2)).squeeze(2))  # (B, F)
        x = torch.cat(pooled, dim=1)       # (B, F * n)
        x = self.dropout(x)
        return self.fc(x)                  # (B, num_classes)
