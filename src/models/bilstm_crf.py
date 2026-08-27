# BiLSTM-CRF 命名实体识别模型
#
# BiLSTM 提取上下文特征，得到每个位置各标签的发射分数；
# CRF 层学习相邻标签的转移约束（如 B 后不能直接跟同类型 I），
# 训练用前向算法计算配分函数（最大化真实序列的对数似然），
# 预测用 Viterbi 动态规划解码最优标签序列。CRF 为自实现，不依赖第三方库。

from __future__ import annotations

import torch
import torch.nn as nn


class CRF(nn.Module):
    """条件随机场解码层（自实现）。"""

    def __init__(self, num_tags: int):
        super().__init__()
        self.num_tags = num_tags
        self.start_transitions = nn.Parameter(torch.zeros(num_tags))
        self.end_transitions = nn.Parameter(torch.zeros(num_tags))
        self.transitions = nn.Parameter(torch.randn(num_tags, num_tags))

    def forward(self, emissions, labels, mask):
        """返回负对数似然（每个样本一个标量，batch 维度保留）。"""
        return -self.log_likelihood(emissions, labels, mask)

    def log_likelihood(self, emissions, labels, mask):
        """真实标签序列的对数似然：score - logsumexp(配分函数)。"""
        batch_size = emissions.shape[0]
        batch_idx = torch.arange(batch_size, device=emissions.device)
        # 起始转移 + 第一个位置的发射分数
        score = self.start_transitions[labels[:, 0]] + emissions[batch_idx, 0, labels[:, 0]]
        # 后续位置的转移 + 发射分数（padding 位置不计）
        for t in range(1, emissions.shape[1]):
            valid = mask[:, t]
            score += torch.where(
                valid,
                self.transitions[labels[:, t - 1], labels[:, t]]
                + emissions[batch_idx, t, labels[:, t]],
                torch.zeros_like(score),
            )
        # 最后一个有效位置的结束转移
        lengths = mask.sum(dim=1)
        score += self.end_transitions[labels[batch_idx, lengths - 1]]
        return score - self._forward_alg(emissions, mask)

    def _forward_alg(self, emissions, mask):
        """前向算法：所有标签序列分数的 log-sum-exp（配分函数）。

        padding 位置不更新 alpha（torch.where 冻结为上一有效位置的状态），
        因此循环结束后的 alpha 即各样本最后有效位置的前向分数。
        """
        alpha = self.start_transitions + emissions[:, 0]  # (B, T)
        for t in range(1, emissions.shape[1]):
            # alpha[b, i] + trans[i][j] + emit[b, t, j]
            scores = (
                alpha.unsqueeze(2)
                + self.transitions.unsqueeze(0)
                + emissions[:, t].unsqueeze(1)
            )  # (B, T, T)
            nxt = torch.logsumexp(scores, dim=1)  # (B, T)
            alpha = torch.where(mask[:, t:t + 1], nxt, alpha)
        return torch.logsumexp(alpha + self.end_transitions, dim=1)

    def decode(self, emissions, mask):
        """Viterbi 解码，返回最优标签序列 (B, L)。"""
        seq_len = emissions.shape[1]
        alpha = self.start_transitions + emissions[:, 0]  # (B, T)
        backpointers = []
        for t in range(1, seq_len):
            scores = (
                alpha.unsqueeze(2)
                + self.transitions.unsqueeze(0)
                + emissions[:, t].unsqueeze(1)
            )  # (B, T, T)
            best_scores, best_tags = scores.max(dim=1)  # (B, T)
            backpointers.append(best_tags)
            alpha = torch.where(mask[:, t:t + 1], best_scores, alpha)

        # 循环结束后 alpha 位于各样本最后有效位置
        best_last = (alpha + self.end_transitions).argmax(dim=1)  # (B,)

        preds = [best_last.unsqueeze(1)]
        for t in range(seq_len - 1, 0, -1):
            best_last = backpointers[t - 1].gather(1, best_last.unsqueeze(1)).squeeze(1)
            preds.append(best_last.unsqueeze(1))
        return torch.cat(preds[::-1], dim=1)


class BiLSTMCRF(nn.Module):
    """BiLSTM + CRF 命名实体识别模型。

    Args:
        vocab_size: 字符词表大小。
        embed_dim: 字符嵌入维度。
        hidden_dim: LSTM 隐层维度（双向拼接后为 2*hidden_dim）。
        num_tags: 标签类别数（含 O）。
        num_layers: LSTM 层数。
        dropout: dropout 概率。
        padding_idx: 字符嵌入的 padding 索引。
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 256,
        num_tags: int = 7,
        num_layers: int = 1,
        dropout: float = 0.5,
        padding_idx: int = 0,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_tags)
        self.crf = CRF(num_tags)

    def _get_emissions(self, input_ids, mask):
        """字符嵌入 → BiLSTM → 线性层，得到每个位置的发射分数。"""
        lengths = mask.sum(dim=1)  # (B,)
        x = self.embedding(input_ids)  # (B, L, E)

        # pack_padded_sequence 要求按长度降序，避免 padding 干扰双向 LSTM
        sorted_lengths, sort_idx = lengths.sort(descending=True)
        packed = nn.utils.rnn.pack_padded_sequence(
            x[sort_idx], sorted_lengths.cpu(), batch_first=True, enforce_sorted=True
        )
        out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)

        # 还原 batch 顺序
        unsort_idx = sort_idx.argsort()
        out = out[unsort_idx]
        return self.fc(self.dropout(out))  # (B, L, num_tags)

    def forward(self, input_ids, mask, labels=None):
        """labels 不为 None 时返回 CRF 平均损失（训练用），否则返回 Viterbi 解码结果。"""
        emissions = self._get_emissions(input_ids, mask)
        mask_bool = mask.bool()
        if labels is not None:
            return self.crf(emissions, labels, mask_bool).mean()
        return self.crf.decode(emissions, mask_bool)
