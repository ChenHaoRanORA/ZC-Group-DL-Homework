# 分类指标（纯 torch 实现，不依赖 sklearn）
from __future__ import annotations

import torch


def confusion_matrix(y_true, y_pred, num_classes: int = 2) -> torch.Tensor:
    """计算混淆矩阵，cm[i][j] 表示真实 i 被预测为 j 的样本数。"""
    y_true = torch.as_tensor(y_true)
    y_pred = torch.as_tensor(y_pred)
    cm = torch.zeros(num_classes, num_classes, dtype=torch.long)
    for t, p in zip(y_true.tolist(), y_pred.tolist()):
        cm[t, p] += 1
    return cm


def accuracy(y_true, y_pred) -> float:
    """准确率。"""
    y_true = torch.as_tensor(y_true)
    y_pred = torch.as_tensor(y_pred)
    return (y_true == y_pred).float().mean().item()


def macro_f1(y_true, y_pred, num_classes: int = 2) -> float:
    """宏平均 F1：各类别 F1 的算术平均，适合类别不平衡时使用。"""
    cm = confusion_matrix(y_true, y_pred, num_classes).float()
    tp = torch.diag(cm)
    fp = cm.sum(dim=0) - tp
    fn = cm.sum(dim=1) - tp
    precision = tp / (tp + fp + 1e-9)
    recall = tp / (tp + fn + 1e-9)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)
    return f1.mean().item()
