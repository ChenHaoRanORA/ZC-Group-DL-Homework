# FER2013 表情识别训练与评估循环
from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.metrics import accuracy, macro_f1


def train_fer_epoch(model: nn.Module, dataloader: DataLoader, criterion, optimizer,
                    device: torch.device) -> tuple[float, float]:
    """训练一个 epoch，返回 (平均损失, 准确率)。"""
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in dataloader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(labels)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += len(labels)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate_fer(model: nn.Module, dataloader: DataLoader, criterion,
                 device: torch.device, num_classes: int = 7) -> dict:
    """在数据集上评估，返回 {loss, acc, macro_f1}。"""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    y_true, y_pred = [], []
    for images, labels in dataloader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        if criterion is not None:
            total_loss += criterion(logits, labels).item() * len(labels)
        y_true.extend(labels.tolist())
        y_pred.extend(logits.argmax(dim=1).tolist())
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += len(labels)
    n = len(y_true)
    return {
        'loss': total_loss / n,
        'acc': accuracy(y_true, y_pred),
        'macro_f1': macro_f1(y_true, y_pred, num_classes),
    }
