# 微博情感分类训练与评估循环
from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.metrics import accuracy, macro_f1


def train_epoch(model: nn.Module, dataloader: DataLoader, criterion, optimizer,
                device: torch.device) -> tuple[float, float]:
    """训练一个 epoch，返回 (平均损失, 准确率)。"""
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for batch in dataloader:
        input_ids = batch['input_ids'].to(device)
        labels = batch['label'].to(device)

        optimizer.zero_grad()
        logits = model(input_ids)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(labels)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += len(labels)
    return total_loss / total, correct / total


@torch.no_grad()
def _infer(model: nn.Module, dataloader: DataLoader, criterion, device: torch.device):
    """统一推理：跑一遍数据集，返回 (总损失, y_true, y_pred)。criterion 为 None 时不算损失。"""
    model.eval()
    total_loss, y_true, y_pred = 0.0, [], []
    for batch in dataloader:
        input_ids = batch['input_ids'].to(device)
        labels = batch['label'].to(device)

        logits = model(input_ids)
        if criterion is not None:
            total_loss += criterion(logits, labels).item() * len(labels)
        y_true.extend(labels.tolist())
        y_pred.extend(logits.argmax(dim=1).tolist())
    return total_loss, y_true, y_pred


def predict(model: nn.Module, dataloader: DataLoader,
            device: torch.device) -> tuple[list[int], list[int]]:
    """在数据集上推理，返回 (y_true, y_pred)。"""
    _, y_true, y_pred = _infer(model, dataloader, None, device)
    return y_true, y_pred


def evaluate(model: nn.Module, dataloader: DataLoader, criterion,
             device: torch.device, num_classes: int = 2) -> dict:
    """在数据集上评估，返回 {loss, acc, macro_f1}。"""
    total_loss, y_true, y_pred = _infer(model, dataloader, criterion, device)
    n = len(y_true)
    return {
        'loss': total_loss / n,
        'acc': accuracy(y_true, y_pred),
        'macro_f1': macro_f1(y_true, y_pred, num_classes),
    }
