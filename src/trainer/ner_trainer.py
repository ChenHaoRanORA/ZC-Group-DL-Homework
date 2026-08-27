# NER 训练与评估循环
from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.metrics import entity_f1_report, token_accuracy


def train_ner_epoch(model: nn.Module, dataloader: DataLoader, optimizer,
                    device: torch.device) -> float:
    """训练一个 epoch，返回平均损失。"""
    model.train()
    total_loss, total = 0.0, 0
    for batch in dataloader:
        input_ids = batch['input_ids'].to(device)
        mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)

        optimizer.zero_grad()
        loss = model(input_ids, mask, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(input_ids)
        total += len(input_ids)
    return total_loss / total


@torch.no_grad()
def evaluate_ner(model: nn.Module, dataloader: DataLoader, device: torch.device,
                 id2label: dict) -> dict:
    """评估，返回 {loss, token_acc, precision, recall, f1, per_type}。"""
    model.eval()
    total_loss, total = 0.0, 0
    true_seqs, pred_seqs = [], []
    for batch in dataloader:
        input_ids = batch['input_ids'].to(device)
        mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)

        loss = model(input_ids, mask, labels)
        total_loss += loss.item() * len(input_ids)
        total += len(input_ids)

        pred_ids = model(input_ids, mask)  # Viterbi 解码
        lengths = mask.sum(dim=1).tolist()
        for b, length in enumerate(lengths):
            true_seqs.append([id2label[i] for i in labels[b, :length].tolist()])
            pred_seqs.append([id2label[i] for i in pred_ids[b, :length].tolist()])

    report = entity_f1_report(true_seqs, pred_seqs)
    report['loss'] = total_loss / total
    report['token_acc'] = token_accuracy(true_seqs, pred_seqs)
    return report
