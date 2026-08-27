# 通用工具：随机种子、设备选择、checkpoint 保存/加载
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """固定随机种子，保证可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(device: str = 'auto') -> torch.device:
    """解析设备：'auto' 时优先 CUDA。"""
    if device == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(device)


def save_checkpoint(path, cfg, vocab, model_state_dict) -> Path:
    """保存训练产物：配置 + 词表 + 模型权重。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {'config': cfg, 'vocab': vocab, 'model_state_dict': model_state_dict},
        path,
    )
    return path


def load_checkpoint(path):
    """加载 save_checkpoint 保存的产物，返回 (config, vocab, model_state_dict)。"""
    ckpt = torch.load(path, map_location='cpu')
    return ckpt['config'], ckpt['vocab'], ckpt['model_state_dict']
