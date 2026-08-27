# 训练曲线绘制
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use('Agg')  # 无显示环境也能保存图片
import matplotlib.pyplot as plt


def plot_curves(
    train_losses: list[float],
    train_metrics: list[float],
    val_metrics: list[float],
    save_path,
    metric_name: str = 'accuracy',
) -> Path:
    """绘制训练损失与训练/验证指标曲线并保存为图片。

    Args:
        train_losses: 每个 epoch 的训练损失。
        train_metrics: 每个 epoch 的训练指标值（准确率或 F1 等）。
        val_metrics: 每个 epoch 的验证指标值。
        save_path: 图片保存路径。
        metric_name: 指标名，用于图例/坐标轴（默认 accuracy）。
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    epochs = range(1, len(train_losses) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(epochs, train_losses, marker='o', label='train loss')
    axes[0].set_title('Training Loss')
    axes[0].set_xlabel('epoch')
    axes[0].set_ylabel('loss')
    axes[0].legend()

    axes[1].plot(epochs, train_metrics, marker='o', label=f'train {metric_name}')
    axes[1].plot(epochs, val_metrics, marker='s', label=f'val {metric_name}')
    axes[1].set_title(metric_name.title())
    axes[1].set_xlabel('epoch')
    axes[1].set_ylabel(metric_name)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path
