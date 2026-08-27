# FER2013 表情识别模型：ResNet18（torchvision 预定义，随机初始化训练）
#
# FER2013 是 48×48 灰度小图，7 类表情。ResNet18 参数量适中、残差连接利于训练。
# 改动点：首层卷积从 3 通道改为 1 通道（灰度输入），末层全连接改为 7 类。
# 不加载预训练权重（weights=None），不产生任何网络下载。
from __future__ import annotations

import torch.nn as nn
from torchvision import models


def build_resnet18(num_classes: int = 7, in_channels: int = 1) -> nn.Module:
    """构建 FER2013 用的 ResNet18（随机初始化）。

    Args:
        num_classes: 表情类别数。
        in_channels: 输入图像通道数（灰度图为 1）。
    """
    model = models.resnet18(weights=None)
    # 首层：3 通道 → 1 通道灰度
    model.conv1 = nn.Conv2d(
        in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
    )
    # 末层：ImageNet 1000 类 → 表情类别数
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model
