# FER2013 人脸表情识别超参数配置
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class FER2013Config:
    """FER2013 表情识别 ResNet18 训练配置。

    数据源用 icml_face_data.csv（含 Usage 列）：
      Training(28708) 划出 10% 作验证集，PrivateTest(3589) 作测试集（本地评分）。
    """

    # 数据
    data_csv: str = 'data/datasets/fer2013/icml_face_data.csv'
    img_size: int = 48                # 灰度图边长 48×48
    num_classes: int = 7              # 表情类别数
    val_split: float = 0.1            # 从 Training 中划分验证集的比例

    # 数据增强（训练集）
    hflip: bool = True                # 随机水平翻转
    pad_crop: int = 4                 # 随机裁剪 padding 像素

    # 模型
    hidden_dim: int = 512             # ResNet18 全连接层维度（fc 前）

    # 训练
    batch_size: int = 128
    epochs: int = 20
    lr: float = 1e-3
    num_workers: int = 0
    seed: int = 42
    device: str = 'auto'              # auto / cpu / cuda

    # 输出
    save_dir: str = 'outputs'
