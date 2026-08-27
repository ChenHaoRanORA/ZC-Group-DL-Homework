# FER2013 人脸表情识别数据集加载模块
#
# 数据格式：CSV 每行一条样本，pixels 为 48×48=2304 个 0-255 灰度值（空格分隔），
# emotion 为 0-6 类别。完整数据用 icml_face_data.csv 的 Usage 列划分：
#   Training → 训练/验证（按 val_split 再划分），PrivateTest → 测试集。
# 训练集做数据增强（随机水平翻转 + padding 随机裁剪 + 归一化）。
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / 'data' / 'datasets' / 'fer2013'

DEFAULT_DATA_CSV = DATA_DIR / 'icml_face_data.csv'

IMG_SIZE = 48

# 标签 id → 表情名（FER2013 官方顺序）
EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']
EMOTIONS_CN = ['生气', '厌恶', '恐惧', '开心', '伤心', '惊讶', '中性']


def read_fer2013_csv(path) -> tuple[pd.DataFrame, np.ndarray]:
    """读取 FER2013 CSV，返回 (df, images)。

    df 保留 emotion/Usage 等元信息；images 为 (N, 48, 48) uint8 数组。
    """
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]  # icml 表头带前导空格，去掉
    images = np.stack(
        [np.array(row.split(), dtype=np.uint8) for row in df['pixels']]
    ).reshape(-1, IMG_SIZE, IMG_SIZE)
    return df, images


def split_indices(total: int, val_ratio: float = 0.1, seed: int = 42) -> tuple[list[int], list[int]]:
    """把 0..total-1 划分为 (训练索引, 验证索引)，固定种子保证可复现。"""
    val_size = int(total * val_ratio)
    train_size = total - val_size
    idx = list(range(total))
    rng = np.random.RandomState(seed)
    rng.shuffle(idx)
    return idx[:train_size], idx[train_size:]


class FER2013Dataset(Dataset):
    """FER2013 表情识别数据集。

    Args:
        images: (N, 48, 48) uint8 灰度图数组。
        labels: (N,) 类别标签。
        indices: 取用样本的索引子集（None 表示全部）。
        transform: 图像变换（数据增强/归一化）。
    """

    def __init__(self, images, labels, indices=None, transform=None):
        if indices is not None:
            images, labels = images[indices], labels[indices]
        self.images = images
        self.labels = labels.astype(np.int64)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx):
        image = self.images[idx]  # (48, 48) uint8 灰度图
        if self.transform is not None:
            image = self.transform(image)  # ToTensor 归一化到 0-1 并补单通道
        else:
            image = torch.from_numpy(image).float().unsqueeze(0) / 255.0
        return image, torch.tensor(self.labels[idx], dtype=torch.long)


def build_transform(train: bool = False, pad_crop: int = 4) -> transforms.Compose:
    """构建图像变换。

    输入为 (1, 48, 48) 0-255 灰度张量：
      ToTensor 归一化到 0-1 → 训练集加随机裁剪/翻转 → Normalize 到 [-1, 1]。
    """
    ops = [transforms.ToTensor()]
    if train:
        if pad_crop > 0:
            ops.append(transforms.Pad(pad_crop, fill=0))
            ops.append(transforms.RandomCrop(IMG_SIZE))
        ops.append(transforms.RandomHorizontalFlip())
    ops.append(transforms.Normalize((0.5,), (0.5,)))
    return transforms.Compose(ops)


def make_fer_loader(
    images,
    labels,
    indices=None,
    batch_size: int = 128,
    shuffle: bool = False,
    num_workers: int = 0,
    train: bool = False,
    pad_crop: int = 4,
) -> DataLoader:
    """按 (图像, 标签) 数组创建 FER2013 DataLoader（train=True 时带数据增强）。"""
    dataset = FER2013Dataset(
        images,
        labels,
        indices=indices,
        transform=build_transform(train=train, pad_crop=pad_crop),
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
    )


def load_fer2013(data_csv=None):
    """读取 FER2013 并按 Usage 划分，返回六元组：
    (train_images, train_labels, val_images, val_labels, test_images, test_labels)

    - train/val：来自 Training 的随机 90%/10%（划分可复现）
    - test：PrivateTest（本地评分用）
    """
    df, images = read_fer2013_csv(data_csv or DEFAULT_DATA_CSV)
    train_mask = df['Usage'].to_numpy() == 'Training'
    test_mask = df['Usage'].to_numpy() == 'PrivateTest'

    train_images, train_labels = images[train_mask], df['emotion'].to_numpy()[train_mask]
    test_images, test_labels = images[test_mask], df['emotion'].to_numpy()[test_mask]

    train_idx, val_idx = split_indices(len(train_images), val_ratio=0.1, seed=42)
    val_images, val_labels = train_images[val_idx], train_labels[val_idx]
    train_images, train_labels = train_images[train_idx], train_labels[train_idx]
    return (train_images, train_labels, val_images, val_labels, test_images, test_labels)


def main():
    (train_images, train_labels,
     val_images, val_labels,
     test_images, test_labels) = load_fer2013()
    print(f'train: {train_images.shape}, val: {val_images.shape}, '
          f'test: {test_images.shape}')
    print(f'label range: {train_labels.min()}..{train_labels.max()}')
    print(f'labels: {dict(zip(EMOTIONS, range(len(EMOTIONS))))}')

    loader = make_fer_loader(
        train_images, train_labels, batch_size=4, train=True,
    )
    images, labels = next(iter(loader))
    print(f'batch images: {tuple(images.shape)}, labels: {labels.tolist()}')


if __name__ == '__main__':
    main()
