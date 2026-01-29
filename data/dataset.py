# -*- coding: utf-8 -*-
"""
数据集模块

实现LOL和LOL-v2数据集的加载。
"""

import os
from pathlib import Path
from typing import Tuple, Optional, Dict, Callable, List
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader

from .transforms import get_train_transforms, get_val_transforms


class LOLDataset(Dataset):
    """
    LOL-v1数据集

    目录结构:
    - our485/
        - low/
        - high/
    - eval15/
        - low/
        - high/

    Args:
        root (str): 数据集根目录
        split (str): 数据集划分，'train' 或 'val'
        transform: 数据变换
    """

    def __init__(self, root: str, split: str = 'train',
                 transform: Optional[Callable] = None):
        super(LOLDataset, self).__init__()

        self.root = Path(root)
        self.split = split
        self.transform = transform

        # 确定子目录
        if split == 'train':
            self.low_dir = self.root / 'our485' / 'low'
            self.high_dir = self.root / 'our485' / 'high'
        else:
            self.low_dir = self.root / 'eval15' / 'low'
            self.high_dir = self.root / 'eval15' / 'high'

        # 获取图像列表
        self.image_names = self._get_image_names()

        print(f"加载LOL-v1 {split}集: {len(self.image_names)} 张图像")

    def _get_image_names(self) -> List[str]:
        """获取图像文件名列表"""
        low_images = set(os.listdir(self.low_dir))
        high_images = set(os.listdir(self.high_dir))

        # 找到配对的图像
        common = low_images.intersection(high_images)
        return sorted(list(common))

    def __len__(self) -> int:
        return len(self.image_names)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        获取一对图像

        Returns:
            包含 'low', 'high', 'name' 的字典
        """
        name = self.image_names[idx]

        low_path = self.low_dir / name
        high_path = self.high_dir / name

        low = Image.open(low_path).convert('RGB')
        high = Image.open(high_path).convert('RGB')

        if self.transform:
            low, high = self.transform(low, high)

        return {
            'low': low,
            'high': high,
            'name': name
        }


class LOLv2Dataset(Dataset):
    """
    LOL-v2数据集

    支持Real和Synthetic两个子集。

    目录结构:
    - Real_captured/
        - Train/
            - Low/
            - Normal/
        - Test/
            - Low/
            - Normal/
    - Synthetic/
        - Train/
            - Low/
            - Normal/
        - Test/
            - Low/
            - Normal/

    Args:
        root (str): 数据集根目录
        split (str): 数据集划分，'train' 或 'val'
        subset (str): 子集类型，'real', 'synthetic' 或 'both'
        transform: 数据变换
    """

    def __init__(self, root: str, split: str = 'train',
                 subset: str = 'both', transform: Optional[Callable] = None):
        super(LOLv2Dataset, self).__init__()

        self.root = Path(root)
        self.split = split
        self.subset = subset
        self.transform = transform

        self.image_pairs = self._get_image_pairs()

        print(f"加载LOL-v2 {split}集 ({subset}): {len(self.image_pairs)} 张图像")

    def _get_image_pairs(self) -> List[Tuple[Path, Path]]:
        """获取所有图像对的路径"""
        pairs = []
        split_dir = 'Train' if self.split == 'train' else 'Test'

        subsets = []
        if self.subset in ['real', 'both']:
            subsets.append('Real_captured')
        if self.subset in ['synthetic', 'both']:
            subsets.append('Synthetic')

        for subset_name in subsets:
            low_dir = self.root / subset_name / split_dir / 'Low'
            high_dir = self.root / subset_name / split_dir / 'Normal'

            if not low_dir.exists() or not high_dir.exists():
                continue

            # 获取低光图像列表
            for low_img in sorted(low_dir.iterdir()):
                if low_img.suffix.lower() not in ['.png', '.jpg', '.jpeg']:
                    continue

                # 尝试找到对应的高光图像
                high_img = high_dir / low_img.name
                if high_img.exists():
                    pairs.append((low_img, high_img))
                else:
                    # 尝试不同的命名方式
                    stem = low_img.stem
                    candidates = [stem]
                    if stem.lower().startswith('low'):
                        candidates.append('normal' + stem[3:])
                        candidates.append('Normal' + stem[3:])
                    for cand in candidates:
                        for ext in ['.png', '.jpg', '.jpeg']:
                            high_img = high_dir / (cand + ext)
                            if high_img.exists():
                                pairs.append((low_img, high_img))
                                break
                        else:
                            continue
                        break

        return pairs

    def __len__(self) -> int:
        return len(self.image_pairs)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        获取一对图像
        """
        low_path, high_path = self.image_pairs[idx]

        low = Image.open(low_path).convert('RGB')
        high = Image.open(high_path).convert('RGB')

        if self.transform:
            low, high = self.transform(low, high)

        return {
            'low': low,
            'high': high,
            'name': low_path.name
        }


class LSRWDataset(Dataset):
    """
    LSRW数据集

    Args:
        root (str): 数据集根目录
        split (str): 数据集划分
        transform: 数据变换
    """

    def __init__(self, root: str, split: str = 'train',
                 transform: Optional[Callable] = None):
        super(LSRWDataset, self).__init__()

        self.root = Path(root)
        self.split = split
        self.transform = transform

        # LSRW数据集结构可能不同，需要根据实际情况调整
        self.image_pairs = self._get_image_pairs()

        print(f"加载LSRW {split}集: {len(self.image_pairs)} 张图像")

    def _get_image_pairs(self) -> List[Tuple[Path, Path]]:
        """获取图像对"""
        pairs = []

        # 尝试不同的目录结构
        possible_structures = [
            ('low', 'high'),
            ('Low', 'High'),
            ('input', 'GT'),
            ('input', 'target')
        ]

        for low_name, high_name in possible_structures:
            low_dir = self.root / low_name
            high_dir = self.root / high_name

            if low_dir.exists() and high_dir.exists():
                for low_img in sorted(low_dir.iterdir()):
                    if low_img.suffix.lower() not in ['.png', '.jpg', '.jpeg']:
                        continue
                    high_img = high_dir / low_img.name
                    if high_img.exists():
                        pairs.append((low_img, high_img))
                break

        return pairs

    def __len__(self) -> int:
        return len(self.image_pairs)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        low_path, high_path = self.image_pairs[idx]

        low = Image.open(low_path).convert('RGB')
        high = Image.open(high_path).convert('RGB')

        if self.transform:
            low, high = self.transform(low, high)

        return {
            'low': low,
            'high': high,
            'name': low_path.name
        }


def build_dataloader(config: Dict, split: str = 'train') -> DataLoader:
    """
    根据配置构建数据加载器

    Args:
        config: 数据配置字典
        split: 数据划分

    Returns:
        DataLoader实例
    """
    dataset_type = config.get('type', 'lol_v1')
    root = config.get('root', '')

    # 构建变换
    if split == 'train':
        transform = get_train_transforms(
            crop_size=config.get('crop_size', 256),
            use_flip=config.get('use_flip', True),
            use_rotation=config.get('use_rotation', True)
        )
    else:
        transform = get_val_transforms()

    # 构建数据集
    if dataset_type == 'lol_v1':
        dataset = LOLDataset(root, split, transform)
    elif dataset_type == 'lol_v2':
        dataset = LOLv2Dataset(
            root, split,
            subset=config.get('subset', 'both'),
            transform=transform
        )
    elif dataset_type == 'lsrw':
        dataset = LSRWDataset(root, split, transform)
    else:
        raise ValueError(f"未知的数据集类型: {dataset_type}")

    # 构建DataLoader
    loader = DataLoader(
        dataset,
        batch_size=config.get('batch_size', 8) if split == 'train' else 1,
        shuffle=(split == 'train'),
        num_workers=config.get('num_workers', 8),
        pin_memory=config.get('pin_memory', True),
        drop_last=(split == 'train')
    )

    return loader
