# -*- coding: utf-8 -*-
"""
数据增强模块

实现用于低光图像增强任务的数据增强策略。
"""

import torch
import torch.nn as nn
import numpy as np
import random
from typing import Tuple, Dict, Any, Optional
from PIL import Image
import torchvision.transforms.functional as TF


class PairedRandomCrop:
    """
    配对随机裁剪

    对低光和正常光图像执行相同位置的随机裁剪。

    Args:
        crop_size (int): 裁剪尺寸
    """

    def __init__(self, crop_size: int):
        self.crop_size = crop_size

    def __call__(self, low: Image.Image, high: Image.Image) -> Tuple[Image.Image, Image.Image]:
        """
        Args:
            low: 低光图像
            high: 正常光图像

        Returns:
            裁剪后的图像对
        """
        w, h = low.size
        if w < self.crop_size or h < self.crop_size:
            # 如果图像小于裁剪尺寸，先resize
            scale = max(self.crop_size / w, self.crop_size / h)
            new_w, new_h = int(w * scale) + 1, int(h * scale) + 1
            low = low.resize((new_w, new_h), Image.BILINEAR)
            high = high.resize((new_w, new_h), Image.BILINEAR)
            w, h = new_w, new_h

        left = random.randint(0, w - self.crop_size)
        top = random.randint(0, h - self.crop_size)

        low = TF.crop(low, top, left, self.crop_size, self.crop_size)
        high = TF.crop(high, top, left, self.crop_size, self.crop_size)

        return low, high


class PairedRandomHorizontalFlip:
    """
    配对随机水平翻转

    Args:
        p (float): 翻转概率
    """

    def __init__(self, p: float = 0.5):
        self.p = p

    def __call__(self, low: Image.Image, high: Image.Image) -> Tuple[Image.Image, Image.Image]:
        if random.random() < self.p:
            low = TF.hflip(low)
            high = TF.hflip(high)
        return low, high


class PairedRandomVerticalFlip:
    """
    配对随机垂直翻转

    Args:
        p (float): 翻转概率
    """

    def __init__(self, p: float = 0.5):
        self.p = p

    def __call__(self, low: Image.Image, high: Image.Image) -> Tuple[Image.Image, Image.Image]:
        if random.random() < self.p:
            low = TF.vflip(low)
            high = TF.vflip(high)
        return low, high


class PairedRandomRotation:
    """
    配对随机旋转

    只支持90度的倍数旋转。

    Args:
        angles (list): 可能的旋转角度列表
    """

    def __init__(self, angles: list = None):
        if angles is None:
            angles = [0, 90, 180, 270]
        self.angles = angles

    def __call__(self, low: Image.Image, high: Image.Image) -> Tuple[Image.Image, Image.Image]:
        angle = random.choice(self.angles)
        if angle != 0:
            low = TF.rotate(low, angle)
            high = TF.rotate(high, angle)
        return low, high


class PairedToTensor:
    """
    将PIL图像对转换为张量
    """

    def __call__(self, low: Image.Image, high: Image.Image) -> Tuple[torch.Tensor, torch.Tensor]:
        low = TF.to_tensor(low)
        high = TF.to_tensor(high)
        return low, high


class PairedNormalize:
    """
    配对归一化

    Args:
        mean (tuple): 均值
        std (tuple): 标准差
    """

    def __init__(self, mean: tuple = (0.5, 0.5, 0.5), std: tuple = (0.5, 0.5, 0.5)):
        self.mean = mean
        self.std = std

    def __call__(self, low: torch.Tensor, high: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        low = TF.normalize(low, self.mean, self.std)
        high = TF.normalize(high, self.mean, self.std)
        return low, high


class PairedColorJitter:
    """
    配对颜色抖动

    仅对低光图像应用轻微的颜色抖动。

    Args:
        brightness (float): 亮度抖动范围
        contrast (float): 对比度抖动范围
        saturation (float): 饱和度抖动范围
        hue (float): 色调抖动范围
    """

    def __init__(self, brightness: float = 0.1, contrast: float = 0.1,
                 saturation: float = 0.1, hue: float = 0.05):
        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation
        self.hue = hue

    def __call__(self, low: Image.Image, high: Image.Image) -> Tuple[Image.Image, Image.Image]:
        # 随机决定是否应用
        if random.random() < 0.5:
            # 生成随机参数
            brightness_factor = random.uniform(1 - self.brightness, 1 + self.brightness)
            contrast_factor = random.uniform(1 - self.contrast, 1 + self.contrast)
            saturation_factor = random.uniform(1 - self.saturation, 1 + self.saturation)
            hue_factor = random.uniform(-self.hue, self.hue)

            low = TF.adjust_brightness(low, brightness_factor)
            low = TF.adjust_contrast(low, contrast_factor)
            low = TF.adjust_saturation(low, saturation_factor)
            low = TF.adjust_hue(low, hue_factor)

        return low, high


class Compose:
    """
    组合多个变换

    Args:
        transforms: 变换列表
    """

    def __init__(self, transforms: list):
        self.transforms = transforms

    def __call__(self, low: Image.Image, high: Image.Image) -> Tuple[Any, Any]:
        for t in self.transforms:
            low, high = t(low, high)
        return low, high


def get_train_transforms(crop_size: int = 256, use_flip: bool = True,
                         use_rotation: bool = True, use_color_jitter: bool = False) -> Compose:
    """
    获取训练时的数据增强

    Args:
        crop_size: 裁剪尺寸
        use_flip: 是否使用翻转
        use_rotation: 是否使用旋转
        use_color_jitter: 是否使用颜色抖动

    Returns:
        组合变换
    """
    transforms = [PairedRandomCrop(crop_size)]

    if use_flip:
        transforms.append(PairedRandomHorizontalFlip(p=0.5))
        transforms.append(PairedRandomVerticalFlip(p=0.5))

    if use_rotation:
        transforms.append(PairedRandomRotation())

    if use_color_jitter:
        transforms.append(PairedColorJitter())

    transforms.append(PairedToTensor())

    return Compose(transforms)


def get_val_transforms() -> Compose:
    """
    获取验证时的变换

    只进行Tensor转换，不做任何增强。

    Returns:
        组合变换
    """
    return Compose([PairedToTensor()])
