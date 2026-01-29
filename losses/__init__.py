# -*- coding: utf-8 -*-
"""
损失函数模块
"""

from .charbonnier_loss import CharbonnierLoss
from .ms_ssim_loss import MS_SSIM_Loss, SSIM_Loss
from .perceptual_loss import PerceptualLoss, VGGFeatureExtractor
from .hvi_loss import HVILoss
from .edge_loss import EdgeLoss
from .loss_builder import build_loss, get_default_loss_config, CombinedLoss

__all__ = [
    'CharbonnierLoss',
    'MS_SSIM_Loss',
    'SSIM_Loss',
    'PerceptualLoss',
    'VGGFeatureExtractor',
    'HVILoss',
    'EdgeLoss',
    'build_loss',
    'get_default_loss_config',
    'CombinedLoss'
]
