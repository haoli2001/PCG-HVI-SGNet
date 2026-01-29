# -*- coding: utf-8 -*-
"""
损失函数构建器

提供统一的损失函数构建接口，支持组合多个损失。
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional

from .charbonnier_loss import CharbonnierLoss
from .ms_ssim_loss import MS_SSIM_Loss, SSIM_Loss
from .perceptual_loss import PerceptualLoss
from .hvi_loss import HVILoss, HVICharbonnierLoss
from .edge_loss import EdgeLoss, SobelEdgeLoss


class CombinedLoss(nn.Module):
    """
    组合损失函数

    将多个损失函数按权重组合。

    Args:
        losses (Dict[str, nn.Module]): 损失函数字典
        weights (Dict[str, float]): 各损失的权重
    """

    def __init__(self, losses: Dict[str, nn.Module], weights: Dict[str, float]):
        super(CombinedLoss, self).__init__()

        self.losses = nn.ModuleDict(losses)
        self.weights = weights

        # 验证权重与损失对应
        for name in losses:
            if name not in weights:
                raise ValueError(f"缺少损失 '{name}' 的权重")

    def forward(self, pred: torch.Tensor, target: torch.Tensor,
                pred_hvi: Optional[torch.Tensor] = None,
                target_hvi: Optional[torch.Tensor] = None,
                edge_weight: Optional[torch.Tensor] = None,
                return_dict: bool = False) -> torch.Tensor:
        """
        前向传播

        Args:
            pred: 预测RGB图像
            target: 目标RGB图像
            pred_hvi: 预测HVI图像 (可选，用于HVI损失)
            target_hvi: 目标HVI图像 (可选，用于HVI损失)
            return_dict: 是否返回各损失的详细字典

        Returns:
            总损失值，如果 return_dict=True，还返回各损失字典
        """
        total_loss = 0
        loss_dict = {}

        for name, loss_fn in self.losses.items():
            weight = self.weights[name]

            if weight <= 0:
                continue

            if 'hvi' in name.lower():
                if pred_hvi is not None and target_hvi is not None:
                    loss_val = loss_fn(pred_hvi, target_hvi)
                else:
                    continue
            elif name.lower() == 'edge' and edge_weight is not None:
                loss_val = loss_fn(pred, target, weight=edge_weight)
            else:
                loss_val = loss_fn(pred, target)

            weighted_loss = weight * loss_val
            total_loss += weighted_loss
            loss_dict[name] = loss_val.item()

        if return_dict:
            loss_dict['total'] = total_loss.item()
            return total_loss, loss_dict

        return total_loss


def build_loss(config: Dict) -> nn.Module:
    """
    根据配置构建损失函数

    Args:
        config: 损失配置字典，格式如下:
            {
                'charbonnier': {'weight': 1.0, 'eps': 1e-6},
                'ms_ssim': {'weight': 0.5},
                'perceptual': {'weight': 0.01, 'layer_weights': {...}},
                'hvi': {'weight': 1.0, 'i_weight': 1.0, 'hv_weight': 1.0},
                'edge': {'weight': 50.0}
            }

    Returns:
        组合损失函数
    """
    losses = {}
    weights = {}

    # Charbonnier损失
    if 'charbonnier' in config:
        cfg = config['charbonnier']
        losses['charbonnier'] = CharbonnierLoss(
            eps=cfg.get('eps', 1e-6),
            loss_weight=1.0  # 权重在CombinedLoss中处理
        )
        weights['charbonnier'] = cfg.get('weight', 1.0)

    # MS-SSIM损失
    if 'ms_ssim' in config:
        cfg = config['ms_ssim']
        losses['ms_ssim'] = MS_SSIM_Loss(
            window_size=cfg.get('window_size', 11),
            loss_weight=1.0
        )
        weights['ms_ssim'] = cfg.get('weight', 0.5)

    # SSIM损失 (替代MS-SSIM)
    if 'ssim' in config:
        cfg = config['ssim']
        losses['ssim'] = SSIM_Loss(
            window_size=cfg.get('window_size', 11),
            loss_weight=1.0
        )
        weights['ssim'] = cfg.get('weight', 0.5)

    # 感知损失
    if 'perceptual' in config:
        cfg = config['perceptual']
        losses['perceptual'] = PerceptualLoss(
            layer_weights=cfg.get('layer_weights', None),
            use_input_norm=cfg.get('use_input_norm', True),
            range_norm=cfg.get('range_norm', False),
            perceptual_weight=1.0,
            style_weight=cfg.get('style_weight', 0.0),
            criterion=cfg.get('criterion', 'l1')
        )
        weights['perceptual'] = cfg.get('weight', 0.01)

    # HVI域损失
    if 'hvi' in config:
        cfg = config['hvi']
        losses['hvi'] = HVILoss(
            i_weight=cfg.get('i_weight', 1.0),
            hv_weight=cfg.get('hv_weight', 1.0),
            loss_weight=1.0
        )
        weights['hvi'] = cfg.get('weight', 1.0)

    # 边缘损失
    if 'edge' in config:
        cfg = config['edge']
        loss_type = cfg.get('type', 'laplacian')
        if loss_type == 'laplacian':
            losses['edge'] = EdgeLoss(loss_weight=1.0)
        else:
            losses['edge'] = SobelEdgeLoss(loss_weight=1.0)
        weights['edge'] = cfg.get('weight', 50.0)

    return CombinedLoss(losses, weights)


def get_default_loss_config() -> Dict:
    """
    获取默认损失配置

    Returns:
        默认损失配置字典
    """
    return {
        'charbonnier': {
            'weight': 1.0,
            'eps': 1e-6
        },
        'ms_ssim': {
            'weight': 0.5,
            'window_size': 11
        },
        'perceptual': {
            'weight': 0.01,
            'layer_weights': {
                'relu3_4': 1.0,
                'relu4_4': 1.0,
                'relu5_4': 1.0
            }
        },
        'hvi': {
            'weight': 1.0,
            'i_weight': 1.0,
            'hv_weight': 1.0
        },
        'edge': {
            'weight': 50.0,
            'type': 'laplacian'
        }
    }
