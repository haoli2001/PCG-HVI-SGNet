# -*- coding: utf-8 -*-
"""
检查点工具模块
"""

import os
import torch
from pathlib import Path
from typing import Dict, Any, Optional


def save_checkpoint(state: Dict[str, Any], save_path: str,
                    is_best: bool = False, max_keep: int = 5):
    """
    保存检查点

    Args:
        state: 要保存的状态字典，通常包含:
            - epoch: 当前epoch
            - model_state_dict: 模型权重
            - optimizer_state_dict: 优化器状态
            - scheduler_state_dict: 学习率调度器状态 (可选)
            - best_metric: 最佳指标值 (可选)
        save_path: 保存路径
        is_best: 是否为最佳模型
        max_keep: 最多保留的检查点数量
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    # 保存检查点
    torch.save(state, save_path)

    # 如果是最佳模型，额外保存一份
    if is_best:
        best_path = save_path.parent / 'best_model.pth'
        torch.save(state, best_path)

    # 清理旧的检查点
    _cleanup_checkpoints(save_path.parent, max_keep)


def load_checkpoint(load_path: str, model: torch.nn.Module,
                    optimizer: Optional[torch.optim.Optimizer] = None,
                    scheduler: Optional[Any] = None,
                    strict: bool = True) -> Dict[str, Any]:
    """
    加载检查点

    Args:
        load_path: 检查点路径
        model: 模型实例
        optimizer: 优化器实例 (可选)
        scheduler: 学习率调度器实例 (可选)
        strict: 是否严格匹配模型权重

    Returns:
        检查点中的其他信息 (epoch, best_metric等)
    """
    if not os.path.exists(load_path):
        raise FileNotFoundError(f"检查点不存在: {load_path}")

    checkpoint = torch.load(load_path, map_location='cpu')

    # 加载模型权重
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'], strict=strict)
    elif 'state_dict' in checkpoint:
        model.load_state_dict(checkpoint['state_dict'], strict=strict)
    else:
        model.load_state_dict(checkpoint, strict=strict)

    # 加载优化器状态
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    # 加载调度器状态
    if scheduler is not None and 'scheduler_state_dict' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

    # 返回其他信息
    info = {
        'epoch': checkpoint.get('epoch', 0),
        'best_metric': checkpoint.get('best_metric', 0),
    }

    return info


def _cleanup_checkpoints(checkpoint_dir: Path, max_keep: int):
    """
    清理旧的检查点，只保留最新的 max_keep 个

    Args:
        checkpoint_dir: 检查点目录
        max_keep: 最多保留的数量
    """
    # 获取所有epoch检查点
    checkpoints = list(checkpoint_dir.glob('epoch_*.pth'))

    if len(checkpoints) <= max_keep:
        return

    # 按修改时间排序
    checkpoints.sort(key=lambda x: x.stat().st_mtime)

    # 删除最旧的
    for ckpt in checkpoints[:-max_keep]:
        ckpt.unlink()


def load_pretrained(model: torch.nn.Module, pretrained_path: str,
                    prefix: str = '', strict: bool = False):
    """
    加载预训练权重

    支持部分加载，适用于迁移学习场景。

    Args:
        model: 模型实例
        pretrained_path: 预训练权重路径
        prefix: 权重键名前缀 (用于去除)
        strict: 是否严格匹配
    """
    pretrained = torch.load(pretrained_path, map_location='cpu')

    if 'model_state_dict' in pretrained:
        pretrained = pretrained['model_state_dict']
    elif 'state_dict' in pretrained:
        pretrained = pretrained['state_dict']

    # 去除前缀
    if prefix:
        pretrained = {k.replace(prefix, ''): v for k, v in pretrained.items()}

    # 获取模型当前的权重
    model_dict = model.state_dict()

    # 过滤不匹配的权重
    pretrained_filtered = {}
    for k, v in pretrained.items():
        if k in model_dict:
            if v.shape == model_dict[k].shape:
                pretrained_filtered[k] = v
            else:
                print(f"跳过形状不匹配的权重: {k} "
                      f"(预训练: {v.shape}, 模型: {model_dict[k].shape})")
        elif not strict:
            print(f"跳过不存在的权重: {k}")

    # 更新模型权重
    model_dict.update(pretrained_filtered)
    model.load_state_dict(model_dict, strict=False)

    print(f"加载了 {len(pretrained_filtered)}/{len(pretrained)} 个预训练权重")
