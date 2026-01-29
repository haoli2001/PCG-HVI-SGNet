# -*- coding: utf-8 -*-
"""
PCG-HVI-SGNet 训练脚本

使用方法:
    python train/train.py --config configs/train_lolv1.yaml

分阶段训练:
    # Phase 1: 主干预训练
    python train/train.py --config configs/train_lolv1.yaml --phase 1

    # Phase 2: 引入结构注入
    python train/train.py --config configs/train_lolv1.yaml --phase 2 --resume experiments/weights/phase1_best.pth

    # Phase 3: 完整方案
    python train/train.py --config configs/train_lolv1.yaml --phase 3 --resume experiments/weights/phase2_best.pth
"""

import os
import sys
import argparse
import yaml
import torch
import random
import numpy as np
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from models import PCG_HVI_SGNet
from data.dataset import build_dataloader
from losses import build_loss, get_default_loss_config
from train.trainer import Trainer
from utils.logger import setup_logger


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='PCG-HVI-SGNet 训练脚本')

    parser.add_argument('--config', type=str, default='configs/train_lolv1.yaml',
                        help='配置文件路径')
    parser.add_argument('--phase', type=int, default=1, choices=[1, 2, 3],
                        help='训练阶段')
    parser.add_argument('--resume', type=str, default=None,
                        help='恢复训练的检查点路径')
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子')
    parser.add_argument('--gpu', type=int, default=0,
                        help='GPU设备ID')

    return parser.parse_args()


def set_seed(seed: int):
    """设置随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_config(config_path: str) -> dict:
    """加载YAML配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def get_phase_config(config: dict, phase: int) -> dict:
    """
    根据训练阶段调整配置

    Args:
        config: 原始配置
        phase: 训练阶段

    Returns:
        调整后的配置
    """
    phase_config = config.copy()

    if phase == 1:
        # Phase 1: 主干预训练
        phase_config['train']['epochs'] = config.get('phase1', {}).get('epochs', 400)
        phase_config['train']['lr'] = config.get('phase1', {}).get('lr', 1e-4)
    elif phase == 2:
        # Phase 2: 引入结构注入
        phase_config['train']['epochs'] = config.get('phase2', {}).get('epochs', 200)
        phase_config['train']['lr'] = config.get('phase2', {}).get('lr', 5e-5)
    else:
        # Phase 3: 完整方案
        phase_config['train']['epochs'] = config.get('phase3', {}).get('epochs', 200)
        phase_config['train']['lr'] = config.get('phase3', {}).get('lr', 2e-5)

    return phase_config


def main():
    """主函数"""
    args = parse_args()

    # 设置随机种子
    set_seed(args.seed)

    # 设置GPU
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 加载配置
    if os.path.exists(args.config):
        config = load_config(args.config)
    else:
        # 使用默认配置
        config = get_default_config()

    # 根据阶段调整配置
    config = get_phase_config(config, args.phase)

    # 设置保存目录
    save_dir = Path(config.get('save_dir', 'experiments'))
    phase_dir = save_dir / f'phase{args.phase}'
    phase_dir.mkdir(parents=True, exist_ok=True)

    # 设置日志
    log_file = phase_dir / 'train.log'
    logger = setup_logger('PCG-HVI-SGNet', str(log_file))
    logger.info(f'训练配置: {config}')
    logger.info(f'训练阶段: Phase {args.phase}')

    # 构建数据加载器
    train_data_config = config.get('data', {})
    train_data_config['root'] = train_data_config.get('root', '/mnt/wsl/wsl-data/data/lol_dataset')
    train_loader = build_dataloader(train_data_config, 'train')

    val_data_config = train_data_config.copy()
    val_loader = build_dataloader(val_data_config, 'val')

    logger.info(f'训练集: {len(train_loader.dataset)} 张图像')
    logger.info(f'验证集: {len(val_loader.dataset)} 张图像')

    # 构建模型
    model_config = config.get('model', {})
    model = PCG_HVI_SGNet(training_phase=args.phase, **model_config)
    logger.info(f'模型参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M')

    # 构建损失函数
    loss_config = config.get('loss', get_default_loss_config())
    criterion = build_loss(loss_config)

    # 构建优化器
    train_config = config.get('train', {})
    lr = train_config.get('lr', 1e-4)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
        weight_decay=train_config.get('weight_decay', 1e-4)
    )

    # 构建学习率调度器
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=train_config.get('epochs', 400),
        eta_min=train_config.get('min_lr', 1e-6)
    )

    # 创建训练器
    trainer_config = {
        'use_amp': train_config.get('use_amp', True),
        'grad_clip': train_config.get('grad_clip', 0.01),
        'log_interval': train_config.get('log_interval', 50),
        'val_interval': train_config.get('val_interval', 1),
        'save_interval': train_config.get('save_interval', 10),
        'save_dir': str(phase_dir)
    }

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        config=trainer_config,
        device=device
    )

    # 恢复训练
    start_epoch = 0
    if args.resume:
        trainer.load(args.resume)
        start_epoch = trainer.current_epoch

    # 开始训练
    num_epochs = train_config.get('epochs', 400)
    trainer.train(num_epochs, start_epoch)


def get_default_config() -> dict:
    """获取默认配置"""
    return {
        'data': {
            'type': 'lol_v1',
            'root': '/mnt/wsl/wsl-data/data/lol_dataset',
            'crop_size': 256,
            'batch_size': 16,
            'num_workers': 12,
            'pin_memory': True
        },
        'model': {
            'channels': [36, 36, 72, 144],
            'heads': [1, 2, 4, 8],
            'use_norm': False,
            'plm_mode': 'fixed',
            'ciconv_invariant': 'W',
            'sgca_scales': [2, 3]
        },
        'loss': get_default_loss_config(),
        'train': {
            'epochs': 400,
            'lr': 1e-4,
            'min_lr': 1e-6,
            'weight_decay': 1e-4,
            'use_amp': True,
            'grad_clip': 0.01,
            'log_interval': 50,
            'val_interval': 1,
            'save_interval': 10
        },
        'phase1': {'epochs': 400, 'lr': 1e-4},
        'phase2': {'epochs': 200, 'lr': 5e-5},
        'phase3': {'epochs': 200, 'lr': 2e-5},
        'save_dir': 'experiments'
    }


if __name__ == '__main__':
    main()
