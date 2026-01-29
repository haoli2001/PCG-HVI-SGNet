# -*- coding: utf-8 -*-
"""
模型测试脚本

验证模型结构和前向传播是否正常。
"""

import torch
import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from models import PCG_HVI_SGNet
from models.pcg_hvi_sgnet import PCG_HVI_SGNet_Lite


def test_model_forward():
    """测试模型前向传播"""
    print("=" * 60)
    print("测试 PCG-HVI-SGNet 模型")
    print("=" * 60)

    # 创建模型
    model = PCG_HVI_SGNet(training_phase=1)
    print(f"\n模型创建成功!")
    print(f"参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    print(f"可训练参数量: {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.2f}M")

    # 测试Phase 1 (无结构注入)
    print("\n--- Phase 1 测试 (无结构注入) ---")
    model.set_training_phase(1)
    x = torch.randn(2, 3, 256, 256)
    with torch.no_grad():
        output = model(x, return_intermediate=True)

    print(f"输入形状: {x.shape}")
    print(f"输出RGB形状: {output['rgb'].shape}")
    print(f"输入HVI形状: {output['input_hvi'].shape}")
    assert output['rgb'].shape == x.shape, "输出形状不匹配!"
    print("Phase 1 测试通过 ✓")

    # 测试Phase 2 (结构注入，门控=1)
    print("\n--- Phase 2 测试 (结构注入，门控=1) ---")
    model.set_training_phase(2)
    with torch.no_grad():
        output = model(x, return_intermediate=True)

    print(f"输出RGB形状: {output['rgb'].shape}")
    if 'structure' in output:
        print(f"结构图形状: {output['structure'].shape}")
    assert output['rgb'].shape == x.shape, "输出形状不匹配!"
    print("Phase 2 测试通过 ✓")

    # 测试Phase 3 (完整方案)
    print("\n--- Phase 3 测试 (完整方案) ---")
    model.set_training_phase(3)
    with torch.no_grad():
        output = model(x, return_intermediate=True)

    print(f"输出RGB形状: {output['rgb'].shape}")
    if 'gates' in output:
        print(f"门控权重数量: {len(output['gates'])}")
        for i, g in enumerate(output['gates']):
            print(f"  Scale {i} 门控形状: {g.shape}")
    assert output['rgb'].shape == x.shape, "输出形状不匹配!"
    print("Phase 3 测试通过 ✓")

    # 测试轻量级版本
    print("\n--- 轻量级版本测试 ---")
    model_lite = PCG_HVI_SGNet_Lite(training_phase=3)
    print(f"轻量级模型参数量: {sum(p.numel() for p in model_lite.parameters()) / 1e6:.2f}M")

    with torch.no_grad():
        output_lite = model_lite(x)
    print(f"输出RGB形状: {output_lite['rgb'].shape}")
    assert output_lite['rgb'].shape == x.shape, "输出形状不匹配!"
    print("轻量级版本测试通过 ✓")

    print("\n" + "=" * 60)
    print("所有测试通过!")
    print("=" * 60)


def test_model_backward():
    """测试模型反向传播"""
    print("\n" + "=" * 60)
    print("测试模型反向传播")
    print("=" * 60)

    model = PCG_HVI_SGNet(training_phase=3)
    model.train()

    x = torch.randn(2, 3, 128, 128, requires_grad=True)
    target = torch.randn(2, 3, 128, 128)

    output = model(x)
    pred = output['rgb']

    # 计算简单的L1损失
    loss = torch.abs(pred - target).mean()
    print(f"损失值: {loss.item():.4f}")

    # 反向传播
    loss.backward()

    # 检查梯度
    grad_count = 0
    for name, param in model.named_parameters():
        if param.grad is not None:
            grad_count += 1
            if grad_count <= 3:
                print(f"参数 {name}: 梯度范数 = {param.grad.norm().item():.6f}")

    print(f"共有 {grad_count} 个参数有梯度")
    print("反向传播测试通过 ✓")


def test_cuda():
    """测试CUDA运行"""
    if not torch.cuda.is_available():
        print("\nCUDA不可用，跳过GPU测试")
        return

    print("\n" + "=" * 60)
    print("测试CUDA运行")
    print("=" * 60)

    device = torch.device('cuda')
    model = PCG_HVI_SGNet(training_phase=3).to(device)

    x = torch.randn(2, 3, 256, 256).to(device)

    # 预热
    with torch.no_grad():
        for _ in range(3):
            _ = model(x)

    # 测试推理时间
    import time
    torch.cuda.synchronize()
    start = time.time()

    with torch.no_grad():
        for _ in range(10):
            _ = model(x)

    torch.cuda.synchronize()
    elapsed = (time.time() - start) / 10

    print(f"平均推理时间: {elapsed * 1000:.2f}ms (batch_size=2, 256x256)")
    print(f"GPU内存使用: {torch.cuda.max_memory_allocated() / 1e9:.2f}GB")
    print("CUDA测试通过 ✓")


if __name__ == '__main__':
    test_model_forward()
    test_model_backward()
    test_cuda()
