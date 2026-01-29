# PCG-HVI-SGNet

PLM-CIConv门控结构引导的HVI双分支增强网络，用于低光图像增强任务。

## 网络架构

PCG-HVI-SGNet 采用双分支编解码器结构，分别处理HVI颜色空间的强度(I)分量和色度(HV)分量：

- **HVI变换**: RGB ↔ HVI 双向转换
- **PLM (Photometric Linearization Module)**: 光度线性化，消除ISP非线性影响
- **CIConv**: 颜色不变结构提取，获得与光照无关的边缘信息
- **Structure Pyramid**: 多尺度结构金字塔
- **Noise-Aware Gate**: 噪声感知门控，在极暗区域自动降低结构注入强度
- **SGCA (Structure-Guided Cross Attention)**: 结构引导交叉注意力

## 目录结构

```
PCG-HVI-SGNet/
├── configs/                    # 配置文件
├── data/                       # 数据加载
├── models/                     # 模型定义
│   └── components/            # 网络组件
├── losses/                     # 损失函数
├── train/                      # 训练相关
├── eval/                       # 评估相关
├── utils/                      # 工具函数
└── experiments/                # 实验输出
```

## 安装

```bash
# 创建conda环境
conda create -n pcg-hvi-sgnet python=3.9
conda activate pcg-hvi-sgnet

# 安装依赖
pip install -r requirements.txt
```

## 数据集

支持以下数据集：
- LOL-v1: `/mnt/wsl/wsl-data/data/lol_dataset`
- LOL-v2: `/mnt/wsl/wsl-data/data/LOL-v2`
- LSRW: `/mnt/d/GraduateDesign/LSRW_dataset`

## 训练

### 分阶段训练策略

PCG-HVI-SGNet 采用三阶段训练策略：

#### Phase 1: 主干预训练 (无结构注入)
```bash
python train/train.py --config configs/train_lolv1.yaml --phase 1
```
- SGCA关闭，仅训练编解码器主干
- Epochs: 400, LR: 1e-4

#### Phase 2: 引入结构注入 (无门控)
```bash
python train/train.py --config configs/train_lolv1.yaml --phase 2 --resume experiments/phase1/weights/best_model.pth
```
- 门控固定为1，验证CIConv结构先验的增益
- Epochs: 200, LR: 5e-5

#### Phase 3: 启用完整方案
```bash
python train/train.py --config configs/train_lolv1.yaml --phase 3 --resume experiments/phase2/weights/best_model.pth
```
- 训练噪声感知门控网络
- Epochs: 200, LR: 2e-5

## 评估

```bash
python eval/evaluate.py --checkpoint experiments/phase3/weights/best_model.pth --data_root /path/to/lol_dataset
```

## 损失函数

```
L = λ1·L_charb + λ2·(1-MS-SSIM) + λ3·L_perc + λ4·L_HVI + λ5·L_edge
```

| 损失项 | 权重 | 说明 |
|--------|------|------|
| Charbonnier | 1.0 | 主重建损失 |
| MS-SSIM | 0.5 | 结构相似性 |
| Perceptual | 0.01 | VGG感知损失 |
| HVI域 | 1.0 | I和HV分量的L1损失 |
| Edge | 50.0 | 边缘一致性 |

## RTX4090优化配置

```yaml
batch_size: 16
crop_size: 256  # 可增至384
use_amp: true   # 混合精度
num_workers: 12
pin_memory: true
grad_clip: 0.01
```

## 测试

```bash
python test_model.py
```

## 参考

- HVI-CIDNet: HVI颜色空间变换和网络结构
- CIConv: 颜色不变卷积
- RetinexFormer: 交叉注意力设计
