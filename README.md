# OB-MoC 模型与学习资料

整理 OB-MoC 模型代码、深度学习入门资料，以及气象与海洋预测方向的论文链接。

| 内容 | 入口 |
| --- | --- |
| OB-MoC 模型代码 | [model/](model/) |
| 深度学习学习资料与学习顺序 | [深度学习学习资料](docs/deep-learning.md) |
| 气象、海洋和海气耦合论文（2024—2026，15 篇） | [论文链接](docs/papers-2024-2026.md) |

## 模型代码

`model/` 包含主模型及其直接、间接依赖的 13 个 Python 文件，按现有工程的导入关系提取，文件内容保持原样。

| 模块 | 文件 |
| --- | --- |
| 模型入口与扩散接口 | `gencast_ob_moc.py`、`gencast_pytorch.py` |
| 开放边界去噪器与基础去噪器 | `denoiser_ob_moc.py`、`denoiser_pytorch.py` |
| 边界上下文路由与吸收算子 | `boundary_context_router.py`、`boundary_absorption_operator.py` |
| 图网络、Transformer 与 MLP | `deep_typed_graph_net_pytorch.py`、`sparse_transformer_pytorch.py`、`mlp_pytorch.py` |
| 网格连接、球面网格与垂向编码 | `grid_mesh_connectivity_pytorch.py`、`icosahedral_mesh_pytorch.py`、`columnar_physics_encoder.py` |
| Python 包入口 | `__init__.py` |

本仓库仅提供模型部分。训练脚本、数据处理、数据集、模型权重、日志和实验产物未收录。

使用 Python 3.10 或更新版本，并安装 PyTorch 和 NumPy。在仓库根目录可以导入模型：

```bash
pip install torch numpy
```

```python
from model import OpenBoundaryMoCGenCast, OpenBoundaryRouterConfig
from model.denoiser_pytorch import DenoiserArchitectureConfig, NoiseEncoderConfig
```

## 从哪里开始学

先跟着[小土堆 PyTorch 入门教程](https://www.bilibili.com/video/BV1hE411t7RN/)完成环境配置，跑通数据加载、模型构建、训练和测试流程；再补机器学习与计算机视觉基础，进入经典论文阅读。具体资料见[学习清单](docs/deep-learning.md)。

## 文献范围

论文按气象、海洋、海气耦合各整理 5 篇，重点关注 AI 预测与模拟。正式发表信息和预印本状态分别标注，保留原始来源与公开 PDF 链接。
