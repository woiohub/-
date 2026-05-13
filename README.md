# 猫种类分类 - 端侧部署项目

一个完整的深度学习模型端侧部署示例项目，从数据准备到训练，再到ONNX导出和C++边缘推理。

## 项目概述

本项目实现了一个猫种类分类系统，包含完整的端到端流程：
- 使用公开数据集训练猫种类分类器（约10种猫）
- PyTorch模型训练与验证
- 导出为ONNX格式
- 使用ONNX Runtime在C++环境中进行推理

## 项目结构

```
pictest/
├── README.md                  # 项目说明文档
├── requirements.txt           # Python依赖
├── docs/                      # 文档目录
│   ├── LEARNING_GUIDE.md     # 学习指南
│   └── SOLUTION.md           # 解决思路
├── scripts/                   # Python脚本
│   ├── data_prepare.py       # 数据准备与下载
│   ├── train.py              # PyTorch模型训练
│   └── export_onnx.py        # ONNX模型导出
├── cpp_inference/            # C++推理工程
│   ├── CMakeLists.txt        # CMake构建配置
│   ├── include/              # 头文件
│   ├── src/                  # 源文件
│   └── models/               # 存放ONNX模型
└── data/                     # 数据目录（运行时创建）
    ├── raw/                  # 原始数据
    └── processed/            # 处理后的数据
```

## 环境要求

### Python环境
- Python 3.8+
- PyTorch 2.0+
- ONNX 1.14+
- ONNX Runtime 1.15+

### C++环境（WSL Ubuntu 20.04）
- GCC/G++ 9.0+
- CMake 3.16+
- ONNX Runtime C++ Library

## 快速开始

### 1. 环境配置

```bash
# 创建Python虚拟环境
python3 -m venv venv
source venv/bin/activate

# 安装Python依赖
pip install -r requirements.txt
```

### 2. 数据准备

```bash
# 下载数据集并划分训练/验证集
python scripts/data_prepare.py
```

### 3. 模型训练

```bash
# 训练PyTorch模型
python scripts/train.py --epochs 30 --batch-size 32
```

### 4. 导出ONNX模型

```bash
# 导出训练好的模型为ONNX格式
python scripts/export_onnx.py --checkpoint checkpoints/best_model.pth
```

### 5. C++推理

```bash
# 编译C++推理程序
cd cpp_inference
mkdir build && cd build
cmake ..
make

# 运行推理（在build目录下）
./cat_classifier ../models/cat_classifier.onnx /path/to/cat/image.jpg
```

## 详细文档

| 文档 | 说明 | 适合人群 |
|------|------|----------|
| [快速安装指南](docs/QUICKSTART.md) | 快速环境配置和测试 | 想快速上手的人 |
| [学习指南](docs/LEARNING_GUIDE.md) | 核心概念讲解和常见问题 | AI部署初学者 |
| [解决思路](docs/SOLUTION.md) | 技术选型和架构设计 | 想深入了解的人 |

## 项目特色

✨ **完整的端到端流程** - 从数据准备到C++推理，一步到位

📚 **详细的代码注释** - 每个关键步骤都有详细说明

🎓 **适合学习** - 包含完整的学习指南和原理讲解

⚡ **高性能推理** - 使用ONNX Runtime + C++，推理速度快

🔧 **易于扩展** - 模块化设计，方便修改和扩展

## 训练参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--epochs` | 30 | 训练轮数 |
| `--batch-size` | 32 | 批次大小 |
| `--lr` | 0.001 | 学习率 |
| `--num-classes` | 10 | 猫种类数量 |
| `--data-dir` | ./data | 数据目录 |

## 推理示例

```bash
# 进入构建目录
cd cpp_inference/build

# 推理单张图片
./cat_classifier ../models/cat_classifier.onnx /path/to/cat/image.jpg

# 输出示例：
# ========================================
#   分类结果
# ========================================
#
# 图像: /path/to/cat/image.jpg
#
# Top-5 预测:
#
# 排名  类别                 置信度
# ----------------------------------------
# 1     Persian             85.3200%
# 2     Maine_Coon           8.2100%
# 3     Siamese              3.1500%
# 4     Bengal              1.9800%
# 5     Sphynx              0.8900%
#
# ========================================
```

## 快速测试（5分钟体验）

```bash
# 1. 克隆/进入项目
cd pictest

# 2. 安装依赖
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 3. 快速训练（5个epoch，约2-5分钟）
python scripts/train.py --epochs 5 --batch-size 16

# 4. 导出ONNX
python scripts/export_onnx.py --checkpoint checkpoints/best_model.pth

# 5. 编译并测试
cd cpp_inference && ./build.sh
cd build
./cat_classifier ../models/cat_classifier.onnx ../../data/processed/val/Persian/*.jpg | head -20
```

## 技术栈

- **深度学习框架**: PyTorch 2.0+
- **模型架构**: MobileNetV2（轻量级，适合边缘部署）
- **推理引擎**: ONNX Runtime
- **编程语言**: Python（训练）, C++（推理）

## 注意事项

1. 首次运行数据准备脚本会下载约500MB的数据集
2. 训练过程建议使用GPU加速（约需30分钟）
3. CPU训练约需2-3小时
4. ONNX Runtime C++库需要手动安装，详见学习指南

## 许可证

MIT License
