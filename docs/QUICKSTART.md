# 快速安装指南

本文档提供快速安装步骤，帮助你快速开始运行本项目。

## 一、环境要求

- Ubuntu 20.04 / WSL Ubuntu
- Python 3.8+
- CMake 3.16+
- 至少5GB可用磁盘空间

## 二、安装步骤

### 步骤1: 安装系统依赖

```bash
sudo apt update
sudo apt install -y python3.8 python3-pip python3-venv \
                     build-essential cmake git \
                     libopencv-dev
```

### 步骤2: 安装ONNX Runtime

```bash
# 创建安装目录
sudo mkdir -p /opt/onnxruntime
cd /opt/onnxruntime

# 下载并解压（以Linux CPU版本为例）
sudo wget https://github.com/microsoft/onnxruntime/releases/download/v1.15.0/onnxruntime-linux-x64-1.15.0.tgz
sudo tar -xzf onnxruntime-linux-x64-1.15.0.tgz
sudo mv onnxruntime-linux-x64-1.15.0/* .
sudo rm -rf onnxruntime-linux-x64-1.15.0 onnxruntime-linux-x64-1.15.0.tgz

# 配置库路径
echo 'export LD_LIBRARY_PATH=/opt/onnxruntime/lib:$LD_LIBRARY_PATH' >> ~/.bashrc
source ~/.bashrc
```

### 步骤3: 设置Python虚拟环境

```bash
cd pictest  # 进入项目目录
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 步骤4: 验证安装

```bash
# 验证Python环境
python3 -c "import torch; print('PyTorch:', torch.__version__)"
python3 -c "import onnx; print('ONNX:', onnx.__version__)"

# 验证C++环境
cmake --version
pkg-config --modversion opencv4
```

## 三、快速测试

```bash
# 1. 准备数据
python scripts/data_prepare.py

# 2. 训练模型（快速测试：5个epoch）
python scripts/train.py --epochs 5 --batch-size 16

# 3. 导出ONNX
python scripts/export_onnx.py --checkpoint checkpoints/best_model.pth

# 4. 编译C++程序
cd cpp_inference
./build.sh

# 5. 运行推理
cd build
./cat_classifier ../models/cat_classifier.onnx ../../data/processed/val/Persian/cat_1.jpg
```

## 四、常见问题

### 问题1: pip安装速度慢

```bash
# 使用国内镜像
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 问题2: CUDA out of memory

```bash
# 使用CPU训练或减小batch size
python scripts/train.py --batch-size 8
```

### 问题3: ONNX Runtime找不到

```bash
# 检查库路径
echo $LD_LIBRARY_PATH | grep onnxruntime

# 如果没有，手动设置
export LD_LIBRARY_PATH=/opt/onnxruntime/lib:$LD_LIBRARY_PATH
```

## 五、下一步

安装完成后，请阅读：

1. [学习指南](LEARNING_GUIDE.md) - 了解核心概念
2. [解决思路](SOLUTION.md) - 理解技术细节
3. [项目README](../README.md) - 查看完整使用说明

---

**需要帮助？** 请查看 [LEARNING_GUIDE.md](LEARNING_GUIDE.md) 的常见问题部分。
