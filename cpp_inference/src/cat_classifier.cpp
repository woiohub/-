/**
 * @file cat_classifier.cpp
 * @brief 猫种类分类器 - 实现文件
 *
 * 详细实现说明：
 * - ONNX模型加载与初始化
 * - 图像预处理（OpenCV）
 * - ONNX Runtime推理
 * - 后处理与Top-K结果提取
 *
 * @author AI助手
 * @date 2026-05-13
 */

#include "cat_classifier.h"
#include <iostream>
#include <fstream>
#include <algorithm>
#include <numeric>

// JSON解析（简单实现，用于读取标签文件）
// 注意：生产环境建议使用nlohmann/json等库
#include <sstream>

/**
 * @brief 简单的JSON解析器（用于读取标签数组）
 *
 * 从JSON文件提取字符串数组，如: {"classes": ["Persian", "Siamese", ...]}
 */
class SimpleJSONParser {
public:
    static std::vector<std::string> extractArray(const std::string& json_path) {
        std::vector<std::string> result;
        std::ifstream file(json_path);
        if (!file.is_open()) {
            throw std::runtime_error("Cannot open label file: " + json_path);
        }

        std::string line;
        bool in_array = false;

        while (std::getline(file, line)) {
            // 查找 "classes": [
            if (line.find("\"classes\"") != std::string::npos) {
                in_array = true;
                continue;
            }

            if (in_array) {
                // 解析数组元素: "Class_Name",
                size_t start = line.find('"');
                if (start == std::string::npos) {
                    if (line.find(']') != std::string::npos) {
                        break;  // 数组结束
                    }
                    continue;
                }
                size_t end = line.find('"', start + 1);
                if (end != std::string::npos) {
                    result.push_back(line.substr(start + 1, end - start - 1));
                }
            }
        }

        return result;
    }
};

// ===== CatClassifier 实现 =====

CatClassifier::CatClassifier(const std::string& model_path,
                             const std::string& labels_path)
    : input_size_(224) {

    // 1. 创建ONNX Runtime环境
    // OrtLoggingLevel: ORT_LOGGING_LEVEL_WARNING 表示只输出警告和错误
    env_ = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "CatClassifier");

    // 2. 配置会话选项
    session_options_ = std::make_unique<Ort::SessionOptions>();
    session_options_->SetIntraOpNumThreads(1);  // 单线程（推理通常不需要多线程）

    // 3. 创建推理会话
    try {
#ifdef _WIN32
        // Windows下使用宽字符路径
        std::wstring w_model_path(model_path.begin(), model_path.end());
        session_ = std::make_unique<Ort::Session>(*env_, w_model_path.c_str(), *session_options_);
#else
        // Linux/Mac下使用普通字符串路径
        session_ = std::make_unique<Ort::Session>(*env_, model_path.c_str(), *session_options_);
#endif
        std::cout << "✓ 模型加载成功: " << model_path << std::endl;
    } catch (const Ort::Exception& e) {
        throw std::runtime_error("Failed to load ONNX model: " + std::string(e.what()));
    }

    // 4. 获取输入输出信息
    // 输入节点数量（通常为1）
    size_t num_input_nodes = session_->GetInputCount();
    size_t num_output_nodes = session_->GetOutputCount();

    // 分配器用于获取名称和shape
    Ort::AllocatorWithDefaultOptions allocator;

    // 获取输入名称和shape
    input_names_.resize(num_input_nodes);
    input_shapes_.resize(num_input_nodes);
    for (size_t i = 0; i < num_input_nodes; ++i) {
        // 获取输入名称（使用GetInputNameAllocated API）
        Ort::AllocatedStringPtr input_name_ptr = session_->GetInputNameAllocated(i, allocator);
        std::string input_name(input_name_ptr.get());
        input_names_[i] = input_name;

        // 获取输入shape
        auto input_shape = session_->GetInputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape();
        input_shapes_[i] = input_shape;

        std::cout << "输入 [" << i << "]: " << input_name << " shape=[";
        for (size_t j = 0; j < input_shape.size(); ++j) {
            std::cout << input_shape[j];
            if (j < input_shape.size() - 1) std::cout << ", ";
        }
        std::cout << "]" << std::endl;
    }

    // 获取输出名称和shape
    output_names_.resize(num_output_nodes);
    output_shapes_.resize(num_output_nodes);
    for (size_t i = 0; i < num_output_nodes; ++i) {
        // 获取输出名称（使用GetOutputNameAllocated API）
        Ort::AllocatedStringPtr output_name_ptr = session_->GetOutputNameAllocated(i, allocator);
        std::string output_name(output_name_ptr.get());
        output_names_[i] = output_name;

        auto output_shape = session_->GetOutputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape();
        output_shapes_[i] = output_shape;

        std::cout << "输出 [" << i << "]: " << output_name << " shape=[";
        for (size_t j = 0; j < output_shape.size(); ++j) {
            std::cout << output_shape[j];
            if (j < output_shape.size() - 1) std::cout << ", ";
        }
        std::cout << "]" << std::endl;
    }

    // 5. 加载类别标签
    loadLabels(labels_path);
}

CatClassifier::~CatClassifier() {
    // 智能指针自动清理
    std::cout << "模型已卸载" << std::endl;
}

void CatClassifier::loadLabels(const std::string& labels_path) {
    try {
        class_labels_ = SimpleJSONParser::extractArray(labels_path);
        std::cout << "✓ 加载了 " << class_labels_.size() << " 个类别标签" << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "⚠ 加载标签失败: " << e.what() << std::endl;
        std::cerr << "使用默认标签: Class_0, Class_1, ..." << std::endl;

        // 使用默认标签
        int num_classes = output_shapes_[0][1];  // 假设输出shape为[batch, num_classes]
        for (int i = 0; i < num_classes; ++i) {
            class_labels_.push_back("Class_" + std::to_string(i));
        }
    }
}

std::vector<float> CatClassifier::preprocessImage(const std::string& image_path) {
    // 1. 读取图像（OpenCV默认为BGR格式）
    cv::Mat img = cv::imread(image_path);
    if (img.empty()) {
        throw std::runtime_error("无法读取图像: " + image_path);
    }

    // 2. BGR转RGB
    cv::Mat rgb_img;
    cv::cvtColor(img, rgb_img, cv::COLOR_BGR2RGB);

    // 3. Resize到模型输入尺寸
    cv::Mat resized_img;
    cv::resize(rgb_img, resized_img, cv::Size(input_size_, input_size_));

    // 4. 转换为浮点数并归一化
    // 输出数据维度: [H, W, C] (Height, Width, Channels)
    cv::Mat float_img;
    resized_img.convertTo(float_img, CV_32FC3, 1.0 / 255.0);  // 归一化到[0,1]

    // 5. 应用ImageNet标准化: (x - mean) / std
    // 需要逐通道处理
    std::vector<float> output;
    output.reserve(input_size_ * input_size_ * 3);

    // 遍历每个像素
    for (int h = 0; h < input_size_; ++h) {
        for (int w = 0; w < input_size_; ++w) {
            cv::Vec3f pixel = float_img.at<cv::Vec3f>(h, w);

            // 对RGB三个通道分别归一化
            for (int c = 0; c < 3; ++c) {
                float normalized = (pixel[c] - mean_[c]) / std_[c];
                output.push_back(normalized);
            }
        }
    }

    // 6. HWC → CHW转换
    // 当前: [H, W, C] 格式
    // 目标: [C, H, W] 格式（PyTorch模型需要的格式）
    std::vector<float> chw_data(input_size_ * input_size_ * 3);
    for (int c = 0; c < 3; ++c) {
        for (int h = 0; h < input_size_; ++h) {
            for (int w = 0; w < input_size_; ++w) {
                int hwc_idx = h * input_size_ * 3 + w * 3 + c;  // HWC索引
                int chw_idx = c * input_size_ * input_size_ + h * input_size_ + w;  // CHW索引
                chw_data[chw_idx] = output[hwc_idx];
            }
        }
    }

    // 注意: batch维度在runInference中添加
    return chw_data;
}

std::vector<float> CatClassifier::runInference(const std::vector<float>& input_data) {
    // 创建输入tensor
    // shape: [1, 3, 224, 224] = [batch_size, channels, height, width]
    std::vector<int64_t> input_shape = {1, 3, input_size_, input_size_};

    // 创建内存信息（指定CPU上分配）
    Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(
        OrtArenaAllocator,  // 使用竞技场分配器（高效）
        OrtMemTypeDefault   // 默认内存类型
    );

    // 创建输入tensor
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        memory_info,
        const_cast<float*>(input_data.data()),  // 数据指针
        input_data.size(),                       // 数据大小
        input_shape.data(),                      // Shape
        input_shape.size()                       // Shape维度
    );

    // 运行推理
    // 输入输出名称（C字符串）
    std::vector<const char*> input_name_cstrings;
    std::vector<const char*> output_name_cstrings;

    for (const auto& name : input_names_) input_name_cstrings.push_back(name.c_str());
    for (const auto& name : output_names_) output_name_cstrings.push_back(name.c_str());

    // 执行推理
    auto start = std::chrono::high_resolution_clock::now();

    std::vector<Ort::Value> outputs = session_->Run(
        Ort::RunOptions{nullptr},              // 运行选项（默认）
        input_name_cstrings.data(),             // 输入名称数组
        &input_tensor,                          // 输入tensor数组
        1,                                      // 输入数量
        output_name_cstrings.data(),            // 输出名称数组
        1                                       // 输出数量
    );

    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    std::cout << "推理耗时: " << duration.count() << " ms" << std::endl;

    // 获取输出数据
    float* output_data = outputs[0].GetTensorMutableData<float>();
    auto output_shape = outputs[0].GetTensorTypeAndShapeInfo().GetShape();

    // 计算输出大小
    size_t output_size = 1;
    for (auto dim : output_shape) output_size *= dim;

    // 复制到vector
    std::vector<float> result(output_data, output_data + output_size);
    return result;
}

std::vector<float> CatClassifier::softmax(const std::vector<float>& logits) {
    /**
     * Softmax函数
     *
     * 公式: softmax(x_i) = exp(x_i) / sum(exp(x_j))
     *
     * 作用: 将任意实数转换为概率分布（和为1）
     *
     * 数值稳定性技巧:
     * - 直接计算exp可能导致溢出
     * - 使用 softmax(x) = softmax(x - max(x)) 避免溢出
     */

    // 1. 找到最大值（用于数值稳定）
    float max_val = *std::max_element(logits.begin(), logits.end());

    // 2. 计算 exp(x_i - max)
    std::vector<float> exp_values(logits.size());
    float sum_exp = 0.0f;
    for (size_t i = 0; i < logits.size(); ++i) {
        exp_values[i] = std::exp(logits[i] - max_val);
        sum_exp += exp_values[i];
    }

    // 3. 归一化
    std::vector<float> probabilities(logits.size());
    for (size_t i = 0; i < logits.size(); ++i) {
        probabilities[i] = exp_values[i] / sum_exp;
    }

    return probabilities;
}

std::vector<Prediction> CatClassifier::getTopKPredictions(
    const std::vector<float>& probabilities,
    int top_k) {

    // 创建预测结果列表
    std::vector<Prediction> predictions;
    for (size_t i = 0; i < probabilities.size(); ++i) {
        Prediction pred;
        pred.class_id = static_cast<int>(i);
        pred.label = (i < class_labels_.size()) ? class_labels_[i] : "Unknown";
        pred.confidence = probabilities[i];
        predictions.push_back(pred);
    }

    // 排序（降序）
    std::sort(predictions.begin(), predictions.end());

    // 取Top-K
    if (top_k > static_cast<int>(predictions.size())) {
        top_k = predictions.size();
    }
    return std::vector<Prediction>(predictions.begin(), predictions.begin() + top_k);
}

std::vector<Prediction> CatClassifier::predict(const std::string& image_path, int top_k) {
    std::cout << "\n========== 推理开始 ==========" << std::endl;
    std::cout << "图像路径: " << image_path << std::endl;

    // 1. 预处理图像
    std::cout << "预处理图像..." << std::endl;
    std::vector<float> input_data = preprocessImage(image_path);
    std::cout << "✓ 预处理完成，输入shape: [1, 3, " << input_size_ << ", " << input_size_ << "]" << std::endl;

    // 2. 运行推理
    std::cout << "运行ONNX推理..." << std::endl;
    std::vector<float> logits = runInference(input_data);
    std::cout << "✓ 推理完成" << std::endl;

    // 3. 应用Softmax获取概率
    std::vector<float> probabilities = softmax(logits);

    // 4. 获取Top-K结果
    std::vector<Prediction> top_predictions = getTopKPredictions(probabilities, top_k);

    std::cout << "========== 推理完成 ==========\n" << std::endl;

    return top_predictions;
}
