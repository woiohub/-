/**
 * @file cat_classifier.h
 * @brief 猫种类分类器 - 头文件
 *
 * 功能说明：
 * - 加载ONNX模型
 * - 图像预处理（Resize、Normalize、HWC→CHW）
 * - 运行推理
 * - 输出Top-K分类结果
 *
 * 技术要点：
 * - 使用ONNX Runtime C++ API
 * - OpenCV用于图像处理
 * - 支持动态batch size
 *
 * @author AI助手
 * @date 2026-05-13
 */

#ifndef CAT_CLASSIFIER_H
#define CAT_CLASSIFIER_H

#include <string>
#include <vector>
#include <memory>
#include <onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>

/**
 * @struct Prediction
 * @brief 分类预测结果
 *
 * 存储单个类别的预测信息
 */
struct Prediction {
    int class_id;       // 类别ID（0-9）
    std::string label;  // 类别名称（如"Persian"）
    float confidence;   // 置信度/概率（0.0-1.0）

    // 用于排序的比较运算符
    bool operator<(const Prediction& other) const {
        return confidence > other.confidence;  // 降序排列
    }
};

/**
 * @class CatClassifier
 * @brief 猫种类分类器类
 *
 * 使用ONNX Runtime进行模型推理的完整实现
 *
 * 使用示例：
 * @code
 * CatClassifier classifier("model.onnx", "labels.json");
 * std::vector<Prediction> results = classifier.predict("cat.jpg");
 *
 * for (const auto& pred : results) {
 *     std::cout << pred.label << ": " << pred.confidence << std::endl;
 * }
 * @endcode
 */
class CatClassifier {
public:
    /**
     * @brief 构造函数
     *
     * @param model_path ONNX模型文件路径
     * @param labels_path 类别标签文件路径（JSON格式）
     *
     * @throws std::runtime_error 如果模型加载失败
     */
    CatClassifier(const std::string& model_path, const std::string& labels_path);

    /**
     * @brief 析构函数
     *
     * 释放ONNX Runtime资源
     */
    ~CatClassifier();

    /**
     * @brief 预测图片的猫种类
     *
     * @param image_path 输入图片路径
     * @param top_k 返回前k个预测结果（默认5）
     * @return std::vector<Prediction> Top-K预测结果列表
     *
     * @throws std::runtime_error 如果图片读取或推理失败
     */
    std::vector<Prediction> predict(const std::string& image_path, int top_k = 5);

    /**
     * @brief 获取输入图像尺寸
     *
     * @return int 输入图像尺寸（默认224，正方形）
     */
    int getInputSize() const { return input_size_; }

private:
    // ===== 成员变量 =====

    // ONNX Runtime相关
    std::unique_ptr<Ort::Env> env_;                    // ONNX Runtime环境
    std::unique_ptr<Ort::Session> session_;            // 推理会话
    std::unique_ptr<Ort::SessionOptions> session_options_;  // 会话选项
    Ort::AllocatorWithDefaultOptions allocator_;       // 内存分配器

    // 模型信息
    std::vector<std::string> input_names_;             // 输入节点名称
    std::vector<std::string> output_names_;            // 输出节点名称
    std::vector<std::vector<int64_t>> input_shapes_;   // 输入shape
    std::vector<std::vector<int64_t>> output_shapes_;  // 输出shape

    // 类别标签
    std::vector<std::string> class_labels_;            // 类别名称列表

    // 预处理参数
    int input_size_;                                   // 输入尺寸（224）
    const float mean_[3] = {0.485f, 0.456f, 0.406f};  // ImageNet均值
    const float std_[3] = {0.229f, 0.224f, 0.225f};   // ImageNet标准差

    // ===== 私有方法 =====

    /**
     * @brief 加载类别标签
     *
     * 从JSON文件读取类别名称
     *
     * @param labels_path 标签文件路径
     */
    void loadLabels(const std::string& labels_path);

    /**
     * @brief 预处理图像
     *
     * 预处理步骤：
     * 1. 读取图像（BGR格式）
     * 2. 转换为RGB
     * 3. Resize到input_size_ × input_size_
     * 4. 归一化: (pixel / 255.0 - mean) / std
     * 5. HWC → CHW转换
     * 6. 添加batch维度: CHW → 1CHW
     *
     * @param image_path 图像路径
     * @return std::vector<float> 预处理后的数据（1×3×H×W）
     */
    std::vector<float> preprocessImage(const std::string& image_path);

    /**
     * @brief 运行推理
     *
     * @param input_data 预处理后的输入数据
     * @return std::vector<float> 模型输出（类别分数/概率）
     */
    std::vector<float> runInference(const std::vector<float>& input_data);

    /**
     * @brief 应用Softmax获取概率
     *
     * Softmax公式: exp(x_i) / sum(exp(x_j))
     *
     * @param logits 模型原始输出（logits）
     * @return std::vector<float> 概率分布（和为1）
     */
    std::vector<float> softmax(const std::vector<float>& logits);

    /**
     * @brief 获取Top-K预测结果
     *
     * @param probabilities 类别概率分布
     * @param top_k 返回前k个结果
     * @return std::vector<Prediction> Top-K预测结果
     */
    std::vector<Prediction> getTopKPredictions(
        const std::vector<float>& probabilities,
        int top_k
    );
};

#endif // CAT_CLASSIFIER_H
