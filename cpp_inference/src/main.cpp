/**
 * @file main.cpp
 * @brief 猫种类分类 - 主程序入口
 *
 * 功能说明：
 * - 命令行参数解析
 * - 调用CatClassifier进行推理
 * - 格式化输出结果
 *
 * 使用方法：
 *   ./cat_classifier <model_path> <image_path> [--top-k K]
 *
 * 示例：
 *   ./cat_classifier models/cat_classifier.onnx test_cat.jpg --top-k 3
 *
 * @author AI助手
 * @date 2026-05-13
 */

#include "cat_classifier.h"
#include <iostream>
#include <string>
#include <stdexcept>
#include <iomanip>

/**
 * @brief 打印使用说明
 *
 * @param program_name 程序名称
 */
void printUsage(const char* program_name) {
    std::cout << "========================================\n";
    std::cout << "  猫种类分类推理程序\n";
    std::cout << "========================================\n\n";
    std::cout << "用法:\n";
    std::cout << "  " << program_name << " <model_path> <image_path> [--top-k K]\n\n";
    std::cout << "参数:\n";
    std::cout << "  model_path  : ONNX模型文件路径\n";
    std::cout << "  image_path  : 待分类的猫图片路径\n";
    std::cout << "  --top-k K   : 显示前K个预测结果（默认:5）\n\n";
    std::cout << "示例:\n";
    std::cout << "  " << program_name << " models/cat_classifier.onnx cat.jpg\n";
    std::cout << "  " << program_name << " models/cat_classifier.onnx cat.jpg --top-k 3\n\n";
}

/**
 * @brief 打印预测结果
 *
 * @param predictions 预测结果列表
 * @param image_path 输入图像路径
 */
void printResults(const std::vector<Prediction>& predictions, const std::string& image_path) {
    std::cout << "========================================\n";
    std::cout << "  分类结果\n";
    std::cout << "========================================\n\n";
    std::cout << "图像: " << image_path << "\n\n";
    std::cout << "Top-" << predictions.size() << " 预测:\n\n";

    // 打印表头
    std::cout << std::left << std::setw(5) << "排名"
              << std::left << std::setw(20) << "类别"
              << std::left << "置信度\n";
    std::cout << std::string(40, '-') << "\n";

    // 打印每个预测
    for (size_t i = 0; i < predictions.size(); ++i) {
        const auto& pred = predictions[i];

        std::cout << std::left << std::setw(5) << (i + 1)
                  << std::left << std::setw(20) << pred.label
                  << std::fixed << std::setprecision(4)
                  << pred.confidence * 100.0f << "%\n";
    }

    std::cout << "\n========================================\n";
}

/**
 * @brief 主函数
 *
 * 程序入口点
 *
 * @param argc 参数个数
 * @param argv 参数数组
 * @return int 程序退出码
 */
int main(int argc, char* argv[]) {
    try {
        // ===== 1. 参数解析 =====

        // 检查最小参数数量
        if (argc < 3) {
            printUsage(argv[0]);
            return 1;
        }

        // 必需参数
        std::string model_path = argv[1];
        std::string image_path = argv[2];

        // 可选参数
        int top_k = 5;  // 默认Top-5

        // 解析可选参数
        for (int i = 3; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--top-k" && i + 1 < argc) {
                top_k = std::stoi(argv[++i]);
            } else {
                std::cerr << "警告: 未知参数 '" << arg << "'，已忽略\n";
            }
        }

        // 验证参数
        if (top_k < 1 || top_k > 100) {
            std::cerr << "错误: --top-k 值必须在 1 到 100 之间\n";
            return 1;
        }

        // ===== 2. 创建分类器 =====

        // 构造标签文件路径
        // 假设标签文件与模型在同一目录
        size_t last_slash = model_path.find_last_of("/\\");
        std::string model_dir = (last_slash != std::string::npos)
                                ? model_path.substr(0, last_slash)
                                : ".";
        std::string labels_path = model_dir + "/cat_labels.json";

        // 打印配置信息
        std::cout << "\n========================================\n";
        std::cout << "配置信息\n";
        std::cout << "========================================\n";
        std::cout << "模型路径: " << model_path << "\n";
        std::cout << "标签路径: " << labels_path << "\n";
        std::cout << "图像路径: " << image_path << "\n";
        std::cout << "Top-K:    " << top_k << "\n";
        std::cout << "========================================\n\n";

        // 创建分类器（加载ONNX模型）
        CatClassifier classifier(model_path, labels_path);

        // ===== 3. 运行推理 =====

        std::vector<Prediction> results = classifier.predict(image_path, top_k);

        // ===== 4. 输出结果 =====

        printResults(results, image_path);

        return 0;

    } catch (const std::exception& e) {
        // 异常处理
        std::cerr << "\n错误: " << e.what() << std::endl;
        return 1;
    } catch (...) {
        // 未知异常
        std::cerr << "\n错误: 发生未知异常" << std::endl;
        return 1;
    }
}
