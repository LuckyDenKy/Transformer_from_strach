#include <iostream>
#include <vector>
#include <fstream>
#include <string>
#include <sstream>
#include <float.h>
#include <chrono>
#include <onnxruntime_cxx_api.h>

class OnnxModelInference {
private:
    Ort::Env env;
    Ort::Session session;
    Ort::AllocatorWithDefaultOptions allocator;
    std::vector<const char*> input_names = {"input_ids","attention_mask"};
    std::vector<const char*> output_names = {"logits"};

public:
    OnnxModelInference(const std::string& model_path)
        :env(ORT_LOGGING_LEVEL_WARNING,"sentiment"),
        session(env,model_path.c_str(),Ort::SessionOptions{}){

        // Session 配置
        Ort::SessionOptions session_options;
        session_options.SetIntraOpNumThreads(1);
        session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

        // 启用 Cuda
        OrtCUDAProviderOptions cuda_options;
        cuda_options.device_id = 0;
        cuda_options.arena_extend_strategy = 0;
        cuda_options.gpu_mem_limit = SIZE_MAX;
        cuda_options.do_copy_in_default_stream = 1;

        session_options.AppendExecutionProvider_CUDA(cuda_options);
        // 创建 Session
        session = Ort::Session(env,model_path.c_str(),session_options);
    }

    float* run(std::vector<int64_t> input_ids,std::vector<int64_t> attention_mask){
        if (input_ids.size() != attention_mask.size()){
            throw std::runtime_error("Input_ids and attention_mask must have the same size");
        }

        int64_t batch_size = 1;
        int64_t seq_length = input_ids.size();
        std::vector<int64_t> input_shape = {batch_size,seq_length};

        // 创建内存信息
        Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);

        // 创建输入张量
        Ort::Value input_ids_tensor = Ort::Value::CreateTensor<int64_t>(
            memory_info,
            input_ids.data(),
            input_ids.size(),
            input_shape.data(),
            input_shape.size()
        );

        Ort::Value attention_mask_tensor = Ort::Value::CreateTensor<int64_t>(
            memory_info,
            attention_mask.data(),
            attention_mask.size(),
            input_shape.data(),
            input_shape.size()
        );

        std::vector<Ort::Value> input_tensors;
        input_tensors.push_back(std::move(input_ids_tensor));
        input_tensors.push_back(std::move(attention_mask_tensor));
        
        // 执行推理
        auto output_tensors = session.Run(
            Ort::RunOptions{nullptr},
            input_names.data(),
            input_tensors.data(),
            input_tensors.size(),
            output_names.data(),
            output_names.size()
        );

        // 获取输出
        float* output_data = output_tensors[0].GetTensorMutableData<float>();

        return output_data;
    }

};

float* softmax(float* data,int size){
    // 找到最大值，用于数值稳定性
    float max_val = *std::max_element(data, data + size);
    
    // 计算 exp(x - max_val) 并求和
    float sum = 0.0f;
    for (int i = 0; i < size; i++) {
        data[i] = std::exp(data[i] - max_val);
        sum += data[i];
    }
    
    // 归一化，使所有元素之和为 1
    for (int i = 0; i < size; i++) {
        data[i] /= sum;
    }
    
    return data;
}

int maxIndex(float* data,int size){
    int res;
    float maxData = FLT_MIN;
    for(int i = 0;i<size;++i){
        if(data[i] > maxData){
            maxData = data[i];
            res = i;
        }
    }
    return res;
}

int main() {
    const std::string labels[6] = {"sadness", "joy", "love", "anger", "fear", "surprise"};
    try {
        // 初始化模型
        OnnxModelInference model("../best_model.onnx");

        std::ifstream file("../sample_input.txt");
        if(!file.is_open()){
            std::cerr<<"无法打开文件！"<<std::endl;
            return -1;
        }

        std::string line;
        int line_num = 0;
        std::vector<int64_t> input_ids,attention_mask;
        auto start = std::chrono::high_resolution_clock::now();
        while(std::getline(file,line)){
            ++line_num;
            int select = line_num % 3;
            if(select == 1){
                continue;
            }else if(select == 2){
                std::stringstream iss(line);
                int64_t id;
                while(iss>>id){
                    input_ids.push_back(id);
                }
            }else{
                std::stringstream iss(line);
                int64_t mask;
                while(iss>>mask){
                    attention_mask.push_back(mask);
                }

                // 执行推理
                float* output_data = model.run(input_ids, attention_mask);
                output_data = softmax(output_data,6);
                std::string pred = labels[maxIndex(output_data,6)];

                std::cout<<pred<<std::endl;

                input_ids.clear();
                attention_mask.clear();
            }
        }
        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end-start);

        std::cout<<"\n本次测试共"<<line_num/3<<"个样本，耗时："<<duration.count() / 1000000.0<<"s"<<std::endl;

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return -1;
    }
    
    return 0;
}


// // 1. 创建环境
// Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "sentiment");

// // 2. Session 配置
// Ort::SessionOptions session_options;
// session_options.SetIntraOpNumThreads(1);
// session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

// // 3. 启用 CUDA
// OrtCUDAProviderOptions cuda_options;
// cuda_options.device_id = 0;
// cuda_options.arena_extend_strategy = 0;
// cuda_options.gpu_mem_limit = SIZE_MAX;
// // cuda_options.cudnn_conv_algo_search = OrtCudnnConvAlgoSearch::DEFAULT;
// cuda_options.do_copy_in_default_stream = 1;

// session_options.AppendExecutionProvider_CUDA(cuda_options);

// // 4. 创建 Session
// const char* model_path = "../best_model.onnx";
// Ort::Session session(env, model_path, session_options);

// Ort::AllocatorWithDefaultOptions allocator;

// // 5. 输入 / 输出名
// const char* input_names[] = {"input_ids", "attention_mask"};
// const char* output_names[] = {"logits"};

// // 6. 构造输入数据 (1, 60)
// std::vector<int64_t> input_ids(60, 101);        // 示例 token id
// std::vector<int64_t> attention_mask(60, 1);     // 全 1

// std::vector<int64_t> input_shape = {1, 60};

// // 7. 创建 Tensor
// Ort::MemoryInfo memory_info =
//     Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

// Ort::Value input_ids_tensor = Ort::Value::CreateTensor<int64_t>(
//     memory_info,
//     input_ids.data(),
//     input_ids.size(),
//     input_shape.data(),
//     input_shape.size()
// );

// Ort::Value attention_mask_tensor = Ort::Value::CreateTensor<int64_t>(
//     memory_info,
//     attention_mask.data(),
//     attention_mask.size(),
//     input_shape.data(),
//     input_shape.size()
// );

// std::vector<Ort::Value> input_tensors;
// input_tensors.push_back(std::move(input_ids_tensor));
// input_tensors.push_back(std::move(attention_mask_tensor));

// // 8. 推理
// auto output_tensors = session.Run(
//     Ort::RunOptions{nullptr},
//     input_names,
//     input_tensors.data(),
//     input_tensors.size(),
//     output_names,
//     1
// );

// // 9. 读取输出 (1, 6)
// float* output_data = output_tensors[0].GetTensorMutableData<float>();

// std::cout << "Model output probabilities:\n";
// for (int i = 0; i < 6; i++) {
//     std::cout << "Class " << i << ": " << output_data[i] << std::endl;
// }