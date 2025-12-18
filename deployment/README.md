# deployment
这里使用训练后的.onnx模型，使用onnxruntime部署，使用C++。
关键包：onnxruntime-linux-x64-gpu-1.23.2

使用时，需要在CMakeLists.txt修改onnxruntime包路径：
set(ONNXRUNTIME_ROOT /mnt/c/Users/liuhz/Desktop/files/projects/Transformer_From_Strach/deployment/onnxruntime-linux-x64-gpu-1.23.2)

包下载地址：https://github.com/microsoft/onnxruntime/releases/download/v1.23.2/onnxruntime-linux-x64-gpu-1.23.2.tgz
下载后解压：tar -xzvf onnxruntime-linux-x64-gpu-1.23.2.tgz
解压后就会有一个文件夹：onnxruntime-linux-x64-gpu-1.23.2

使用：
在deployment为工作目录，假如没有build则：
mkdir build
cd build
cmake ..
make -j

运行：
./infer

描述：程序会读入sample_input.txt（事先用python准备好的测试集），对每个测试样例进行推理。文件中每个测试样例由3行组成，第一行是原始句子，第二行是token_ids（事先在python中使用tokenizer处理好），第三行是attention_mask（在python中使用tokenizer处理好）。