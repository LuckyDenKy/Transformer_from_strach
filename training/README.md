# training
描述：自搭建了一个bert-base，训练了一个自然语言情感分类模型

数据集下载：https://huggingface.co/datasets/dair-ai/emotion
tokenizer下载：https://huggingface.co/google-bert/bert-base-uncased/tree/main

关键环境：
datasets==4.4.1
torch==2.7.0+cu128
transformers==4.57.0
鄙人显卡：RTX 3060 Laptop 6GB显存

数据集和tokenizer路径设置：
dataset.py：
DATA_PATH = "/mnt/d/Datasets/dair-ai_emotion"   # 换上你的路径
TOKENIZER_PATH = "/mnt/d/Models/bert-base-uncased"   # 换上你的路径

训练命令（在train.py所在工作目录下）：
python train.py

使用deepspeed(这里没有保存模型为.pth文件)
deepspeed train_ds.py

测试命令（针对测试集）,--resume_path使用自己的训练结果保存路径，使用.pth模型
python run_testSet.py --resume_path "output/2025-12-17_14-41-56"

推理小程序,--resume_path使用自己的训练结果保存路径，使用.pth模型
python inference.py --resume_path "output/2025-12-17_14-41-56"

# 导出了.onnx模型
在export_onnx.py里导出了.onnx类型文件，以及相应验证