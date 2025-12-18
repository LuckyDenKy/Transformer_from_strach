# 导出ONNX
import torch
import json
import os
import onnx
import onnxruntime as ort
import numpy as np
from transformers import BertTokenizer

class Config:
    def __init__(self,
                batch_size = 32,
                val_batch_size = 4,
                num_workers = 0,
                seed = 42,
                epochs = 3,
                learning_rate = 1e-5,
                output_path = "output",
                vocab_size = None,
                max_position_length = None,
                classes = 6,
                hidden_dim = 768,
                num_layers = 12,
                num_heads = 12,
                ffn_inter_dim = 3072,
                dropout = 0.1,
                ):
        # 数据
        self.batch_size = batch_size
        self.val_batch_size = val_batch_size
        self.num_workers = num_workers

        # 训练
        self.seed = seed
        self.epochs = epochs
        self.learning_rate = learning_rate
        assert output_path is not None
        self.output_path = output_path

        # 模型
        self.vocab_size = vocab_size
        self.max_position_length = max_position_length
        self.classes = classes
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.ffn_inter_dim = ffn_inter_dim
        self.dropout = dropout

# 全局
resume_path = "output/2025-12-17_14-41-56"
model_path = os.path.join(resume_path,"best_model.pth")
config_path = os.path.join(resume_path,"config.json")
with open(config_path,"r",encoding='utf-8') as f:
    config_dict = json.load(f)
config = Config(**config_dict)

tokenizer = BertTokenizer.from_pretrained(resume_path)
save_path = os.path.join(resume_path,"best_model.onnx")


def export():
    from model import build_model
    model = build_model(config)
    model.load_state_dict(torch.load(model_path))
    model.eval()
    export(save_path,model,config)

    text = "I do not like you"
    inputs = tokenizer(
        text,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=config.max_position_length
    )
    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]
    torch.onnx.export(
        model,
        args=(input_ids,attention_mask),
        f=save_path,
        input_names=["input_ids","attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids":{0:"batch_size",1:"seq_len"},
            "attention_mask":{0:"batch_size",1:"seq_len"},
            "logits":{0:"batch_size"}
        },
        opset_version=13,
        do_constant_folding=True,
    )

def run_onnx(text):
    # model = onnx.load(save_path)
    # onnx.checker.check_model(model)
    providers = ["CUDAExecutionProvider","CPUExecutionProvider"]
    sess = ort.InferenceSession(save_path,providers=providers)

    inputs = tokenizer(
        text,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=config.max_position_length
    )
    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]
    outputs = sess.run(
        None,
        {
            "input_ids":input_ids.numpy(),
            "attention_mask":attention_mask.numpy()
        }
    )
    labels = ['sadness', 'joy', 'love', 'anger', 'fear', 'surprise']
    pred = labels[outputs[0].argmax()]
    print(f"Text : {text} \n Prediction is : {pred}")

if __name__ == "__main__":
    # ['sadness', 'joy', 'love', 'anger', 'fear', 'surprise']
    # 验证
    text = "Happy birthday to you"
    run_onnx(text)