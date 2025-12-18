import argparse
from transformers import BertTokenizer
import json
import os
import torch

from model import build_model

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

def run_inference(max_length,tokenizer,model,labels,device):
    text = input("输入英文句子(#退出程序)：")
    while(text != "#"):
        inputs = tokenizer(text,padding="max_length",max_length=max_length,truncation=True,return_tensors="pt")
        input_ids = inputs["input_ids"].to(device)
        attention_mask = inputs["attention_mask"].to(device)
        with torch.no_grad():
            logits = model(input_ids,attention_mask)[0].cpu().numpy()
        pred = labels[logits.argmax().item()]
        print(f"Text : {text} \n Prediction is : {pred} \n")
        text = input("输入英文句子(#退出程序)：")

if __name__ == "__main__":
    '''
    python inference.py --resume_path "output/2025-12-17_14-41-56"
    '''
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume_path',type=str,default="output/2025-12-17_14-41-56",required=False,help="path to your training output dir which stored model file and tokenizer file")
    args = parser.parse_args()

    config_path = os.path.join(args.resume_path,'config.json')
    tokenizer_path = args.resume_path
    model_path = os.path.join(args.resume_path,'best_model.pth')

    with open(config_path,"r",encoding='utf-8') as f:
        config_dict = json.load(f)
    config = Config(**config_dict)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = BertTokenizer.from_pretrained(tokenizer_path)
    model = build_model(config).to(device)
    model.load_state_dict(torch.load(model_path))
    model.eval()
    labels = ['sadness', 'joy', 'love', 'anger', 'fear', 'surprise']

    run_inference(config.max_position_length,tokenizer,model,labels,device)
