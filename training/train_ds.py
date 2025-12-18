# 训练脚本
import torch
# from torch.optim import AdamW
# from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm
import numpy as np
import random
import os
import json
import deepspeed

from dataset import tokenizer,train_processed,val_processed,dataLoader,MAX_LENGHT
from model import build_model
from metrics import compute_metrics
from utils import cross_entropy_loss,create_dirs,plot_results

# 设置配置
class Config:
    def __init__(self,
                batch_size = 32,
                val_batch_size = 4,
                num_workers = 0,
                seed = 42,
                epochs = 3,
                learning_rate = 1e-5,
                output_path = "output",
                vocab_size = tokenizer.vocab_size,
                max_position_length = MAX_LENGHT,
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


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
      

def train_one_epoch(train_loader,model,device):
    model.train()
    step_losses = []
    for i,batch in enumerate(tqdm(train_loader)):
        label = batch["label"].to(device)
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        logits = model(input_ids,attention_mask)
        loss = cross_entropy_loss(logits,label) # 这个batch每个样本的平均loss
        
        # optimizer.zero_grad()
        # loss.backward()
        # optimizer.step()
        # lr_schedule.step()

        model.backward(loss)
        model.step()

        step_losses.append(loss.item())
    return step_losses

def evaluate(val_loader,model,device):
    model.eval()
    step_losses = []
    preds = []
    labels = []
    with torch.no_grad():
        for i,batch in enumerate(tqdm(val_loader)):
            label = batch["label"].to(device)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            logits = model(input_ids,attention_mask)
            loss = cross_entropy_loss(logits,label)
            pred = logits.argmax(dim=-1)

            step_losses.append(loss.item())
            preds.extend(pred.tolist())
            labels.extend(label.tolist())
    # 计算指标，返回指标和混淆矩阵
    metrics_results,cm = compute_metrics(preds,labels)
    # print(metrics_results)
    for key,value in metrics_results.items():
        print(key,value)
    return step_losses,metrics_results,cm

def train(train_loader,val_loader,model,optimizer,lr_schedule,epochs,output_path,device,load_best=True):
    train_step_losses = []
    eval_step_losses = []
    eval_metrics = {
        "macro_precision":[],
        "macro_recall":[],
        "macro_f1":[],
        "micro_precision":[],
        "micro_recall":[],
        "micro_f1":[],
        "weighted_precision":[],
        "weighted_recall":[],
        "weighted_f1":[],
    }
    best_cm = None

    best = 0.0
    save_file = None
    for i in range(1,epochs+1):
        print(f"===================== epoch: {i} / {epochs} =====================")
        tran_step_loss = train_one_epoch(train_loader,model,device)
        train_step_losses.extend(tran_step_loss)
        
        # 验证
        metric_values_list = []
        eval_step_loss,metrics_results,cm = evaluate(val_loader,model,device)
        eval_step_losses.extend(eval_step_loss)
        for key,value in metrics_results.items():
            eval_metrics[key].append(value)
            metric_values_list.append(value)
        avg_val = np.mean(metric_values_list)
        if avg_val>best:
            # 保存模型权重
            # save_file = os.path.join(output_path,f"best_model.pth")
            # torch.save(model.state_dict(),save_file)
            model.save_checkpoint(output_path)
            print(f"模型已保存到: {output_path}")
            best = avg_val
            best_cm = cm

        # 打印本次epoch的平均训练loss和eval loss
        print(f"train loss: {np.mean(tran_step_loss)}")
        print(f"eval loss: {np.mean(eval_step_loss)}")
        print()
    print("训练完成")
    tokenizer.save_pretrained(output_path)
    if load_best:
        # model.load_state_dict(torch.load(save_file,map_location=device))
        print("Do not load model")
    return train_step_losses,eval_step_losses,eval_metrics,best_cm


def main(config:Config):
    set_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 数据
    train_loader = dataLoader(train_processed,config.batch_size,shuffle=True,num_workers=config.num_workers,pin_memory=True)
    val_loader = dataLoader(val_processed,config.val_batch_size,shuffle=False,num_workers=config.num_workers,pin_memory=True)

    # train_loader = dis_dataLoader(train_processed,config.batch_size,shuffle=True,num_workers=config.num_workers,pin_memory=True)
    # val_loader = dis_dataLoader(val_processed,config.val_batch_size,shuffle=False,num_workers=config.num_workers,pin_memory=True)

    # 模型
    # model = build_model(config).to(device)
    model = build_model(config)

    # 优化器 和 学习率调度器
    # optimizer = AdamW(model.parameters(),lr = config.learning_rate)
    training_steps = len(train_loader) * config.epochs
    warmup_steps = int(training_steps * 0.25)
    # lr_schedule = get_linear_schedule_with_warmup(optimizer,num_warmup_steps=warmup_steps,num_training_steps=training_steps)
    model,optimizer,_,lr_schedule = deepspeed.initialize(
        model = model,
        model_parameters=model.parameters(),
        config="ds_config.json"
    )

    # 训练开始
    train_step_losses,eval_step_losses,eval_metrics,best_cm = train(train_loader,val_loader,model,optimizer,lr_schedule,config.epochs,config.output_path,device)

    # 记录结果
    results = {
        "train_step_losses":train_step_losses,
        "eval_step_losses":eval_step_losses,
        "confusion_matrix":best_cm,
    }
    results.update(eval_metrics)
    results_save_path = os.path.join(config.output_path,"results.json")
    with open(results_save_path,'w',encoding='utf-8') as f:
        json.dump(results,f,indent=4,ensure_ascii=False)

    # 画图
    plot_results(results_save_path,config.output_path)

    # 保存配置
    with open(os.path.join(config.output_path,"config.json"),"w",encoding='utf-8') as f:
        json.dump(config.__dict__,f,indent=4,ensure_ascii=False)

    
if __name__ == "__main__":
    config = Config(epochs = 10)
    config.output_path = create_dirs(config.output_path)
    main(config)
    
    