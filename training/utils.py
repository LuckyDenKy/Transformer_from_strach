import torch
from datetime import datetime
import os
import matplotlib.pyplot as plt
import json
import numpy as np
import seaborn as sns

def smooth_curve(data,window_size=20):
    '''对一维数据做移动平均距离'''
    padded = np.pad(data,(window_size//2,window_size//2),mode='edge')
    smoothed = np.convolve(padded,np.ones(window_size)/window_size,mode='valid')
    return smoothed

def plot_results(result_json=None,save_path=None,is_test=False):
    '''输入训练结果输出的results.json'''
    if result_json is None:
        return
    with open(result_json,"r",encoding='utf-8') as f:
        results = json.load(f)
    
    # train/eval loss
    def plot_train_eval_loss(train_losses,eval_losses):
        plt.figure(figsize=(8,5))
        smooth_train_losses = smooth_curve(train_losses,window_size=50)
        smooth_eval_losses = smooth_curve(eval_losses,window_size=50)
        plt.plot(train_losses,color="blue",alpha=0.2)
        plt.plot(eval_losses,color="orange",alpha=0.2)
        plt.plot(smooth_train_losses,label="train",color="blue",alpha=1)
        plt.plot(smooth_eval_losses,label="eval",color="orange",alpha=1)

        plt.legend()
        plt.title("train/eval step loss")
        plt.xlabel("step")
        plt.tight_layout()
        plt.savefig(os.path.join(save_path,"Losses.png"),dpi=300)
        plt.close()
    
    def plot_test_loss(test_losses):
        plt.figure(figsize=(8,5))
        smooth_test_losses = smooth_curve(test_losses,window_size=50)
        plt.plot(test_losses,color="green",alpha=0.2)
        plt.plot(smooth_test_losses,label="test",color="green",alpha=1)

        plt.legend()
        plt.title("test step loss")
        plt.xlabel("step")
        plt.tight_layout()
        plt.savefig(os.path.join(save_path,"Losses.png"),dpi=300)
        plt.close()
    
    def plot_metrics(macro_precision,macro_recall,macro_f1,micro_precision,micro_recall,micro_f1,weighted_precision,weighted_recall,weighted_f1):
        linewidth = 1.5
        fig,ax = plt.subplots(nrows=1,ncols=3,figsize=(15,5))
        
        ax[0].plot(macro_precision,label="ma_p",linewidth=linewidth)
        ax[0].plot(macro_recall,label="ma_r",linewidth=linewidth)
        ax[0].plot(macro_f1,label="ma_f1",linewidth=linewidth)
        ax[0].legend()
        
        ax[1].plot(micro_precision,label="mi_p",linewidth=linewidth)
        ax[1].plot(micro_recall,label="mi_r",linewidth=linewidth)
        ax[1].plot(micro_f1,label="mi_f1",linewidth=linewidth)
        ax[1].legend()

        ax[2].plot(weighted_precision,label="w_p",linewidth=linewidth)
        ax[2].plot(weighted_recall,label="w_r",linewidth=linewidth)
        ax[2].plot(weighted_f1,label="w_f1",linewidth=linewidth)
        ax[2].legend()

        fig.suptitle("metrics vs epoch")
        fig.supxlabel("epoch")

        plt.tight_layout()
        plt.savefig(os.path.join(save_path,"metrics.png"),dpi=300)
        plt.close()
    
    def plot_cm(cm):
        cm = np.array(cm)
        plt.figure(figsize=(6,5))
        sns.heatmap(cm,annot=True,fmt='d',cmap='Blues')
        plt.title('Confusion Matrix')
        plt.xticks([])
        plt.yticks([])
        plt.tight_layout()
        plt.savefig(os.path.join(save_path,"confusion_matrix.png"),dpi=300)
        plt.close()
    if is_test:
        plot_test_loss(results["test_step_losses"])
    else:
        plot_train_eval_loss(results["train_step_losses"],results["eval_step_losses"])
        plot_metrics(
            results["macro_precision"],
            results["macro_recall"],
            results["macro_f1"],
            results["micro_precision"],
            results["micro_recall"],
            results["micro_f1"],
            results["weighted_precision"],
            results["weighted_recall"],
            results["weighted_f1"],
        )
    plot_cm(results["confusion_matrix"])

def create_dirs(path):
    time_str = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    path = os.path.join(path,time_str)
    os.makedirs(path)
    return path

def log_softmax(logits,dim=-1):
    max_val,_ = torch.max(logits,dim=dim,keepdim=True)
    logits_stable = logits - max_val

    log_sum = torch.log(torch.sum(torch.exp(logits_stable),dim=dim,keepdim=True))
    return logits_stable - log_sum

def cross_entropy_loss(logits,label):
    log_probs = log_softmax(logits,dim=-1)
    nll = -log_probs[torch.arange(logits.size(0)),label]
    return nll.mean()

def softmax(x:torch.Tensor,dim=-1):
    exp_x = torch.exp(x)
    res = exp_x / exp_x.sum(dim=dim,keepdim=True)
    return res

if __name__ =="__main__":
    result_json = "/mnt/c/Users/liuhz/Desktop/files/projects/Transformer_From_Strach/training/output/2025-12-17_14-41-56/results.json"
    save_path = "/mnt/c/Users/liuhz/Desktop/files/projects/Transformer_From_Strach/training/output/2025-12-17_14-41-56"
    plot_results(result_json,save_path)