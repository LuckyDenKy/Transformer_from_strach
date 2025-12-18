import argparse
import json
import os
import torch

from model import build_model
from train import Config,set_seed,evaluate
from dataset import test_processed,dataLoader
from utils import plot_results

if __name__ == "__main__":
    '''
    命令
    cd /mnt/c/Users/liuhz/Desktop/files/projects/Transformer_From_Strach/training
    python run_testSet.py --resume_path "output/2025-12-17_14-41-56"
    '''

    parser = argparse.ArgumentParser(description="Test dataset for evaluation")
    parser.add_argument("--resume_path",type=str,default="",required=True,help="Path to resume dir")
    args = parser.parse_args()

    save_path = os.path.join(args.resume_path,"test")
    os.makedirs(save_path,exist_ok=True)
    with open(os.path.join(args.resume_path,"config.json"),"r",encoding='utf-8') as f:
        config_dict = json.load(f)
    config = Config(**config_dict)
    
    set_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 数据
    test_loader = dataLoader(test_processed,config.val_batch_size,shuffle=False,num_workers=config.num_workers,pin_memory=True)

    # 模型
    model = build_model(config).to(device)
    model.load_state_dict(torch.load(os.path.join(args.resume_path,"best_model.pth"),map_location=device))

    # 测试集测试
    test_step_losses = []
    test_metrics = {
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
    test_step_loss,metrics_results,cm = evaluate(test_loader,model,device)
    test_step_losses.extend(test_step_loss)
    for key,value in metrics_results.items():
        test_metrics[key].append(value)
    
    # 记录结果
    results = {
        "test_step_losses":test_step_losses,
        "confusion_matrix":cm,
    }
    results.update(metrics_results)
    results_save_path = os.path.join(save_path,"results.json")
    with open(results_save_path,'w',encoding='utf-8') as f:
        json.dump(results,f,indent=4,ensure_ascii=False)

    # 画图
    plot_results(results_save_path,save_path,is_test=True)

    print(f"测试结果保存到了: {save_path}")