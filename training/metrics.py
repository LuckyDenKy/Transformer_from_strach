import numpy as np

def compute_metrics(preds:list,labels:list):
    '''
    计算Weighted precision、Weighted recall、Weighted f1-score、Macro precision、Macro recall、Macro f1-score、Micro precision、Micro recall和Micro f1-score
    '''
    preds = np.array(preds)
    labels = np.array(labels)

    num_classes = len(np.unique(np.concatenate([preds,labels])))
    classes = np.arange(num_classes)

    # 计算混淆矩阵(所有指标的基础)
    C = len(classes)
    cm = np.zeros((C,C),dtype=int)

    # 填充混淆矩阵
    for i in range(len(labels)):
        true = labels[i]
        pred = preds[i]
        cm[true,pred] += 1  # cm[i,j]表示真实为i，预测为j的样本数
    
    # 计算每个类别的TP，FP，FN
    tp = np.diag(cm) # shape: (C,)
    fp = cm.sum(axis=0)-tp # 预测为 j 但真实不是 j
    fn = cm.sum(axis=1)-tp # 真实为 i 但预测不是 i

    # 计算每个类别的Precision Recall F1
    precision_per_class = np.where(tp+fp>0,tp/(tp+fp),0.0)
    recall_per_class = np.where(tp+fn>0,tp/(tp+fn),0.0)
    f1_per_class = np.where(
        precision_per_class+recall_per_class>0,
        2*(precision_per_class*recall_per_class) / (precision_per_class+recall_per_class),
        0.0
    )

    # 计算 Macro Micro Weighted
    ## Macro:简单平均（不考虑类别频率）
    macro_precision = np.mean(precision_per_class)
    macro_recall = np.mean(recall_per_class)
    macro_f1 = np.mean(f1_per_class)

    ## Micro:全局计算（等价于 Accuracy，但在多标签中不同）
    total_tp = tp.sum()
    total_fp = fp.sum()
    total_fn = fn.sum()

    micro_precision = total_tp / (total_tp+total_fp) if (total_tp+total_fp) > 0 else 0.0
    micro_recall = total_tp / (total_tp+total_fn) if (total_tp+total_fn) > 0 else 0.0
    micro_f1 = (2 * (micro_precision*micro_recall) / (micro_precision + micro_recall)) if (micro_precision + micro_recall) > 0 else 0.0

    ## Weighted:按每个类别的支持度（样本数）加权平均
    support = cm.sum(axis=1) # 每个类的真实数量
    weighted_precision = np.average(precision_per_class,weights=support)
    weighted_recall = np.average(recall_per_class,weights=support)
    weighted_f1 = np.average(f1_per_class,weights=support)

    results = {
        "macro_precision":float(macro_precision),
        "macro_recall":float(macro_recall),
        "macro_f1":float(macro_f1),
        "micro_precision":float(micro_precision),
        "micro_recall":float(micro_recall),
        "micro_f1":float(micro_f1),
        "weighted_precision":float(weighted_precision),
        "weighted_recall":float(weighted_recall),
        "weighted_f1":float(weighted_f1),
    }
    return results,cm.tolist()