import torch
from datasets import load_dataset
from transformers import AutoTokenizer
from torch.utils.data import DataLoader,DistributedSampler

DATA_PATH = "/mnt/d/Datasets/dair-ai_emotion"
TOKENIZER_PATH = "/mnt/d/Models/bert-base-uncased"
MAX_LENGHT = 60
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH)
dataset = load_dataset(DATA_PATH)
FEATURE_NAMES = dataset["train"].features['label'].names # ['sadness', 'joy', 'love', 'anger', 'fear', 'surprise']
# train_set = dataset['train']
# val_set = dataset['validation']
# test_set = dataset['test']

def preprocessed(sample):
    sample = tokenizer(sample["text"],max_length=MAX_LENGHT,truncation=True,padding="max_length")
    return {
        "input_ids":sample["input_ids"],
        "attention_mask":sample["attention_mask"]
    }

train_processed = dataset["train"].map(preprocessed,batched=True,remove_columns=["text"])
val_processed = dataset["validation"].map(preprocessed,batched=True,remove_columns=["text"])
test_processed = dataset["test"].map(preprocessed,batched=True)

def collate_fn(batch):
    label = []
    input_ids = []
    attention_mask = []
    for sample in batch:
        label.append(sample['label'])
        input_ids.append(sample['input_ids'])
        attention_mask.append(sample['attention_mask'])
    return{
        "label":torch.tensor(label,dtype=torch.int),
        "input_ids":torch.tensor(input_ids,dtype=torch.int),
        "attention_mask":torch.tensor(attention_mask,dtype=torch.bool)
    }

def dataLoader(dataset,batch_size=2,shuffle=False,num_workers=0,pin_memory=False):
    return DataLoader(dataset,batch_size=batch_size,shuffle=shuffle,num_workers=num_workers,pin_memory=pin_memory,collate_fn=collate_fn)

def dis_dataLoader(dataset,batch_size=2,shuffle=False,num_workers=0,pin_memory=False):
    sampler = DistributedSampler(dataset,shuffle=shuffle)
    return DataLoader(dataset,batch_size=batch_size,sampler=sampler,num_workers=num_workers,pin_memory=pin_memory,collate_fn=collate_fn)
