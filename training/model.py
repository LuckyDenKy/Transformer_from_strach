# Transformer toy model
import torch
import torch.nn as nn

from utils import softmax

class TestModel(nn.Module):
    def __init__(self,vocab_size,embedding_dim,classes=6):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size,embedding_dim)
        self.linear1 = nn.Linear(embedding_dim,classes)
    
    def forward(self,input_ids,attention_mask=None):
        x = self.embedding(input_ids)
        logits = self.linear1(x).mean(dim=1)
        return logits

class MultiHeadAttention(nn.Module):
    def __init__(self,hidden_dim,num_heads,dropout=0.1):
        super().__init__()
        assert hidden_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.q_proj = nn.Linear(hidden_dim,hidden_dim)
        self.k_proj = nn.Linear(hidden_dim,hidden_dim)
        self.v_proj = nn.Linear(hidden_dim,hidden_dim)
        self.dropout = nn.Dropout(dropout)

        self.o_proj = nn.Linear(hidden_dim,hidden_dim)
    
    def forward(self,x,key_padding_mask=None):
        b,seq_len,_ = x.shape
        # Q K V
        Q = self.q_proj(x).view(b,seq_len,self.num_heads,self.head_dim).permute(0,2,1,3)
        K = self.k_proj(x).view(b,seq_len,self.num_heads,self.head_dim).permute(0,2,1,3)
        V = self.v_proj(x).view(b,seq_len,self.num_heads,self.head_dim).permute(0,2,1,3)

        # attn_score = log_softmax(
        #     Q @ K.transpose(-2,-1) / (K.size(-1) ** 0.5),dim=-1
        # )
        attn_weights = Q @ K.transpose(-2,-1) / (K.size(-1)**0.5)
        if key_padding_mask is not None:
            key_mask = (key_padding_mask == 0)
            key_mask = key_mask.unsqueeze(1).unsqueeze(2)
            attn_weights = attn_weights.masked_fill(key_mask,float('-inf'))
        attn_score = softmax(attn_weights,dim=-1)
        attn_out = self.dropout(attn_score @ V).transpose(1,2).contiguous().view(b,seq_len,-1)
        output = self.o_proj(attn_out)
        return output

class FeedForwardNetwork(nn.Module):
    def __init__(self,hidden_dim,inter_dim,dropout=0.1):
        super().__init__()
        self.linear1 = nn.Linear(hidden_dim,inter_dim)
        self.act_fun = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(inter_dim,hidden_dim)

    def forward(self,x):
        x = self.linear1(x)
        x = self.act_fun(x)
        x = self.dropout(x)
        x = self.linear2(x)
        return x

class EncoderLayer(nn.Module):
    def __init__(self,config):
        super().__init__()
        # 注意力层
        self.attn = MultiHeadAttention(config.hidden_dim,config.num_heads,config.dropout)
        # 层归一化
        self.layer_norm1 = nn.LayerNorm(config.hidden_dim)
        # FFN
        self.ffn = FeedForwardNetwork(config.hidden_dim,config.ffn_inter_dim,config.dropout)
        # 层归一化
        self.layer_norm2 = nn.LayerNorm(config.hidden_dim)

    def forward(self,x,key_padding_mask=None):
        attn_out = self.attn(x,key_padding_mask)
        x = self.layer_norm1(x+attn_out)
        ffn_out = self.ffn(x)
        x = self.layer_norm2(x+ffn_out)
        return x

class Encoder(nn.Module):
    def __init__(self,config):
        super().__init__()
        self.layers = nn.ModuleList([
            EncoderLayer(config)
            for _ in range(config.num_layers)
        ])

    def forward(self,x,key_padding_mask=None):
        output = x
        for layer in self.layers:
            output = layer(output,key_padding_mask)
        return output

class MyBert(nn.Module):
    def __init__(self,config):
        super().__init__()
        # embedding 层
        self.embedding = nn.Embedding(config.vocab_size,config.hidden_dim)

        # 可学习的位置编码
        self.position_emd = nn.Parameter(torch.rand(config.max_position_length,config.hidden_dim))

        # 编码器（多个编码器层）
        self.encoder = Encoder(config)

        # 输出投影层
        self.out_proj = nn.Linear(config.hidden_dim,config.classes)
        
    def forward(self,input_ids,attention_mask=None):
        b,seq_len = input_ids.shape
        input_embeddings = self.embedding(input_ids)
        pos_embeddings = self.position_emd[:seq_len,:].unsqueeze(0)
        input_embeddings = input_embeddings + pos_embeddings
        
        x = self.encoder(input_embeddings,attention_mask)
        cls_x = x[:,0,:]
        logits = self.out_proj(cls_x)
        return logits


def build_model(config):
    return MyBert(config)

if __name__ == "__main__":
    # layer = nn.AvgPool1d()
    # x = torch.rand((2,5,16))
    # out = layer(x)
    # print(out)
    from train import Config
    config = Config()
    x = [
        [2,3,44,1],
        [1,5,6,2]
    ]
    x = torch.tensor(x,dtype=torch.int)
    mask = [
        [1,1,0,0],
        [1,0,0,0]
    ]
    mask = torch.tensor(mask,dtype=torch.int)
    model = build_model(config)
    logits = model(x,mask)
    print(logits.shape)