# transfomer-based model
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import copy

# Input Embedding 词嵌入层
class EmbeddingLayer(nn.Module):
    def __init__(self, vocab_size, d_model):
        # 初始化方法，vocab_size是词汇表大小，d_model是嵌入维度
        super(EmbeddingLayer, self).__init__()
        # Embedding层，将词汇表大小映射到嵌入维度
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.emded_dim = d_model

    def forward(self, x):
        # 对嵌入进行缩放，乘以嵌入维度的平方根, 加速训练过程
        return self.embedding(x) * math.sqrt(self.emded_dim)  

# Positional Encoding 位置编码层
class PositionEncoding(nn.Module):
    def __init__(self, max_len, d_model):
        # 初始化方法，max_len是最大序列长度，d_model是嵌入维度
        super(PositionEncoding, self).__init__()
        # 创建一个位置编码矩阵，大小为(max_len, d_model)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)  # 位置索引
        div_term = torch.exp(torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model))  # 计算分母项
        pe[:, 0::2] = torch.sin(position * div_term)  # 偶数位置使用正弦函数
        pe[:, 1::2] = torch.cos(position * div_term)  # 奇数位置使用余弦函数
        pe = pe.unsqueeze(0)  # 扩展维度以适应批处理
        self.register_buffer('pe', pe)  # 将位置编码注册为缓冲区

    def forward(self, x):
        # 将输入的嵌入与位置编码相加
        return x + self.pe[:, :x.size(1), :]

# Attention 注意力机制
def Attention(query, key, value, mask=None):
    # 获取查询的维度
    dk = query.size(-1)  
    # 计算注意力分数
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(dk)  
    # 如果提供了掩码，则使用掩码将无效位置的分数设置为负无穷
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9) 
    # 对分数进行softmax归一化
    p_attn = torch.softmax(scores, dim=-1)  
    # 计算加权值
    return torch.matmul(p_attn, value), p_attn  # 返回加权值和注意力权重

# Multi-Head Attention 多头注意力机制
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        # 初始化方法，d_model是嵌入维度，num_heads是头数
        super(MultiHeadAttention, self).__init__()
        assert d_model % num_heads == 0, "嵌入维度必须能被注意力头数整除"
        self.d_k = d_model // num_heads  # 每个头的维度
        self.num_heads = num_heads
        # 定义线性层，用于将输入映射到查询、键和值
        self.linear_q = nn.Linear(d_model, d_model)
        self.linear_k = nn.Linear(d_model, d_model)
        self.linear_v = nn.Linear(d_model, d_model)
        self.linear_out = nn.Linear(d_model, d_model)  # 输出线性层
        self.attn = None  # 用于存储注意力权重

    def forward(self, query, key, value, mask=None):
        # 扩展掩码维度以适应多头注意力
        if mask is not None:
            mask = mask.unsqueeze(1)  
        # 获取批次大小和序列长度
        batch_size = query.size(0)
        # 将输入映射到查询、键和值，并分割成多个头
        query = self.linear_q(query).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        key = self.linear_k(key).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        value = self.linear_v(value).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        # 计算注意力
        # 调用前面定义的Attention函数，计算加权值和注意力权重
        x, self.attn = Attention(query, key, value, mask=mask)
        # 将多头的输出合并，并通过输出线性层
        x = x.transpose(1, 2).contiguous().view(batch_size, -1, self.num_heads * self.d_k)
        return self.linear_out(x)  # 返回最终的输出 

# Layer Normalization 层归一化
class LayerNorm(nn.Module):
    def __init__(self, features, eps=1e-6):
        # 初始化方法，features是特征维度，eps是一个小数用于数值稳定性
        super(LayerNorm, self).__init__()
        self.gamma = nn.Parameter(torch.ones(features))  # 可学习的缩放参数
        self.beta = nn.Parameter(torch.zeros(features))  # 可学习的偏移参数
        self.eps = eps  # 数值稳定性常数

    def forward(self, x):
        # 计算均值和标准差
        mean = x.mean(-1, keepdim=True)  
        std = x.std(-1, keepdim=True)  
        # 对输入进行归一化，并应用缩放和偏移
        return self.gamma * (x - mean) / (std + self.eps) + self.beta

# Position-wise Feed-Forward Networks 前馈神经网络
class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, ff_dim):
        # 初始化方法，d_model是嵌入维度，ff_dim是前馈网络的隐藏层维度
        super(PositionwiseFeedForward, self).__init__()
        # 定义两个线性层和一个ReLU激活函数
        self.linear1 = nn.Linear(d_model, ff_dim)
        self.linear2 = nn.Linear(ff_dim, d_model)
        self.relu = nn.ReLU()

    def forward(self, x):
        # 前馈网络的前向传播，先通过第一个线性层和ReLU激活函数，再通过第二个线性层
        return self.linear2(self.relu(self.linear1(x))) 
    
# Sublayer Connection 子层连接
class SublayerConnection(nn.Module):
    def __init__(self, size, dropout):
        # 初始化方法，size是特征维度，dropout是丢弃率
        super(SublayerConnection, self).__init__()
        self.norm = LayerNorm(size)  # 层归一化
        self.dropout = nn.Dropout(dropout)  # Dropout层

    def forward(self, x, sublayer):
        # 子层连接的前向传播，先进行层归一化，然后通过子层，最后添加残差连接并应用Dropout
        return x + self.dropout(sublayer(self.norm(x)))
    
# Encoder Layer 编码器层
class EncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, ff_dim, dropout):
        # 初始化方法，d_model是嵌入维度，num_heads是头数，ff_dim是前馈网络的隐藏层维度，dropout是丢弃率
        super(EncoderLayer, self).__init__()
        self.size = d_model 
        self.multi_attn = MultiHeadAttention(d_model, num_heads)  # 自注意力机制
        self.sublayer1 = SublayerConnection(d_model, dropout)  # 第一个子层连接
        self.feed_forward = PositionwiseFeedForward(d_model, ff_dim)  # 前馈神经网络
        self.sublayer2 = SublayerConnection(d_model, dropout)  # 第二个子层连接

    def forward(self, x, mask=None):
        # 编码器层的前向传播，先通过自注意力机制，再通过前馈神经网络
        x = self.sublayer1(x, lambda x: self.multi_attn(x, x, x, mask))  # 自注意力子层
        x = self.sublayer2(x, self.feed_forward)                         # 前馈网络子层
        return x 
    
# Decoder Layer 解码器层      
class DecoderLayer(nn.Module): 
    def __init__(self, d_model, num_heads, ff_dim, dropout): 
        # 初始化方法，d_model是嵌入维度，num_heads是头数，ff_dim是前馈网络的隐藏层维度，dropout是丢弃率
        super(DecoderLayer, self).__init__()
        self.size = d_model
        self.mask_attn = MultiHeadAttention(d_model, num_heads)       # 掩码注意力机制
        self.sublayer1 = SublayerConnection(d_model, dropout)         # 第一个子层连接
        self.mult_attn = MultiHeadAttention(d_model, num_heads)       # 自注意力机制
        self.sublayer2 = SublayerConnection(d_model, dropout)         # 第二个子层连接
        self.feed_forward = PositionwiseFeedForward(d_model, ff_dim)  # 前馈神经网络
        self.sublayer3 = SublayerConnection(d_model, dropout)         # 第三个子层连接

    def forward(self, x, memory, src_mask, tgt_mask):
        # 解码器层的前向传播，先通过掩码注意力机制，再通过子层连接，最后通过前馈神经网络
        x = self.sublayer1(x, lambda x: self.mask_attn(x, x, x, tgt_mask))
        x = self.sublayer2(x, lambda x: self.mult_attn(x, memory, memory, src_mask))
        x = self.sublayer3(x, self.feed_forward)
        return x 

# clones function
def clones(module, N):
    # 复制N个相同的模块，并放入ModuleList中方便模型管理参数
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])

# encoder transformer编码器
class Encoder(nn.Module):
    def __init__(self, layer, N):
        # 初始化方法，layer是编码器层，N是编码器层的数量
        super(Encoder, self).__init__()
        self.layers = clones(layer, N)
        self.norm = LayerNorm(layer.size)

    def forward(self, x, mask):
        # 编码器的前向传播，依次通过N个编码器层，最后进行层归一化
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)
    
# decoder transformer解码器
class Decoder(nn.Module):
    def __init__(self, layer, N):
        # 初始化方法，layer是解码器层，N是解码器层的数量
        super(Decoder, self).__init__()
        self.layers = clones(layer, N)
        self.norm = LayerNorm(layer.size)

    def forward(self, x, memory, src_mask, tgt_mask):
        # 解码器的前向传播，依次通过N个解码器层，最后进行层归一化
        for layer in self.layers:
            x = layer(x, memory, src_mask, tgt_mask)
        return self.norm(x) 

# Generator 生成器
class Generator(nn.Module):
    def __init__(self, d_model, vocab):
        # 初始化方法，d_model是模型维度，vocab是目标词汇表大小
        super(Generator, self).__init__()
        self.proj = nn.Linear(d_model, vocab)

    def forward(self, x):
        # 生成器的前向传播，将模型输出映射到词汇表维度，并计算log_softmax概率
        return F.log_softmax(self.proj(x), dim=-1)

# transformer模型
class Transformer(nn.Module):
    def __init__(self, encoder, decoder, src_pad_idx, tgt_pad_idx, generator):
        # 初始化方法，encoder是编码器，decoder是解码器，src_pad_idx和tgt_pad_idx是填充标记索引，generator是生成器
        super().__init__()
        self.encoder = encoder          # 编码器模块
        self.decoder = decoder          # 解码器模块
        self.src_pad_idx = src_pad_idx  # 源序列填充标记索引
        self.tgt_pad_idx = tgt_pad_idx  # 目标序列填充标记索引
        self.generator = generator      # 输出生成器模块
    
    def encode(self, src, src_mask):
        # 编码过程，将源序列和源序列掩码输入编码器
        return self.encoder(src, src_mask)
    
    def decode(self, tgt, memory, src_mask, tgt_mask):
        # 解码过程，将目标序列、编码器输出和掩码输入解码器
        return self.decoder(tgt, memory, src_mask, tgt_mask)
    
    def forward(self, src, tgt, src_mask, tgt_mask):
        # transformer模型的前向传播，先编码源序列，再解码目标序列，最后生成词汇表概率
        memory = self.encode(src, src_mask)
        output = self.decode(tgt, memory, src_mask, tgt_mask) 
        return self.generator(output)
