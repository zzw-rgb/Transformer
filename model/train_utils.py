import json
import math
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from model.tf_model import (
    Decoder,
    DecoderLayer,
    EmbeddingLayer,
    Encoder,
    EncoderLayer,
    Generator,
    PositionEncoding,
    Transformer,
)


# 加载SentencePiece分词器
def load_tokenizer(model_path):
    # 初始化方法，model_path是分词器模型路径
    import sentencepiece as spm

    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"找不到分词器模型: {model_path}")

    tokenizer = spm.SentencePieceProcessor()
    tokenizer.load(str(model_path))
    return tokenizer


# 翻译数据集
class TranslationDataset(Dataset):
    def __init__(self, json_path, src_tokenizer, tgt_tokenizer, max_len, limit=None):
        # 初始化方法，json_path是数据文件路径，src_tokenizer和tgt_tokenizer是源语言和目标语言分词器
        json_path = Path(json_path)
        if not json_path.exists():
            raise FileNotFoundError(f"找不到数据文件: {json_path}")

        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if limit is not None:
            data = data[:limit]

        self.data = data
        self.src_tokenizer = src_tokenizer
        self.tgt_tokenizer = tgt_tokenizer
        self.max_len = max_len

    def __len__(self):
        # 返回数据集样本数量
        return len(self.data)

    def __getitem__(self, index):
        # 读取一条样本，并把中文和英文文本转换成token id
        item = self.data[index]
        src_text = item["src"]
        tgt_text = item["tgt"]

        src_ids = encode_text(self.src_tokenizer, src_text, self.max_len)
        tgt_ids = encode_text(self.tgt_tokenizer, tgt_text, self.max_len)

        return {
            "src_ids": src_ids,
            "tgt_ids": tgt_ids,
            "src_text": src_text,
            "tgt_text": tgt_text,
        }


# 完整翻译模型
class TranslationModel(nn.Module):
    def __init__(self, transformer, src_vocab_size, tgt_vocab_size, d_model, max_len, dropout):
        # 初始化方法，transformer是基础模型，src_vocab_size和tgt_vocab_size是源语言和目标语言词表大小
        super(TranslationModel, self).__init__()
        self.src_embedding = EmbeddingLayer(src_vocab_size, d_model)
        self.tgt_embedding = EmbeddingLayer(tgt_vocab_size, d_model)
        self.src_position = PositionEncoding(max_len, d_model)
        self.tgt_position = PositionEncoding(max_len, d_model)
        self.dropout = nn.Dropout(dropout)
        self.transformer = transformer

    def encode(self, src, src_mask):
        # 编码过程，先进行词嵌入和位置编码，再输入编码器
        src = self.dropout(self.src_position(self.src_embedding(src)))
        return self.transformer.encode(src, src_mask)

    def decode(self, tgt, memory, src_mask, tgt_mask):
        # 解码过程，先进行词嵌入和位置编码，再输入解码器
        tgt = self.dropout(self.tgt_position(self.tgt_embedding(tgt)))
        return self.transformer.decode(tgt, memory, src_mask, tgt_mask)

    def forward(self, src, tgt, src_mask, tgt_mask):
        # 前向传播，输入token id并输出目标词表上的log概率
        memory = self.encode(src, src_mask)
        output = self.decode(tgt, memory, src_mask, tgt_mask)
        return self.transformer.generator(output)


# 编码文本
def encode_text(tokenizer, text, max_len, bos_id=2, eos_id=3):
    # 将文本编码成token id，并添加bos和eos
    ids = tokenizer.encode(text, out_type=int)
    ids = ids[:max_len - 2]
    return [bos_id] + ids + [eos_id]


# 填充序列
def pad_sequence(ids, max_len, pad_id):
    # 把不同长度的序列补齐到同一个长度
    return ids + [pad_id] * (max_len - len(ids))


# batch整理函数
def collate_fn(batch, pad_id=0):
    # 把一个batch中的样本整理成张量
    src_max_len = max(len(item["src_ids"]) for item in batch)
    tgt_max_len = max(len(item["tgt_ids"]) for item in batch)

    src = [pad_sequence(item["src_ids"], src_max_len, pad_id) for item in batch]
    tgt = [pad_sequence(item["tgt_ids"], tgt_max_len, pad_id) for item in batch]

    src = torch.tensor(src, dtype=torch.long)
    tgt = torch.tensor(tgt, dtype=torch.long)

    return {
        "src": src,
        "tgt_input": tgt[:, :-1],
        "tgt_output": tgt[:, 1:],
        "src_text": [item["src_text"] for item in batch],
        "tgt_text": [item["tgt_text"] for item in batch],
    }


# 创建数据加载器
def build_dataloader(json_path, src_tokenizer, tgt_tokenizer, config, shuffle=False, limit=None):
    # 根据json数据创建DataLoader
    dataset = TranslationDataset(
        json_path=json_path,
        src_tokenizer=src_tokenizer,
        tgt_tokenizer=tgt_tokenizer,
        max_len=config.MAX_LEN,
        limit=limit,
    )

    return DataLoader(
        dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=shuffle,
        num_workers=config.NUM_WORKERS,
        collate_fn=lambda batch: collate_fn(batch, config.PAD_ID),
    )


# 创建源序列mask
def make_src_mask(src, pad_id):
    # 生成源序列mask，pad位置为False
    return (src != pad_id).unsqueeze(1)


# 创建后续位置mask
def subsequent_mask(size, device):
    # 生成下三角mask，防止解码器看到未来位置
    mask = torch.triu(torch.ones(size, size, device=device), diagonal=1).bool()
    return ~mask


# 创建目标序列mask
def make_tgt_mask(tgt, pad_id):
    # 生成目标序列mask，同时屏蔽pad位置和未来位置
    tgt_pad_mask = (tgt != pad_id).unsqueeze(1)
    tgt_sub_mask = subsequent_mask(tgt.size(1), tgt.device).unsqueeze(0)
    return tgt_pad_mask & tgt_sub_mask


# 构建模型
def build_model(config, src_vocab_size, tgt_vocab_size):
    # 根据配置参数创建完整的Transformer翻译模型
    encoder_layer = EncoderLayer(config.D_MODEL, config.NUM_HEADS, config.FF_DIM, config.DROPOUT)
    decoder_layer = DecoderLayer(config.D_MODEL, config.NUM_HEADS, config.FF_DIM, config.DROPOUT)

    encoder = Encoder(encoder_layer, config.NUM_LAYERS)
    decoder = Decoder(decoder_layer, config.NUM_LAYERS)
    generator = Generator(config.D_MODEL, tgt_vocab_size)

    transformer = Transformer(
        encoder=encoder,
        decoder=decoder,
        src_pad_idx=config.PAD_ID,
        tgt_pad_idx=config.PAD_ID,
        generator=generator,
    )

    model = TranslationModel(
        transformer=transformer,
        src_vocab_size=src_vocab_size,
        tgt_vocab_size=tgt_vocab_size,
        d_model=config.D_MODEL,
        max_len=config.MAX_LEN,
        dropout=config.DROPOUT,
    )

    init_parameters(model)
    return model


# 初始化模型参数
def init_parameters(model):
    # 对模型中维度大于1的参数使用Xavier初始化
    for parameter in model.parameters():
        if parameter.dim() > 1:
            nn.init.xavier_uniform_(parameter)


# 计算损失
def compute_loss(log_probs, target, pad_id):
    # 计算忽略pad位置后的NLLLoss
    vocab_size = log_probs.size(-1)
    loss = nn.functional.nll_loss(
        log_probs.reshape(-1, vocab_size),
        target.reshape(-1),
        ignore_index=pad_id,
        reduction="sum",
    )
    token_count = (target != pad_id).sum().clamp_min(1)
    return loss / token_count


# 训练一个epoch
def train_one_epoch(model, dataloader, optimizer, config, epoch):
    # 模型训练过程，返回平均损失
    model.train()
    device = torch.device(config.DEVICE)
    total_loss = 0.0
    total_tokens = 0

    progress = tqdm(dataloader, desc=f"训练 Epoch {epoch}", ncols=100)
    for batch in progress:
        src = batch["src"].to(device)
        tgt_input = batch["tgt_input"].to(device)
        tgt_output = batch["tgt_output"].to(device)

        src_mask = make_src_mask(src, config.PAD_ID)
        tgt_mask = make_tgt_mask(tgt_input, config.PAD_ID)

        optimizer.zero_grad()
        log_probs = model(src, tgt_input, src_mask, tgt_mask)
        loss = compute_loss(log_probs, tgt_output, config.PAD_ID)
        loss.backward()

        if config.CLIP_GRAD is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.CLIP_GRAD)

        optimizer.step()

        token_count = (tgt_output != config.PAD_ID).sum().item()
        total_loss += loss.item() * token_count
        total_tokens += token_count
        progress.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / max(total_tokens, 1)


# 验证模型
@torch.no_grad()
def evaluate_loss(model, dataloader, config, desc="验证"):
    # 在验证集或测试集上计算平均损失和困惑度
    model.eval()
    device = torch.device(config.DEVICE)
    total_loss = 0.0
    total_tokens = 0
    correct_tokens = 0

    for batch in tqdm(dataloader, desc=desc, ncols=100):
        src = batch["src"].to(device)
        tgt_input = batch["tgt_input"].to(device)
        tgt_output = batch["tgt_output"].to(device)

        src_mask = make_src_mask(src, config.PAD_ID)
        tgt_mask = make_tgt_mask(tgt_input, config.PAD_ID)

        log_probs = model(src, tgt_input, src_mask, tgt_mask)
        loss = compute_loss(log_probs, tgt_output, config.PAD_ID)

        pred = log_probs.argmax(dim=-1)
        non_pad = tgt_output != config.PAD_ID
        correct_tokens += ((pred == tgt_output) & non_pad).sum().item()

        token_count = non_pad.sum().item()
        total_loss += loss.item() * token_count
        total_tokens += token_count

    avg_loss = total_loss / max(total_tokens, 1)
    ppl = math.exp(min(avg_loss, 20))
    token_acc = correct_tokens / max(total_tokens, 1)
    return avg_loss, ppl, token_acc


# 贪心解码
@torch.no_grad()
def greedy_decode(model, src, src_mask, max_len, bos_id, eos_id, pad_id, device):
    # 使用贪心策略逐个生成目标语言token
    model.eval()
    memory = model.encode(src, src_mask)
    ys = torch.full((src.size(0), 1), bos_id, dtype=torch.long, device=device)

    for _ in range(max_len - 1):
        tgt_mask = make_tgt_mask(ys, pad_id)
        out = model.decode(ys, memory, src_mask, tgt_mask)
        log_probs = model.transformer.generator(out[:, -1])
        next_word = log_probs.argmax(dim=-1).unsqueeze(1)
        ys = torch.cat([ys, next_word], dim=1)

        if (next_word == eos_id).all():
            break

    return ys


# 翻译一句话
def translate_sentence(model, sentence, src_tokenizer, tgt_tokenizer, config):
    # 输入中文句子，输出英文翻译结果
    device = torch.device(config.DEVICE)
    model.eval()

    src_ids = encode_text(src_tokenizer, sentence, config.MAX_LEN, config.BOS_ID, config.EOS_ID)
    src = torch.tensor([src_ids], dtype=torch.long, device=device)
    src_mask = make_src_mask(src, config.PAD_ID)

    pred_ids = greedy_decode(
        model=model,
        src=src,
        src_mask=src_mask,
        max_len=config.DECODE_MAX_LEN,
        bos_id=config.BOS_ID,
        eos_id=config.EOS_ID,
        pad_id=config.PAD_ID,
        device=device,
    )[0].tolist()

    pred_ids = clean_ids(pred_ids, config.PAD_ID, config.BOS_ID, config.EOS_ID)
    return tgt_tokenizer.decode(pred_ids)


# 清理特殊token
def clean_ids(ids, pad_id, bos_id, eos_id):
    # 去掉bos、eos和pad，得到真正需要解码的token id
    result = []
    for token_id in ids:
        if token_id == bos_id or token_id == pad_id:
            continue
        if token_id == eos_id:
            break
        result.append(token_id)
    return result


# 保存模型
def save_checkpoint(path, model, optimizer, epoch, best_loss):
    # 保存模型参数、优化器参数和训练状态
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
            "epoch": epoch,
            "best_loss": best_loss,
        },
        path,
    )


# 加载模型
def load_checkpoint(path, model, optimizer=None, device="cpu"):
    # 加载模型参数，如果传入优化器则同时恢复优化器参数
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"找不到模型权重: {path}")

    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    if optimizer is not None and checkpoint.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    return checkpoint
