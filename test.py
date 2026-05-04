import torch

import config
from model.train_utils import (
    build_dataloader,
    build_model,
    evaluate_loss,
    load_checkpoint,
    load_tokenizer,
    translate_sentence,
)


# 测试入口
def main():
    # 加载分词器
    src_tokenizer = load_tokenizer(config.SRC_TOKENIZER_PATH)
    tgt_tokenizer = load_tokenizer(config.TGT_TOKENIZER_PATH)

    src_vocab_size = src_tokenizer.get_piece_size()
    tgt_vocab_size = tgt_tokenizer.get_piece_size()

    # 创建模型并加载权重
    model = build_model(config, src_vocab_size, tgt_vocab_size).to(config.DEVICE)
    checkpoint = load_checkpoint(config.BEST_MODEL_PATH, model, device=config.DEVICE)
    print(f"加载模型: {config.BEST_MODEL_PATH}")
    print(f"模型epoch: {checkpoint.get('epoch')}")

    # 计算测试集loss、困惑度和token准确率
    test_loader = build_dataloader(
        config.TEST_JSON,
        src_tokenizer,
        tgt_tokenizer,
        config,
        shuffle=False,
        limit=config.TEST_LIMIT,
    )
    test_loss, test_ppl, test_acc = evaluate_loss(model, test_loader, config, desc="测试")

    print(f"test_loss: {test_loss:.4f}")
    print(f"test_ppl : {test_ppl:.4f}")
    print(f"token_acc: {test_acc:.4f}")

    # 计算BLEU分数，样本数可以在config.py中调整
    bleu_score = evaluate_bleu(model, src_tokenizer, tgt_tokenizer)
    print(f"BLEU: {bleu_score:.2f}")


# 计算BLEU分数
def evaluate_bleu(model, src_tokenizer, tgt_tokenizer):
    # 使用贪心解码在测试集上计算BLEU
    import json
    import sacrebleu

    with open(config.TEST_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    if config.BLEU_SAMPLES is not None:
        data = data[:config.BLEU_SAMPLES]

    preds = []
    refs = []

    for item in data:
        pred = translate_sentence(model, item["src"], src_tokenizer, tgt_tokenizer, config)
        preds.append(pred)
        refs.append(item["tgt"])

    return sacrebleu.corpus_bleu(preds, [refs]).score


if __name__ == "__main__":
    with torch.no_grad():
        main()
