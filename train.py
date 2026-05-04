import torch

import config
from model.train_utils import (
    build_dataloader,
    build_model,
    evaluate_loss,
    load_tokenizer,
    save_checkpoint,
    train_one_epoch,
)


# 训练入口
def main():
    # 加载分词器
    src_tokenizer = load_tokenizer(config.SRC_TOKENIZER_PATH)
    tgt_tokenizer = load_tokenizer(config.TGT_TOKENIZER_PATH)

    src_vocab_size = src_tokenizer.get_piece_size()
    tgt_vocab_size = tgt_tokenizer.get_piece_size()

    print(f"训练设备: {config.DEVICE}")
    print(f"源语言词表大小: {src_vocab_size}")
    print(f"目标语言词表大小: {tgt_vocab_size}")

    # 创建数据加载器
    train_loader = build_dataloader(
        config.TRAIN_JSON,
        src_tokenizer,
        tgt_tokenizer,
        config,
        shuffle=True,
        limit=config.TRAIN_LIMIT,
    )
    valid_loader = build_dataloader(
        config.VALID_JSON,
        src_tokenizer,
        tgt_tokenizer,
        config,
        shuffle=False,
        limit=config.VALID_LIMIT,
    )

    # 创建模型和优化器
    model = build_model(config, src_vocab_size, tgt_vocab_size).to(config.DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)

    best_loss = float("inf")

    # 开始训练
    for epoch in range(1, config.EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, config, epoch)
        valid_loss, valid_ppl, valid_acc = evaluate_loss(model, valid_loader, config, desc="验证")

        print(
            f"Epoch {epoch}: "
            f"train_loss={train_loss:.4f}, "
            f"valid_loss={valid_loss:.4f}, "
            f"valid_ppl={valid_ppl:.4f}, "
            f"valid_acc={valid_acc:.4f}"
        )

        save_checkpoint(config.LAST_MODEL_PATH, model, optimizer, epoch, best_loss)

        if valid_loss < best_loss:
            best_loss = valid_loss
            save_checkpoint(config.BEST_MODEL_PATH, model, optimizer, epoch, best_loss)
            print(f"保存最优模型: {config.BEST_MODEL_PATH}")

    print("训练完成")


if __name__ == "__main__":
    main()
