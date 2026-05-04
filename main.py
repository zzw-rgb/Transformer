import config
from model.train_utils import build_model, load_checkpoint, load_tokenizer, translate_sentence


# 推理入口
def main():
    # 加载分词器
    src_tokenizer = load_tokenizer(config.SRC_TOKENIZER_PATH)
    tgt_tokenizer = load_tokenizer(config.TGT_TOKENIZER_PATH)

    src_vocab_size = src_tokenizer.get_piece_size()
    tgt_vocab_size = tgt_tokenizer.get_piece_size()

    # 创建模型并加载权重
    model = build_model(config, src_vocab_size, tgt_vocab_size).to(config.DEVICE)
    checkpoint_path = config.BEST_MODEL_PATH if config.BEST_MODEL_PATH.exists() else config.LAST_MODEL_PATH
    load_checkpoint(checkpoint_path, model, device=config.DEVICE)

    print(f"加载模型: {checkpoint_path}")
    print("请输入中文句子，输入q退出")

    while True:
        sentence = input("中文: ").strip()

        if sentence.lower() in ["q", "quit", "exit"]:
            break

        if not sentence:
            continue

        result = translate_sentence(model, sentence, src_tokenizer, tgt_tokenizer, config)
        print(f"英文: {result}")


if __name__ == "__main__":
    main()
