from pathlib import Path

import sentencepiece as spm


TOKENIZER_DIR = Path(__file__).resolve().parent
CH_MODEL = TOKENIZER_DIR / "chn.model"
EN_MODEL = TOKENIZER_DIR / "eng.model"


def load_tokenizer(model_path):
    """加载 SentencePiece 模型。"""
    if not model_path.exists():
        raise FileNotFoundError(f"找不到模型文件: {model_path}")

    tokenizer = spm.SentencePieceProcessor()
    tokenizer.load(str(model_path))

    return tokenizer


def test_tokenizer(tokenizer, text, name):
    """展示一条文本的分词、编码和解码结果。"""
    pieces = tokenizer.encode(text, out_type=str)
    ids = tokenizer.encode(text, out_type=int)
    decode_text = tokenizer.decode(ids)

    print(f"========== {name} 分词器测试 ==========")
    print(f"原始文本: {text}")
    print(f"分词结果: {pieces}")
    print(f"编码结果: {ids}")
    print(f"解码结果: {decode_text}")
    print(f"词表大小: {tokenizer.get_piece_size()}")
    print()


def show_special_tokens(tokenizer, name):
    """确认特殊 token 的 id 是否符合训练配置。"""
    print(f"========== {name} 特殊 token ==========")
    print(f"<pad> id: {tokenizer.piece_to_id('<pad>')}")
    print(f"<unk> id: {tokenizer.piece_to_id('<unk>')}")
    print(f"<bos> id: {tokenizer.piece_to_id('<bos>')}")
    print(f"<eos> id: {tokenizer.piece_to_id('<eos>')}")
    print()


def main():
    ch_tokenizer = load_tokenizer(CH_MODEL)
    en_tokenizer = load_tokenizer(EN_MODEL)

    show_special_tokens(ch_tokenizer, "中文")
    show_special_tokens(en_tokenizer, "英文")

    ch_text = "我正在学习 Transformer 翻译模型。"
    en_text = "I am learning the Transformer translation model."

    test_tokenizer(ch_tokenizer, ch_text, "中文")
    test_tokenizer(en_tokenizer, en_text, "英文")

if __name__ == "__main__":
    main()
