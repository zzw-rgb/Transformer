import json
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parent
JSON_FILE = DATA_DIR / "json" / "train.json"

OUT_DIR = DATA_DIR / "corpus"
CH_FILE = OUT_DIR / "corpus.ch"
EN_FILE = OUT_DIR / "corpus.en"


def build_parallel_corpus(json_file, ch_file, en_file):
    """从 train.json 抽取中文和英文，供分词器训练使用。"""
    if not json_file.exists():
        raise FileNotFoundError(f"找不到 JSON 文件: {json_file}")

    with open(json_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    count = 0
    skipped = 0
    ch_file.parent.mkdir(parents=True, exist_ok=True)

    with open(ch_file, "w", encoding="utf-8") as f_ch, \
         open(en_file, "w", encoding="utf-8") as f_en:

        for item in data:
            # 当前项目方向是 zh-en，所以 src 是中文，tgt 是英文。
            ch_text = item.get("src", "").strip()
            en_text = item.get("tgt", "").strip()

            if not ch_text or not en_text:
                skipped += 1
                continue

            f_ch.write(ch_text + "\n")
            f_en.write(en_text + "\n")

            count += 1

    print("语料生成完成！")
    print(f"中文文件: {ch_file}")
    print(f"英文文件: {en_file}")
    print(f"总句对数: {count}")
    print(f"跳过空样本: {skipped}")


def main():
    build_parallel_corpus(JSON_FILE, CH_FILE, EN_FILE)


if __name__ == "__main__":
    main()
