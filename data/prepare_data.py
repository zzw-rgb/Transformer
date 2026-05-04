import gzip
import json
import random
from pathlib import Path


# 把路径都写成“相对当前脚本”，避免从不同目录运行时找不到文件。
DATA_DIR = Path(__file__).resolve().parent
RAW_FILE = DATA_DIR / "wmt18_zh_en" / "corpus.gz"
OUT_DIR = DATA_DIR / "json"

# 最大保留样本数；None 表示保留全部有效样本。
MAX_SAMPLES = 500000
SEED = 42

# 翻译方向：zh-en 表示中文到英文，en-zh 表示英文到中文
DIRECTION = "zh-en"

# 建议训练前去重，避免同一句同时出现在训练集和测试集。
DEDUPLICATE = True

# 数据集比例：72% train，8% valid，20% test。
TRAIN_RATIO = 0.72
VALID_RATIO = 0.08


def pick_direction(zh, en):
    """根据翻译方向返回 src 和 tgt。"""
    if DIRECTION == "zh-en":
        return zh, en
    if DIRECTION == "en-zh":
        return en, zh

    raise ValueError("DIRECTION 只能是 'zh-en' 或 'en-zh'")


def read_gz_file(path):
    """读取 gz 原始文件，整理成统一的样本列表。"""
    examples = []
    seen_pairs = set()

    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            parts = line.split("\t")
            if len(parts) < 2:
                continue

            zh = parts[0].strip()
            en = parts[1].strip()
            domain = parts[2].strip() if len(parts) >= 3 else None

            if not zh or not en:
                continue

            src, tgt = pick_direction(zh, en)

            if DEDUPLICATE:
                pair = (src, tgt)
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)

            examples.append({
                "id": len(examples) + 1,
                "src": src,
                "tgt": tgt,
                "domain": domain,
            })

            if MAX_SAMPLES is not None and len(examples) >= MAX_SAMPLES:
                break

    return examples


def save_json(path, data):
    """保存为 UTF-8 JSON。训练数据较大，所以默认不缩进。"""
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)


def split_dataset(data):
    """按固定比例划分 train、valid、test。"""
    total = len(data)
    train_size = int(total * TRAIN_RATIO)
    valid_size = int(total * VALID_RATIO)

    train_data = data[:train_size]
    valid_data = data[train_size:train_size + valid_size]
    test_data = data[train_size + valid_size:]

    return train_data, valid_data, test_data


def add_split_info(split_name, split_data):
    """给每个 split 重新编号，并写入 split 名称。"""
    for i, item in enumerate(split_data, start=1):
        item["id"] = i
        item["split"] = split_name

    return split_data


def main():
    if not RAW_FILE.exists():
        raise FileNotFoundError(f"找不到原始文件: {RAW_FILE}")

    print("正在读取 gz 文件...")
    data = read_gz_file(RAW_FILE)

    print(f"读取完成，总样本数: {len(data)}")

    # 固定随机种子，保证每次划分结果一致。
    random.Random(SEED).shuffle(data)

    train_data, valid_data, test_data = split_dataset(data)

    train_data = add_split_info("train", train_data)
    valid_data = add_split_info("valid", valid_data)
    test_data = add_split_info("test", test_data)

    save_json(OUT_DIR / "train.json", train_data)
    save_json(OUT_DIR / "valid.json", valid_data)
    save_json(OUT_DIR / "test.json", test_data)

    total = len(data)

    print("划分完成！")
    print(f"train: {len(train_data)} 条，占 {len(train_data) / total:.2%}")
    print(f"valid: {len(valid_data)} 条，占 {len(valid_data) / total:.2%}")
    print(f"test : {len(test_data)} 条，占 {len(test_data) / total:.2%}")


if __name__ == "__main__":
    main()
