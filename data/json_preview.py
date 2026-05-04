import argparse
import json
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parent
JSON_DIR = DATA_DIR / "json"

DEFAULT_SPLIT = "train"
PREVIEW_NUM = 5


def preview_json_samples(json_file, num=5):
    """打印 JSON 数据集前几条样本。"""
    if not json_file.exists():
        raise FileNotFoundError(f"找不到 JSON 文件: {json_file}")

    with open(json_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"文件路径: {json_file}")
    print(f"数据总数: {len(data)}")
    print(f"预览前 {num} 条数据：\n")

    for i, item in enumerate(data[:num], start=1):
        print(f"========== 第 {i} 条 ==========")
        print(json.dumps(item, ensure_ascii=False, indent=2))
        print()


def main():
    parser = argparse.ArgumentParser(description="预览 train/valid/test JSON 数据。")
    parser.add_argument(
        "--split",
        default=DEFAULT_SPLIT,
        choices=["train", "valid", "test"],
        help="要预览的数据集",
    )
    parser.add_argument("--num", type=int, default=PREVIEW_NUM, help="预览条数")
    args = parser.parse_args()

    json_file = JSON_DIR / f"{args.split}.json"
    preview_json_samples(json_file, args.num)


if __name__ == "__main__":
    main()
