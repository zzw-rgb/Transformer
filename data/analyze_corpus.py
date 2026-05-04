from pathlib import Path


DATA_DIR = Path(__file__).resolve().parent
CH_FILE = DATA_DIR / "corpus" / "corpus.ch"
EN_FILE = DATA_DIR / "corpus" / "corpus.en"


def analyze_corpus_file(file_path):
    """统计语料文件的行数、字符数和分词后 token 数。"""
    if not file_path.exists():
        raise FileNotFoundError(f"找不到语料文件: {file_path}")

    file_size = file_path.stat().st_size

    line_count = 0
    char_count = 0
    token_count = 0
    max_line_len = 0
    min_line_len = None

    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            text = line.rstrip("\n")
            line_len = len(text)

            line_count += 1
            char_count += line_len
            token_count += len(text.split())
            max_line_len = max(max_line_len, line_len)

            if min_line_len is None:
                min_line_len = line_len
            else:
                min_line_len = min(min_line_len, line_len)

    avg_line_len = char_count / line_count if line_count > 0 else 0
    avg_token_count = token_count / line_count if line_count > 0 else 0

    print(f"文件路径: {file_path}")
    print(f"文件大小: {file_size / 1024 / 1024:.2f} MB")
    print(f"总行数: {line_count}")
    print(f"总字符数: {char_count}")
    print(f"总 token 数: {token_count}")
    print(f"平均每行字符数: {avg_line_len:.2f}")
    print(f"平均每行 token 数: {avg_token_count:.2f}")
    print(f"最长行字符数: {max_line_len}")
    print(f"最短行字符数: {min_line_len or 0}")
    print()


def main():
    analyze_corpus_file(CH_FILE)
    analyze_corpus_file(EN_FILE)


if __name__ == "__main__":
    main()
