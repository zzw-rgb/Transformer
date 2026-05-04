import argparse
import re
import subprocess
import sys
from pathlib import Path

import sentencepiece as spm
from tqdm import tqdm


def enable_utf8_output():
    """Windows 终端容易乱码，统一把输出切到 UTF-8。"""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")


enable_utf8_output()

TOKENIZER_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TOKENIZER_DIR.parent

LOG_DIR = TOKENIZER_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

EN_INPUT = PROJECT_ROOT / "data" / "corpus" / "corpus.en"
CH_INPUT = PROJECT_ROOT / "data" / "corpus" / "corpus.ch"

# 两个分词器的配置集中在这里，后面训练逻辑共用一套。
TOKENIZER_CONFIGS = [
    {
        "label": "英文",
        "input_file": EN_INPUT,
        "vocab_size": 32000,
        "model_name": "eng",
        "model_type": "bpe",
        "character_coverage": 1.0,
    },
    {
        "label": "中文",
        "input_file": CH_INPUT,
        "vocab_size": 32000,
        "model_name": "chn",
        "model_type": "bpe",
        "character_coverage": 0.9995,
    },
]


def train_worker(input_file, vocab_size, model_name, model_type, character_coverage):
    """子进程里真正调用 SentencePiece 训练。"""
    model_prefix = TOKENIZER_DIR / model_name

    spm.SentencePieceTrainer.train(
        input=str(input_file),
        model_prefix=str(model_prefix),
        vocab_size=vocab_size,
        model_type=model_type,
        character_coverage=character_coverage,
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,
        pad_piece="<pad>",
        unk_piece="<unk>",
        bos_piece="<bos>",
        eos_piece="<eos>",
        # 语料不足时不强行报错，实际词表可以略小于目标词表。
        hard_vocab_limit=False,
    )


def train_with_progress(input_file, vocab_size, model_name, model_type, character_coverage):
    """训练分词器，同时把 SentencePiece 日志写入 logs。"""
    log_file = LOG_DIR / f"{model_name}_train.log"

    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--input_file", str(input_file),
        "--vocab_size", str(vocab_size),
        "--model_name", model_name,
        "--model_type", model_type,
        "--character_coverage", str(character_coverage),
    ]

    pattern = re.compile(r"Added:.*?size=(\d+)")

    with open(log_file, "w", encoding="utf-8") as f_log:
        # 合并 stdout/stderr，既能记录日志，也避免子进程输出太多时阻塞。
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )

        with tqdm(
            total=vocab_size,
            desc=f"构建 {model_name} 分词器",
            unit="piece",
            ncols=100,
        ) as pbar:
            for line in process.stdout:
                f_log.write(line)
                f_log.flush()

                match = pattern.search(line)
                if match:
                    current_size = int(match.group(1))
                    current_size = min(current_size, vocab_size)

                    if current_size > pbar.n:
                        pbar.update(current_size - pbar.n)

            process.wait()

            if process.returncode != 0:
                raise RuntimeError(f"{model_name} 分词器构建失败，请查看日志: {log_file}")

            if pbar.n < vocab_size:
                pbar.update(vocab_size - pbar.n)


def main():
    parser = argparse.ArgumentParser(description="构建中英文 SentencePiece 分词器。")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--input_file", type=str)
    parser.add_argument("--vocab_size", type=int)
    parser.add_argument("--model_name", type=str)
    parser.add_argument("--model_type", type=str)
    parser.add_argument("--character_coverage", type=float)
    args = parser.parse_args()

    if args.worker:
        train_worker(
            input_file=Path(args.input_file),
            vocab_size=args.vocab_size,
            model_name=args.model_name,
            model_type=args.model_type,
            character_coverage=args.character_coverage
        )
        return

    print("项目根目录:", PROJECT_ROOT)
    for config in TOKENIZER_CONFIGS:
        print(f"{config['label']}语料:", config["input_file"])
    print()

    for config in TOKENIZER_CONFIGS:
        if not config["input_file"].exists():
            raise FileNotFoundError(f"找不到{config['label']}语料文件: {config['input_file']}")

    for config in TOKENIZER_CONFIGS:
        print(f"开始构建{config['label']}分词器...")
        train_with_progress(
            input_file=config["input_file"],
            vocab_size=config["vocab_size"],
            model_name=config["model_name"],
            model_type=config["model_type"],
            character_coverage=config["character_coverage"],
        )
        print(f"{config['label']}分词器构建完成。")
        print()

    print("全部分词器构建完成！")
    print(f"英文模型: {TOKENIZER_DIR / 'eng.model'}")
    print(f"英文词表: {TOKENIZER_DIR / 'eng.vocab'}")
    print(f"中文模型: {TOKENIZER_DIR / 'chn.model'}")
    print(f"中文词表: {TOKENIZER_DIR / 'chn.vocab'}")
    print(f"日志目录: {LOG_DIR}")


if __name__ == "__main__":
    main()
