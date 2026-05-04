# Transformer 中英翻译模型

本项目是一个基于 Transformer 的中文到英文翻译模型。

项目整体流程是：先下载中英平行语料，再处理数据，然后训练分词器，接着训练 Transformer 模型，最后加载训练好的权重进行中文到英文翻译。

## 项目结构

```text
Transformer/
├── config.py                 # 配置参数，例如训练轮数、batch_size、学习率、模型维度等
├── train.py                  # 训练模型，并把模型权重保存到weights目录
├── test.py                   # 测试模型效果，计算token准确率和BLEU分数
├── main.py                   # 加载模型权重，输入中文句子并翻译成英文
├── requirements.txt          # 项目环境依赖
├── data/                     # 数据处理相关文件
│   ├── prepare_data.py       # 把原始语料处理成train、valid、test三个json文件
│   ├── build_corpus.py       # 从训练集中抽取中英文语料，供分词器训练使用
│   ├── analyze_corpus.py     # 统计语料信息
│   └── json/                 # 存放处理后的json数据集
├── tokenizer/                # 分词器相关文件
│   ├── build_tokenizer.py    # 训练中文和英文SentencePiece分词器
│   ├── check_tokenizer.py    # 检查分词器效果
│   ├── chn.model             # 中文分词器模型
│   └── eng.model             # 英文分词器模型
├── model/                    # 模型相关代码
│   ├── tf_model.py           # Transformer模型结构
│   └── train_utils.py        # 数据加载、mask、训练、验证、推理辅助函数
└── weights/                  # 存放训练好的模型权重
```

## 环境安装

先进入项目目录，然后安装依赖：

```bash
pip install -r requirements.txt
```

如果使用 GPU 训练，需要确保本机已经安装了匹配 CUDA 版本的 PyTorch。

## 数据集说明

本项目使用 WMT18 中英翻译数据集。可以从 Hugging Face 的 [`wmt/wmt18`](https://huggingface.co/datasets/wmt/wmt18) 下载，其中 `zh-en` 子集就是中文到英文翻译任务。也可以参考 TensorFlow Datasets 的 [`wmt18_translate/zh-en`](https://tensorflow.google.cn/datasets/catalog/wmt18_translate) 说明。

项目中的 `data/prepare_data.py` 默认读取下面这个文件：

```text
data/wmt18_zh_en/corpus.gz
```

这个文件需要保存成三列格式：

```text
中文句子\t英文句子\t数据来源
```

下面的命令会从 Hugging Face 下载 WMT18 `zh-en` 训练集，并转换成项目需要的 `corpus.gz` 格式。

## Windows下载数据集

在 PowerShell 中运行：

```powershell
New-Item -ItemType Directory -Force -Path data/wmt18_zh_en

@'
import gzip
from datasets import load_dataset

out_file = "data/wmt18_zh_en/corpus.gz"
max_samples = 500000

dataset = load_dataset("wmt/wmt18", "zh-en", split="train", streaming=True)

count = 0
with gzip.open(out_file, "wt", encoding="utf-8") as f:
    for item in dataset:
        text = item["translation"]
        zh = text.get("zh", "").strip()
        en = text.get("en", "").strip()

        if not zh or not en:
            continue

        f.write(f"{zh}\t{en}\twmt18\n")
        count += 1

        if count % 10000 == 0:
            print("已下载样本数:", count)

        if max_samples is not None and count >= max_samples:
            break

print("数据保存完成:", out_file)
print("样本数量:", count)
'@ | python -
```

## Linux或macOS下载数据集

在终端中运行：

```bash
mkdir -p data/wmt18_zh_en

python - <<'PY'
import gzip
from datasets import load_dataset

out_file = "data/wmt18_zh_en/corpus.gz"
max_samples = 500000

dataset = load_dataset("wmt/wmt18", "zh-en", split="train", streaming=True)

count = 0
with gzip.open(out_file, "wt", encoding="utf-8") as f:
    for item in dataset:
        text = item["translation"]
        zh = text.get("zh", "").strip()
        en = text.get("en", "").strip()

        if not zh or not en:
            continue

        f.write(f"{zh}\t{en}\twmt18\n")
        count += 1

        if count % 10000 == 0:
            print("已下载样本数:", count)

        if max_samples is not None and count >= max_samples:
            break

print("数据保存完成:", out_file)
print("样本数量:", count)
PY
```

默认下载前 `500000` 条样本。如果只想调试，可以把 `max_samples = 500000` 改成 `10000`。如果想下载完整训练集，可以改成：

```python
max_samples = None
```

注意：完整 WMT18 中英训练集非常大，下载、预处理和训练都会比较耗时。建议先用少量样本把完整流程跑通。

## 数据处理流程

第一步，把原始语料处理成训练集、验证集和测试集：

```bash
python data/prepare_data.py
```

第二步，从训练集中生成中英文纯文本语料：

```bash
python data/build_corpus.py
```

第三步，训练中文和英文分词器：

```bash
python tokenizer/build_tokenizer.py
```

第四步，检查分词器是否能正常编码和解码：

```bash
python tokenizer/check_tokenizer.py
```

## 训练模型

运行训练：

```bash
python train.py
```

训练完成后，权重会保存到：

```text
weights/best_model.pt
weights/last_model.pt
```

## 测试模型

运行测试：

```bash
python test.py
```

测试脚本会加载 `weights/best_model.pt`，然后计算测试集 loss、困惑度、token 准确率和 BLEU 分数。

## 使用模型翻译

运行推理：

```bash
python main.py
```

程序启动后，输入中文句子即可得到英文翻译结果。输入 `q`、`quit` 或 `exit` 可以退出程序。

## 调试建议

第一次运行时，建议先在 `config.py` 中把 `TRAIN_LIMIT` 和 `VALID_LIMIT` 设置成较小数字，例如：

```python
TRAIN_LIMIT = 1000
VALID_LIMIT = 200
TEST_LIMIT = 200
```

确认流程能跑通后，再改回：

```python
TRAIN_LIMIT = None
VALID_LIMIT = None
TEST_LIMIT = None
```
