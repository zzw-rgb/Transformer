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

## 数据集下载

本项目使用 WMT18 中英翻译数据集，原始数据下载地址：

```text
https://data.statmt.org/wmt18/translation-task/preprocessed/zh-en/corpus.gz
```

项目中的 `data/prepare_data.py` 默认读取下面这个文件：

```text
data/wmt18_zh_en/corpus.gz
```

## Windows下载数据集

在 PowerShell 中运行：

```powershell
New-Item -ItemType Directory -Force -Path data/wmt18_zh_en
curl.exe -L -o data/wmt18_zh_en/corpus.gz https://data.statmt.org/wmt18/translation-task/preprocessed/zh-en/corpus.gz
```

## Linux或macOS下载数据集

在终端中运行：

```bash
mkdir -p data/wmt18_zh_en
curl -L -o data/wmt18_zh_en/corpus.gz https://data.statmt.org/wmt18/translation-task/preprocessed/zh-en/corpus.gz
```

如果 Linux 环境没有 `curl`，也可以使用 `wget`：

```bash
wget -O data/wmt18_zh_en/corpus.gz https://data.statmt.org/wmt18/translation-task/preprocessed/zh-en/corpus.gz
```

下载完成后确认文件存在：

```text
data/wmt18_zh_en/corpus.gz
```

注意：WMT18 中英数据集比较大，下载、预处理和训练都会比较耗时。建议先把 `config.py` 里的 `TRAIN_LIMIT`、`VALID_LIMIT` 和 `TEST_LIMIT` 设置小一点，把完整流程跑通后再训练完整数据。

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
