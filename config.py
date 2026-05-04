from pathlib import Path

import torch


# 项目根目录
BASE_DIR = Path(__file__).resolve().parent

# 数据路径
TRAIN_JSON = BASE_DIR / "data" / "json" / "train.json"
VALID_JSON = BASE_DIR / "data" / "json" / "valid.json"
TEST_JSON = BASE_DIR / "data" / "json" / "test.json"

# 分词器路径
SRC_TOKENIZER_PATH = BASE_DIR / "tokenizer" / "chn.model"
TGT_TOKENIZER_PATH = BASE_DIR / "tokenizer" / "eng.model"

# 权重保存路径
WEIGHTS_DIR = BASE_DIR / "weights"
BEST_MODEL_PATH = WEIGHTS_DIR / "best_model.pt"
LAST_MODEL_PATH = WEIGHTS_DIR / "last_model.pt"

# 特殊token的id，需要和SentencePiece训练配置保持一致
PAD_ID = 0
UNK_ID = 1
BOS_ID = 2
EOS_ID = 3

# 模型参数
D_MODEL = 128
NUM_HEADS = 4
FF_DIM = 512
NUM_LAYERS = 2
DROPOUT = 0.1
MAX_LEN = 80

# 训练参数
BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 1e-4
CLIP_GRAD = 1.0
NUM_WORKERS = 0

# 调试时可以设置为较小数字，正式训练时改成None
TRAIN_LIMIT = None
VALID_LIMIT = None
TEST_LIMIT = None
BLEU_SAMPLES = 200

# 推理参数
DECODE_MAX_LEN = 80

# 训练设备
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
