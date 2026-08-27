## 研一深度学习作业

>题目一 微博情感分类 (NLP-文本分类)
>数据集：weibo-senti-100k
>
>题目二 人脸表情识别 (CV-图像分类)
>数据集：FER‑2013
>
>题目三 中文命名实体识别 (NLP-序列标注)
>数据集：MSRA_NER

### Quickstart
你们应该已经在windows上搭建好了pytorch的conda环境，首先下载数据集：
```
我用夸克网盘给你分享了「datasets.rar」，点击链接或复制整段内容，打开「夸克APP」即可获取。
/~abc23aS8zA~:/
链接：https://pan.quark.cn/s/c3de5a54c4de
提取码：mg6e
```
解压后将datasets/目录放在data/目录下，
在pytorch三件套环境的基础上，还需要安装jieba、matplotlib、Pillow。分别用于分词、绘图、图片读取。

### 数据集介绍

| 题目 | 数据集 | 数据量 | 任务类型 | 类别/标签 |
|------|--------|--------|----------|-----------|
| 一 | weibo-senti-100k | ~12万条微博 | 二分类 | 0=消极, 1=积极 |
| 二 | FER2013 | 35887张人脸图 | 7分类 | 生气/厌恶/恐惧/开心/伤心/惊讶/中性 |
| 三 | MSRA_NER | 46364句训练+4365句测试 | 序列标注 | PER人名/ORG机构/LOC地名（BIO标注） |

- **weibo-senti-100k**：`train.csv` / `test.csv`，每行一条微博文本和情感标签。文本需 jieba 分词后构建词表。
- **FER2013**：`icml_face_data.csv`，每行 48×48=2304 个灰度像素值（0-255）+ 表情类别。`Usage` 列划分 Training(28708)/PublicTest/PrivateTest(3589)，本地评分用 PrivateTest。
- **MSRA_NER**：`train.txt` / `test.txt`，每行一个字符和 BIO 标签（如 `北 B-LOC`），空行分隔句子。

### 项目目录结构

```
ZC-Group-DL-Homework/
├── data/
│   ├── datasets/                # 数据集（gitignore，需手动下载）
│   │   ├── fer2013/
│   │   ├── msra-ner/
│   │   └── weibo-senti-100k/
│   └── sample/                  # 测试样本图片
├── outputs/                     # 训练产物（模型、曲线图）(未上传到git仓库，需重新训练)
│   ├── weibo-senti_best_model.pt
│   ├── weibo-senti_curves.png
│   ├── fer2013_best_model.pt
│   ├── fer2013_curves.png
│   ├── fer2013_predictions.png
│   ├── msra-ner_best_model.pt
│   └── msra-ner_curves.png
├── src/
│   ├── config/                  # 各题超参数配置（dataclass）
│   │   ├── textcnn_config.py
│   │   ├── fer2013_config.py
│   │   └── ner_config.py
│   ├── data/                    # 数据加载（Dataset + DataLoader）
│   │   ├── weibo_dataset.py     # 微博：Vocabulary + jieba 分词
│   │   ├── fer2013_dataset.py   # FER2013：CSV 解析 + 数据增强
│   │   └── msra_ner_dataset.py  # MSRA：字符级 BIO 读取
│   ├── models/                  # 模型定义
│   │   ├── textcnn.py           # TextCNN 文本分类
│   │   ├── fer_resnet.py        # ResNet18 表情识别
│   │   └── bilstm_crf.py        # BiLSTM-CRF（自实现 CRF）
│   ├── trainer/                 # 训练/评估循环
│   │   ├── weibo_trainer.py
│   │   ├── fer_trainer.py
│   │   └── ner_trainer.py
│   ├── metrics/                 # 评估指标（纯实现，无额外依赖）
│   │   ├── classification.py    # accuracy / macro_f1 / confusion_matrix
│   │   └── ner_metrics.py       # 实体级 P/R/F1 + token 准确率
│   ├── utils/                   # 通用工具
│   │   └── common.py            # set_seed / get_device / save_load_checkpoint
│   ├── visualize/               # 可视化
│   │   ├── plot.py              # 训练曲线绘制
│   │   └── plot_fer_predictions.py  # 表情识别预测方阵图
│   ├── scripts/                 # 单点预测脚本
│   │   ├── predict_weibo.py     # 输入一句话 → 情感分类
│   │   ├── predict_fer.py       # 输入图片路径 → 表情识别
│   │   └── predict_ner.py       # 输入一句话 → 实体提取
│   ├── train_weibo.py           # 微博情感分类训练入口
│   ├── train_fer.py             # FER2013 表情识别训练入口
│   └── train_ner.py             # MSRA NER 训练入口
├── .gitignore
└── README.md
```

### baseline

三个任务均采用规范的 **train/val/test 三段式**：词表只从训练集构建，验证集按指标选优，测试集仅在训练结束后一次性评估。

#### 题目一：微博情感分类 — TextCNN

- **模型**：TextCNN（Embedding → 多核宽卷积 → MaxPool → Dropout → FC），不加载预训练词向量
- **训练**：3 epoch，Adam(lr=1e-3)，batch_size=128
- **结果**：test accuracy = **0.9573**

```
python src/train_weibo.py --epochs 3
```

#### 题目二：人脸表情识别 — ResNet18 + 数据增强

- **模型**：ResNet18（torchvision 随机初始化，首层改为单通道灰度输入，末层 7 类）
- **数据增强**：训练集随机水平翻转 + padding 随机裁剪
- **训练**：10 epoch，Adam(lr=1e-3)，batch_size=128
- **结果**：test accuracy = **0.6013**，macro_f1 = 0.5584

```
python src/train_fer.py --epochs 10
```

#### 题目三：中文命名实体识别 — BiLSTM-CRF

- **模型**：BiLSTM-CRF（Embedding → BiLSTM + pack_padded_sequence → Linear → CRF）
- **CRF**：自实现前向算法（log-sum-exp）和 Viterbi 解码，不依赖 torchcrf/pytorch-crf
- **评估**：实体级严格匹配（类型+起止位置三元组），不依赖 seqeval
- **训练**：10 epoch，Adam(lr=1e-3)，batch_size=64
- **结果**：test F1 = **0.8512**（LOC 0.8731, ORG 0.7992, PER 0.8560）

```
python src/train_ner.py --epochs 10
```

#### 单点预测

训练完成后，可用以下脚本对单条输入做推理：

```bash
# 微博情感分类
python src/scripts/predict_weibo.py --text "今天天气真不错，心情很好"

# 人脸表情识别
python src/scripts/predict_fer.py --image data/sample/R-C.jpg

# 命名实体识别
python src/scripts/predict_ner.py --text "李明在腾讯公司工作，住在北京"
```
