# PJ1: Vision-Language Alignment Comparison

本项目对比三种视觉-语言对齐范式在COCO val2017数据集上的表现：

- **Contrastive**: CLIP / OpenCLIP
- **Matching**: BLIP
- **Projection/Query-based**: BLIP-2 (Q-Former)

## 项目结构

```
pj1/
├── config.py                 # 配置文件（路径、参数）
├── requirements.txt          # Python依赖
├── models/                   # 预训练模型（下载后存放）
├── datasets/                 # COCO数据集
│   ├── val2017/              # 5000张图像
│   └── annotations/          # 标注文件
├── scripts/
│   ├── py/                           # Python功能模块
│   │   ├── retrieval.py              # 任务一：图文检索
│   │   ├── captioning.py             # 任务二：Caption生成
│   │   ├── captioning_comparison.py  # 任务二扩展：BLIP vs BLIP-2案例对比
│   │   ├── visualization.py          # 任务三A：Embedding可视化
│   │   ├── nearest_neighbor.py       # 任务三B：最近邻分析
│   │   └── utils.py                  # 共享工具函数
│   └── sh/                           # Shell脚本
│       ├── download.sh               # 下载数据集和模型
│       ├── task1_retrieval.sh
│       ├── task2_captioning.sh
│       ├── task2_captioning_comparison.sh
│       └── task3_analysis.sh
└── results/                          # 输出结果目录
```

## 使用方法

### 1. 下载数据和模型

```bash
cd /inspire/qb-ilm/project/robotsimulation/public/users/wangyifan/1/pj1/project
bash scripts/sh/download.sh
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 运行评测

**任务一：图文检索**
```bash
CUDA_VISIBLE_DEVICES=1 bash scripts/sh/task1_retrieval.sh
```
输出：`results/retrieval_results.json`
指标：Recall@1, Recall@5, Recall@10

**任务二：Caption生成对比**
```bash
CUDA_VISIBLE_DEVICES=1 bash scripts/sh/task2_captioning.sh
```
输出：`results/captioning_results.json`
指标：BLEU-4, CIDEr, METEOR, ROUGE-L, SPICE

**任务二（扩展）：BLIP vs BLIP-2案例对比**
```bash
CUDA_VISIBLE_DEVICES=1 bash scripts/sh/task2_captioning_comparison.sh [样本数]
```
输出：
- `results/blip_vs_blip2_captioning_comparison.png` - 可视化对比图
- `results/blip_vs_blip2_captioning_comparison.json` - 详细JSON数据

**任务三：表征分析**
```bash
CUDA_VISIBLE_DEVICES=1 bash scripts/sh/task3_analysis.sh
```
输出：
- `results/*_visualization.png` - Embedding可视化图
- `results/nearest_neighbor_results.json` - 最近邻分析JSON
- `results/nn_image_to_text_{model}.png` - Image→Text最近邻可视化（3样本×5近邻）
- `results/nn_text_to_image_{model}.png` - Text→Image最近邻可视化（3样本×5近邻）

## 三个任务概述

### 任务一：图文检索
- Text-to-Image: 给定文本，检索最相关的图像
- Image-to-Text: 给定图像，检索最相关的文本
- 使用Recall@K评估

### 任务二：生成能力对比
- 使用BLIP和BLIP-2为COCO图像生成caption
- 与人工标注的caption对比评测

### 任务三：表征分析
- **Part A**: PCA/t-SNE/UMAP降维可视化image/text embeddings
- **Part B**: 最近邻分析，探索模型对主物体/属性词/关系词的处理，生成可视化对比图

## 依赖

- Python 3.8+
- PyTorch
- Transformers
- SALTO/Lavis (Salesforce)
- scikit-learn
- pycocoevalcap (用于captioning评测)
- umap-learn (可选)
