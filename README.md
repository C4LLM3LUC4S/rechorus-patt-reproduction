# 多阶代数收缩与去偏方差稳定化概率注意力序列推荐（CMR-PAtt）

**机器学习课程期末作业（第 14 小组）**  
**小组成员**：马博睿（24334094，贡献度 55%） · 罗璇（24334093，贡献度 45%）  
**选读论文**：Yuli Liu, Christian Walder, Lexing Xie, Yiqun Liu. *Probabilistic Attention for Sequential Recommendation*. **KDD 2024**, pp. 1956–1967. DOI: `10.1145/3637528.3671733`

---

## 1. 项目简介

本项目基于清华大学开源推荐框架 [ReChorus](https://github.com/THUwangcy/ReChorus)（固定提交 `c164ec4303cc20ddcfbd1b57de366a481811d1e5`），完成了 KDD 2024 概率注意力模型 $\text{PAtt}_2$ 的公式级复现、内部注意力机制诊断与创新算法设计。

针对基础 $\text{PAtt}_2$ 在长序列下无归一化指数权重行和线性膨胀（长度 30 时上下文与残差范数比升至 $19.22$）以及三阶子集依赖受限于 $\binom{T}{3}$ 组合枚举的两类核心瓶颈，本项目提出 **CMR-PAtt**（Contracted Multi-Order, Variance-Stabilized & Debiased Probabilistic Attention）：

1. **$3$-DPP 三阶边缘概率的 $O(T^3)$ 精确代数收缩**：利用核矩阵平方 $\mathbf{G}=\mathbf{L}^2$ 导出三阶主子式边缘和的闭式矩阵恒等式，以零采样方差与零新增参数融合二阶与三阶共现依赖；
2. **亚线性组合规模缩放、有界时序衰减与 $\ell_2$ 单位行范数归一化**：保持短序列非竞争门控优势的同时，将任意长度下的聚合上下文方差稳定在 $O(1)$ 量级；
3. **目标相对位置编码与单标量双视野序列读出**：对齐不同长度序列的预测末端位置索引，并通过单标量门控自适应融合近期转移状态与长期兴趣均值；
4. **训练历史假负例掩码与 Log-Q 采样纠偏批内对比排序**：严格基于训练集经验分布修正流行度采样偏差并屏蔽已交互假负例，在不引入额外编码开销的前提下解决单负例 BPR 梯度饱和问题。

整套改进模型相比基础 $\text{PAtt}_2$ **仅增加 2 个可学习标量参数**。

---

## 2. 核心实验结果

所有模型在 **Grocery\_and\_Gourmet\_Food** 与 **MovieLens-1M（ML\_1MTOPK）** 两个数据集上共享相同的嵌入维度（$d=64$）、最大序列长度（$T=30$）、批大小（$256$）与早停准则（验证集 `NDCG@20`，耐心值 10）。固定种子 `14` 在 $\{10^{-3}, 10^{-4}\}$ 中仅凭验证集选定学习率后，使用随机种子 `{14, 42, 2026}` 独立从头训练，全部 60 次正式测试运行的保存预测矩阵均经独立脚本复算对齐（最大绝对误差 `0.0`）。

### 2.1 主实验测试集准确性与综合指标（3 种子均值 ± 样本标准差）

| 数据集 | 模型 | 参数量 | HR@5 | NDCG@5 | HR@20 | NDCG@20 | ILD@20 | F1@20 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Grocery** | Caser | 1,553,080 | 0.3105±0.0040 | 0.2159±0.0037 | 0.5506±0.0047 | 0.2841±0.0015 | 0.0825±0.0017 | 0.0574±0.0005 |
| **Grocery** | GRU4Rec | 586,816 | 0.3402±0.0051 | 0.2412±0.0044 | 0.5718±0.0046 | 0.3071±0.0039 | 0.0790±0.0022 | 0.0568±0.0007 |
| **Grocery** | SASRec | 580,736 | 0.3796±0.0014 | 0.2854±0.0006 | 0.5697±0.0028 | 0.3393±0.0007 | 0.0865±0.0004 | 0.0595±0.0001 |
| **Grocery** | PAtt₂ | 597,248 | 0.4269±0.0025 | 0.3061±0.0018 | **0.6512±0.0022** | 0.3708±0.0014 | 0.0877±0.0003 | 0.0602±0.0001 |
| **Grocery** | LC-PAtt₂ | 597,248 | 0.4056±0.0021 | 0.2927±0.0014 | 0.6102±0.0029 | 0.3512±0.0002 | 0.0857±0.0011 | 0.0594±0.0003 |
| **Grocery** | **CMR-PAtt (Ours)** | **597,250** | **0.4422±0.0017** | **0.3428±0.0027** | 0.6441±0.0033 | **0.4003±0.0029** | **0.0913±0.0012** | **0.0617±0.0004** |
| **MovieLens-1M** | Caser | 641,912 | 0.4968±0.0073 | 0.3537±0.0052 | 0.8195±0.0022 | 0.4475±0.0027 | **0.8106±0.0008** | 0.5413±0.0019 |
| **MovieLens-1M** | GRU4Rec | 229,184 | 0.5194±0.0091 | 0.3786±0.0045 | 0.8165±0.0009 | 0.4645±0.0016 | 0.8024±0.0046 | 0.5482±0.0012 |
| **MovieLens-1M** | SASRec | 223,104 | 0.5267±0.0016 | 0.3857±0.0016 | 0.8178±0.0070 | 0.4697±0.0032 | 0.8013±0.0025 | 0.5531±0.0020 |
| **MovieLens-1M** | PAtt₂ | 239,616 | 0.5290±0.0041 | 0.3907±0.0018 | 0.8205±0.0042 | 0.4750±0.0017 | 0.7982±0.0022 | 0.5558±0.0010 |
| **MovieLens-1M** | LC-PAtt₂ | 239,616 | 0.5282±0.0057 | 0.3921±0.0039 | 0.8215±0.0046 | 0.4771±0.0020 | 0.7953±0.0022 | 0.5562±0.0024 |
| **MovieLens-1M** | **CMR-PAtt (Ours)** | **239,618** | **0.5515±0.0013** | **0.4131±0.0021** | **0.8299±0.0006** | **0.4939±0.0017** | 0.7899±0.0035 | **0.5636±0.0032** |

### 2.2 受控组件消融实验（测试集 NDCG@20）

| 消融变体 | Grocery | MovieLens-1M |
|---|---:|---:|
| **CMR-PAtt（完整模型）** | **0.4003±0.0029** | **0.4939±0.0017** |
| w/o $3$-DPP 闭式收缩（$\alpha=0$） | 0.4009±0.0026 | 0.4925±0.0018 |
| w/o 相对位置与双视野读出 | 0.3970±0.0005 | 0.4914±0.0022 |
| w/o $\ell_2$ 归一化与时序衰减（Grocery 21–30 长序列组由 **0.5372** 跌至 0.5069） | 0.4010±0.0031 | 0.4893±0.0046 |
| w/o 去偏批内对比损失（仅单负例 BPR） | 0.3716±0.0004 | 0.4789±0.0068 |
| 基础 PAtt₂ | 0.3708±0.0014 | 0.4750±0.0017 |

---

## 3. 仓库结构

```text
├── implementation/
│   ├── PAtt2.py                  # 按 KDD 2024 论文公式精确实现的二元概率注意力模型 PAtt2 / LC-PAtt2
│   └── CMRPAtt.py                # 本文提出的多阶收缩与去偏方差稳定化概率注意力模型 CMR-PAtt
├── scripts/
│   ├── prepare_movielens.py      # MovieLens-1M 正反馈提取、5-core 过滤与全局时间切分脚本
│   ├── test_patt.py              # PAtt2 二阶主子式、尺度/补零不变性与梯度单元测试
│   ├── test_cmrpatt.py           # CMR-PAtt 三阶收缩闭式恒等式、L2 行归一化与数据集等价性测试
│   ├── run_rechorus.py           # 基础模型与基线统一训练评价入口
│   ├── run_v2_entry.py           # CMR-PAtt、Caser 与消融变体统一训练评价入口
│   ├── run_v2_suite.py           # 学习率选优、3 种子正式训练与消融实验批处理调度器
│   ├── diversity_metrics.py      # 去重 Top-K 类别覆盖率（CC@K）与 Jaccard 列表内距离（ILD@K）计算
│   ├── analyze_v2_complete.py    # 60 次正式测试预测独立复算、长短序列分层与注意力内部激活诊断
│   ├── plot_v2_figures.py        # 报告全部 5 张学术矢量图（PDF/PNG）一键生成脚本
│   └── verify_v2_release.py      # 报告数值一致性、字数范围、单元测试与交付包完整性核验脚本
├── analysis/v2/                  # 独立复算通过的主实验、消融、分层、去重敏感性与机制诊断汇总数据
├── report/v2/
│   ├── 机器学习期末作业报告.tex   # 期末报告 LaTeX 源码
│   ├── 机器学习期末作业报告.pdf   # 编译生成的期末报告 PDF
│   └── figures/                  # 5 张嵌入式字体矢量图（fig1 ~ fig5）
└── requirements.txt              # Python 依赖清单
```

---

## 4. 环境配置与复现指南

### 4.1 依赖安装与框架准备

验证环境：Python 3.10、PyTorch 2.5.1（CUDA 12.1）、NumPy 2.2、pandas 2.3、Matplotlib 3.10。设仓库根目录路径为 `PROJECT_ROOT`：

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt

git clone https://github.com/THUwangcy/ReChorus sources/ReChorus
git -C sources/ReChorus checkout c164ec4303cc20ddcfbd1b57de366a481811d1e5
```

`Grocery_and_Gourmet_Food` 直接包含于 `sources/ReChorus/data/` 中；对于 `MovieLens-1M`，从 [GroupLens 官方页面](https://grouplens.org/datasets/movielens/1m/) 下载 `ml-1m.zip` 置于 `data/raw/ml-1m.zip`，运行预处理脚本：

```bash
python scripts/prepare_movielens.py --root PROJECT_ROOT
```

### 4.2 数学性质与实现单元测试

运行以下脚本可分别验证二阶/三阶闭式主子式与暴力枚举行列式的一致性（误差 `< 1e-12`）、尺度不变性、右侧补零不变性、逐行 $\ell_2$ 能量守恒及向量化 `Dataset` 的逐位等价性：

```bash
python scripts/test_patt.py --root PROJECT_ROOT
python scripts/test_cmrpatt.py --root PROJECT_ROOT
```

### 4.3 模型训练、统计复算与图表生成

单次运行改进模型 `CMR-PAtt` 示例：

```bash
# Grocery_and_Gourmet_Food
python scripts/run_v2_entry.py --root PROJECT_ROOT --model CMRPAtt --run-name demo_grocery_cmrpatt --stage final --lr 0.0001 --random-seed 14

# MovieLens-1M
python scripts/run_v2_entry.py --root PROJECT_ROOT --model CMRPAtt --path PROJECT_ROOT/data/processed --dataset ML_1MTOPK --run-name demo_ml1m_cmrpatt --stage final --lr 0.001 --random-seed 14
```

完整运行实验队列、复算全部 60 个正式测试预测文件并重绘报告矢量图：

```bash
python scripts/run_experiment_queue.py --root PROJECT_ROOT
python scripts/run_v2_suite.py --root PROJECT_ROOT
python scripts/analyze_v2_complete.py --root PROJECT_ROOT
python scripts/plot_v2_figures.py --root PROJECT_ROOT --output PROJECT_ROOT/report/v2/figures
```

使用 XeLaTeX 编译期末报告：

```bash
cd report/v2
xelatex -interaction=nonstopmode 机器学习期末作业报告.tex
xelatex -interaction=nonstopmode 机器学习期末作业报告.tex
```

---

## 5. 参考与致谢

- 上游推荐框架 ReChorus（[THUwangcy/ReChorus](https://github.com/THUwangcy/ReChorus)，MIT License）。
- 原论文参考实现（[l-lyl/PAtt](https://github.com/l-lyl/PAtt)，提交 `cefe8b639f9a03c7c4e4da515046909079b472a3`）。

---

## 附：历史独立工具归档说明

RankProbe 已迁入独立公开仓库：[C4LLM3LUC4S/rankprobe](https://github.com/C4LLM3LUC4S/rankprobe)；本仓库主入口专注呈现机器学习课程期末作业源码、实验结果与最终报告。
