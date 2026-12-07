# KDD 2024 原论文公式与上游开源代码审计及本仓库实现对照

选读论文：Yuli Liu, Christian Walder, Lexing Xie, Yiqun Liu. *Probabilistic Attention for Sequential Recommendation*. **KDD 2024**, pp. 1956–1967. DOI: `10.1145/3637528.3671733`

## 1. 论文公式与上游代码差异及本仓库实现方案

对照论文第 3 节公式（4）、（7）—（9）与原作者公开代码（`l-lyl/PAtt`，提交 `cefe8b639f9a03c7c4e4da515046909079b472a3`），关键模块的实现差异与本仓库设计对照如下：

| 模块 | KDD 2024 论文定义 | 上游参考代码执行分支 | 本仓库基础版 `PAtt2.py` | 本仓库改进版 `CMRPAtt.py` |
|---|---|---|---|---|
| 采样投影 $\mathbf{S}$ | 单一无偏置线性映射 $\mathbf{M}\mathbf{W}_S$（式 8） | 线性映射后逐元素平方 | 无偏置线性映射 $\mathbf{M}\mathbf{W}_S$ | 无偏置线性映射 $\mathbf{M}\mathbf{W}_S$ |
| 核稳定性 | 半正定核 $\mathbf{L}=\mathbf{S}\mathbf{S}^\top$ | 无迹缩放 | 迹归一化 $\mathbf{L}/\operatorname{tr}(\mathbf{L})$ | 迹归一化 $\mathbf{L}/\operatorname{tr}(\mathbf{L})$ |
| 子集边缘概率 | $2$-DPP 二阶主子式归一化；$3$-DPP 随机采样 4 个三元组近似 | 展平一维张量后调用 `triu`，混入对角与下三角 | 二维严格上三角精确求和（误差 $<10^{-12}$） | 二阶主子式 + $\mathbf{G}=\mathbf{L}^2$ 闭式 $O(T^3)$ 精确收缩三阶边缘概率 |
| 因果依赖门控 | $D_{rt}=\exp(-\lambda p_{rt})$，对角线为 1（式 7） | 负概率缩放后附加 `Softmax` | 严格按式（7）无归一化指数门控 | 亚线性组合规模缩放 $\lambda_{\mathrm{eff}}(n)$ + 有界时序衰减 $\gamma(r-t)$ + 逐行 $\ell_2$ 单位范数归一化 |
| 聚合与序列读出 | 无 Value 投影直接聚合 $\mathbf{D}\mathbf{M}$，正向位置编码，末端读出 | 无 Value 投影，末端读出 | 无 Value 投影，正向位置，末端读出 | 无 Value 投影，目标相对位置 $\mathrm{pos}(t;n)=n-t+1$，单标量双视野读出 $(1-\beta)\mathbf{h}_n+\beta\bar{\mathbf{h}}$ |
| 训练排序目标 | 成对排序损失 | 成对 BPR 损失 | ReChorus 单负例 BPR | 单负例 BPR + 训练集历史假负例掩码与 Log-Q 采样纠偏批内对比损失 |

## 2. 数据协议说明

原论文 4.1 节在 MovieLens-1M 上将全部评分视作隐式反馈，采用 10-core 过滤与按用户留一法全库排序（原文表 2 中 $\text{PAtt}_2$ 的 `NDCG@20` 为 `0.0896`，`SASRec` 为 `0.0849`）。本项目统一遵循 ReChorus 框架标准 Top-$K$ 协议：
- **Grocery\_and\_Gourmet\_Food**：框架内置划分（14,681 用户、8,713 物品、57 个类目），每条测试样本含 1 个正例与 99 个负采样候选；
- **MovieLens-1M（ML\_1MTOPK）**：保留评分 $\ge 4$ 的显式正反馈，执行 5-core 过滤后按全局时间戳 80%/90% 切分训练、验证与测试集（6,032 用户、3,125 物品、18 个原子流派），每条测试样本含 1 个正例与 99 个无放回负采样候选。

在各自统一的协议与训练预算下，概率注意力相对传统点积注意力的性能增益趋势完全一致，且 `CMR-PAtt` 在两个数据集上进一步取得了显著的跨长度区间提升。
