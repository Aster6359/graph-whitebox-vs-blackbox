# 图算法中的“白盒”与“黑盒”：从 Dijkstra 到图神经网络
# White-Box vs. Black-Box Graph Algorithms: From Dijkstra to Graph Neural Networks

本项目围绕图计算中 **可解释性（Interpretability）vs. 性能（Performance）** 的辩证关系，从 **准确率、鲁棒性、可解释性** 三个维度提供完整可复现的基准实验代码、原始测试数据与可视化图表，系统对比三类图算法范式：

- **白盒范式**：确定性符号算法（`Dijkstra`）
- **黑盒范式**：端到端图神经网络（`GCN-4`、`GCN-8`、`GAT-6`、`MPNN-Sum`）
- **灰盒融合范式**：对齐 Tropical 半环 $(\mathbb{R}\cup\{\infty\},\min,+)$ 的神经算法推理（`NAR-MinPlus` / `NeuralCost+Dijkstra`）

![范式架构对比](figures/fig1_paradigm_architecture.png)

---

## 目录结构

```text
graph-whitebox-vs-blackbox/
├── src/
│   ├── run_experiments.py      # 三组对比实验主脚本（PyTorch + NetworkX，SEED=42）
│   └── plot_figures.py         # 读取实验结果并生成 6 张学术对比图表
├── results/
│   └── experiment_results.json # 实测原始指标与案例图数据
├── figures/                    # 300-DPI PNG 高清实验图表
│   ├── fig1_paradigm_architecture.png
│   ├── fig2_ood_generalization.png
│   ├── fig3_contextual_and_robustness.png
│   ├── fig4_interpretability_metrics.png
│   ├── fig5_case_study_graph.png
│   └── fig6_pareto_dialectic.png
├── requirements.txt            # Python 依赖清单
└── README.md
```

---

## 一键复现实验

### 1. 环境准备
推荐使用 Python 3.10+（支持 CUDA GPU 加速或纯 CPU 运行）：

```bash
pip install -r requirements.txt
```

### 2. 运行全部对照实验
脚本内置固定随机种子 `SEED = 42`，将自动生成图数据集、训练所有对比模型，并将原始结果保存至 `results/experiment_results.json`：

```bash
python -u src/run_experiments.py
```

### 3. 生成对比实验图表
```bash
python src/plot_figures.py
```

---

## 核心实验结果摘要

### 实验一：符号图跨尺度分布外（OOD）泛化与过平滑（`N = 16 → 64`）
训练集仅包含 $N=16$ 节点图，测试集外推至 $N \in \{16, 24, 32, 48, 64\}$（最大跳数由 6 增至 13）：

| 模型（范式） | $N=16$ 下一跳 / 可达率 | $N=32$ 下一跳 / 可达率 | $N=64$ 下一跳 / 可达率 | $N=64$ MAE |
| :--- | :---: | :---: | :---: | :---: |
| **Dijkstra（白盒）** | 100.0% / 100.0% | 100.0% / 100.0% | 100.0% / 100.0% | 0.000 |
| **NAR-MinPlus（灰盒）** | **100.0% / 100.0%** | **100.0% / 100.0%** | **100.0% / 100.0%** | **0.000** |
| GAT-6（黑盒） | 90.3% / 98.9% | 76.8% / 86.4% | 53.0% / 53.9% | 0.860 |
| GCN-4（黑盒） | 76.9% / 76.1% | 70.8% / 64.5% | 54.9% / 46.9% | 0.963 |
| GCN-8（黑盒深层） | 71.5% / 64.6% | 70.7% / 61.0% | 55.5% / 37.6% | 1.072 |
| MPNN-Sum（黑盒） | 86.8% / 89.5% | 48.3% / 31.7% | 24.5% / 11.9% | 2.195 |

### 实验二：非线性上下文耦合（$\alpha \in [0, 2.0]$）与噪声鲁棒性
当边真实通行代价受隐含节点上下文非线性影响时，仅见名义边权的白盒算法出现明显退化，在 $\alpha \approx 0.38$ 处被神经模型反超：

| 模型 | $\alpha=0.0$ Gap / NH | $\alpha=1.0$ Gap / NH | $\alpha=2.0$ Gap / NH | 特征噪声 $\sigma_X=0.8$ Gap |
| :--- | :---: | :---: | :---: | :---: |
| Dijkstra（名义白盒） | 0.00% / 100.0% | 14.59% / 67.1% | 29.57% / 58.3% | **14.59%**（免疫节点特征噪声） |
| GAT-6（黑盒） | 1.12% / 86.8% | 7.88% / 73.6% | 12.13% / 68.8% | **13.02%** |
| **GreyBox（NeuralCost+Dijkstra）** | **0.03% / 97.8%** | **3.25% / 80.6%** | **7.92% / 75.8%** | 15.19% |

### 实验三：可解释性定量评测（因果一致度与忠实度）

| 方法 | Path F1 | Path IoU | $\mathrm{Fidelity}+@0.2$ | $\mathrm{Fidelity}-@0.2$ |
| :--- | :---: | :---: | :---: | :---: |
| **Dijkstra（白盒）** | **1.000** | **1.000** | 0.547 | **0.000** |
| **NAR-MinPlus（灰盒）** | **1.000** | **1.000** | 3.940 | **0.000** |
| GCN + Grad-Saliency | 0.435 | 0.343 | 0.278 | 0.156 |
| GCN + GNNExplainer | 0.397 | 0.336 | 0.212 | 0.152 |
| GAT + Attention | 0.169 | 0.100 | 0.274 | 0.262 |

![帕累托前沿与能力雷达图](figures/fig6_pareto_dialectic.png)
