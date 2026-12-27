"""
Generate all publication-grade figures for the SHU Algorithm Design & Analysis Report.
Reads real metrics from results/experiment_results.json and outputs 300-DPI PNGs to figures/.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_PATH = BASE_DIR / "results" / "experiment_results.json"
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Clean academic styling with reliable Windows Chinese fonts
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "FangSong", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.28
plt.rcParams["grid.linestyle"] = "--"

PALETTE = {
    "Dijkstra": "#1f4e78",      # Deep Navy (White-box)
    "NAR-MinPlus": "#1b7837",   # Emerald Green (Grey-box)
    "GreyBox": "#1b7837",
    "GAT-6": "#d95f02",         # Warm Orange (Attention Black-box)
    "GCN-4": "#7570b3",         # Indigo (Shallow GCN)
    "GCN-6": "#7570b3",
    "GCN-8": "#e7298a",         # Magenta (Deep GCN)
    "MPNN-Sum": "#666666",      # Slate Gray (Sum MPNN)
    "GNNExplainer": "#a6761d",  # Ochre
}


def load_results():
    with open(RESULTS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def plot_fig1_architecture():
    """Figure 1: Schematic comparison of White-Box, Black-Box, and Grey-Box paradigms."""
    fig, axes = plt.subplots(3, 1, figsize=(10.5, 7.6))
    plt.subplots_adjust(hspace=0.22)

    configs = [
        (
            "(a) 白盒图算法范式（以 Dijkstra 为代表：确定性符号推理）",
            "#eaf2f8",
            "#1f4e78",
            [
                ("输入图 $G=(V,E,w)$\n显式非负边权 $w \\geq 0$", "#ffffff"),
                ("优先队列贪心选择\n$u = \\arg\\min_{v\\in Q} d[v]$", "#d4e6f1"),
                ("三角不等式松弛\n$d[v]\\leftarrow\\min(d[v],d[u]+w_{uv})$", "#d4e6f1"),
                ("输出：精确最短路树 $\\pi$\n因果证明证书（100%可解释）", "#aed6f1"),
            ],
            "理论保证：环不变式精确性 + $O((|V|+|E|)\\log|V|)$ | 局限：无法直接处理隐含非线性上下文特征",
        ),
        (
            "(b) 黑盒图神经网络范式（以 GCN / GAT 为代表：端到端表示学习）",
            "#fef5e7",
            "#d95f02",
            [
                ("输入 $(G, X, w_{obs})$\n高维节点上下文特征 $X$", "#ffffff"),
                ("多层消息传递 / 注意力\n$H^{(l+1)}=\\sigma(\\hat{A}H^{(l)}W^{(l)})$", "#fdebd0"),
                ("非线性读取头\n距离回归 + 邻接边打分", "#fdebd0"),
                ("输出：预测距离/下一跳\n需事后解释（Attention/Mask）", "#fad7a0"),
            ],
            "优势：强特征拟合与含噪感知能力 | 局限：受限感受野（$L$跳）、过平滑（$E\\to 0$）、事后归因失真",
        ),
        (
            "(c) 灰盒神经算法推理范式（NeuralCost + Tropical (min,+) / Dijkstra 融合）",
            "#eafaf1",
            "#1b7837",
            [
                ("输入 $(G, X, w_{obs})$\n特征与先验拓扑联合感知", "#ffffff"),
                ("神经边权修正器\n$\\hat{w}_\\theta(x_u,x_v,w_{obs})>0$", "#d5f5e3"),
                ("Tropical $(\\min,+)$ 对齐\n可微软最小化或精确 Dijkstra", "#d5f5e3"),
                ("输出：100%可达最优路径\n内置因果路径追溯（F1=1.0）", "#abebc6"),
            ],
            "辩证统一：神经前端负责“复杂环境感知”，符号后端保障“算法不变式、跨尺度泛化与因果可解释性”",
        ),
    ]

    for ax, (title, bg_col, border_col, boxes, footer) in zip(axes, configs):
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 2.5)
        ax.axis("off")
        ax.grid(False)

        outer = FancyBboxPatch(
            (0.1, 0.08), 9.8, 2.34,
            boxstyle="round,pad=0.06,rounding_size=0.12",
            facecolor=bg_col, edgecolor=border_col, linewidth=1.6,
        )
        ax.add_patch(outer)
        ax.text(0.28, 2.16, title, fontsize=11.5, fontweight="bold", color=border_col, va="center")

        xs = [0.32, 2.75, 5.18, 7.61]
        bw, bh = 2.08, 1.12
        by = 0.65
        for i, (txt, fc) in enumerate(boxes):
            box = FancyBboxPatch(
                (xs[i], by), bw, bh,
                boxstyle="round,pad=0.04,rounding_size=0.08",
                facecolor=fc, edgecolor=border_col, linewidth=1.1,
            )
            ax.add_patch(box)
            ax.text(xs[i] + bw / 2, by + bh / 2, txt, fontsize=8.8, ha="center", va="center", color="#1b2631")
            if i < len(boxes) - 1:
                arr = FancyArrowPatch(
                    (xs[i] + bw + 0.04, by + bh / 2),
                    (xs[i + 1] - 0.04, by + bh / 2),
                    arrowstyle="-|>,head_length=5,head_width=3",
                    color=border_col, linewidth=1.6,
                )
                ax.add_patch(arr)

        ax.text(5.0, 0.30, footer, fontsize=8.6, ha="center", va="center", color="#34495e", style="italic")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig1_paradigm_architecture.png", bbox_inches="tight")
    plt.close()


def plot_fig2_ood_generalization(data):
    """Figure 2: Exp 1 - OOD Scale Generalization & Over-smoothing Dirichlet Energy."""
    exp1 = data["exp1"]
    sizes = [16, 24, 32, 48, 64]
    str_sizes = [str(s) for s in sizes]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))

    model_specs = [
        ("Dijkstra", "白盒 Dijkstra", PALETTE["Dijkstra"], "s", "-"),
        ("NAR-MinPlus", "灰盒 NAR-MinPlus", PALETTE["NAR-MinPlus"], "^", "--"),
        ("GAT-6", "黑盒 GAT-6", PALETTE["GAT-6"], "o", "-"),
        ("GCN-4", "黑盒 GCN-4", PALETTE["GCN-4"], "D", "-."),
        ("GCN-8", "黑盒 GCN-8", PALETTE["GCN-8"], "v", ":"),
        ("MPNN-Sum", "黑盒 MPNN-Sum", PALETTE["MPNN-Sum"], "x", "-."),
    ]

    # Panel (a): Next-Hop Accuracy
    ax = axes[0]
    for key, label, col, mk, ls in model_specs:
        ys = [exp1[key][s]["next_hop_acc"] for s in str_sizes]
        ax.plot(sizes, ys, label=label, color=col, marker=mk, linestyle=ls, linewidth=2.0, markersize=6.5)
    ax.axvline(16, color="#7f8c8d", linestyle="--", linewidth=1.1)
    ax.text(17.2, 92.0, "训练基准规模\n($N=16$)", fontsize=8.2, color="#566573",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.85))
    ax.set_title("(a) 跨图规模下一跳预测准确率 (%)", fontsize=11, fontweight="bold")
    ax.set_xlabel("测试图节点数 $N$（分布外外推）", fontsize=10)
    ax.set_ylabel("下一跳准确率 (%)", fontsize=10)
    ax.set_ylim(15, 106)
    ax.set_xticks(sizes)
    ax.legend(fontsize=8.0, loc="lower left", frameon=True, facecolor="white", framealpha=0.9)

    # Panel (b): Path Reachability Rate
    ax = axes[1]
    for key, label, col, mk, ls in model_specs:
        ys = [exp1[key][s]["path_reach_rate"] for s in str_sizes]
        ax.plot(sizes, ys, label=label, color=col, marker=mk, linestyle=ls, linewidth=2.0, markersize=6.5)
    ax.set_title("(b) 端到端有效路径可达率 (%)", fontsize=11, fontweight="bold")
    ax.set_xlabel("测试图节点数 $N$（最大跳数 $6 \\to 13$）", fontsize=10)
    ax.set_ylabel("路径可达率 (%)", fontsize=10)
    ax.set_ylim(5, 106)
    ax.set_xticks(sizes)

    # Panel (c): Over-smoothing Dirichlet Energy Decay
    ax = axes[2]
    e_trained = exp1["dirichlet_energy"]["GCN-8-trained"]
    e_probe = exp1["dirichlet_energy"]["GCN-12-probe"]
    ax.plot(range(1, len(e_trained) + 1), e_trained, marker="o", color=PALETTE["GCN-8"], linewidth=2.2, label="已训练 GCN-8 ($N=32$)")
    ax.plot(range(1, len(e_probe) + 1), e_probe, marker="s", linestyle="--", color=PALETTE["GCN-4"], linewidth=2.0, label="深层探针 GCN-12 ($N=32$)")
    ax.set_title("(c) 深层 GCN 狄利克雷能量指数衰减（过平滑）", fontsize=11, fontweight="bold")
    ax.set_xlabel("网络层数 $l$", fontsize=10)
    ax.set_ylabel("归一化狄利克雷能量 $\\tilde{E}(H^{(l)})$", fontsize=10)
    ax.set_xticks(range(1, 13))
    ax.legend(fontsize=8.5, loc="upper right", frameon=True)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig2_ood_generalization.png", bbox_inches="tight")
    plt.close()


def plot_fig3_contextual_and_robustness(data):
    """Figure 3: Exp 2 - Contextual Nonlinearity & Feature/Structural Perturbations."""
    exp2 = data["exp2"]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))

    # Panel (a): Contextual Coupling alpha vs Optimality Cost Gap
    ax = axes[0]
    alphas = [0.0, 0.5, 1.0, 1.5, 2.0]
    a_strs = [str(a) for a in alphas]
    specs_2a = [
        ("Dijkstra (Nominal)", "白盒 Dijkstra（仅名义边权）", PALETTE["Dijkstra"], "s", "-"),
        ("GreyBox (Neural+Dijkstra)", "灰盒 NeuralCost+Dijkstra", PALETTE["GreyBox"], "^", "-"),
        ("GAT-6", "黑盒 GAT-6", PALETTE["GAT-6"], "o", "--"),
        ("GCN-6", "黑盒 GCN-6", PALETTE["GCN-6"], "D", ":"),
    ]
    for k, lbl, col, mk, ls in specs_2a:
        ys = [exp2["part2a_contextual"][a][k]["cost_gap_pct"] for a in a_strs]
        ax.plot(alphas, ys, label=lbl, color=col, marker=mk, linestyle=ls, linewidth=2.1, markersize=6.5)
    ax.annotate("性能交叉点\n($\\alpha \\approx 0.38$)", xy=(0.38, 4.0), xytext=(0.65, 17.5),
                arrowprops=dict(arrowstyle="->", color="#34495e", lw=1.2), fontsize=8.5, color="#1b2631")
    ax.set_title("(a) 隐含上下文耦合强度 $\\alpha$ vs. 路径代价偏差", fontsize=10.8, fontweight="bold")
    ax.set_xlabel("上下文非线性耦合强度 $\\alpha$", fontsize=10)
    ax.set_ylabel("真实最优代价偏差 Gap (%)", fontsize=10)
    ax.legend(fontsize=8.0, loc="upper left", frameon=True)

    # Panel (b): Feature Noise sigma_X vs Cost Gap
    ax = axes[1]
    sigmas = [0.0, 0.1, 0.2, 0.4, 0.6, 0.8]
    s_strs = [str(s) for s in sigmas]
    for k, lbl, col, mk, ls in specs_2a:
        ys = [exp2["part2b_feature_noise"][k][s]["cost_gap_pct"] for s in s_strs]
        ax.plot(sigmas, ys, label=lbl, color=col, marker=mk, linestyle=ls, linewidth=2.1, markersize=6.5)
    ax.set_title("(b) 节点特征噪声 $\\sigma_X$ 下的代价鲁棒性", fontsize=10.8, fontweight="bold")
    ax.set_xlabel("节点属性高斯扰动标准差 $\\sigma_X$", fontsize=10)
    ax.set_ylabel("真实最优代价偏差 Gap (%)", fontsize=10)
    ax.legend(fontsize=8.0, loc="center left", bbox_to_anchor=(0.02, 0.62), frameon=True, facecolor="white", framealpha=0.92)

    # Panel (c): Structural Edge Drop Rate vs Next-Hop Acc & MAE
    ax = axes[2]
    drops = [0.0, 0.05, 0.10, 0.15, 0.20]
    d_strs = [str(d) for d in drops]
    drop_pct = [int(d * 100) for d in drops]
    for k, lbl, col, mk, ls in specs_2a:
        ys = [exp2["part2b_edge_drop"][k][d]["next_hop_acc"] for d in d_strs]
        ax.plot(drop_pct, ys, label=lbl, color=col, marker=mk, linestyle=ls, linewidth=2.1, markersize=6.5)
    ax.set_title("(c) 拓扑边随机损毁率下的决策准确率", fontsize=10.8, fontweight="bold")
    ax.set_xlabel("非桥边随机移除比例 $p_{\\mathrm{drop}}$ (%)", fontsize=10)
    ax.set_ylabel("下一跳决策准确率 (%)", fontsize=10)
    ax.set_xticks(drop_pct)
    ax.legend(fontsize=8.0, loc="lower right", frameon=True)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig3_contextual_and_robustness.png", bbox_inches="tight")
    plt.close()


def plot_fig4_interpretability_metrics(data):
    """Figure 4: Exp 3 - Causal Path F1/IoU & Fidelity+ / Fidelity- curves."""
    summ = data["exp3"]["summary"]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))

    methods = [
        ("Dijkstra (White-Box)", "白盒\nDijkstra", PALETTE["Dijkstra"]),
        ("NAR-MinPlus (Grey-Box)", "灰盒\nNAR-MinPlus", PALETTE["GreyBox"]),
        ("GCN Grad-Saliency", "黑盒 GCN\n梯度显著性", PALETTE["GCN-4"]),
        ("GCN GNNExplainer", "黑盒 GCN\nGNNExplainer", PALETTE["GNNExplainer"]),
        ("GAT Attention", "黑盒 GAT\n注意力权重", PALETTE["GAT-6"]),
    ]

    # Panel (a): Causal Path F1 and IoU
    ax = axes[0]
    x = np.arange(len(methods))
    w = 0.35
    f1s = [summ[m[0]]["path_f1"] for m in methods]
    ious = [summ[m[0]]["path_iou"] for m in methods]
    b1 = ax.bar(x - w / 2, f1s, width=w, color="#2e86c1", label="因果路径 F1")
    b2 = ax.bar(x + w / 2, ious, width=w, color="#f39c12", label="因果路径 IoU")
    for bar in b1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02, f"{bar.get_height():.2f}", ha="center", fontsize=8.0)
    for bar in b2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02, f"{bar.get_height():.2f}", ha="center", fontsize=8.0)
    ax.set_xticks(x)
    ax.set_xticklabels([m[1] for m in methods], fontsize=8.2)
    ax.set_ylim(0, 1.15)
    ax.set_title("(a) 解释子图与真实最短路因果一致度", fontsize=10.8, fontweight="bold")
    ax.set_ylabel("一致度得分（越高越好）", fontsize=10)
    ax.legend(fontsize=8.5, loc="upper right", frameon=True)

    # Panel (b): Fidelity+ (Necessity)
    ratios = [0.1, 0.2, 0.3, 0.5, 0.7]
    r_strs = [str(r) for r in ratios]
    r_pct = [int(r * 100) for r in ratios]

    ax = axes[1]
    line_specs = [
        ("Dijkstra (White-Box)", "白盒 Dijkstra", PALETTE["Dijkstra"], "s", "-"),
        ("NAR-MinPlus (Grey-Box)", "灰盒 NAR-MinPlus", PALETTE["GreyBox"], "^", "--"),
        ("GCN Grad-Saliency", "GCN 梯度显著性", PALETTE["GCN-4"], "D", "-."),
        ("GCN GNNExplainer", "GCN GNNExplainer", PALETTE["GNNExplainer"], "v", ":"),
        ("GAT Attention", "GAT 注意力权重", PALETTE["GAT-6"], "o", "-"),
    ]
    for k, lbl, col, mk, ls in line_specs:
        # Clip display or use log/clean scale; note NAR Fid+ grows large due to 50.0 unreachable penalty
        ys = [summ[k]["fid_plus"][r] for r in r_strs]
        ax.plot(r_pct, ys, label=lbl, color=col, marker=mk, linestyle=ls, linewidth=2.0, markersize=6)
    ax.set_yscale("symlog", linthresh=0.5)
    ax.set_title("(b) 必要性指标 $\\mathrm{Fidelity}+$（移除解释边后误差增幅）", fontsize=10.2, fontweight="bold")
    ax.set_xlabel("移除高重要性边比例 $r$ (%)", fontsize=10)
    ax.set_ylabel("$\\mathrm{Fidelity}+$（越高越充分证明因果必要性）", fontsize=9.5)
    ax.set_xticks(r_pct)
    ax.legend(fontsize=7.8, loc="center right", bbox_to_anchor=(0.98, 0.56), frameon=True, facecolor="white", framealpha=0.92)

    # Panel (c): Fidelity- (Sufficiency, lower is better)
    ax = axes[2]
    for k, lbl, col, mk, ls in line_specs:
        ys = [summ[k]["fid_minus"][r] for r in r_strs]
        ax.plot(r_pct, ys, label=lbl, color=col, marker=mk, linestyle=ls, linewidth=2.0, markersize=6)
    ax.set_title("(c) 充分性指标 $\\mathrm{Fidelity}-$（仅保留解释边误差）", fontsize=10.2, fontweight="bold")
    ax.set_xlabel("仅保留高重要性边比例 $r$ (%)", fontsize=10)
    ax.set_ylabel("$\\mathrm{Fidelity}-$（越低越说明子图自足）", fontsize=9.5)
    ax.set_xticks(r_pct)
    ax.legend(fontsize=7.8, loc="upper right", frameon=True)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig4_interpretability_metrics.png", bbox_inches="tight")
    plt.close()


def plot_fig5_case_study(data):
    """Figure 5: Visual case study on the exact N=16 test graph (s=15 -> t=5)."""
    cs = data["exp3"]["case_study"]
    pos = {int(k): np.array(v) for k, v in cs["pos"].items()}
    src, tgt = cs["source"], cs["target"]
    true_path = cs["true_path"]
    edges = cs["edges"]

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 10.2))
    panels = [
        ("(a) 白盒 Dijkstra：精确最短路 $15\\to 2\\to 3\\to 13\\to 5$（Path F1=1.00）", "dijk"),
        ("(b) 黑盒 GAT-6：多头注意力热力图（注意力发散至非路径边）", "gat"),
        ("(c) 黑盒 GCN-4 + GNNExplainer：扰动掩码归因（含冗余噪声边）", "expl"),
        ("(d) 灰盒 NAR-MinPlus：Tropical 松弛回溯路径（完全对齐真实因果链）", "nar"),
    ]

    for ax, (title, mode) in zip(axes.flat, panels):
        ax.set_aspect("equal")
        ax.set_xlim(-0.06, 1.06)
        ax.set_ylim(-0.18, 1.06)
        ax.axis("off")
        ax.grid(False)
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)

        # Normalize continuous scores for GAT / GNNExplainer
        if mode == "gat":
            vals = np.array([e["gat_attn"] for e in edges])
            vmin, vmax = vals.min(), vals.max()
        elif mode == "expl":
            vals = np.array([e["gcn_expl"] for e in edges])
            vmin, vmax = vals.min(), vals.max()

        for e in edges:
            u, v = e["u"], e["v"]
            x1, y1 = pos[u]
            x2, y2 = pos[v]
            if mode == "dijk":
                if e["is_true_path"]:
                    ax.plot([x1, x2], [y1, y2], color="#1f4e78", linewidth=4.0, zorder=2)
                    ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.02, f"{e['w']:.2f}", fontsize=7.8,
                            color="#1f4e78", fontweight="bold", ha="center",
                            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8))
                else:
                    ax.plot([x1, x2], [y1, y2], color="#d0d7de", linewidth=1.1, zorder=1)
            elif mode == "nar":
                if e["nar_path"]:
                    ax.plot([x1, x2], [y1, y2], color="#1b7837", linewidth=4.0, zorder=2)
                    ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.02, f"{e['w']:.2f}", fontsize=7.8,
                            color="#1b7837", fontweight="bold", ha="center",
                            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8))
                else:
                    ax.plot([x1, x2], [y1, y2], color="#d0d7de", linewidth=1.1, zorder=1)
            else:
                raw_s = e["gat_attn"] if mode == "gat" else e["gcn_expl"]
                norm_s = (raw_s - vmin) / max(1e-6, vmax - vmin)
                col = plt.cm.OrRd(0.15 + 0.85 * norm_s) if mode == "gat" else plt.cm.YlOrBr(0.15 + 0.85 * norm_s)
                lw = 0.9 + 3.6 * norm_s
                ax.plot([x1, x2], [y1, y2], color=col, linewidth=lw, zorder=2 if norm_s > 0.5 else 1)
                if e["is_true_path"]:
                    # Dashed ground-truth reference overlay
                    ax.plot([x1, x2], [y1, y2], color="#1f4e78", linewidth=1.3, linestyle="--", zorder=3)
                if norm_s > 0.68:
                    ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.015, f"{raw_s:.2f}", fontsize=7.3,
                            color="#7b241c", ha="center",
                            bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.75))

        # Draw nodes
        for nid, (px, py) in pos.items():
            if nid == src:
                fc, ec, sz = "#27ae60", "#145a32", 260
            elif nid == tgt:
                fc, ec, sz = "#e74c3c", "#78281f", 260
            elif nid in true_path:
                fc, ec, sz = "#ebf5fb", "#1f4e78", 180
            else:
                fc, ec, sz = "#f8f9f9", "#7f8c8d", 145
            ax.scatter([px], [py], s=sz, c=fc, edgecolors=ec, linewidths=1.6, zorder=4)
            txt_col = "white" if nid in (src, tgt) else "#1b2631"
            ax.text(px, py, str(nid), fontsize=8.0, fontweight="bold", ha="center", va="center", color=txt_col, zorder=5)

        # Compact legend on first panel
        if mode == "dijk":
            h1 = mpatches.Patch(color="#27ae60", label=f"源节点 s={src}")
            h2 = mpatches.Patch(color="#e74c3c", label=f"目标节点 t={tgt}")
            h3 = plt.Line2D([0], [0], color="#1f4e78", lw=3, label=f"真实最短路 (总长={cs['true_dist']:.2f})")
            ax.legend(handles=[h1, h2, h3], fontsize=8.0, loc="lower left", frameon=True, facecolor="white")
        elif mode == "gat":
            h_dash = plt.Line2D([0], [0], color="#1f4e78", lw=1.4, ls="--", label="真实最短路（虚线参照）")
            ax.legend(handles=[h_dash], fontsize=8.0, loc="lower left", frameon=True, facecolor="white")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig5_case_study_graph.png", bbox_inches="tight")
    plt.close()


def plot_fig6_pareto_dialectic(data):
    """Figure 6: Interpretability vs Performance Pareto Frontier & 5-Axis Radar."""
    exp1 = data["exp1"]
    exp2a = data["exp2"]["part2a_contextual"]["1.0"]
    exp3 = data["exp3"]["summary"]

    fig = plt.figure(figsize=(13.6, 5.2))
    ax1 = fig.add_subplot(1, 2, 1)
    ax2 = fig.add_subplot(1, 2, 2, polar=True)

    # Panel (a): Interpretability (Path F1) vs Contextual Performance (100 - Cost Gap % at alpha=1.0)
    # Bubble size = OOD N=64 Reachability
    points = [
        ("白盒 Dijkstra\n(名义权重)", exp3["Dijkstra (White-Box)"]["path_f1"],
         100.0 - exp2a["Dijkstra (Nominal)"]["cost_gap_pct"], exp1["Dijkstra"]["64"]["path_reach_rate"],
         PALETTE["Dijkstra"], (-128, -32)),
        ("黑盒 GCN-4/6\n(Grad-Saliency)", exp3["GCN Grad-Saliency"]["path_f1"],
         100.0 - exp2a["GCN-6"]["cost_gap_pct"], exp1["GCN-4"]["64"]["path_reach_rate"],
         PALETTE["GCN-4"], (16, 6)),
        ("黑盒 GAT-6\n(Attention)", exp3["GAT Attention"]["path_f1"],
         100.0 - exp2a["GAT-6"]["cost_gap_pct"], exp1["GAT-6"]["64"]["path_reach_rate"],
         PALETTE["GAT-6"], (16, -28)),
        ("灰盒融合\n(NeuralCost+Dijkstra)", exp3["NAR-MinPlus (Grey-Box)"]["path_f1"],
         100.0 - exp2a["GreyBox (Neural+Dijkstra)"]["cost_gap_pct"], exp1["NAR-MinPlus"]["64"]["path_reach_rate"],
         PALETTE["GreyBox"], (-155, -14)),
    ]

    # Shaded regions
    ax1.axvspan(0.0, 0.55, ymin=0.0, ymax=1.0, color="#fef5e7", alpha=0.55, zorder=0)
    ax1.axvspan(0.85, 1.10, ymin=0.0, ymax=1.0, color="#eafaf1", alpha=0.55, zorder=0)

    for lbl, x_val, y_val, ood_reach, col, offset in points:
        sz = 120 + 4.5 * ood_reach
        ax1.scatter([x_val], [y_val], s=sz, color=col, alpha=0.88, edgecolors="#1b2631", linewidths=1.3, zorder=3)
        ax1.annotate(f"{lbl}\n(OOD可达={ood_reach:.1f}%)", xy=(x_val, y_val), xytext=offset,
                     textcoords="offset points", fontsize=8.2, fontweight="bold", color=col,
                     bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=col, alpha=0.92), zorder=4)

    # Pareto arrows placed cleanly without crossing label boxes
    ax1.annotate("", xy=(0.97, 97.2), xytext=(0.20, 92.6),
                 arrowprops=dict(arrowstyle="->", color="#1b7837", lw=1.6, ls="--", connectionstyle="arc3,rad=-0.12"), zorder=2)
    ax1.annotate("", xy=(1.00, 94.8), xytext=(1.00, 87.2),
                 arrowprops=dict(arrowstyle="->", color="#1b7837", lw=1.6, ls="--"), zorder=2)

    ax1.set_title("(a) 可解释性 vs. 复杂上下文性能帕累托前沿 ($\\alpha=1.0$)", fontsize=10.8, fontweight="bold")
    ax1.set_xlabel("因果可解释性（解释子图 Path F1）", fontsize=10)
    ax1.set_ylabel("上下文最优性保持率 $100\\% - \\mathrm{Gap}$ (%)", fontsize=10)
    ax1.set_xlim(0.05, 1.10)
    ax1.set_ylim(55, 104)

    # Panel (b): 5-Axis Radar Chart (all normalized 0..1 from real experiment metrics!)
    # Axes:
    # 1. 符号精确性: (1 - MAE_N16_norm) / 100% NH at N=16
    # 2. 复杂环境性能: (100 - CostGap at alpha=1.5)/100
    # 3. 跨尺度泛化: Reachability at N=64 / 100
    # 4. 特征扰动鲁棒性: (100 - CostGap at sigma=0.8)/100
    # 5. 因果可解释性: Path F1
    categories = ["符号精确性\n($N=16$)", "复杂环境性能\n($\\alpha=1.5$)", "跨尺度泛化\n($N=64$)", "特征噪声鲁棒性\n($\\sigma_X=0.8$)", "因果可解释性\n(Path F1)"]
    N_cat = len(categories)
    angles = np.linspace(0, 2 * np.pi, N_cat, endpoint=False).tolist()
    angles += angles[:1]

    exp2_a15 = data["exp2"]["part2a_contextual"]["1.5"]
    fn = data["exp2"]["part2b_feature_noise"]

    radar_data = {
        "白盒 Dijkstra": [
            exp1["Dijkstra"]["16"]["next_hop_acc"] / 100.0,
            (100.0 - exp2_a15["Dijkstra (Nominal)"]["cost_gap_pct"]) / 100.0,
            exp1["Dijkstra"]["64"]["path_reach_rate"] / 100.0,
            (100.0 - fn["Dijkstra (Nominal)"]["0.8"]["cost_gap_pct"]) / 100.0,
            exp3["Dijkstra (White-Box)"]["path_f1"],
        ],
        "黑盒 GAT-6": [
            exp1["GAT-6"]["16"]["next_hop_acc"] / 100.0,
            (100.0 - exp2_a15["GAT-6"]["cost_gap_pct"]) / 100.0,
            exp1["GAT-6"]["64"]["path_reach_rate"] / 100.0,
            (100.0 - fn["GAT-6"]["0.8"]["cost_gap_pct"]) / 100.0,
            exp3["GAT Attention"]["path_f1"],
        ],
        "黑盒 GCN": [
            exp1["GCN-4"]["16"]["next_hop_acc"] / 100.0,
            (100.0 - exp2_a15["GCN-6"]["cost_gap_pct"]) / 100.0,
            exp1["GCN-4"]["64"]["path_reach_rate"] / 100.0,
            (100.0 - fn["GCN-6"]["0.8"]["cost_gap_pct"]) / 100.0,
            exp3["GCN Grad-Saliency"]["path_f1"],
        ],
        "灰盒融合 (NAR/Neural+Dijk)": [
            exp1["NAR-MinPlus"]["16"]["next_hop_acc"] / 100.0,
            (100.0 - exp2_a15["GreyBox (Neural+Dijkstra)"]["cost_gap_pct"]) / 100.0,
            exp1["NAR-MinPlus"]["64"]["path_reach_rate"] / 100.0,
            (100.0 - fn["GreyBox (Neural+Dijkstra)"]["0.8"]["cost_gap_pct"]) / 100.0,
            exp3["NAR-MinPlus (Grey-Box)"]["path_f1"],
        ],
    }
    radar_cols = {
        "白盒 Dijkstra": PALETTE["Dijkstra"],
        "黑盒 GAT-6": PALETTE["GAT-6"],
        "黑盒 GCN": PALETTE["GCN-4"],
        "灰盒融合 (NAR/Neural+Dijk)": PALETTE["GreyBox"],
    }

    for name, vals in radar_data.items():
        v_closed = vals + vals[:1]
        ax2.plot(angles, v_closed, linewidth=2.1, label=name, color=radar_cols[name])
        ax2.fill(angles, v_closed, alpha=0.12, color=radar_cols[name])

    ax2.set_xticks(angles[:-1])
    ax2.set_xticklabels(categories, fontsize=8.5)
    ax2.set_ylim(0, 1.05)
    ax2.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax2.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], fontsize=7.5, color="#566573")
    ax2.set_title("(b) 多维综合能力雷达图（实测归一化指标）", fontsize=10.8, fontweight="bold", pad=20)
    ax2.legend(fontsize=8.2, loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=2, frameon=True)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig6_pareto_dialectic.png", bbox_inches="tight")
    plt.close()


def main():
    data = load_results()
    plot_fig1_architecture()
    plot_fig2_ood_generalization(data)
    plot_fig3_contextual_and_robustness(data)
    plot_fig4_interpretability_metrics(data)
    plot_fig5_case_study(data)
    plot_fig6_pareto_dialectic(data)
    print("Generated all 6 figures in:", FIG_DIR)


if __name__ == "__main__":
    main()
