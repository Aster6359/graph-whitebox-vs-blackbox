"""
Algorithm Design & Analysis Project:
White-Box vs. Black-Box Graph Algorithms: From Dijkstra to Graph Neural Networks
Reproducible Experimental Suite (Accuracy, Robustness, Interpretability)
"""

import json
import math
import os
import random
import time
from pathlib import Path

import networkx as nx
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SEED = 42
BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==============================================================================
# 1. Graph Generation & White-Box Exact Solvers
# ==============================================================================

def generate_knn_geometric_graph(
    n_nodes: int,
    k: int = 4,
    feat_dim: int = 4,
    alpha_context: float = 0.0,
    context_W1: np.ndarray = None,
    context_M: np.ndarray = None,
    noise_std: float = 0.0,
):
    """
    Generate a connected undirected weighted 2D k-NN geometric graph.
    Ensures non-trivial diameter scaling O(sqrt(N)) for OOD hop tests.
    """
    pos = np.random.rand(n_nodes, 2).astype(np.float32)
    dist_mat = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)

    G = nx.Graph()
    for i in range(n_nodes):
        G.add_node(i, pos=pos[i])

    # Connect k nearest neighbors symmetrically
    for i in range(n_nodes):
        nbrs = np.argsort(dist_mat[i])[1 : k + 1]
        for j in nbrs:
            if not G.has_edge(i, int(j)):
                base_w = float(dist_mat[i, j] * 2.5 + np.random.uniform(0.15, 0.45))
                G.add_edge(i, int(j), w_obs=base_w)

    # Ensure single connected component
    while not nx.is_connected(G):
        comps = [list(c) for c in nx.connected_components(G)]
        best_pair = None
        best_d = 1e9
        for a in comps[0]:
            for b in comps[1]:
                if dist_mat[a, b] < best_d:
                    best_d = dist_mat[a, b]
                    best_pair = (a, b)
        u, v = best_pair
        G.add_edge(u, v, w_obs=float(dist_mat[u, v] * 2.5 + 0.25))

    # Node features (context attributes)
    X = np.random.randn(n_nodes, feat_dim).astype(np.float32)

    # Compute true edge weights (for alpha=0, w_true == w_obs)
    for u, v, data in G.edges(data=True):
        w_obs = data["w_obs"]
        if alpha_context > 0.0 and context_W1 is not None and context_M is not None:
            xu, xv = X[u], X[v]
            pair_feat = np.concatenate([xu + xv, np.abs(xu - xv)])
            nonlin = max(0.0, float(context_W1 @ pair_feat)) + 0.45 * math.sin(float(xu @ context_M @ xv)) + 0.45
            noise = float(np.random.normal(0.0, noise_std)) if noise_std > 0 else 0.0
            w_true = max(0.08, w_obs + alpha_context * nonlin + noise)
        else:
            w_true = w_obs
        data["w_true"] = float(w_true)

    return G, X


def dijkstra_with_trace(G: nx.Graph, source: int, weight_key: str = "w_true"):
    """
    White-box Dijkstra returning distances, predecessors, and relaxation trace.
    """
    import heapq

    n = G.number_of_nodes()
    dist = np.full(n, np.inf, dtype=np.float32)
    pred = np.full(n, -1, dtype=np.int64)
    visited = np.zeros(n, dtype=bool)
    dist[source] = 0.0
    pred[source] = source
    pq = [(0.0, source)]
    relaxations = 0
    pop_order = []

    while pq:
        d, u = heapq.heappop(pq)
        if visited[u]:
            continue
        visited[u] = True
        pop_order.append(u)
        for v in G.neighbors(u):
            w = G[u][v][weight_key]
            relaxations += 1
            if d + w < dist[v] - 1e-7:
                dist[v] = d + w
                pred[v] = u
                heapq.heappush(pq, (float(dist[v]), v))

    return dist, pred, relaxations, pop_order


def graph_to_tensors(G: nx.Graph, X: np.ndarray, source: int, weight_key: str = "w_true"):
    """Convert graph + source into dense tensors for batched GNN processing."""
    n = G.number_of_nodes()
    adj = np.zeros((n, n), dtype=np.float32)
    w_obs_mat = np.full((n, n), 1e4, dtype=np.float32)
    w_true_mat = np.full((n, n), 1e4, dtype=np.float32)
    np.fill_diagonal(w_obs_mat, 0.0)
    np.fill_diagonal(w_true_mat, 0.0)

    for u, v, d in G.edges(data=True):
        adj[u, v] = adj[v, u] = 1.0
        w_obs_mat[u, v] = w_obs_mat[v, u] = d["w_obs"]
        w_true_mat[u, v] = w_true_mat[v, u] = d["w_true"]

    dist_true, pred_true, _, _ = dijkstra_with_trace(G, source, weight_key=weight_key)
    src_oh = np.zeros((n, 1), dtype=np.float32)
    src_oh[source, 0] = 1.0
    node_feat = np.concatenate([src_oh, X], axis=-1)

    return {
        "adj": torch.tensor(adj, dtype=torch.float32),
        "w_obs": torch.tensor(w_obs_mat, dtype=torch.float32),
        "w_true": torch.tensor(w_true_mat, dtype=torch.float32),
        "node_feat": torch.tensor(node_feat, dtype=torch.float32),
        "dist_true": torch.tensor(dist_true, dtype=torch.float32),
        "pred_true": torch.tensor(pred_true, dtype=torch.long),
        "source": source,
    }


def make_dataset(
    num_graphs: int,
    n_nodes: int,
    alpha_context: float = 0.0,
    context_W1: np.ndarray = None,
    context_M: np.ndarray = None,
    noise_std: float = 0.0,
):
    items = []
    for _ in range(num_graphs):
        G, X = generate_knn_geometric_graph(
            n_nodes,
            k=4,
            feat_dim=4,
            alpha_context=alpha_context,
            context_W1=context_W1,
            context_M=context_M,
            noise_std=noise_std,
        )
        source = int(np.random.randint(0, n_nodes))
        t = graph_to_tensors(G, X, source, weight_key="w_true")
        t["nx_graph"] = G
        t["raw_X"] = X
        items.append(t)
    return items


def collate_batch(items, device=DEVICE):
    B = len(items)
    N = items[0]["adj"].shape[0]
    F_dim = items[0]["node_feat"].shape[1]
    adj = torch.stack([x["adj"] for x in items]).to(device)
    w_obs = torch.stack([x["w_obs"] for x in items]).to(device)
    w_true = torch.stack([x["w_true"] for x in items]).to(device)
    node_feat = torch.stack([x["node_feat"] for x in items]).to(device)
    dist_true = torch.stack([x["dist_true"] for x in items]).to(device)
    pred_true = torch.stack([x["pred_true"] for x in items]).to(device)
    sources = torch.tensor([x["source"] for x in items], dtype=torch.long, device=device)
    return {
        "adj": adj,
        "w_obs": w_obs,
        "w_true": w_true,
        "node_feat": node_feat,
        "dist_true": dist_true,
        "pred_true": pred_true,
        "sources": sources,
        "B": B,
        "N": N,
        "F": F_dim,
    }


# ==============================================================================
# 2. Black-Box GNN & Grey-Box Neural Algorithmic Models
# ==============================================================================

class EdgePredictorHead(nn.Module):
    """Predict next-hop/predecessor logits over neighbors + distance."""
    def __init__(self, hid_dim: int):
        super().__init__()
        self.dist_head = nn.Sequential(
            nn.Linear(hid_dim, hid_dim),
            nn.GELU(),
            nn.Linear(hid_dim, 1),
        )
        self.edge_scorer = nn.Sequential(
            nn.Linear(hid_dim * 2 + 1, hid_dim),
            nn.GELU(),
            nn.Linear(hid_dim, 1),
        )

    def forward(self, h, adj, w_mat):
        # h: [B, N, D]
        B, N, D = h.shape
        dist_pred = F.softplus(self.dist_head(h).squeeze(-1))  # [B, N]

        hi = h.unsqueeze(2).expand(B, N, N, D)  # target v
        hj = h.unsqueeze(1).expand(B, N, N, D)  # candidate pred u
        w_feat = (w_mat * adj).unsqueeze(-1)
        pair = torch.cat([hi, hj, w_feat], dim=-1)
        logits = self.edge_scorer(pair).squeeze(-1)  # [B, N, N] (v, u)

        # Mask non-neighbors (allow self-loop only for source prediction)
        eye = torch.eye(N, device=h.device).unsqueeze(0)
        valid_mask = (adj + eye) > 0.5
        logits = logits.masked_fill(~valid_mask, -1e9)
        return dist_pred, logits


class GCNModel(nn.Module):
    """Standard Spectral GCN (Kipf & Welling) with L layers."""
    def __init__(self, in_dim: int, hid_dim: int = 64, num_layers: int = 4, use_edge_inv: bool = True):
        super().__init__()
        self.num_layers = num_layers
        self.use_edge_inv = use_edge_inv
        self.enc = nn.Linear(in_dim, hid_dim)
        self.convs = nn.ModuleList([nn.Linear(hid_dim, hid_dim) for _ in range(num_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hid_dim) for _ in range(num_layers)])
        self.head = EdgePredictorHead(hid_dim)

    def forward(self, node_feat, adj, w_mat, steps=None, return_dirichlet=False):
        B, N, _ = node_feat.shape
        eye = torch.eye(N, device=node_feat.device).unsqueeze(0)
        if self.use_edge_inv:
            # Weight-modulated adjacency: closer edges have stronger coupling
            A_tilde = adj * torch.exp(-0.5 * w_mat.clamp(max=20.0)) + eye
        else:
            A_tilde = adj + eye
        deg = A_tilde.sum(dim=-1).clamp(min=1e-6)
        deg_inv_sqrt = deg.pow(-0.5)
        A_norm = deg_inv_sqrt.unsqueeze(-1) * A_tilde * deg_inv_sqrt.unsqueeze(-2)

        h = F.relu(self.enc(node_feat))
        energies = []
        # Compute normalized Laplacian for Dirichlet energy monitoring
        if return_dirichlet:
            A_bin = adj + eye
            d_bin = A_bin.sum(dim=-1).clamp(min=1e-6)
            d_isq = d_bin.pow(-0.5)
            L_sym = eye - d_isq.unsqueeze(-1) * A_bin * d_isq.unsqueeze(-2)

        for l in range(self.num_layers):
            agg = torch.bmm(A_norm, h)
            h = F.relu(self.norms[l](self.convs[l](agg)))
            if return_dirichlet:
                # E(H) = 0.5 * tr(H^T L_sym H) / ||H||_F^2 (normalized to measure smoothness)
                num = (h * torch.bmm(L_sym, h)).sum(dim=(1, 2))
                den = (h * h).sum(dim=(1, 2)).clamp(min=1e-8)
                energies.append((0.5 * num / den).mean().item())

        dist_pred, logits = self.head(h, adj, w_mat)
        if return_dirichlet:
            return dist_pred, logits, energies
        return dist_pred, logits


class GATLayer(nn.Module):
    def __init__(self, hid_dim: int, num_heads: int = 4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hid_dim // num_heads
        self.W = nn.Linear(hid_dim, hid_dim, bias=False)
        self.a_src = nn.Parameter(torch.randn(num_heads, self.head_dim) * 0.1)
        self.a_dst = nn.Parameter(torch.randn(num_heads, self.head_dim) * 0.1)
        self.a_edge = nn.Parameter(torch.randn(num_heads, 1) * 0.1)
        self.norm = nn.LayerNorm(hid_dim)

    def forward(self, h, adj, w_mat):
        B, N, D = h.shape
        H = self.num_heads
        d_k = self.head_dim

        Wh = self.W(h).view(B, N, H, d_k)  # [B, N, H, d_k]
        e_src = (Wh * self.a_src.view(1, 1, H, d_k)).sum(-1)  # [B, N, H]
        e_dst = (Wh * self.a_dst.view(1, 1, H, d_k)).sum(-1)  # [B, N, H]

        edge_bias = (w_mat * adj).unsqueeze(-1) * self.a_edge.view(1, 1, 1, H)  # [B, N, N, H]
        e = F.leaky_relu(e_dst.unsqueeze(2) + e_src.unsqueeze(1) + edge_bias, 0.2)  # [B, N, N, H]

        eye = torch.eye(N, device=h.device).unsqueeze(0)
        mask = ((adj + eye) > 0.5).unsqueeze(-1)
        e = e.masked_fill(~mask, -1e9)
        attn = F.softmax(e, dim=2)  # attention from j (col) to i (row): [B, N, N, H]

        # Aggregate
        Wh_p = Wh.permute(0, 2, 1, 3)  # [B, H, N, d_k]
        attn_p = attn.permute(0, 3, 1, 2)  # [B, H, N, N]
        out = torch.matmul(attn_p, Wh_p).permute(0, 2, 1, 3).reshape(B, N, D)
        out = F.elu(self.norm(out + h))
        return out, attn.mean(dim=-1)  # return head-averaged attention [B, N, N]


class GATModel(nn.Module):
    def __init__(self, in_dim: int, hid_dim: int = 64, num_layers: int = 6, num_heads: int = 4):
        super().__init__()
        self.enc = nn.Linear(in_dim, hid_dim)
        self.layers = nn.ModuleList([GATLayer(hid_dim, num_heads) for _ in range(num_layers)])
        self.head = EdgePredictorHead(hid_dim)

    def forward(self, node_feat, adj, w_mat, steps=None, return_attn=False):
        h = F.relu(self.enc(node_feat))
        attns = []
        for layer in self.layers:
            h, attn = layer(h, adj, w_mat)
            if return_attn:
                attns.append(attn)
        dist_pred, logits = self.head(h, adj, w_mat)
        if return_attn:
            return dist_pred, logits, torch.stack(attns, dim=0).mean(dim=0)  # [B, N, N]
        return dist_pred, logits


class MPNNSumModel(nn.Module):
    """Recurrent Sum-Aggregation MPNN (black-box baseline with T steps)."""
    def __init__(self, in_dim: int, hid_dim: int = 64, default_steps: int = 8):
        super().__init__()
        self.default_steps = default_steps
        self.enc = nn.Linear(in_dim, hid_dim)
        self.msg_mlp = nn.Sequential(
            nn.Linear(hid_dim * 2 + 1, hid_dim),
            nn.GELU(),
            nn.Linear(hid_dim, hid_dim),
        )
        self.upd_gru = nn.GRUCell(hid_dim, hid_dim)
        self.head = EdgePredictorHead(hid_dim)

    def forward(self, node_feat, adj, w_mat, steps=None):
        T = steps if steps is not None else self.default_steps
        B, N, _ = node_feat.shape
        h0 = F.relu(self.enc(node_feat))
        h = h0
        D = h.shape[-1]
        w_feat = (w_mat * adj).unsqueeze(-1)
        mask = adj.unsqueeze(-1)

        for _ in range(T):
            hi = h.unsqueeze(2).expand(B, N, N, D)
            hj = h.unsqueeze(1).expand(B, N, N, D)
            m = self.msg_mlp(torch.cat([hi, hj, w_feat], dim=-1)) * mask
            agg = m.sum(dim=2) / adj.sum(dim=-1, keepdim=True).clamp(min=1.0)
            h = self.upd_gru(agg.reshape(B * N, D), h.reshape(B * N, D)).reshape(B, N, D)

        return self.head(h, adj, w_mat)


class NARMinPlusModel(nn.Module):
    """
    Grey-Box Neural Algorithmic Reasoner (NAR-MinPlus):
    Structurally aligned with Bellman-Ford over the Tropical Semiring (R U {inf}, min, +).
    Learns neural edge-weight correction + performs differentiable soft-min / hard-min relaxation.
    """
    def __init__(self, in_dim: int, default_steps: int = 12, use_learned_cost: bool = True):
        super().__init__()
        self.default_steps = default_steps
        self.use_learned_cost = use_learned_cost
        # Edge cost network: w_hat = softplus(w_obs + delta_w(x_u, x_v, w_obs))
        feat_only_dim = in_dim - 1
        self.edge_cost_net = nn.Sequential(
            nn.Linear(feat_only_dim * 2 + 1, 32),
            nn.GELU(),
            nn.Linear(32, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )
        # Initialize last layer near zero so initially w_hat ~= w_obs
        nn.init.zeros_(self.edge_cost_net[-1].weight)
        nn.init.zeros_(self.edge_cost_net[-1].bias)
        self.log_tau = nn.Parameter(torch.tensor(-2.5))

    def predict_edge_weights(self, node_feat, adj, w_mat):
        if not self.use_learned_cost:
            return w_mat
        B, N, _ = node_feat.shape
        x = node_feat[:, :, 1:]  # exclude source indicator
        xi = x.unsqueeze(2).expand(B, N, N, x.shape[-1])
        xj = x.unsqueeze(1).expand(B, N, N, x.shape[-1])
        pair_in = torch.cat([xi + xj, torch.abs(xi - xj), (w_mat * adj).unsqueeze(-1)], dim=-1)
        delta = self.edge_cost_net(pair_in).squeeze(-1)
        delta_sym = 0.5 * (delta + delta.transpose(1, 2))
        w_hat = F.softplus(w_mat + delta_sym) * adj + (1.0 - adj) * 1e4
        diag_mask = torch.eye(N, device=node_feat.device).unsqueeze(0)
        w_hat = w_hat * (1.0 - diag_mask)
        return w_hat

    def forward(self, node_feat, adj, w_mat, steps=None, hard_eval: bool = False):
        T = steps if steps is not None else self.default_steps
        B, N, _ = node_feat.shape
        src_mask = node_feat[:, :, 0] > 0.5  # [B, N]

        w_hat = self.predict_edge_weights(node_feat, adj, w_mat)
        # Initialize d^(0)[s] = 0, d^(0)[v != s] = 50.0
        d = torch.where(src_mask, torch.zeros_like(src_mask, dtype=torch.float32), torch.full_like(src_mask, 50.0, dtype=torch.float32))

        eye = torch.eye(N, device=node_feat.device).unsqueeze(0)
        valid_nbr = (adj + eye) > 0.5
        tau = torch.exp(self.log_tau).clamp(min=0.01, max=0.5)

        for _ in range(T):
            # candidate[b, v, u] = d[b, u] + w_hat[b, v, u] (with self-loop w=0)
            w_eff = torch.where(eye > 0.5, torch.zeros_like(w_hat), w_hat)
            cand = d.unsqueeze(1) + w_eff  # [B, N, N]
            cand = cand.masked_fill(~valid_nbr, 1e4)
            if hard_eval or not self.training:
                d_new = cand.min(dim=2).values
            else:
                # Differentiable soft-min
                weights = F.softmax(-cand / tau, dim=2)
                d_new = (weights * cand).sum(dim=2)
            d = torch.where(src_mask, torch.zeros_like(d), d_new)

        # Final predecessor logits: non-source nodes must select an actual neighbor (never self-loop)
        valid_pred = (adj > 0.5) | (src_mask.unsqueeze(-1) & (eye > 0.5))
        cand_pred = d.unsqueeze(1) + w_hat
        cand_pred = cand_pred.masked_fill(~valid_pred, 1e4)
        logits = -cand_pred * 10.0
        logits = logits.masked_fill(~valid_pred, -1e9)
        return d, logits


# ==============================================================================
# 3. Training & Evaluation Utilities
# ==============================================================================

def train_model(model, train_items, val_items, epochs=60, lr=2e-3, batch_size=64, name="Model"):
    model = model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    # Pre-collate entire train and val datasets onto DEVICE once for 10x speedup
    tr_b = collate_batch(train_items, device=DEVICE)
    va_b = collate_batch(val_items, device=DEVICE)
    n_tr = tr_b["B"]

    best_val = 1e9
    best_state = None
    t0 = time.time()

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, device=DEVICE)
        for i in range(0, n_tr, batch_size):
            idx = perm[i : i + batch_size]
            nf = tr_b["node_feat"][idx]
            adj = tr_b["adj"][idx]
            w_obs = tr_b["w_obs"][idx]
            dt = tr_b["dist_true"][idx]
            pt = tr_b["pred_true"][idx]

            dist_pred, logits = model(nf, adj, w_obs)
            loss_dist = F.smooth_l1_loss(dist_pred, dt)
            loss_edge = F.cross_entropy(logits.view(-1, tr_b["N"]), pt.view(-1))
            loss = loss_dist + 1.2 * loss_edge
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        scheduler.step()

        if (ep + 1) % 10 == 0 or ep == epochs - 1:
            model.eval()
            with torch.no_grad():
                dp, lg = model(va_b["node_feat"], va_b["adj"], va_b["w_obs"])
                v_loss = F.smooth_l1_loss(dp, va_b["dist_true"]).item() + 1.2 * F.cross_entropy(
                    lg.view(-1, va_b["N"]), va_b["pred_true"].view(-1)
                ).item()
                if v_loss < best_val:
                    best_val = v_loss
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_time = time.time() - t0
    if best_state is not None:
        model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    return model, train_time


def reconstruct_path_metrics(pred_mat, source, w_true_np, dist_true_np):
    """
    Given predicted predecessors pred_mat[N], reconstruct path from every target v != s to s.
    Returns (reachability_rate, mean_cost_gap_on_reached).
    """
    N = len(pred_mat)
    reached = 0
    total_targets = N - 1
    gaps = []

    for t in range(N):
        if t == source:
            continue
        cur = t
        seen = {cur}
        cost = 0.0
        ok = False
        for _ in range(N):
            p = int(pred_mat[cur])
            if p == cur or p < 0 or p >= N:
                break
            if w_true_np[cur, p] > 1e3:
                break
            cost += float(w_true_np[cur, p])
            if p == source:
                ok = True
                break
            if p in seen:
                break
            seen.add(p)
            cur = p
        if ok:
            reached += 1
            opt_c = float(dist_true_np[t])
            if opt_c > 1e-6:
                gaps.append((cost - opt_c) / opt_c)
            else:
                gaps.append(0.0)
    reach_rate = reached / max(1, total_targets)
    mean_gap = float(np.mean(gaps)) if gaps else 1.0
    return reach_rate, mean_gap


@torch.no_grad()
def evaluate_model(model, items, steps=None):
    model.eval()
    batch = collate_batch(items)
    t0 = time.time()
    dist_pred, logits = model(batch["node_feat"], batch["adj"], batch["w_obs"], steps=steps)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    infer_ms = (time.time() - t0) * 1000.0 / len(items)

    mae = torch.abs(dist_pred - batch["dist_true"]).mean().item()
    rel_err = (torch.abs(dist_pred - batch["dist_true"]) / batch["dist_true"].clamp(min=0.1)).mean().item()

    pred_nxt = logits.argmax(dim=-1)  # [B, N]
    # Next-hop accuracy (excluding source node)
    N = batch["N"]
    src_mask = torch.arange(N, device=DEVICE).unsqueeze(0) == batch["sources"].unsqueeze(1)
    non_src = ~src_mask
    nh_acc = (pred_nxt[non_src] == batch["pred_true"][non_src]).float().mean().item()

    # Path reachability & optimality gap
    pred_nxt_np = pred_nxt.cpu().numpy()
    w_true_np = batch["w_true"].cpu().numpy()
    dist_true_np = batch["dist_true"].cpu().numpy()
    srcs_np = batch["sources"].cpu().numpy()

    reaches, gaps = [], []
    for b in range(len(items)):
        r, g = reconstruct_path_metrics(pred_nxt_np[b], int(srcs_np[b]), w_true_np[b], dist_true_np[b])
        reaches.append(r)
        gaps.append(g)

    return {
        "mae": float(mae),
        "rel_err": float(rel_err),
        "next_hop_acc": float(nh_acc * 100.0),
        "path_reach_rate": float(np.mean(reaches) * 100.0),
        "cost_gap_pct": float(np.mean(gaps) * 100.0),
        "infer_ms_per_graph": float(infer_ms),
    }


def evaluate_dijkstra_baseline(items, use_obs_weight: bool = True):
    t0 = time.time()
    maes, nh_accs, reaches, gaps = [], [], [], []
    w_key = "w_obs" if use_obs_weight else "w_true"
    for item in items:
        G = item["nx_graph"]
        src = item["source"]
        dist_p, pred_p, _, _ = dijkstra_with_trace(G, src, weight_key=w_key)
        dist_t = item["dist_true"].numpy()
        pred_t = item["pred_true"].numpy()
        w_true_np = item["w_true"].numpy()

        mask = np.arange(len(dist_t)) != src
        # True cost of path chosen by nominal Dijkstra
        r, g = reconstruct_path_metrics(pred_p, src, w_true_np, dist_t)
        maes.append(float(np.abs(dist_p - dist_t).mean()))
        nh_accs.append(float((pred_p[mask] == pred_t[mask]).mean()))
        reaches.append(r)
        gaps.append(g)
    infer_ms = (time.time() - t0) * 1000.0 / len(items)
    return {
        "mae": float(np.mean(maes)),
        "next_hop_acc": float(np.mean(nh_accs) * 100.0),
        "path_reach_rate": float(np.mean(reaches) * 100.0),
        "cost_gap_pct": float(np.mean(gaps) * 100.0),
        "infer_ms_per_graph": float(infer_ms),
    }


# ==============================================================================
# 4. Experiment 1: OOD Scale Generalization & Over-Smoothing
# ==============================================================================

def run_experiment_1():
    print("\n=== Running Experiment 1: Exact Symbolic Graphs & OOD Size Generalization ===")
    train_items = make_dataset(600, n_nodes=16, alpha_context=0.0)
    val_items = make_dataset(100, n_nodes=16, alpha_context=0.0)
    test_sizes = [16, 24, 32, 48, 64]
    test_sets = {n: make_dataset(100, n_nodes=n, alpha_context=0.0) for n in test_sizes}

    models = {
        "GCN-4": (GCNModel(5, hid_dim=64, num_layers=4), 80, 2e-3),
        "GCN-8": (GCNModel(5, hid_dim=64, num_layers=8), 80, 2e-3),
        "GAT-6": (GATModel(5, hid_dim=64, num_layers=6, num_heads=4), 80, 2e-3),
        "MPNN-Sum": (MPNNSumModel(5, hid_dim=64, default_steps=8), 80, 2e-3),
        "NAR-MinPlus": (NARMinPlusModel(5, default_steps=12, use_learned_cost=False), 40, 1e-2),
    }

    results = {"Dijkstra": {}, "train_times": {}, "param_counts": {}, "dirichlet_energy": {}}

    for n in test_sizes:
        results["Dijkstra"][str(n)] = evaluate_dijkstra_baseline(test_sets[n], use_obs_weight=True)

    trained_models = {}
    for m_name, (m, ep, lr) in models.items():
        print(f"Training {m_name}...")
        m, t_sec = train_model(m, train_items, val_items, epochs=ep, lr=lr, name=m_name)
        trained_models[m_name] = m
        results["train_times"][m_name] = round(t_sec, 2)
        results["param_counts"][m_name] = sum(p.numel() for p in m.parameters())
        results[m_name] = {}

        for n in test_sizes:
            # For recurrent models, scale steps proportionally to sqrt(N) or diameter
            steps = None
            if m_name in ("MPNN-Sum", "NAR-MinPlus"):
                steps = max(10, int(2.2 * math.sqrt(n) + 4))
            metrics = evaluate_model(m, test_sets[n], steps=steps)
            results[m_name][str(n)] = metrics
            print(
                f"  [{m_name} @ N={n}] MAE={metrics['mae']:.3f}, "
                f"NextHop={metrics['next_hop_acc']:.1f}%, Reach={metrics['path_reach_rate']:.1f}%"
            )

    # Measure layer-wise Dirichlet Energy (Over-smoothing verification on N=32)
    b32 = collate_batch(test_sets[32])
    with torch.no_grad():
        _, _, e_gcn8 = trained_models["GCN-8"](b32["node_feat"], b32["adj"], b32["w_obs"], return_dirichlet=True)
        # Also create an untrained/12-layer deep GCN probe to show exponential decay across L=1..12
        gcn12 = GCNModel(5, hid_dim=64, num_layers=12).to(DEVICE)
        gcn12.eval()
        _, _, e_gcn12_init = gcn12(b32["node_feat"], b32["adj"], b32["w_obs"], return_dirichlet=True)
        results["dirichlet_energy"]["GCN-8-trained"] = e_gcn8
        results["dirichlet_energy"]["GCN-12-probe"] = e_gcn12_init

    # Average hop distance across graph sizes for theoretical interpretation
    avg_hops = {}
    for n in test_sizes:
        hops = []
        for item in test_sets[n][:50]:
            lens = nx.single_source_shortest_path_length(item["nx_graph"], item["source"])
            hops.extend(list(lens.values()))
        avg_hops[str(n)] = {"mean_hops": float(np.mean(hops)), "max_hops": int(np.max(hops))}
    results["graph_hop_stats"] = avg_hops

    return results, trained_models, test_sets


# ==============================================================================
# 5. Experiment 2: Contextual Non-Linear Costs & Adversarial Robustness
# ==============================================================================

def run_experiment_2():
    print("\n=== Running Experiment 2: Noisy/Contextual Observation & Adversarial Robustness ===")
    # Fixed ground-truth non-linear cost mapping
    rng = np.random.RandomState(123)
    W1 = rng.randn(8).astype(np.float32) * 0.45
    M = rng.randn(4, 4).astype(np.float32) * 0.55

    # Part 2A: Varying non-linear context coupling alpha in [0.0, 0.5, 1.0, 1.5, 2.0]
    alphas = [0.0, 0.5, 1.0, 1.5, 2.0]
    part2a = {}

    # Train models at each alpha (or train a unified model; training per alpha gives true capacity comparison)
    saved_alpha15_models = None
    saved_alpha15_test = None

    for alpha in alphas:
        tr = make_dataset(500, n_nodes=20, alpha_context=alpha, context_W1=W1, context_M=M, noise_std=0.05)
        va = make_dataset(80, n_nodes=20, alpha_context=alpha, context_W1=W1, context_M=M, noise_std=0.05)
        te = make_dataset(100, n_nodes=20, alpha_context=alpha, context_W1=W1, context_M=M, noise_std=0.05)

        res_dijk = evaluate_dijkstra_baseline(te, use_obs_weight=True)

        m_gcn = GCNModel(5, hid_dim=64, num_layers=6)
        m_gcn, _ = train_model(m_gcn, tr, va, epochs=55, lr=2.5e-3, batch_size=64, name=f"GCN-a{alpha}")
        res_gcn = evaluate_model(m_gcn, te)

        m_gat = GATModel(5, hid_dim=64, num_layers=6, num_heads=4)
        m_gat, _ = train_model(m_gat, tr, va, epochs=55, lr=2.5e-3, batch_size=64, name=f"GAT-a{alpha}")
        res_gat = evaluate_model(m_gat, te)

        m_nar = NARMinPlusModel(5, default_steps=14, use_learned_cost=True)
        m_nar, _ = train_model(m_nar, tr, va, epochs=50, lr=6e-3, batch_size=64, name=f"NAR-a{alpha}")
        res_nar = evaluate_model(m_nar, te, steps=16)

        # Grey-Box NeuralCost + Exact Dijkstra (uses NAR's learned edge weights inside exact Dijkstra!)
        m_nar.eval()
        gb_maes, gb_nhs, gb_reaches, gb_gaps = [], [], [], []
        with torch.no_grad():
            b_te = collate_batch(te)
            w_hat_batch = m_nar.predict_edge_weights(b_te["node_feat"], b_te["adj"], b_te["w_obs"]).cpu().numpy()
            for idx, item in enumerate(te):
                G_copy = item["nx_graph"].copy()
                for u, v in G_copy.edges():
                    G_copy[u][v]["w_hat"] = float(w_hat_batch[idx, u, v])
                src = item["source"]
                dp, pp, _, _ = dijkstra_with_trace(G_copy, src, weight_key="w_hat")
                dt = item["dist_true"].numpy()
                pt = item["pred_true"].numpy()
                wt = item["w_true"].numpy()
                mask = np.arange(len(dt)) != src
                r, g = reconstruct_path_metrics(pp, src, wt, dt)
                gb_maes.append(float(np.abs(dp - dt).mean()))
                gb_nhs.append(float((pp[mask] == pt[mask]).mean()))
                gb_reaches.append(r)
                gb_gaps.append(g)
        res_gb = {
            "mae": float(np.mean(gb_maes)),
            "next_hop_acc": float(np.mean(gb_nhs) * 100.0),
            "path_reach_rate": float(np.mean(gb_reaches) * 100.0),
            "cost_gap_pct": float(np.mean(gb_gaps) * 100.0),
        }

        part2a[str(alpha)] = {
            "Dijkstra (Nominal)": res_dijk,
            "GCN-6": res_gcn,
            "GAT-6": res_gat,
            "NAR-MinPlus": res_nar,
            "GreyBox (Neural+Dijkstra)": res_gb,
        }
        print(
            f"  [alpha={alpha}] Gap%: Dijk={res_dijk['cost_gap_pct']:.2f}%, "
            f"GCN={res_gcn['cost_gap_pct']:.2f}%, GAT={res_gat['cost_gap_pct']:.2f}%, "
            f"GreyBox={res_gb['cost_gap_pct']:.2f}% | NH%: Dijk={res_dijk['next_hop_acc']:.1f}%, "
            f"GAT={res_gat['next_hop_acc']:.1f}%, GreyBox={res_gb['next_hop_acc']:.1f}%"
        )

        if alpha == 1.0:
            saved_alpha15_models = {"GCN-6": m_gcn, "GAT-6": m_gat, "NAR-MinPlus": m_nar}
            saved_alpha15_test = te

    # Part 2B: Perturbation & Adversarial Robustness on alpha=1.0 models
    # 1) Node Feature Noise / FGSM Adversarial Perturbation
    sigmas = [0.0, 0.1, 0.2, 0.4, 0.6, 0.8]
    feat_robust = {k: {} for k in ["Dijkstra (Nominal)", "GCN-6", "GAT-6", "GreyBox (Neural+Dijkstra)"]}

    for sig in sigmas:
        perturbed_te = []
        for item in saved_alpha15_test:
            new_item = dict(item)
            nf = item["node_feat"].clone()
            noise = torch.randn_like(nf[:, 1:]) * sig
            nf[:, 1:] = nf[:, 1:] + noise
            new_item["node_feat"] = nf
            perturbed_te.append(new_item)

        feat_robust["Dijkstra (Nominal)"][str(sig)] = evaluate_dijkstra_baseline(perturbed_te, use_obs_weight=True)
        feat_robust["GCN-6"][str(sig)] = evaluate_model(saved_alpha15_models["GCN-6"], perturbed_te)
        feat_robust["GAT-6"][str(sig)] = evaluate_model(saved_alpha15_models["GAT-6"], perturbed_te)

        # GreyBox under feature noise
        m_nar = saved_alpha15_models["NAR-MinPlus"]
        m_nar.eval()
        gb_nhs, gb_gaps = [], []
        with torch.no_grad():
            b_te = collate_batch(perturbed_te)
            w_hat_batch = m_nar.predict_edge_weights(b_te["node_feat"], b_te["adj"], b_te["w_obs"]).cpu().numpy()
            for idx, item in enumerate(perturbed_te):
                G_copy = item["nx_graph"].copy()
                for u, v in G_copy.edges():
                    G_copy[u][v]["w_hat"] = float(w_hat_batch[idx, u, v])
                src = item["source"]
                _, pp, _, _ = dijkstra_with_trace(G_copy, src, weight_key="w_hat")
                dt = item["dist_true"].numpy()
                pt = item["pred_true"].numpy()
                wt = item["w_true"].numpy()
                mask = np.arange(len(dt)) != src
                _, g = reconstruct_path_metrics(pp, src, wt, dt)
                gb_nhs.append(float((pp[mask] == pt[mask]).mean()))
                gb_gaps.append(g)
        feat_robust["GreyBox (Neural+Dijkstra)"][str(sig)] = {
            "next_hop_acc": float(np.mean(gb_nhs) * 100.0),
            "cost_gap_pct": float(np.mean(gb_gaps) * 100.0),
        }

    # 2) Structural Edge Drop Perturbation (tested on clean symbolic models from Exp 1 or alpha=0)
    # Use alpha=1.0 test set: randomly remove p_drop fraction of non-bridge edges
    drop_rates = [0.0, 0.05, 0.10, 0.15, 0.20]
    struct_robust = {k: {} for k in ["Dijkstra (Nominal)", "GCN-6", "GAT-6", "GreyBox (Neural+Dijkstra)"]}
    for p_drop in drop_rates:
        drop_te = []
        for item in saved_alpha15_test:
            G = item["nx_graph"].copy()
            edges = list(G.edges())
            random.shuffle(edges)
            target_rem = int(len(edges) * p_drop)
            removed = 0
            for u, v in edges:
                if removed >= target_rem:
                    break
                G.remove_edge(u, v)
                if nx.is_connected(G):
                    removed += 1
                else:
                    G.add_edge(u, v, **item["nx_graph"][u][v])
            t_new = graph_to_tensors(G, item["raw_X"], item["source"], weight_key="w_true")
            t_new["nx_graph"] = G
            t_new["raw_X"] = item["raw_X"]
            drop_te.append(t_new)

        struct_robust["Dijkstra (Nominal)"][str(p_drop)] = evaluate_dijkstra_baseline(drop_te, use_obs_weight=True)
        struct_robust["GCN-6"][str(p_drop)] = evaluate_model(saved_alpha15_models["GCN-6"], drop_te)
        struct_robust["GAT-6"][str(p_drop)] = evaluate_model(saved_alpha15_models["GAT-6"], drop_te)

        m_nar = saved_alpha15_models["NAR-MinPlus"]
        m_nar.eval()
        gb_nhs, gb_gaps = [], []
        with torch.no_grad():
            b_te = collate_batch(drop_te)
            w_hat_batch = m_nar.predict_edge_weights(b_te["node_feat"], b_te["adj"], b_te["w_obs"]).cpu().numpy()
            for idx, item in enumerate(drop_te):
                G_copy = item["nx_graph"].copy()
                for u, v in G_copy.edges():
                    G_copy[u][v]["w_hat"] = float(w_hat_batch[idx, u, v])
                src = item["source"]
                _, pp, _, _ = dijkstra_with_trace(G_copy, src, weight_key="w_hat")
                dt = item["dist_true"].numpy()
                pt = item["pred_true"].numpy()
                wt = item["w_true"].numpy()
                mask = np.arange(len(dt)) != src
                _, g = reconstruct_path_metrics(pp, src, wt, dt)
                gb_nhs.append(float((pp[mask] == pt[mask]).mean()))
                gb_gaps.append(g)
        struct_robust["GreyBox (Neural+Dijkstra)"][str(p_drop)] = {
            "next_hop_acc": float(np.mean(gb_nhs) * 100.0),
            "cost_gap_pct": float(np.mean(gb_gaps) * 100.0),
        }

    return {"part2a_contextual": part2a, "part2b_feature_noise": feat_robust, "part2b_edge_drop": struct_robust}


# ==============================================================================
# 6. Experiment 3: Quantitative Interpretability & Case Study Visualization Data
# ==============================================================================

def compute_gnn_explainer_mask(model, item, target_node: int, steps: int = 80, lr: float = 0.1):
    """
    GNNExplainer-style soft edge-mask optimization for a black-box GNN on target node distance.
    Finds symmetric edge mask M in [0,1] preserving d_hat(target) while maximizing sparsity.
    """
    model.eval()
    adj = item["adj"].unsqueeze(0).to(DEVICE)
    w_obs = item["w_obs"].unsqueeze(0).to(DEVICE)
    nf = item["node_feat"].unsqueeze(0).to(DEVICE)
    N = adj.shape[1]

    with torch.no_grad():
        orig_dist, _ = model(nf, adj, w_obs)
        orig_val = orig_dist[0, target_node].detach()

    mask_logits = nn.Parameter(torch.zeros(N, N, device=DEVICE))
    opt = torch.optim.Adam([mask_logits], lr=lr)

    for _ in range(steps):
        m = torch.sigmoid(mask_logits)
        m_sym = 0.5 * (m + m.transpose(0, 1)) * adj[0]
        # Soft-mask adjacency
        adj_masked = m_sym.unsqueeze(0)
        dist_m, _ = model(nf, adj_masked, w_obs)
        pred_loss = (dist_m[0, target_node] - orig_val).pow(2)
        size_loss = 0.04 * m_sym.sum()
        ent = -(m_sym * torch.log(m_sym.clamp(min=1e-6)) + (1 - m_sym) * torch.log((1 - m_sym).clamp(min=1e-6))) * adj[0]
        ent_loss = 0.02 * ent.sum()
        loss = pred_loss + size_loss + ent_loss
        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        m = torch.sigmoid(mask_logits)
        m_sym = (0.5 * (m + m.transpose(0, 1)) * adj[0]).cpu().numpy()
    return m_sym


def compute_grad_saliency_edges(model, item, target_node: int):
    """Input-edge gradient saliency |d(pred_t)/d(w_obs)| for black-box GCN."""
    model.eval()
    adj = item["adj"].unsqueeze(0).to(DEVICE)
    w_obs = item["w_obs"].unsqueeze(0).to(DEVICE).clone().detach().requires_grad_(True)
    nf = item["node_feat"].unsqueeze(0).to(DEVICE)

    dist_p, _ = model(nf, adj, w_obs)
    dist_p[0, target_node].backward()
    grad = w_obs.grad[0].abs().cpu().numpy()
    grad_sym = 0.5 * (grad + grad.T) * item["adj"].numpy()
    return grad_sym


def run_experiment_3(trained_models, test_sets):
    print("\n=== Running Experiment 3: Quantitative Interpretability & Case Study ===")
    # Evaluate over 60 test graphs of size N=16 (symbolic clean graphs)
    eval_items = test_sets[16][:60]
    m_gcn4 = trained_models["GCN-4"]
    m_gat6 = trained_models["GAT-6"]
    m_nar = trained_models["NAR-MinPlus"]

    ratios = [0.1, 0.2, 0.3, 0.5, 0.7]
    methods = ["Dijkstra (White-Box)", "GAT Attention", "GCN Grad-Saliency", "GCN GNNExplainer", "NAR-MinPlus (Grey-Box)"]
    agg = {
        m: {"path_f1": [], "path_iou": [], "fid_plus": {str(r): [] for r in ratios}, "fid_minus": {str(r): [] for r in ratios}}
        for m in methods
    }

    case_study_data = None

    for idx, item in enumerate(eval_items):
        G = item["nx_graph"]
        src = item["source"]
        # Choose farthest reachable node as target t for rich multi-hop path
        dists_true = item["dist_true"].numpy()
        target = int(np.argmax(dists_true))
        if target == src:
            continue

        true_path = nx.shortest_path(G, source=src, target=target, weight="w_true")
        true_edges = {tuple(sorted((true_path[i], true_path[i + 1]))) for i in range(len(true_path) - 1)}
        k_true = len(true_edges)
        all_edges = [tuple(sorted((u, v))) for u, v in G.edges()]
        if k_true == 0 or len(all_edges) < 4:
            continue

        # 1) Dijkstra score matrix
        dijk_scores = {e: (1.0 if e in true_edges else 0.0) for e in all_edges}

        # 2) GAT attention score matrix
        with torch.no_grad():
            nf = item["node_feat"].unsqueeze(0).to(DEVICE)
            adj = item["adj"].unsqueeze(0).to(DEVICE)
            w_obs = item["w_obs"].unsqueeze(0).to(DEVICE)
            _, _, attn_mat = m_gat6(nf, adj, w_obs, return_attn=True)
            attn_np = attn_mat[0].cpu().numpy()
        gat_scores = {e: float(0.5 * (attn_np[e[0], e[1]] + attn_np[e[1], e[0]])) for e in all_edges}

        # 3) GCN Grad-Saliency
        grad_mat = compute_grad_saliency_edges(m_gcn4, item, target)
        grad_scores = {e: float(grad_mat[e[0], e[1]]) for e in all_edges}

        # 4) GCN GNNExplainer
        expl_mat = compute_gnn_explainer_mask(m_gcn4, item, target, steps=60, lr=0.12)
        expl_scores = {e: float(expl_mat[e[0], e[1]]) for e in all_edges}

        # 5) NAR-MinPlus trace back from target
        with torch.no_grad():
            _, logits_nar = m_nar(nf, adj, w_obs, steps=16)
            preds_nar = logits_nar[0].argmax(dim=-1).cpu().numpy()
        nar_edges = set()
        cur = target
        for _ in range(len(G)):
            p = int(preds_nar[cur])
            if p == cur or p < 0:
                break
            nar_edges.add(tuple(sorted((cur, p))))
            if p == src:
                break
            cur = p
        nar_scores = {e: (1.0 if e in nar_edges else 0.0) for e in all_edges}

        score_map = {
            "Dijkstra (White-Box)": (dijk_scores, None),
            "GAT Attention": (gat_scores, m_gat6),
            "GCN Grad-Saliency": (grad_scores, m_gcn4),
            "GCN GNNExplainer": (expl_scores, m_gcn4),
            "NAR-MinPlus (Grey-Box)": (nar_scores, m_nar),
        }

        for m_name, (sc_dict, model_ref) in score_map.items():
            ranked = sorted(all_edges, key=lambda e: sc_dict[e], reverse=True)
            pred_top = set(ranked[:k_true])
            inter = len(pred_top & true_edges)
            union = len(pred_top | true_edges)
            f1 = 2 * inter / (len(pred_top) + len(true_edges))
            iou = inter / max(1, union)
            agg[m_name]["path_f1"].append(f1)
            agg[m_name]["path_iou"].append(iou)

            # Fidelity+ & Fidelity- across sparsity ratios
            with torch.no_grad():
                if model_ref is None:
                    orig_val = float(dists_true[target])
                else:
                    dp_orig, _ = model_ref(nf, adj, w_obs)
                    orig_val = float(dp_orig[0, target].item())

                for r in ratios:
                    k_r = max(1, int(round(r * len(all_edges))))
                    top_r = set(ranked[:k_r])

                    # Mask out top_r -> Fidelity+ (larger change = higher necessity)
                    adj_drop = item["adj"].clone()
                    adj_keep = torch.zeros_like(item["adj"])
                    for u, v in all_edges:
                        if (u, v) in top_r:
                            adj_drop[u, v] = adj_drop[v, u] = 0.0
                            adj_keep[u, v] = adj_keep[v, u] = 1.0
                        else:
                            adj_keep[u, v] = adj_keep[v, u] = 0.0

                    if model_ref is None:
                        # White-box exact re-evaluation
                        G_drop = G.copy()
                        G_drop.remove_edges_from(list(top_r))
                        d_drop = nx.shortest_path_length(G_drop, src, target, weight="w_true") if nx.has_path(G_drop, src, target) else orig_val * 2.5
                        G_keep = nx.Graph()
                        G_keep.add_nodes_from(G.nodes(data=True))
                        for u, v in top_r:
                            G_keep.add_edge(u, v, **G[u][v])
                        d_keep = nx.shortest_path_length(G_keep, src, target, weight="w_true") if nx.has_path(G_keep, src, target) else orig_val * 2.5
                        fid_p = abs(d_drop - orig_val) / max(0.1, orig_val)
                        fid_m = abs(d_keep - orig_val) / max(0.1, orig_val)
                    else:
                        dp_drop, _ = model_ref(nf, adj_drop.unsqueeze(0).to(DEVICE), w_obs)
                        dp_keep, _ = model_ref(nf, adj_keep.unsqueeze(0).to(DEVICE), w_obs)
                        fid_p = abs(float(dp_drop[0, target].item()) - orig_val) / max(0.1, orig_val)
                        fid_m = abs(float(dp_keep[0, target].item()) - orig_val) / max(0.1, orig_val)

                    agg[m_name]["fid_plus"][str(r)].append(fid_p)
                    agg[m_name]["fid_minus"][str(r)].append(fid_m)

        # Save a clean visual case study with ~4-5 hops
        if case_study_data is None and len(true_path) >= 5:
            pos_dict = {n: G.nodes[n]["pos"].tolist() for n in G.nodes()}
            edges_list = [
                {
                    "u": int(u),
                    "v": int(v),
                    "w": round(float(G[u][v]["w_true"]), 3),
                    "is_true_path": tuple(sorted((u, v))) in true_edges,
                    "gat_attn": round(gat_scores[tuple(sorted((u, v)))], 4),
                    "gcn_expl": round(expl_scores[tuple(sorted((u, v)))], 4),
                    "nar_path": tuple(sorted((u, v))) in nar_edges,
                }
                for u, v in G.edges()
            ]
            case_study_data = {
                "n_nodes": G.number_of_nodes(),
                "source": int(src),
                "target": int(target),
                "true_path": [int(x) for x in true_path],
                "true_dist": round(float(dists_true[target]), 3),
                "pos": pos_dict,
                "edges": edges_list,
            }

    summary = {}
    for m_name in methods:
        summary[m_name] = {
            "path_f1": float(np.mean(agg[m_name]["path_f1"])),
            "path_iou": float(np.mean(agg[m_name]["path_iou"])),
            "fid_plus": {r: float(np.mean(v)) for r, v in agg[m_name]["fid_plus"].items()},
            "fid_minus": {r: float(np.mean(v)) for r, v in agg[m_name]["fid_minus"].items()},
        }
        print(
            f"  [{m_name}] Path F1={summary[m_name]['path_f1']:.3f}, "
            f"IoU={summary[m_name]['path_iou']:.3f}, "
            f"Fid+@0.2={summary[m_name]['fid_plus']['0.2']:.3f}, "
            f"Fid-@0.2={summary[m_name]['fid_minus']['0.2']:.3f}"
        )

    return {"summary": summary, "case_study": case_study_data}


def main():
    set_seed(SEED)
    print(f"Using device: {DEVICE}")
    exp1_res, trained_models, test_sets = run_experiment_1()
    exp2_res = run_experiment_2()
    exp3_res = run_experiment_3(trained_models, test_sets)

    all_results = {
        "device": str(DEVICE),
        "seed": SEED,
        "exp1": exp1_res,
        "exp2": exp2_res,
        "exp3": exp3_res,
    }
    out_path = RESULTS_DIR / "experiment_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\nAll experiments finished! Saved to {out_path}")


if __name__ == "__main__":
    main()
