"""Supervised neural KG retrieval baselines: SubgraphRAG-DDE (ICLR 2025) & InHouse-QGAT."""

from __future__ import annotations

import copy
import time
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from dcqw_rag.graph import QuerySubgraph
from dcqw_rag.metrics import mrr_score

DDE_FEATURE_DIM = 14


def extract_dde_node_features(subg: QuerySubgraph, num_rounds: int = 3) -> np.ndarray:
    """Compute 14-dim Directional Distance Encoding (DDE) + semantic features per node.

    Features (columns 0..13):
      0:      seed indicator s_0 = 1_{seed_vec > 0}
      1..3:   3-round forward row-normalized propagation from s_0
      4..6:   3-round reverse row-normalized propagation from s_0
      7:      inverse seed BFS distance 1 / (1 + seed_dist)
      8..9:   log1p(in_deg)/5, log1p(out_deg)/5
      10:     node semantic similarity align(q, v)
      11..13: max incoming fwd_score, max outgoing fwd_score, mean incident edge relevance
    """
    n = subg.num_nodes
    feats = np.zeros((n, 8 + 2 * num_rounds), dtype=np.float32)
    if n == 0:
        return feats

    s0 = (subg.seed_vec > 0).astype(np.float64)
    feats[:, 0] = s0.astype(np.float32)

    fwd_adj: List[List[int]] = [[] for _ in range(n)]
    rev_adj: List[List[int]] = [[] for _ in range(n)]
    in_deg = np.zeros(n, dtype=np.float64)
    out_deg = np.zeros(n, dtype=np.float64)
    max_in_fwd = np.zeros(n, dtype=np.float64)
    max_out_fwd = np.zeros(n, dtype=np.float64)
    inc_sum = np.zeros(n, dtype=np.float64)
    inc_cnt = np.zeros(n, dtype=np.float64)

    for e in subg.edges:
        fwd_adj[e.u].append(e.v)
        rev_adj[e.v].append(e.u)
        out_deg[e.u] += 1.0
        in_deg[e.v] += 1.0
        rel_sc = float(max(e.fwd_score, e.bwd_score))
        max_out_fwd[e.u] = max(max_out_fwd[e.u], float(e.fwd_score))
        max_in_fwd[e.v] = max(max_in_fwd[e.v], float(e.fwd_score))
        inc_sum[e.u] += rel_sc
        inc_sum[e.v] += rel_sc
        inc_cnt[e.u] += 1.0
        inc_cnt[e.v] += 1.0

    # Forward DDE propagation (columns 1..num_rounds)
    h_f = s0.copy()
    for r in range(num_rounds):
        nxt = np.zeros(n, dtype=np.float64)
        for v in range(n):
            nbrs = rev_adj[v]
            if nbrs:
                nxt[v] = float(np.mean([h_f[u] for u in nbrs]))
        h_f = nxt
        feats[:, 1 + r] = h_f.astype(np.float32)

    # Reverse DDE propagation (columns 1+num_rounds..2*num_rounds)
    h_b = s0.copy()
    for r in range(num_rounds):
        nxt = np.zeros(n, dtype=np.float64)
        for u in range(n):
            nbrs = fwd_adj[u]
            if nbrs:
                nxt[u] = float(np.mean([h_b[v] for v in nbrs]))
        h_b = nxt
        feats[:, 1 + num_rounds + r] = h_b.astype(np.float32)

    base = 1 + 2 * num_rounds
    feats[:, base] = (1.0 / (1.0 + np.maximum(0.0, subg.seed_dist.astype(np.float64)))).astype(np.float32)
    feats[:, base + 1] = (np.log1p(in_deg) / 5.0).astype(np.float32)
    feats[:, base + 2] = (np.log1p(out_deg) / 5.0).astype(np.float32)
    feats[:, base + 3] = subg.node_align.astype(np.float32)
    feats[:, base + 4] = max_in_fwd.astype(np.float32)
    feats[:, base + 5] = max_out_fwd.astype(np.float32)
    feats[:, base + 6] = np.where(inc_cnt > 0, inc_sum / np.maximum(inc_cnt, 1.0), 0.0).astype(np.float32)
    return feats


def _build_gat_tensors(subg: QuerySubgraph, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build node features, edge_index (with self-loops), and 3-dim edge attributes."""
    x = torch.as_tensor(extract_dde_node_features(subg), dtype=torch.float32, device=device)
    n = subg.num_nodes
    src: List[int] = []
    dst: List[int] = []
    e_attr: List[List[float]] = []

    for e in subg.edges:
        src.append(e.u)
        dst.append(e.v)
        e_attr.append([float(e.fwd_score), float(e.bwd_score), 0.0])
        src.append(e.v)
        dst.append(e.u)
        e_attr.append([float(e.bwd_score), float(e.fwd_score), 1.0])

    # Self-loops ensure every destination node has >=1 incoming message (NaN-proof softmax)
    for i in range(n):
        src.append(i)
        dst.append(i)
        e_attr.append([float(subg.node_align[i]), float(subg.node_align[i]), 0.5])

    edge_index = torch.tensor([src, dst], dtype=torch.int64, device=device)
    edge_attr = torch.tensor(e_attr, dtype=torch.float32, device=device)
    return x, edge_index, edge_attr


class SubgraphRAGDDERetriever(nn.Module):
    """Lightweight SubgraphRAG-style MLP scorer (ICLR 2025) over 14-dim DDE + semantic features."""

    def __init__(self, in_dim: int = DDE_FEATURE_DIM, hidden_dim: int = 128, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor | None = None, edge_attr: torch.Tensor | None = None) -> torch.Tensor:
        del edge_index, edge_attr
        return self.net(x).squeeze(-1)


class _EdgeAwareGATLayer(nn.Module):
    """Pure-PyTorch multi-head edge-conditioned graph attention layer."""

    def __init__(self, dim: int, edge_dim: int = 3, n_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        if dim % n_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by n_heads={n_heads}")
        self.n_heads = n_heads
        self.d_head = dim // n_heads
        self.w_node = nn.Linear(dim, dim, bias=False)
        self.w_edge = nn.Linear(edge_dim, n_heads, bias=False)
        self.a_src = nn.Parameter(torch.empty(n_heads, self.d_head))
        self.a_dst = nn.Parameter(torch.empty(n_heads, self.d_head))
        nn.init.xavier_uniform_(self.a_src)
        nn.init.xavier_uniform_(self.a_dst)
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        n = x.size(0)
        src, dst = edge_index[0], edge_index[1]
        h = self.w_node(x).view(n, self.n_heads, self.d_head)

        e_src = (h * self.a_src[None, :, :]).sum(dim=-1)
        e_dst = (h * self.a_dst[None, :, :]).sum(dim=-1)
        logits = F.leaky_relu(e_src[src] + e_dst[dst] + self.w_edge(edge_attr), negative_slope=0.2)

        max_dst = torch.full((n, self.n_heads), -1e9, dtype=x.dtype, device=x.device)
        max_dst.scatter_reduce_(0, dst[:, None].expand(-1, self.n_heads), logits, reduce="amax", include_self=True)
        exp_w = torch.exp(torch.clamp(logits - max_dst[dst], min=-30.0, max=0.0))
        denom = torch.zeros((n, self.n_heads), dtype=x.dtype, device=x.device)
        denom.index_add_(0, dst, exp_w)
        alpha = self.drop(exp_w / torch.clamp(denom[dst], min=1e-12))

        msg = h[src] * alpha.unsqueeze(-1)
        agg = torch.zeros((n, self.n_heads, self.d_head), dtype=x.dtype, device=x.device)
        agg.index_add_(0, dst, msg)
        out = agg.reshape(n, self.n_heads * self.d_head)
        return self.norm(x + F.gelu(out))


class QueryConditionedGAT(nn.Module):
    """2-layer InHouse-QGAT edge-aware Graph Attention Network baseline."""

    def __init__(self, in_dim: int = DDE_FEATURE_DIM, hidden_dim: int = 128, n_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.gat1 = _EdgeAwareGATLayer(hidden_dim, edge_dim=3, n_heads=n_heads, dropout=dropout)
        self.gat2 = _EdgeAwareGATLayer(hidden_dim, edge_dim=3, n_heads=n_heads, dropout=dropout)
        self.head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU(), nn.Linear(hidden_dim // 2, 1))

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        h = self.gat1(h, edge_index, edge_attr)
        h = self.gat2(h, edge_index, edge_attr)
        return self.head(h).squeeze(-1)


def _prepare_cached_graphs(
    items: Sequence[Tuple[QuerySubgraph, Set[int], Set[int]]],
    device: torch.device,
) -> List[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Set[int], Set[int]]]:
    cached = []
    for sg, pos, seeds in items:
        x, edge_index, edge_attr = _build_gat_tensors(sg, device)
        n = sg.num_nodes
        y = torch.zeros(n, dtype=torch.float32, device=device)
        for p in pos:
            y[p] = 1.0
        mask = torch.ones(n, dtype=torch.bool, device=device)
        for s in seeds:
            mask[s] = False
        cached.append((x, edge_index, edge_attr, y, mask, pos, seeds))
    return cached


def train_neural_retriever(
    model_kind: str,
    train_items: Sequence[Tuple[QuerySubgraph, Set[int], Set[int]]],
    val_items: Sequence[Tuple[QuerySubgraph, Set[int], Set[int]]],
    device: str = "cuda",
    lr_grid: Sequence[float] = (3e-3, 1e-3),
    hidden_grid: Sequence[int] = (64, 128),
    epochs: int = 20,
    seed: int = 42,
) -> Tuple[nn.Module, dict]:
    """Train SubgraphRAG-DDE or InHouse-QGAT over a fixed tuning budget on CWQ train/val."""
    if model_kind not in ("subgraphrag_dde", "inhouse_qgat"):
        raise ValueError(f"Unknown model_kind={model_kind}")
    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")

    t0 = time.perf_counter()
    train_cached = _prepare_cached_graphs(train_items, dev)
    val_cached = _prepare_cached_graphs(val_items, dev)

    best_model: nn.Module | None = None
    best_cfg: Dict[str, float] = {}
    best_val_mrr = -1.0
    grid_history: List[dict] = []

    for hidden_dim in hidden_grid:
        for lr in lr_grid:
            torch.manual_seed(seed)
            np.random.seed(seed)
            model: nn.Module = (
                SubgraphRAGDDERetriever(hidden_dim=hidden_dim)
                if model_kind == "subgraphrag_dde"
                else QueryConditionedGAT(hidden_dim=hidden_dim)
            ).to(dev)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

            cfg_best_mrr = -1.0
            cfg_best_state = copy.deepcopy(model.state_dict())
            rng = np.random.default_rng(seed)
            order = np.arange(len(train_cached))

            for ep in range(1, epochs + 1):
                model.train()
                rng.shuffle(order)
                for idx in order:
                    x, ei, ea, y, mask, _, _ = train_cached[int(idx)]
                    if not bool(mask.any().item()):
                        continue
                    logits = model(x, ei, ea)[mask]
                    targets = y[mask]
                    n_pos = float(targets.sum().item())
                    n_neg = float(targets.numel() - n_pos)
                    pw = torch.tensor([min(30.0, max(1.0, n_neg / max(n_pos, 1.0)))], device=dev, dtype=torch.float32)
                    loss = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pw)
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()

                if ep == 1 or ep % 2 == 0 or ep == epochs:
                    model.eval()
                    mrrs = []
                    with torch.no_grad():
                        for x, ei, ea, _, _, pos, seeds in val_cached:
                            probs = torch.sigmoid(model(x, ei, ea)).detach().cpu().numpy().astype(np.float64)
                            mrrs.append(mrr_score(probs, pos, exclude=seeds))
                    val_mrr = float(np.mean(mrrs)) if mrrs else 0.0
                    if val_mrr > cfg_best_mrr:
                        cfg_best_mrr = val_mrr
                        cfg_best_state = copy.deepcopy(model.state_dict())

            grid_history.append({"hidden_dim": int(hidden_dim), "lr": float(lr), "val_mrr": float(cfg_best_mrr)})
            if cfg_best_mrr > best_val_mrr:
                best_val_mrr = cfg_best_mrr
                best_cfg = {"hidden_dim": int(hidden_dim), "lr": float(lr)}
                model.load_state_dict(cfg_best_state)
                best_model = copy.deepcopy(model)

    assert best_model is not None
    best_model.eval()
    n_params = sum(p.numel() for p in best_model.parameters())
    report = {
        "model_kind": model_kind,
        "num_params": int(n_params),
        "train_queries": len(train_cached),
        "val_queries": len(val_cached),
        "epochs_per_cfg": int(epochs),
        "best_config": best_cfg,
        "best_val_mrr": float(best_val_mrr),
        "grid_history": grid_history,
        "train_seconds": float(time.perf_counter() - t0),
    }
    return best_model, report


def score_neural_retriever(
    model: nn.Module,
    subg: QuerySubgraph,
    device: str = "cuda",
) -> np.ndarray:
    """Run inference with a trained SubgraphRAG-DDE or InHouse-QGAT retriever."""
    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    model_dev = next(model.parameters()).device
    if model_dev != dev:
        model = model.to(dev)
    x, ei, ea = _build_gat_tensors(subg, dev)
    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(x, ei, ea)).detach().cpu().numpy().astype(np.float64)
    probs = np.maximum(0.0, probs)
    s = float(probs.sum())
    return probs / s if s > 0 else subg.seed_vec.copy()
